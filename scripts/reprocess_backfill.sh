#!/bin/bash
# Fold the WODN backfill into the prompt4 analysis, end to end.
#
# RUN ONLY AFTER check_order reports COMPLETE. This is a driver: it submits a self-chaining PBS
# pipeline and returns immediately. Follow progress in $W/reprocess.log.
#
# WHAT IS AND IS NOT REDONE. The growth response comes from LiDAR, which has not changed, so
# Stages 1 and 2 are NOT re-run -- oaks.gpkg and oak_lidar_features.csv stand, and that is most
# of the compute. Only the predictor side rebuilds.
#
# THE CHAIN, and why it is shaped this way. Each stage submits the next, because PBS needs the
# job ids of a dependency at submission time and the shard counts differ per stage:
#
#   A  extract_ps        10 parallel shards   (needs prep_allcrowns first -- see below)
#   B  assemble + Stage 3                     afterany A
#   C  Stage 4 phenology 20 parallel shards   afterany B      <- 20-wide, NOT sequential:
#   D  collect + 6 + 7 + 8 + figures          afterany C         each shard is up to 4 h
#
# prep_allcrowns must precede extract_ps: the ring-exclusion mask is per order footprint and
# does not exist for a new order. Stage 6 must precede Stage 7 because it applies the retention
# gate, and crossing that gate is the entire point of the backfill -- it is the first result
# worth reading.

set -uo pipefail
source /g/data/xe2/John/geospatenv/bin/activate
cd /g/data/xe2/cb8590/repos/tree-species-full-nora-opus
export PYTHONPATH=src:/g/data/xe2/jb5097/pylibs
# The default treespec scratch belongs to cb8590 and is mode 2755, so prep_allcrowns,
# extract_ps and assemble all fail on it with "Permission denied". The mirror below is owned
# by this user and symlinks every existing input, so reads see all twelve orders while writes
# land somewhere they are allowed to.
export TREESPEC_SCRATCH=/scratch/xe2/jb5097/tree-species-full-nora

SITE=WODN
PREFIX=a74286e6
ORDER=a74286e6-254c-412e-9dd2-7bce289d8ac5
REPO=/g/data/xe2/cb8590/repos/tree-species-full-nora-opus
W=/scratch/xe2/jb5097/tree-species-full-nora/growth
LOG=$W/reprocess.log
mkdir -p $W/logs $W/jobids
say(){ echo "$@" | tee -a $LOG; }

say "=== reprocess driver started $(date '+%Y-%m-%d %H:%M') ==="

# ---------------------------------------------------------------- gate
if ! python -m treespec.check_order $SITE $ORDER --stale-min 999999 >> $LOG 2>&1; then
  say "ABORT: order is not complete. Run check_order $SITE $ORDER for detail."
  exit 1
fi
say "order complete; verifying every raster opens (size cannot catch a broken TIFF directory)"
if ! python -m treespec.check_order $SITE $ORDER --verify --stale-min 999999 >> $LOG 2>&1; then
  say "ABORT: corrupt rasters present. Re-run planet_resume.sh to re-fetch them, then retry."
  say "       (check_order --verify --delete-corrupt will list and remove them)"
  exit 2
fi
say "all rasters readable; proceeding"

PRE='source /g/data/xe2/John/geospatenv/bin/activate
cd '"$REPO"'
export PYTHONPATH=src:/g/data/xe2/jb5097/pylibs
export OMP_NUM_THREADS=${NCPUS:-1}
export TREESPEC_SCRATCH=/scratch/xe2/jb5097/tree-species-full-nora
L='"$W"'/reprocess.log
say(){ echo "$@" | tee -a $L; }'

# ---------------------------------------------------------------- 0. ring-exclusion mask
say "--- [0] prep_allcrowns (idempotent, ~10 min)"
python -u -m treespec.prep_allcrowns $SITE $PREFIX >> $W/logs/prep_allcrowns.log 2>&1
rc=$?
say "    exit=$rc"
MASK=$TREESPEC_SCRATCH/crowns/allcrowns_${SITE}_${PREFIX}.tif
if [ $rc -ne 0 ] || [ ! -s "$MASK" ]; then
  say "ABORT: prep_allcrowns failed (exit=$rc) or the mask is missing: $MASK"
  say "       extract_ps cannot run without it. See $W/logs/prep_allcrowns.log"
  exit 3
fi
say "    mask built: $(du -h "$MASK" | cut -f1)"

# ---------------------------------------------------------------- D: final stage
cat > $W/bf_D.pbs <<PBS
#!/bin/bash
#PBS -N p4_bf_D
#PBS -l ncpus=8
#PBS -l mem=96GB
#PBS -l walltime=08:00:00
#PBS -P xe2
#PBS -l storage=gdata/xe2+scratch/xe2
#PBS -q normalbw
#PBS -j oe
set +e
$PRE
say "--- [D] Stage 4 collect  \$(date '+%H:%M')"
python -u -m treespec.growth_phenology collect; say "    exit=\$?"
say "--- [D] Stage 6 validation + THE RETENTION GATE"
python -u -m treespec.growth_validate --out output/growth_phenology; say "    exit=\$?"
python - <<'PY' 2>&1 | tee -a \$L
import json, os
p = "output/growth_phenology/validation.json"
if os.path.exists(p):
    v = json.load(open(p))
    print("GATE:", v.get("gate_stage7"),
          "| core convergence 2021-2023:", v.get("V5", {}).get("core_convergence_2021_2023"))
PY
say "--- [D] Stage 7 pre-registered tests"
python -u -m treespec.growth_tests --out output/growth_phenology; say "    exit=\$?"
say "--- [D] Stage 8 robustness (bootstrap, ladder, placebo, ICC, H1, derived)"
python -u -m treespec.ndre_robustness; say "    exit=\$?"
say "--- [D] before/after comparison against the 54%-retention snapshot"
python -u -m treespec.compare_backfill; say "    exit=\$?"
say "--- [D] coverage + figures"
python -u -m treespec.coverage_report; say "    exit=\$?"
python -u -m treespec.fig_duration_vs_intensity; say "    exit=\$?"
python -u -m treespec.oak_phylogeny_fig; say "    exit=\$?"
say "=== PIPELINE FINISHED \$(date '+%Y-%m-%d %H:%M') ==="
say "    READ IN THIS ORDER: BACKFILL_COMPARISON.md (what changed), then validation.json GATE,"
say "    then hypothesis_tests.csv. RESULTS_INTERPRETATION.md still describes the OLD sample"
say "    and must be revised by hand against the comparison before it is quoted."
PBS

# ---------------------------------------------------------------- C: Stage 4, 20-wide, submits D
cat > $W/bf_C.pbs <<PBS
#!/bin/bash
#PBS -N p4_bf_C
#PBS -l ncpus=1
#PBS -l mem=16GB
#PBS -l walltime=05:00:00
#PBS -P xe2
#PBS -l storage=gdata/xe2+scratch/xe2
#PBS -q normalbw
#PBS -j oe
set +e
$PRE
say "--- [C] Stage 4 shard \$SHARD/\$NSHARDS start \$(date '+%H:%M')"
python -u -m treespec.growth_phenology --shard "\$SHARD" --nshards "\$NSHARDS"
say "    shard \$SHARD exit=\$?"
PBS

# ---------------------------------------------------------------- B: assemble + Stage 3, submits C and D
cat > $W/bf_B.pbs <<PBS
#!/bin/bash
#PBS -N p4_bf_B
#PBS -l ncpus=4
#PBS -l mem=64GB
#PBS -l walltime=05:00:00
#PBS -P xe2
#PBS -l storage=gdata/xe2+scratch/xe2
#PBS -q normalbw
#PBS -j oe
set +e
$PRE
W=$W
say "--- [B] assemble -> ts2_${SITE}_${PREFIX}.npz  \$(date '+%H:%M')"
python -u -m treespec.assemble $SITE $PREFIX --v2; say "    exit=\$?"
say "--- [B] Stage 3 rebuild oak_timeseries.nc (all orders, globbed)"
python -u -m treespec.growth_timeseries --out output/growth_phenology/oak_timeseries.nc
say "    exit=\$?"
# chain Stage 4 (20-wide) then the final job
IDS=""
for i in \$(seq 0 19); do
  jid=\$(qsub -v SHARD=\$i,NSHARDS=20 \$W/bf_C.pbs)
  IDS="\$IDS:\$jid"
done
say "--- [B] submitted 20 Stage-4 shards:\$IDS"
djid=\$(qsub -W depend=afterany\$IDS \$W/bf_D.pbs)
say "--- [B] submitted final job \$djid"
echo "\$djid" > \$W/jobids/bf_D.jobid
PBS

# ---------------------------------------------------------------- A: extract, 10-wide, then B
cat > $W/bf_A.pbs <<PBS
#!/bin/bash
#PBS -N p4_bf_A
#PBS -l ncpus=4
#PBS -l mem=32GB
#PBS -l walltime=06:00:00
#PBS -P xe2
#PBS -l storage=gdata/xe2+scratch/xe2
#PBS -q normalbw
#PBS -j oe
set +e
$PRE
export OMP_NUM_THREADS=\${NCPUS:-4}
say "--- [A] extract_ps shard \$SHARD/\$NSHARDS start \$(date '+%H:%M')"
python -u -m treespec.extract_ps $SITE $PREFIX --shard "\$SHARD/\$NSHARDS"
say "    shard \$SHARD exit=\$?"
PBS

IDS=""
for i in $(seq 0 9); do
  jid=$(qsub -v SHARD=$i,NSHARDS=10 $W/bf_A.pbs)
  IDS="$IDS:$jid"
done
say "--- [A] submitted 10 extract shards:$IDS"
bjid=$(qsub -W depend=afterany"$IDS" $W/bf_B.pbs)
say "--- [B] queued as $bjid (afterany on extract)"
echo "$bjid" > $W/jobids/bf_B.jobid
say "=== driver done. Watch: tail -f $LOG ==="
