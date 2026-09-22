#!/bin/bash
# Pilot stages of prompts/Claude_prompt_v1.docx.
#   usage: bash jobs/submit_pilot.sh prep          # assemble missing ts2 order + build the composite store
#          bash jobs/submit_pilot.sh stage1 ...    # analysis stages (see PILOT_PLAN.md)
# Every job runs through jobs/run_py.pbs with TREESPEC_TS=ts2 (co-registered extraction).
set -euo pipefail
S=/scratch/xe2/cb8590/tree-species-full-nora
# Resolve the repo root from this script's own location, so the tree can be moved or
# copied without silently operating on a different checkout.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
mkdir -p $S/jobids $S/logs output/pilot

declare -A CMD=(
  [prep]="python -u -m treespec.assemble BELC 0368f287 --v2 && python -u -m treespec.store"
  [stage1]="python -u -m treespec.stage1_qc --out output/pilot/stage1 && python -u -m treespec.stage1_fig --out output/pilot/stage1"
  [stage2]="python -u -m treespec.stage2_ordination --out output/pilot/stage2"
  [stage3]="python -u -m treespec.stage3_taxonomy --out output/pilot/stage3"
  [stage4]="python -u -m treespec.stage4_individual --out output/pilot/stage4"
  [stage5]="python -u -m treespec.stage5_structure --out output/pilot/stage5"
  [stage5chm]="python -u -m treespec.chm2025 --out $S/chm2025"
  [stage6]="python -u -m treespec.stage6_geometry --out output/pilot/stage6"
  [stage6jit]="python -u -m treespec.stage6_jitter --out output/pilot/stage6_jitter"
  [stage3fig]="python -u -m treespec.stage3_fig --out output/pilot/stage3"
  [report]="python -u -m treespec.pilot_report --out output/pilot"
  [gis]="python -u -m treespec.pilot_gis --out output/pilot"
  [stage7]="python -u -m treespec.stage7_preproc --out output/pilot/stage7"
)
declare -A WT=( [prep]=05:00:00 [stage1]=03:00:00 [stage2]=04:00:00 [stage3]=10:00:00 [stage4]=06:00:00 [stage5]=03:00:00 [stage5chm]=06:00:00 [stage6]=10:00:00 [stage6jit]=04:00:00 [stage7]=05:00:00 [stage3fig]=01:00:00 [report]=00:20:00 [gis]=01:00:00 )
declare -A NC=( [prep]=4 [stage1]=4 [stage2]=8 [stage3]=12 [stage4]=8 [stage5]=8 [stage5chm]=8 [stage6]=12 [stage6jit]=8 [stage7]=8 [stage3fig]=4 [report]=1 [gis]=4 )
declare -A MEM=( [prep]=96GB [stage1]=48GB [stage2]=64GB [stage3]=64GB [stage4]=64GB [stage5]=32GB [stage5chm]=32GB [stage6]=64GB [stage6jit]=48GB [stage7]=48GB [stage3fig]=32GB [report]=8GB [gis]=32GB )

for P in "$@"; do
  CF=$S/jobids/cmd_pilot_${P}.sh
  echo "${CMD[$P]} 2>&1 | tee $S/logs/pilot_${P}.live" > $CF
  jid=$(qsub -N pil_$P -l ncpus=${NC[$P]} -l mem=${MEM[$P]} -l walltime=${WT[$P]} \
        -v TREESPEC_REPO=$TREESPEC_REPO,CMDFILE=$CF,TREESPEC_TS=ts2,PYEXTRA=$S/pylibs -o $S/logs/pilot_${P}.o jobs/run_py.pbs)
  echo "$jid pilot_$P $(date)" | tee -a $S/jobids/pilot.txt
done
