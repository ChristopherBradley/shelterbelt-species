#!/bin/bash
# Assemble co-registered v2 series for all 11 orders (one job), then submit the E0 gate (P5) and P4-2023 on ts2.
S=/scratch/xe2/cb8590/tree-species-full-nora; R=output/experiment/pilots
# Resolve the repo root from this script's own location, so the tree can be moved or
# copied without silently operating on a different checkout.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
CF=$S/jobids/cmd_assemble_v2.sh
cat > $CF <<'EOC'
for p in ARBO/7578f778 ARBO/47bcb1be ARBO/395f09b7 ARBO/7b91fc79 BELC/0368f287 BELC/541e0de2 WODN/270b35fb WODN/dbee3e21 MJRA/467a37df MJRA/77144058 MJRA/bde194bc; do python -u -m treespec.assemble ${p%/*} ${p#*/} --v2; done
ls -la /scratch/xe2/cb8590/tree-species-full-nora/features/ts2_*.npz
EOC
jid=$(qsub -N ts2_assemble -l ncpus=1 -l mem=14GB -l walltime=02:00:00 -v TREESPEC_REPO=$TREESPEC_REPO,CMDFILE=$CF -o $S/logs/assemble_v2.o jobs/run_py.pbs)
echo "$jid assemble v2 $(date)" | tee -a $S/jobids/extract.txt
echo "After it finishes: bash jobs/submit_gate_v2.sh"
