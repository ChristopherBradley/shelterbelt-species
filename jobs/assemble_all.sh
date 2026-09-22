#!/bin/bash
# Assemble per-scene npz into per-order time series (one PBS job, loops over orders).
S=/scratch/xe2/cb8590/tree-species-full-nora
# Resolve the repo root from this script's own location, so the tree can be moved or
# copied without silently operating on a different checkout.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
CMD='for p in ARBO/7578f778 ARBO/47bcb1be ARBO/395f09b7 ARBO/7b91fc79 BELC/0368f287 BELC/541e0de2 WODN/270b35fb WODN/dbee3e21 MJRA/467a37df MJRA/77144058 MJRA/bde194bc; do python -u -m treespec.assemble ${p%/*} ${p#*/}; done'
jid=$(qsub -N ts_assemble -l ncpus=1 -l mem=12GB -l walltime=01:30:00 -v CMD="$CMD" -o $S/logs/assemble.o jobs/run_py.pbs)
echo "$jid assemble $(date)" | tee -a $S/jobids/extract.txt
