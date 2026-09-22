#!/bin/bash
# Submit pilots P1-P3 (CPU, 4 cores normalbw = 5 SU/h). Usage: bash jobs/submit_pilots.sh "ORDERS" [YEARS]
ORDERS=${1:?orders e.g. ARBO/7578f778,BELC/0368f287}; YEARS=${2:-2020,2021,2022}
S=/scratch/xe2/cb8590/tree-species-full-nora; R=output/experiment/pilots; mkdir -p $R
# Resolve the repo root from this script's own location, so the tree can be moved or
# copied without silently operating on a different checkout.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
for P in ${PILOTS:-p1 p2 p3}; do
  CF=$S/jobids/cmd_pilot_$P.sh
  echo "python -u -m treespec.pilots $P --orders $ORDERS --years $YEARS --cv ${CV:-block1km,random} --iters ${ITERS:-150} --out $R/${P}.json 2>&1 | tee $S/logs/${P}.live" > $CF
  jid=$(qsub -N pilot_$P -l ncpus=${NCPUS:-8} -l mem=32GB -l walltime=03:30:00 -v TREESPEC_REPO=$TREESPEC_REPO,CMDFILE=$CF -o $S/logs/pilot_$P.o jobs/run_py.pbs)
  echo "$jid $P $ORDERS $(date)" | tee -a $S/jobids/pilots.txt
done
