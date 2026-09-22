#!/bin/bash
# Co-registered (ts2) runs, 2023, four districts:
#   p5 = E0 pipeline-validation gate (leaf habit, known-answer pairs, co-registration summary)
#   p4 = taxonomic levels (species / genus / native-exotic) and where unnamed crowns land
#   p6 = deliverable targets under the location control (xy-only, leave-street-out) and the
#        label-reliability tiers from treespec.labelqa
S=/scratch/xe2/cb8590/tree-species-full-nora; R=output/experiment/pilots
ORD=ARBO/7578f778,BELC/541e0de2,WODN/270b35fb,MJRA/467a37df
# Resolve the repo root from this script's own location, so the tree can be moved or
# copied without silently operating on a different checkout.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
mkdir -p $R
declare -A CV=( [p5]=block1km,lodo,random [p4]=block1km,lodo,random [p6]=block1km,street,lodo,random )
declare -A WT=( [p5]=03:00:00 [p4]=03:00:00 [p6]=05:00:00 )
for P in "${@:-p5 p4 p6}"; do
  CF=$S/jobids/cmd_${P}_v2.sh
  echo "python -u -m treespec.pilots $P --orders $ORD --years 2023 --cv ${CV[$P]} --iters 150 --out $R/${P}_v2_2023.json 2>&1 | tee $S/logs/${P}_v2.live" > $CF
  jid=$(qsub -N gate_${P}v2 -l ncpus=8 -l mem=32GB -l walltime=${WT[$P]} -v TREESPEC_REPO=$TREESPEC_REPO,CMDFILE=$CF,TREESPEC_TS=ts2 -o $S/logs/gate_${P}_v2.o jobs/run_py.pbs)
  echo "$jid $P v2 2023 $(date)" | tee -a $S/jobids/pilots.txt
done
