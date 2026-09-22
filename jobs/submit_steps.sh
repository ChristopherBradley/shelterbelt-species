#!/bin/bash
# Steps 1-6 of output/reports/METHODS_AND_FINDINGS.md.
#   usage: bash jobs/submit_steps.sh step1 step2 step4 step5      (steps 1-5 are independent)
#          bash jobs/submit_steps.sh step3
#          bash jobs/submit_steps.sh step6                        (run AFTER step3: its feature
#                                                                  set depends on step3's verdict)
S=/scratch/xe2/cb8590/tree-species-full-nora
R=output/experiment/steps
ORD=ARBO/7578f778,BELC/541e0de2,WODN/270b35fb,MJRA/467a37df
# Resolve the repo root from this script's own location, so the tree can be moved or
# copied without silently operating on a different checkout.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
mkdir -p $R $S/jobids $S/logs output/figures/steps

declare -A WT=( [step1]=05:00:00 [step2]=04:00:00 [step3]=06:00:00 [step4]=04:00:00 [step5]=03:00:00 [step6]=08:00:00 [step7]=04:00:00 )
declare -A NC=( [step1]=8 [step2]=8 [step3]=8 [step4]=8 [step5]=8 [step6]=12 [step7]=8 )
declare -A MEM=( [step1]=32GB [step2]=32GB [step3]=48GB [step4]=32GB [step5]=32GB [step6]=64GB [step7]=32GB )
declare -A EXTRA=( [step6]="--n_configs 20 --features ${FEATURES:-composites}" )

for P in "$@"; do
  CF=$S/jobids/cmd_${P}.sh
  echo "python -u -m treespec.improve $P --orders $ORD --years 2023 --iters 150 --min_n 300 ${EXTRA[$P]} --out $R/${P}.json 2>&1 | tee $S/logs/${P}.live" > $CF
  jid=$(qsub -N tsp_$P -l ncpus=${NC[$P]} -l mem=${MEM[$P]} -l walltime=${WT[$P]} \
        -v TREESPEC_REPO=$TREESPEC_REPO,CMDFILE=$CF,TREESPEC_TS=ts2 -o $S/logs/${P}.o jobs/run_py.pbs)
  echo "$jid $P $(date)" | tee -a $S/jobids/steps.txt
done
