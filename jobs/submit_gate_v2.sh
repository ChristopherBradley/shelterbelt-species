#!/bin/bash
# E0 gate (P5) + taxonomic levels (P4) on co-registered ts2 series, 2023, four districts.
S=/scratch/xe2/cb8590/tree-species-full-nora; R=output/experiment/pilots; ORD=ARBO/7578f778,BELC/541e0de2,WODN/270b35fb,MJRA/467a37df
cd /home/147/cb8590/Projects/tree-species-full-nora
for P in p5 p4; do
  CF=$S/jobids/cmd_${P}_v2.sh
  echo "python -u -m treespec.pilots $P --orders $ORD --years 2023 --cv block1km,lodo,random --iters 150 --out $R/${P}_v2_2023.json 2>&1 | tee $S/logs/${P}_v2.live" > $CF
  jid=$(qsub -N gate_${P}v2 -l ncpus=8 -l mem=32GB -l walltime=03:00:00 -v CMDFILE=$CF,TREESPEC_TS=ts2 -o $S/logs/gate_${P}_v2.o jobs/run_py.pbs)
  echo "$jid $P v2 gate 2023 $(date)" | tee -a $S/jobids/pilots.txt
done
