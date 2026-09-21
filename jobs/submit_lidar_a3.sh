#!/bin/bash
# prompt3 Stage A3 — stable-surface error budget, the pre-registered gate.
#
#   usage: bash jobs/submit_lidar_a3.sh [NCHUNK] [NCPUS] [MEM] [WALLTIME]
#
# Runs over the same 377 tiles as A2 so that bias can be tested for spatial structure
# tile by tile, as the pre-registration requires. This is a second pass over the LAZ
# rather than a by-product of A2, because the stable-surface measurement needs point
# CLASSIFICATION, which the per-crown statistics do not retain. It imports the ground
# model, normalisation and thinning from lidar_chm, so the processing chain is identical
# by construction rather than by inspection.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
W=/scratch/xe2/jb5097/tree-species-full-nora
NCHUNK=${1:-20}; NC=${2:-4}; MEM=${3:-16GB}; WT=${4:-02:00:00}
mkdir -p $W/logs $W/jobids $W/chunks_a3 $W/errorbudget

rm -f $W/chunks_a3/tiles_*.txt
i=0
while read -r t; do
  [ -z "$t" ] && continue
  [ -f "$W/errorbudget/eb_${t}.csv" ] && continue
  echo "$t" >> $W/chunks_a3/tiles_$((i % NCHUNK)).txt
  i=$((i+1))
done < $W/tiles_both.txt
echo "tiles to process: $i across up to $NCHUNK chunks"

for f in $W/chunks_a3/tiles_*.txt; do
  c=$(basename "$f" .txt | sed 's/tiles_//')
  n=$(wc -l < "$f")
  CF=$W/jobids/cmd_a3_${c}.sh
  echo "python -u -m treespec.lidar_growth errorbudget --tiles $f --out $W/errorbudget" > $CF
  jid=$(qsub -N tsl_a3_$c -l ncpus=$NC -l mem=$MEM -l walltime=$WT \
        -v TREESPEC_REPO=$TREESPEC_REPO,CMDFILE=$CF -o $W/logs/a3_${c}.o jobs/run_lidar.pbs)
  echo "$jid a3_$c ntiles=$n $(date)" | tee -a $W/jobids/lidar.txt
done
