#!/bin/bash
# prompt3 Stage A2 — per-crown structural metrics for both epochs, all crown-bearing tiles.
#
#   usage: bash jobs/submit_lidar_a2.sh [NCHUNK] [NCPUS] [MEM] [WALLTIME]
#
# The tile list is $W/tiles_both.txt, built by the A1 index step: 377 tiles that carry
# labelled crowns and have LAZ in BOTH epochs (all 118,375 crowns are covered). Tiles are
# dealt round-robin across chunks rather than sliced in blocks, so each job gets a mix of
# dense and sparse tiles and the chunks finish at roughly the same time.
#
# prompt3 §1 caps concurrency at 20 jobs, so NCHUNK defaults to 20.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
W=/scratch/xe2/jb5097/tree-species-full-nora
NCHUNK=${1:-20}; NC=${2:-4}; MEM=${3:-32GB}; WT=${4:-06:00:00}
mkdir -p $W/logs $W/jobids $W/chunks $W/crown_stats $W/chm

# Deal tiles round-robin, skipping any tile whose stats parquet already exists, so a
# resubmission after a partial failure does not recompute finished tiles.
rm -f $W/chunks/tiles_*.txt
i=0
while read -r t; do
  [ -z "$t" ] && continue
  [ -f "$W/crown_stats/stats_${t}.parquet" ] && continue
  echo "$t" >> $W/chunks/tiles_$((i % NCHUNK)).txt
  i=$((i+1))
done < $W/tiles_both.txt
echo "tiles to process: $i  across up to $NCHUNK chunks"

for f in $W/chunks/tiles_*.txt; do
  c=$(basename "$f" .txt | sed 's/tiles_//')
  n=$(wc -l < "$f")
  CF=$W/jobids/cmd_a2_${c}.sh
  echo "python -u -m treespec.lidar_chm --tiles $f --out $W/crown_stats --chm-out $W/chm" > $CF
  jid=$(qsub -N tsl_a2_$c -l ncpus=$NC -l mem=$MEM -l walltime=$WT \
        -v TREESPEC_REPO=$TREESPEC_REPO,CMDFILE=$CF -o $W/logs/a2_${c}.o jobs/run_lidar.pbs)
  echo "$jid a2_$c ntiles=$n $(date)" | tee -a $W/jobids/lidar.txt
done
