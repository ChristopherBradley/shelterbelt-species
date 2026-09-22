#!/bin/bash
# Submit sharded extraction jobs for every Canberra PlanetScope order (skip-existing => safe to resubmit).
# Usage: bash jobs/submit_extract.sh [walltime]
WT=${1:-03:00:00}
S=/scratch/xe2/cb8590/tree-species-full-nora
# Resolve the repo root from this script's own location, so the tree can be moved or
# copied without silently operating on a different checkout.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREESPEC_REPO="$PWD"
# order:shards  (shards sized so each job is ~30-60 min on normalbw)
for spec in ${SPECS:-ARBO/7578f778:1 ARBO/47bcb1be:1 ARBO/395f09b7:1 ARBO/7b91fc79:1 BELC/0368f287:2 BELC/541e0de2:3 WODN/270b35fb:3 WODN/dbee3e21:2 MJRA/467a37df:2 MJRA/77144058:1 MJRA/bde194bc:2}; do
  pair=${spec%:*}; n=${spec#*:}; site=${pair%/*}; prefix=${pair#*/}
  for ((i=0;i<n;i++)); do
    jid=$(qsub -N ex_${site:0:2}${prefix:0:4}_$i -l walltime=$WT -l mem=${MEM:-8GB} -v SITE=$site,PREFIX=$prefix,SHARD=$i/$n -o $S/logs/extract${TAG:-}_${site}_${prefix}_$i.o jobs/extract_ps.pbs)
    echo "$jid $pair shard $i/$n $(date)" | tee -a $S/jobids/extract.txt
  done
done
