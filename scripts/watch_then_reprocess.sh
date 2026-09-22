#!/bin/bash
# Wait for the WODN backfill to finish downloading, then fire the reprocessing chain.
#
# WHY DETACHED. An agent session's background tasks die with the session -- that is how the
# first download lost four hours. This runs under setsid in its own session, so it survives
# both the session ending and the login shell closing. Once it fires the driver, everything
# downstream is PBS and robust on its own.
#
# It does NOT restart a dead download; planet_resume.sh owns that. This only watches for the
# manifest and then hands off.

source /g/data/xe2/John/geospatenv/bin/activate
cd /g/data/xe2/cb8590/repos/tree-species-full-nora-opus
export PYTHONPATH=src:/g/data/xe2/jb5097/pylibs

SITE=WODN
ORDER=a74286e6-254c-412e-9dd2-7bce289d8ac5
W=/scratch/xe2/jb5097/tree-species-full-nora/growth
LOG=$W/watch_then_reprocess.log
say(){ echo "$(date '+%Y-%m-%d %H:%M')  $*" | tee -a $LOG; }

say "=== watcher started; polling every 10 min, 36 h ceiling ==="

for i in $(seq 1 216); do
  if python -m treespec.check_order $SITE $ORDER --stale-min 999999 >> $LOG 2>&1; then
    say "ORDER COMPLETE — firing reprocess_backfill.sh"
    bash $W/reprocess_backfill.sh >> $LOG 2>&1
    say "driver returned $? (PBS chain submitted; watch $W/reprocess.log)"
    exit 0
  fi
  # surface a dead download, but do not act on it -- planet_resume.sh retries on its own
  if ! pgrep -f "planet_resume.sh$" >/dev/null 2>&1; then
    say "NOTE: planet_resume.sh is no longer running and the order is incomplete."
    say "      Restart it with:  setsid nohup $W/planet_resume.sh > $W/planet_resume_nohup.log 2>&1 &"
    exit 3
  fi
  sleep 600
done

say "=== watcher expired after 36 h without completion ==="
exit 9
