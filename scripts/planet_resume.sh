#!/bin/bash
# Resume the WODN backfill download, surviving dropped connections.
#
# WHY THIS EXISTS. `planet orders download` has no retry. A single
#   httpx.RemoteProtocolError: peer closed connection without sending complete message body
# ends the whole run -- and it then prints "FINISHED DOWNLOAD FOR: <order>", which is false and
# is how a 31%-complete transfer looked finished.
#
# It DOES resume safely, because planet/models.py opens with mode 'xb' and catches
# FileExistsError, so every file already on disk is skipped. But that is keyed on EXISTENCE,
# not completeness: the file that was in flight when the stream died exists, is short, and
# would be skipped forever. So each attempt deletes the casualties before retrying --
# every zero-byte file, plus the newest file after any crash, since that is the one that was
# being written.
#
# Re-downloading costs no Planet quota; the order was already placed.

set -uo pipefail
source /g/data/xe2/John/geospatenv/bin/activate
cd /g/data/xe2/cb8590/repos/tree-species-full-nora-opus
export PYTHONPATH=src

SITE=WODN
ORDER=a74286e6-254c-412e-9dd2-7bce289d8ac5
BASE=/g/data/xe2/datasets/Planet/Farms/$SITE
D=$BASE/$ORDER
W=/scratch/xe2/jb5097/tree-species-full-nora/growth
LOG=$W/planet_resume.log
RAW=$W/planet_resume_raw.log

echo "=== resume run started $(date '+%Y-%m-%d %H:%M') ===" | tee -a $LOG

for attempt in $(seq 1 60); do
  # --- clear the casualties of any previous crash
  Z=$(find $D -type f -size 0 2>/dev/null | wc -l)
  if [ "$Z" -gt 0 ]; then
    echo "  attempt $attempt: deleting $Z zero-byte file(s)" | tee -a $LOG
    find $D -type f -size 0 -delete 2>/dev/null
  fi

  # A file can be full-size-looking and still unreadable: one scene in this order survived at
  # 247 MB of 333 MB with a broken TIFF directory. Size alone misses that class, and because
  # the file exists the client would skip it forever. Verify and drop the unreadable ones.
  if [ $attempt -gt 1 ]; then
    python -m treespec.check_order "$SITE" "$ORDER" --verify --delete-corrupt --stale-min 999999 >> $LOG 2>&1
  fi

  N0=$(find $D -type f 2>/dev/null | wc -l)
  echo "--- attempt $attempt  $(date '+%H:%M')  starting from $N0 files" | tee -a $LOG

  planet orders download "$ORDER" --directory "$BASE" >> $RAW 2>&1
  rc=$?
  N1=$(find $D -type f 2>/dev/null | wc -l)
  echo "    planet exit=$rc   files $N0 -> $N1" | tee -a $LOG

  # --- complete?
  if python -m treespec.check_order "$SITE" "$ORDER" --stale-min 999999 >> $LOG 2>&1; then
    echo "=== DOWNLOAD COMPLETE after $attempt attempt(s) $(date '+%Y-%m-%d %H:%M') ===" | tee -a $LOG
    exit 0
  fi

  # --- crashed mid-file: the newest file is the casualty, drop it so it is re-fetched
  if [ $rc -ne 0 ]; then
    CAS=$(find $D -type f -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)
    if [ -n "$CAS" ]; then
      echo "    dropping in-flight casualty: $(basename "$CAS") ($(stat -c%s "$CAS") bytes)" | tee -a $LOG
      rm -f "$CAS"
    fi
  fi

  # --- no progress at all this attempt: back off harder
  if [ "$N1" -le "$N0" ]; then
    echo "    no progress; backing off 300 s" | tee -a $LOG
    sleep 300
  else
    sleep 20
  fi
done

echo "=== GAVE UP after 60 attempts $(date '+%Y-%m-%d %H:%M') ===" | tee -a $LOG
exit 9
