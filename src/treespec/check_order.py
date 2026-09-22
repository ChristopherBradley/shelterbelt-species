"""Is a Planet order finished downloading? Checked against its own manifest, not a scene count.

Planet writes manifest.json at the order root listing every file it will deliver, with the
exact byte size and md5 of each. That is the authoritative completion test: an expected scene
count is a guess, and a directory listing cannot tell a finished file from one still being
written. Comparing on-disk size against the manifest catches both missing files and truncated
ones, which is the failure that would otherwise flow silently into the extraction as a corrupt
scene.

manifest.json is written at the END of a delivery, not the start. So its absence does not mean
the order has not begun -- an order can have tens of gigabytes on disk and no manifest. Getting
this backwards is why the first version of this module reported a stalled 19 GB download as
"NOT STARTED" for five hours.

That makes a STALL the state worth detecting: files present, no manifest, and nothing written
for --stale-min minutes. A stall needs human action (restart the delivery), so it exits
non-zero-but-distinct rather than being folded into "in progress", and a polling loop should
break on it exactly as it breaks on completion.

Exit codes are meant for an `until` polling loop:
    0  complete      every manifest file present at its declared size
    2  in progress   actively downloading, or manifest present with files still landing
    3  not started   the order directory does not exist yet
    4  STALLED       files on disk, no manifest, nothing written recently -- needs attention

An order can settle one or two files short of its manifest for benign reasons, so --tolerate
allows a small shortfall to still count as done.

SIZE IS NOT ENOUGH. A dropped connection can leave a raster at its full declared size with a
broken internal TIFF directory -- one such file survived in this order at 247 MB and failed
only on open, and because it existed the client would have skipped it forever. --verify opens
every raster and reports the unreadable ones; --delete-corrupt removes them so the next pass
re-fetches. Run --verify before extraction, always: a corrupt scene that reaches the pipeline
is either a crash or, worse, silent garbage for that date.

Usage:
    python -m treespec.check_order WODN a74286e6-254c-412e-9dd2-7bce289d8ac5 [--stale-min 45]
    python -m treespec.check_order --path /g/data/.../WODN/<uuid>
"""
import argparse
import glob
import json
import os
import sys
import time

ROOT = "/g/data/xe2/datasets/Planet/Farms"


def _scan(order_dir):
    """Files on disk, newest mtime, total bytes, and the obviously-dead ones."""
    n = bytes_ = 0
    newest = 0.0
    empty = []
    for root, _, fs in os.walk(order_dir):
        for f in fs:
            p = os.path.join(root, f)
            try:
                st = os.stat(p)
            except OSError:
                continue
            n += 1
            bytes_ += st.st_size
            newest = max(newest, st.st_mtime)
            if st.st_size == 0:
                empty.append(f)
    return n, bytes_, newest, empty


def verify_rasters(order_dir, delete=False, quiet=False, in_flight_sec=300):
    """Open every raster; a file can be full-size and still be unreadable.

    Files written within `in_flight_sec` are skipped -- they may be downloading right now.
    Returns the list of (name, size, error) for the unreadable ones.
    """
    import rasterio
    d = os.path.join(order_dir, "PSScene")
    if not os.path.isdir(d):
        return []
    now = time.time()
    bad, ok, inflight = [], 0, 0
    for f in sorted(os.listdir(d)):
        if not f.endswith(("SR_8b_clip.tif", "udm2_clip.tif")):
            continue
        p = os.path.join(d, f)
        try:
            if now - os.path.getmtime(p) < in_flight_sec:
                inflight += 1
                continue
            with rasterio.open(p) as s:
                _ = s.bounds, s.count, s.height
            ok += 1
        except OSError:
            continue
        except Exception as e:
            bad.append((f, os.path.getsize(p), str(e).split(":")[-1].strip()[:70]))
    if not quiet:
        print(f"VERIFY       {ok} readable, {len(bad)} corrupt"
              + (f", {inflight} skipped (in flight)" if inflight else ""))
        for f, sz, err in bad:
            print(f"               {sz/1e6:8.1f} MB  {f}")
            print(f"                          {err}")
    if delete:
        for f, _, _ in bad:
            os.remove(os.path.join(d, f))
        if bad and not quiet:
            print(f"               deleted {len(bad)} corrupt file(s) for re-fetch")
    return bad


def check(order_dir, tolerate=0, quiet=False, stale_min=45):
    man = os.path.join(order_dir, "manifest.json")
    if not os.path.isdir(order_dir):
        if not quiet:
            print(f"NOT STARTED  no such directory: {order_dir}")
        return 3, {}

    if not os.path.exists(man):
        n, b, newest, empty = _scan(order_dir)
        idle = (time.time() - newest) / 60 if newest else 0.0
        scenes = len(glob.glob(os.path.join(order_dir, "PSScene", "*_SR_8b_clip.tif")))
        info = dict(files_on_disk=n, gb_have=round(b / 1e9, 1), scenes=scenes,
                    idle_minutes=round(idle), zero_byte=len(empty),
                    last_write=time.strftime("%Y-%m-%d %H:%M", time.localtime(newest)) if newest else None)
        if n and idle >= stale_min:
            if not quiet:
                print(f"STALLED      no manifest; nothing written for {idle/60:.1f} h "
                      f"(last {info['last_write']}). {n} files, {scenes} scenes, "
                      f"{info['gb_have']} GB on disk"
                      + (f", {len(empty)} zero-byte" if empty else ""))
            return 4, info
        if not quiet:
            print(f"IN PROGRESS  no manifest yet; {n} files, {scenes} scenes, "
                  f"{info['gb_have']} GB, last write {idle:.0f} min ago")
        return 2, info

    try:
        files = json.load(open(man)).get("files", [])
    except json.JSONDecodeError:
        if not quiet:
            print("NOT STARTED  manifest.json present but not yet valid JSON (still writing)")
        return 3, {}

    missing, short, done, bytes_have, bytes_want = [], [], 0, 0, 0
    for e in files:
        p = os.path.join(order_dir, e["path"])
        want = int(e.get("size", 0))
        bytes_want += want
        if not os.path.exists(p):
            missing.append(e["path"])
            continue
        have = os.path.getsize(p)
        bytes_have += have
        if want and have < want:
            short.append((e["path"], have, want))
        else:
            done += 1

    scenes = len({e["path"].split("/")[-1][:23] for e in files
                  if e["path"].endswith("_SR_8b_clip.tif")})
    outstanding = len(missing) + len(short)
    info = dict(manifest_files=len(files), complete_files=done, missing=len(missing),
                truncated=len(short), scenes=scenes,
                gb_have=round(bytes_have / 1e9, 1), gb_want=round(bytes_want / 1e9, 1),
                pct=round(100 * bytes_have / bytes_want, 1) if bytes_want else 0.0)

    if not quiet:
        stamp = time.strftime("%Y-%m-%d %H:%M")
        if outstanding <= tolerate:
            print(f"COMPLETE     {stamp}  {done}/{len(files)} files, {scenes} scenes, "
                  f"{info['gb_have']} GB")
        else:
            print(f"IN PROGRESS  {stamp}  {done}/{len(files)} files "
                  f"({info['pct']}% of {info['gb_want']} GB) — "
                  f"{len(missing)} missing, {len(short)} truncated")
            for p, have, want in short[:3]:
                print(f"               short: {p.split('/')[-1]} {have/1e6:.0f}/{want/1e6:.0f} MB")
    return (0 if outstanding <= tolerate else 2), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", nargs="?", help="e.g. WODN")
    ap.add_argument("order", nargs="?", help="full order UUID")
    ap.add_argument("--path", help="order directory, instead of site + order")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--tolerate", type=int, default=0,
                    help="allow this many outstanding files and still call it complete")
    ap.add_argument("--stale-min", type=int, default=45,
                    help="minutes with no write before a manifest-less order counts as stalled")
    ap.add_argument("--verify", action="store_true",
                    help="open every raster and report unreadable ones (size cannot catch these)")
    ap.add_argument("--delete-corrupt", action="store_true",
                    help="with --verify, delete unreadable rasters so they are re-fetched")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.path:
        d = a.path
    elif a.site and a.order:
        d = os.path.join(a.root, a.site, a.order)
    else:
        ap.error("give SITE ORDER or --path")

    if a.verify:
        bad = verify_rasters(d, delete=a.delete_corrupt, quiet=a.json)
        if bad and not a.delete_corrupt:
            sys.exit(5)

    code, info = check(d, tolerate=a.tolerate, quiet=a.json, stale_min=a.stale_min)
    if a.json:
        names = {0: "complete", 2: "in_progress", 3: "not_started", 4: "stalled"}
        print(json.dumps(dict(status=names[code], order_dir=d, **info)))
    sys.exit(code)


if __name__ == "__main__":
    main()
