"""Is a Planet order finished downloading? Checked against its own manifest, not a scene count.

Planet writes manifest.json at the order root listing every file it will deliver, with the
exact byte size and md5 of each. That is the authoritative completion test: an expected scene
count is a guess, and a directory listing cannot tell a finished file from one still being
written. Comparing on-disk size against the manifest catches both missing files and truncated
ones, which is the failure that would otherwise flow silently into the extraction as a corrupt
scene.

Exit codes are meant for an `until` polling loop:
    0  complete      every manifest file present at its declared size
    2  in progress   manifest present, files still missing or short
    3  not started   the order directory or its manifest does not exist yet

Note the manifest may appear before the data — it is written early — so the presence of
manifest.json is NOT completion. Note also that an order can settle one or two files short of
its manifest for benign reasons, so --tolerate allows a small shortfall to still count as done.

Usage:
    python -m treespec.check_order WODN a74286e6-254c-412e-9dd2-7bce289d8ac5 [--tolerate 0]
    python -m treespec.check_order --path /g/data/.../WODN/<uuid>
"""
import argparse
import json
import os
import sys
import time

ROOT = "/g/data/xe2/datasets/Planet/Farms"


def check(order_dir, tolerate=0, quiet=False):
    man = os.path.join(order_dir, "manifest.json")
    if not os.path.isdir(order_dir):
        if not quiet:
            print(f"NOT STARTED  no such directory: {order_dir}")
        return 3, {}
    if not os.path.exists(man):
        n = sum(len(f) for _, _, f in os.walk(order_dir))
        if not quiet:
            print(f"NOT STARTED  manifest.json absent ({n} files present so far)")
        return 3, dict(files_on_disk=n)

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
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.path:
        d = a.path
    elif a.site and a.order:
        d = os.path.join(a.root, a.site, a.order)
    else:
        ap.error("give SITE ORDER or --path")

    code, info = check(d, tolerate=a.tolerate, quiet=a.json)
    if a.json:
        print(json.dumps(dict(status={0: "complete", 2: "in_progress", 3: "not_started"}[code],
                              order_dir=d, **info)))
    sys.exit(code)


if __name__ == "__main__":
    main()
