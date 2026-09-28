"""prompt5 long chips — 0.5 m CHMs for 2015 and 2020 on each sample LiDAR tile, for a 2015 -> 2020
canopy-height-change panel beside the existing 2020 -> 2025 one.

Per 1 km tile `<E>_<N>` (EPSG:7855), under $P5_WORK/tiles_2015/:
  chm15_<E>_<N>_2015.npy, chm15_<E>_<N>_2020.npy   float16, 2000 x 2000, row 0 = north (as p5_canopy)
  diag15_<E>_<N>.json                             pulse densities, thinning target, point counts

WHY EACH CHOICE:
- The 2015 survey is in GDA94 (EPSG:28355). Its x, y are transformed to GDA2020 with pyproj's
  "GDA94 to GDA2020 (1)" Helmert (about +0.5 m E, +1.4 m N here) BEFORE cropping and gridding, so
  a 2015 -> 2020 difference is not a ~1.5 m registration offset (PROJ_NOTES 2026-09-23).
- 2015 tiles are found from their LAS headers (act2015_tile_index.csv), not their names; three
  city-centre tiles are misnamed (lidar_epochs._index_2015).
- Both epochs get their own ground model, and are pulse-thinned to the lower realised pulse density
  of the pair (2015 is ~14 /m2) before the CHM, so the denser survey does not report a taller tree.
  The 2020 CHM here is therefore NOT the one in tiles_seg (thinned against 2025) — each change
  panel pairs CHMs thinned against each other.
- Tiles inside the 2015 structural hole (E 682-684 km, N 6096-6102 km) have no 2015 data and are
  written as diag only.

Usage:  python -m treespec.p5_chm2015 --tiles 693000_6096000,694000_6096000
"""
import argparse, json, os, time
import numpy as np, pandas as pd
from pyproj import Transformer

from treespec import lidar_chm as lc

WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
IDX2015 = "/scratch/xe2/jb5097/tree-species-full-nora/growth/act2015_tile_index.csv"
G, N = 0.5, 2000
BUF = 10.0                     # m read margin around the tile when picking 2015 files (datum shift < 2 m)
T0 = time.time()
_TR = Transformer.from_crs(28355, 7855, always_xy=True)


def log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def _cols(las):
    return dict(x=np.asarray(las.x), y=np.asarray(las.y), z=np.asarray(las.z),
                cls=np.asarray(las.classification), gps=np.asarray(las.gps_time))


def read_2015(e, n):
    import laspy
    t = pd.read_csv(IDX2015)
    m = (t.xmin < e + 1000 + BUF) & (t.xmax > e - BUF) & (t.ymin < n + 1000 + BUF) & (t.ymax > n - BUF)
    parts = []
    for p in t.loc[m, "path"]:
        d = _cols(laspy.read(p))
        k = (d["x"] > e - BUF) & (d["x"] < e + 1000 + BUF) & (d["y"] > n - BUF) & (d["y"] < n + 1000 + BUF)
        d = {c: v[k] for c, v in d.items()}
        d["x"], d["y"] = _TR.transform(d["x"], d["y"])           # GDA94 -> GDA2020
        # gps_time is only unique within a flight file; offset per file so pulses from two files never merge
        d["gps"] = d["gps"] + len(parts) * 1e9
        parts.append(d)
    if not parts:
        return None, 0
    d = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    k = (d["x"] >= e) & (d["x"] < e + 1000) & (d["y"] >= n) & (d["y"] < n + 1000)
    return {c: v[k] for c, v in d.items()}, len(parts)


def read_2020(key):
    import laspy
    p = lc.tile_path(2020, key)
    return _cols(laspy.read(p)) if p else None


def chm(d, e, n, target_pd, seed):
    dtm = lc.ground_model(d["x"], d["y"], d["z"], d["cls"], e, n, grid=G, n=N)
    h = lc.normalise(d["x"], d["y"], d["z"], dtm, e, n, grid=G, n=N)
    keep = lc.thin_to_density(d["gps"], target_pd / d["pd"], seed=seed)
    x, y, h = d["x"][keep], d["y"][keep], h[keep]
    veg = ~np.isin(d["cls"][keep], (7, 18))                     # drop noise classes only; buildings kept, as in tiles_seg chm
    ix = np.clip(((x[veg] - e) / G).astype(np.int32), 0, N - 1)
    iy = np.clip(((n + 1000 - y[veg]) / G).astype(np.int32), 0, N - 1)   # row 0 = north
    c = np.zeros((N, N), np.float32)
    np.maximum.at(c, (iy, ix), np.clip(h[veg], 0, None).astype(np.float32))
    return c


def process(key, out):
    e, n = (int(v) for v in key.split("_"))
    diag = dict(tile=key)
    d15, nfiles = read_2015(e, n)
    d20 = read_2020(key)
    diag.update(n2015_files=nfiles, npts_2015=0 if d15 is None else int(d15["x"].size),
                npts_2020=0 if d20 is None else int(d20["x"].size))
    if d15 is None or d15["x"].size < 1e5 or d20 is None:
        diag["status"] = "no 2015" if d20 is not None else "no 2020"
        log(f"{key}: {diag['status']}")
    else:
        for d in (d15, d20):
            d["pd"] = np.unique(d["gps"]).size / 1e6
        target = min(d15["pd"], d20["pd"])
        diag.update(pd_2015=round(d15["pd"], 2), pd_2020=round(d20["pd"], 2), pd_target=round(target, 2), status="ok")
        for ep, d in ((2015, d15), (2020, d20)):
            np.save(f"{out}/chm15_{key}_{ep}.npy", chm(d, e, n, target, ep).astype(np.float16))
        log(f"{key}: ok {diag}")
    with open(f"{out}/diag15_{key}.json", "w") as f:
        json.dump(diag, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    a = ap.parse_args()
    out = f"{WORK}/tiles_2015"; os.makedirs(out, exist_ok=True)
    for key in a.tiles.split(","):
        if os.path.exists(f"{out}/diag15_{key}.json"):
            continue
        try:
            process(key, out)
        except Exception as ex:
            log(f"{key}: FAILED {ex!r}")


if __name__ == "__main__":
    main()
