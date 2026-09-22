"""Prompt 4 Stage 2 — three-epoch LiDAR processing per 2 km cell (2015 / 2020 / 2025).

Everything is done inside 2 km cells because that is the 2015 tiling; a cell takes one 2015
tile and the four 1 km tiles of 2020 and of 2025 that cover it. Every epoch gets the SAME
treatment, in this order, so no step can put a between-epoch offset into a height difference:

  1. own ground model from that epoch's class-2 returns (min-Z on 0.5 m, holes filled);
  2. height normalisation against it;
  3. realised PULSE density (unique gps_time) measured per epoch, and every epoch pulse-thinned
     to the sparsest one — in practice 2015. Measured densities are ~14 / 19 / 42 pts/m2, so
     without this the denser survey reports a taller tree for the same tree;
  4. per-crown statistics from points, for EVERY crown polygon in the cell (oaks and
     everything else — the expected-growth null model needs all genera), plus a 0.5 m CHM;
  5. stable-surface samples for the error budget, written per cell per epoch so the pairwise
     budget is computed afterwards without re-reading LiDAR:
       - open-ground DTM samples: cells with ground returns and nothing above 2 m in ANY
         epoch (a registration / datum check between surveys);
       - roof-like planar cells: >= 8 returns above 2.5 m, height sd < 0.05 m, returns per
         pulse < 1.15, not vegetation-classified — the normalised-height stability check that
         Stage A did with class 6, which 2015 does not classify.

GPS week time in 2015 is fine for pulse counting (unique within a tile) but carries no date —
the tile's leaf state comes from act2015_leafstate_by_tile.csv, not from here.

Usage:
  python -m treespec.lidar_epochs index  --out <dir>            # oak-bearing 2 km cells -> shards
  python -m treespec.lidar_epochs run --cells <file> --out <dir> [--epochs 2015,2020,2025]
"""
import argparse, glob, os, re, time
import numpy as np, pandas as pd

from treespec import paths
from treespec.lidar_chm import (ground_model, normalise, thin_to_density, crown_labels,
                                per_crown_stats, strata_profile, chm_and_rumple, GRID)

LAZ = {2015: "/scratch/xe2/cb8590/elvis-shelterbelts/ACT2015",
       2020: "/scratch/xe2/cb8590/elvis-shelterbelts/ACT2020",
       2025: "/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ"}
CELL = 2000
N = int(CELL / GRID)          # 4000 x 4000 at 0.5 m
CANOPY = 2.0
T0 = time.time()


def log(m): print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


_T2015 = None


def _index_2015():
    """Spatial index of the 2015 tiles, built from LAS HEADERS, not from filenames.

    Filenames are not a safe key for this survey. The 4 ppm territory layer (740 tiles) encodes
    its SW corner correctly, but of the 79 city-centre 8 ppm tiles THREE do not: e.g.
    ACT2015_8ppm-...6826100... sits at E 658000 / N 6066000, nowhere near the 682000 / 6100000 its
    name implies. Globbing by name therefore silently returns the wrong tile for those, and the
    extent mask in read_epoch() then discards every point, leaving a cell with no 2015 data and no
    error. Indexing on the header bounds removes the failure mode entirely.

    The index ships with the package (act2015_tile_index.csv, built by scripts in the engineering
    log) so a re-run does not have to open 819 headers.
    """
    global _T2015
    if _T2015 is None:
        import pandas as pd
        f = os.path.join(os.path.dirname(__file__), "act2015_tile_index.csv")
        _T2015 = pd.read_csv(f) if os.path.exists(f) else None
    return _T2015


def tiles_for(epoch, e, n):
    """LAZ paths covering the 2 km cell with SW corner (e, n)."""
    if epoch == 2015:
        t = _index_2015()
        if t is None:      # no index available: fall back to the (fragile) name glob
            return sorted(glob.glob(f"{LAZ[2015]}/ACT2015_*ppm-C3-AHD_{e // 1000:03d}{n // 1000:04d}_55_*.laz"))
        m = (t.xmin < e + CELL) & (t.xmax > e) & (t.ymin < n + CELL) & (t.ymax > n)
        return sorted(t.loc[m, "path"].tolist())
    out = []
    for de in (0, 1000):
        for dn in (0, 1000):
            ee, nn = e + de, n + dn
            if epoch == 2020:
                out += sorted(glob.glob(f"{LAZ[2020]}/ACT2020-12ppm-C3-AHD_{ee // 1000:03d}{nn // 1000:04d}_55_*.laz"))
            else:
                out += glob.glob(f"{LAZ[2025]}/**/ACT-16ppm_2025_SW_{ee}_{nn}_1k_class_AHD.laz", recursive=True)
    return out


def read_epoch(epoch, e, n):
    import laspy
    xs, ys, zs, cs, gs, rn, nr, it = [], [], [], [], [], [], [], []
    for p in tiles_for(epoch, e, n):
        las = laspy.read(p)
        xs.append(np.asarray(las.x)); ys.append(np.asarray(las.y)); zs.append(np.asarray(las.z))
        cs.append(np.asarray(las.classification)); gs.append(np.asarray(las.gps_time))
        rn.append(np.asarray(las.return_number)); nr.append(np.asarray(las.number_of_returns))
        it.append(np.asarray(las.intensity)); del las
    if not xs:
        return None
    cat = lambda a: np.concatenate(a)
    x, y = cat(xs), cat(ys)
    m = (x >= e) & (x < e + CELL) & (y >= n) & (y < n + CELL)
    return dict(x=x[m], y=y[m], z=cat(zs)[m], cls=cat(cs)[m], gps=cat(gs)[m],
                rn=cat(rn)[m], nr=cat(nr)[m], inten=cat(it)[m])


def pulse_density(d):
    return np.unique(d["gps"]).size / (CELL * CELL)


def stable_samples(x, y, h, cls, nr, ix, iy):
    """Per-0.5 m-cell samples for the error budget (see module docstring)."""
    flat = iy.astype(np.int64) * N + ix
    df = pd.DataFrame({"c": flat, "h": h, "veg": np.isin(cls, (3, 4, 5)), "nr": nr})
    g = df.groupby("c").agg(n=("h", "size"), hmax=("h", "max"), hsd=("h", "std"), hmean=("h", "mean"),
                            veg=("veg", "mean"), nr=("nr", "mean"))
    ground = g[(g.hmax < CANOPY)]                                # nothing above 2 m in this epoch
    roof = g[(g.n >= 8) & (g.hmean >= 2.5) & (g.hsd < 0.05) & (g.nr < 1.15) & (g.veg < 0.05)]
    return ground.index.values.astype(np.int64), roof.index.values.astype(np.int64), roof.hmean.values.astype(np.float32)


def process_cell(e, n, crowns, epochs, out):
    key = f"{e}_{n}"
    data = {ep: read_epoch(ep, e, n) for ep in epochs}
    data = {ep: d for ep, d in data.items() if d is not None and d["x"].size}
    if len(data) < 2:
        log(f"{key}: <2 epochs present — skipped"); return
    dens = {ep: pulse_density(d) for ep, d in data.items()}
    target = min(dens.values())
    sub = crowns.cx[e:e + CELL, n:n + CELL]
    lab_grid = crown_labels(sub, float(e), float(n), grid=GRID, n=N)
    labs = np.asarray(sorted(set(sub.lab.astype(int)))) if len(sub) else np.array([], int)
    diag = dict(cell=key, target_density=round(target, 3), n_crowns=int(labs.size))
    dtms = {}
    for ep, d in data.items():
        dtm = ground_model(d["x"], d["y"], d["z"], d["cls"], float(e), float(n), grid=GRID, n=N)
        h = normalise(d["x"], d["y"], d["z"], dtm, float(e), float(n), grid=GRID, n=N)
        keep = thin_to_density(d["gps"], target / dens[ep] if dens[ep] > 0 else 1.0, seed=ep)
        x, y, h, cls, rn, nr, it = (a[keep] for a in (d["x"], d["y"], h, d["cls"], d["rn"], d["nr"], d["inten"]))
        ix = np.clip(((x - e) / GRID).astype(np.int32), 0, N - 1)
        iy = np.clip(((n + CELL - y) / GRID).astype(np.int32), 0, N - 1)      # row 0 = north edge
        lab_pt = lab_grid[iy, ix]
        if labs.size:
            st = per_crown_stats(lab_pt, h, rn, nr, it, labs)
            st.update(strata_profile(lab_pt, h, labs))
            chm, rump = chm_and_rumple(lab_grid, lab_pt, h, ix, iy, labs, n=N, grid=GRID)
            st["rumple"] = rump
            area_cells = np.array([(lab_grid == l).sum() for l in labs], float) * GRID * GRID
            st["density"] = st["n_returns"] / np.maximum(area_cells, 1)
            st["crown_volume"] = np.array([float(np.nansum(np.where(lab_grid == l, chm, 0))) * GRID * GRID for l in labs], np.float32)
            df = pd.DataFrame(st); df.insert(0, "lab", labs); df.insert(1, "epoch", ep); df.insert(2, "cell", key)
            df["pulse_density_pre"] = dens[ep]; df["pulse_density_post"] = target
            df.to_parquet(f"{out}/stats/stats_{key}_{ep}.parquet", index=False)
            np.save(f"{out}/chm/chm_{key}_{ep}.npy", chm.astype(np.float32))
        gcells, rcells, rh = stable_samples(x, y, h, cls, nr, ix, iy)
        # DTM sampled on the same lattice so open-ground registration can be compared across epochs
        np.savez_compressed(f"{out}/stable/stable_{key}_{ep}.npz", ground_cells=gcells, roof_cells=rcells,
                            roof_h=rh, dtm=dtm.astype(np.float32))
        diag[f"dens_{ep}"] = round(dens[ep], 3); diag[f"npts_{ep}"] = int(x.size)
        del d, x, y, h, cls, rn, nr, it, lab_pt
    diag["seconds"] = round(time.time() - T0, 1)
    pd.DataFrame([diag]).to_csv(f"{out}/diag/diag_{key}.csv", index=False)
    log(f"{key}: done {diag}")


def load_all_crowns():
    import geopandas as gpd
    a = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"), usecols=["crownID", "lab"])
    g = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))[["crownID", "geometry"]]
    g = g.merge(a, on="crownID").dropna(subset=["lab"]); g["lab"] = g.lab.astype(int)
    return g.to_crs("EPSG:7855")


def index(out, per_shard=8):
    a = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"), usecols=["cx", "cy", "sp_list"])
    o = a[a.sp_list.str.startswith("Quercus", na=False)]
    cells = sorted(set(zip((np.floor(o.cx / CELL) * CELL).astype(int), (np.floor(o.cy / CELL) * CELL).astype(int))))
    os.makedirs(f"{out}/shards", exist_ok=True)
    for i in range(0, len(cells), per_shard):
        with open(f"{out}/shards/cells_{i // per_shard:03d}.txt", "w") as f:
            f.write("\n".join(f"{e}_{n}" for e, n in cells[i:i + per_shard]))
    print(f"{len(cells)} oak-bearing 2 km cells -> {(len(cells) + per_shard - 1) // per_shard} shards of {per_shard}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    ix = sub.add_parser("index"); ix.add_argument("--out", required=True); ix.add_argument("--per-shard", type=int, default=8)
    rn = sub.add_parser("run"); rn.add_argument("--cells", required=True); rn.add_argument("--out", required=True)
    rn.add_argument("--epochs", default="2015,2020,2025")
    a = ap.parse_args()
    if a.cmd == "index":
        index(a.out, a.per_shard); return
    for d in ("stats", "chm", "stable", "diag"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    crowns = load_all_crowns()
    epochs = [int(x) for x in a.epochs.split(",")]
    cells = open(a.cells).read().split()
    for c in cells:
        e, n = (int(v) for v in c.split("_"))
        try:
            process_cell(e, n, crowns, epochs, a.out)
        except Exception as ex:                       # one bad cell must not kill the shard
            log(f"{c}: FAILED {type(ex).__name__}: {ex}")
            pd.DataFrame([dict(cell=c, error=f"{type(ex).__name__}: {ex}")]).to_csv(f"{a.out}/diag/fail_{c}.csv", index=False)


if __name__ == "__main__":
    main()
