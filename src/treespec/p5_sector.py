"""prompt5 Stage 4 (PROTOCOL Amendment 7) — is a crown's canopy loss diffuse or confined to one sector?

Blind iteration 2 found that storm limb loss (one sector gone, the rest intact) is the main contaminant
of the affected tail once Amendment 6 is applied. Dieback thins the crown all round; a lost limb takes
out a wedge. This is measured from the LiDAR alone (no imagery, no PlanetScope), on the 0.5 m
density-matched vegetation CHMs already saved by p5_canopy --seg:

  canopy cell  = inside the crown footprint and CHM_2020 > 2 m
  loss cell    = canopy cell with CHM_2025 - CHM_2020 <= -2 m
  sectors      = 8 x 45 deg wedges about the centroid of the 2020 canopy cells
  sec_loss_frac= loss cells / canopy cells, whole crown
  sec_n30      = number of sectors in which >= 30% of canopy cells are loss cells
  sec_conc3    = the largest share of all loss cells that falls in any 3 adjacent sectors (135 deg);
                 1/8 x 3 = 0.375 for loss spread evenly, -> 1.0 for loss confined to one wedge

Output: output/euc_sample/sector_metrics.parquet (crownID + the metrics) for every candidate crown;
--merge adds the columns to euc_canopy.parquet/.gpkg (NaN for non-candidates).
Usage: python -m treespec.p5_sector [--procs 8] [--merge]
"""
import argparse, os
import numpy as np, pandas as pd

WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
TILEDIR = os.environ.get("P5_TILEDIR", "tiles_seg")
OUT = "output/euc_sample"
G, N = 0.5, 2000
LOSS_M, CAN_M, MIN_CELLS = -2.0, 2.0, 20


def load(tile, ep):
    f = f"{WORK}/{TILEDIR}/chmveg_{tile}_{ep}.npy"
    return np.load(f if os.path.exists(f) else f"{WORK}/{TILEDIR}/chm_{tile}_{ep}.npy").astype(np.float32)


def tile_metrics(args):
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    tile, recs = args
    e, n = (int(v) for v in tile.split("_"))
    c20, c25 = load(tile, 2020), load(tile, 2025)
    lab = rasterize([(g, i + 1) for i, (_, g) in enumerate(recs)], out_shape=(N, N),
                    transform=from_origin(e, n + 1000, G, G), fill=0, dtype="int32")
    rows = []
    for i, (cid, _) in enumerate(recs):
        yy, xx = np.nonzero(lab == i + 1)
        h20, h25 = c20[yy, xx], c25[yy, xx]
        can = h20 > CAN_M
        r = dict(crownID=int(cid), sec_n_canopy=int(can.sum()))
        if can.sum() < MIN_CELLS:
            rows.append(r); continue
        y, x, d = yy[can], xx[can], (h25 - h20)[can]
        loss = d <= LOSS_M
        ang = np.arctan2(-(y - y.mean()), x - x.mean())            # row index grows southwards
        sec = ((ang + np.pi) // (np.pi / 4)).astype(int) % 8
        n_can = np.bincount(sec, minlength=8); n_loss = np.bincount(sec[loss], minlength=8)
        frac = np.where(n_can > 0, n_loss / np.maximum(n_can, 1), 0.0)
        tot = n_loss.sum()
        win = [n_loss[[k, (k + 1) % 8, (k + 2) % 8]].sum() for k in range(8)]
        r.update(sec_loss_frac=float(loss.mean()), sec_n30=int((frac >= 0.3).sum()),
                 sec_conc3=float(max(win) / tot) if tot >= MIN_CELLS else np.nan,
                 sec_max_frac=float(frac.max()), sec_min_frac=float(frac[n_can > 0].min()))
        rows.append(r)
    return rows


def main():
    import geopandas as gpd
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NCPUS", 8)))
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    d = gpd.read_parquet(f"{OUT}/euc_canopy.parquet")
    c = d[d.candidate_final]
    jobs = [(t, list(zip(g.crownID, g.geometry))) for t, g in c.groupby("tile")]
    with Pool(a.procs) as p:
        rows = [r for rs in p.map(tile_metrics, jobs, chunksize=2) for r in rs]
    s = pd.DataFrame(rows)
    s.to_parquet(f"{OUT}/sector_metrics.parquet", index=False)
    print(f"{len(s):,} candidate crowns; sec_conc3 quantiles:",
          s.sec_conc3.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
    if a.merge:
        d = d.drop(columns=[x for x in s.columns if x != "crownID" and x in d.columns]).merge(s, on="crownID", how="left")
        d.to_parquet(f"{OUT}/euc_canopy.parquet")
        tmp = f"{OUT}/euc_canopy.tmp.gpkg"
        if os.path.exists(tmp):
            os.remove(tmp)
        d.to_file(tmp, driver="GPKG", layer="crowns"); os.replace(tmp, f"{OUT}/euc_canopy.gpkg")
        print("merged into euc_canopy.parquet/.gpkg")


if __name__ == "__main__":
    main()
