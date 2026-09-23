"""prompt5 Stage 6 — image chips for candidate crowns, and contact sheets per treatment.

One PNG per tree, eight panels, each 60 x 60 m centred on the crown centroid, polygon outlined:
  1 2023-11 75 mm RGB (ACTmapi tile service 2023_11_full_75mm, fetched at level 12 = 0.149 m;
    CC BY Australian Capital Territory and Aerometrex; mid-interval, inside the 2023-24 dry spell)
  2 2025 RGB and 3 2025 CIR (local 75 mm ECW, cut once per LiDAR tile to 0.15 m GeoTIFF; CIR = NIR/Red/Green,
    band order verified in lidar_chips; these are visual products, never an index)
  4 CHM 2020, 5 CHM 2025 (shared colour scale), 6 CHM 2025 - 2020 (diverging, +-5 m)
  7 side view along E-W and 8 along N-S: 2020 (grey) and 2025 (teal) points in a 3 m strip
A 2020 aerial panel is not drawn: no 2020 imagery was available (runbook D4).
Each chip's panel arrays are cached (npz) so contact sheets assemble without re-reading imagery.

NO PLANETSCOPE is read here.

Usage:
  python -m treespec.p5_chips chips  --sample SAMPLE.csv --out DIR [--limit N]
  python -m treespec.p5_chips sheets --sample SAMPLE.csv --out DIR
SAMPLE.csv needs: crownID, tile, cx, cy, treatment, label (free text for the caption).
"""
import argparse, io, math, os, sys, time
import numpy as np, pandas as pd

WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
SVC = "https://tiles.arcgis.com/tiles/E5n4f1VY84i0xSjy/arcgis/rest/services/2023_11_full_75mm/MapServer"
ORIGIN = (657000.0, 6113000.0); TILE_PX = 512; LEVEL = 12; RES = 0.14929107085191453  # level-12 resolution (m)
HALF = 30.0
TILEDIR = os.environ.get("P5_TILEDIR", "tiles_seg")    # per-tile CHMs / side-view points (seg mode, Amendment 2)
INK, INK2, INK3, SURFACE = "#0b0b0b", "#52514e", "#8a8a85", "#fcfcfb"
C20, C25 = "#8a8a85", "#0d8a7a"


def fetch_2023(cx, cy, cache_dir):
    """Mosaic ACTmapi 2023-11 tiles covering the chip at level 12; returns (rgb uint8, extent)."""
    import requests
    from PIL import Image
    x0, x1, y0, y1 = cx - HALF, cx + HALF, cy - HALF, cy + HALF
    span = TILE_PX * RES
    c0, c1 = int((x0 - ORIGIN[0]) // span), int((x1 - ORIGIN[0]) // span)
    r0, r1 = int((ORIGIN[1] - y1) // span), int((ORIGIN[1] - y0) // span)
    mos = np.zeros(((r1 - r0 + 1) * TILE_PX, (c1 - c0 + 1) * TILE_PX, 3), np.uint8)
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            f = f"{cache_dir}/t2023_{LEVEL}_{r}_{c}.png"
            if not os.path.exists(f):
                for attempt in range(3):
                    try:
                        resp = requests.get(f"{SVC}/tile/{LEVEL}/{r}/{c}", timeout=30)
                        if resp.status_code == 200 and len(resp.content) > 100:
                            tmp = f"{f}.{os.getpid()}.tmp.png"       # atomic: an interrupted run leaves no half file
                            Image.open(io.BytesIO(resp.content)).convert("RGB").save(tmp); os.replace(tmp, f)
                        break
                    except Exception:
                        time.sleep(2)
                time.sleep(0.3)                      # polite to the public service
            if os.path.exists(f):
                from PIL import Image as I
                mos[(r - r0) * TILE_PX:(r - r0 + 1) * TILE_PX, (c - c0) * TILE_PX:(c - c0 + 1) * TILE_PX] = np.asarray(I.open(f))
    # crop mosaic to the chip box
    mx0 = ORIGIN[0] + c0 * span; my1 = ORIGIN[1] - r0 * span
    i0 = int((my1 - y1) / RES); i1 = int((my1 - y0) / RES); j0 = int((x0 - mx0) / RES); j1 = int((x1 - mx0) / RES)
    return mos[i0:i1, j0:j1]


ORTHO_RES = 0.15      # m; chips are 400 px at this resolution, twice the 2023 service's level 12


def mosaic_for(product, y):
    """The 2025 ECW mosaics are northing bands (extents read once with gdalinfo, see METHODS)."""
    ext = pd.read_csv(f"{WORK}/ecw_mosaic_extents.csv")
    m = ext[(ext["product"] == product) & (ext.ymin <= y) & (ext.ymax > y)]
    return m.src.iloc[0] if len(m) else None


def prep_tile_ortho(tile, product, buf=40.0):
    """Cut one 1 km LiDAR tile (+40 m) of the 2025 ECW to a DEFLATE GeoTIFF at 0.15 m, once.
    One ECW decode per tile instead of one per chip (13 s each)."""
    import subprocess
    from treespec.lidar_chips import GDAL_ECW
    e, n = (int(v) for v in tile.split("_"))
    out = f"{WORK}/ortho/{product}_{tile}.tif"
    if os.path.exists(out):
        return out
    os.makedirs(f"{WORK}/ortho", exist_ok=True)
    srcs = sorted({mosaic_for(product, y) for y in (n - buf, n + 500, n + 1000 + buf)} - {None})
    tmp = out + ".tmp.tif"
    if len(srcs) == 1:
        cmd = [GDAL_ECW, "gdal_translate", "-q", "-of", "GTiff", "-tr", str(ORTHO_RES), str(ORTHO_RES),
               "-projwin", str(e - buf), str(n + 1000 + buf), str(e + 1000 + buf), str(n - buf),
               "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", srcs[0], tmp]
    else:          # tile straddles two northing bands: warp both into one grid
        cmd = [GDAL_ECW, "gdalwarp", "-q", "-of", "GTiff", "-tr", str(ORTHO_RES), str(ORTHO_RES),
               "-te", str(e - buf), str(n - buf), str(e + 1000 + buf), str(n + 1000 + buf),
               "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", *srcs, tmp]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env={**os.environ, "ECW_CACHE_MAXMEM": "4000000000"})
    if r.returncode != 0:
        raise RuntimeError(f"ortho prep failed {tile} {product}: {r.stderr[-400:]}")
    os.replace(tmp, out)
    return out


def ecw_chip(cx, cy, product, tile, cid=None):
    """Window of the per-tile ortho GeoTIFF if it exists; otherwise a single-crown ECW cut
    (13 s), cached, so a sample spread over many tiles does not pay a whole-tile decode each."""
    import rasterio
    from rasterio.windows import from_bounds
    f = f"{WORK}/ortho/{product}_{tile}.tif"
    if not os.path.exists(f):
        from treespec.lidar_chips import extract_chip
        f = f"{WORK}/chip_cache/{product}_{cid if cid is not None else f'{cx:.0f}_{cy:.0f}'}.tif"
        if not os.path.exists(f):
            tmp = f + ".tmp.tif"
            if not extract_chip(cx, cy, tmp, product=product, half=HALF + 2):
                return None
            os.replace(tmp, f)
    with rasterio.open(f) as src:
        w = from_bounds(cx - HALF, cy - HALF, cx + HALF, cy + HALF, src.transform)
        a = src.read([1, 2, 3], window=w, boundless=True, fill_value=0)
    return np.moveaxis(a, 0, -1)


def chm_crop(tile, ep, cx, cy):
    f = f"{WORK}/{TILEDIR}/chm_{tile}_{ep}.npy"
    if not os.path.exists(f):
        f = f"{WORK}/tiles/chm_{tile}_{ep}.npy"
    if not os.path.exists(f):
        return None
    c = np.load(f).astype(np.float32)
    e, n = (int(v) for v in tile.split("_"))
    j = int((cx - e) / 0.5); i = int((n + 1000 - cy) / 0.5); h = int(HALF / 0.5)
    out = np.full((2 * h, 2 * h), np.nan, np.float32)
    ii0, jj0 = max(i - h, 0), max(j - h, 0); ii1, jj1 = min(i + h, c.shape[0]), min(j + h, c.shape[1])
    out[ii0 - (i - h):ii1 - (i - h), jj0 - (j - h):jj1 - (j - h)] = c[ii0:ii1, jj0:jj1]
    return out


_PTS = {}


def side_points(tile, cid):
    if tile not in _PTS:
        f = f"{WORK}/{TILEDIR}/pts_{tile}.npz"
        if not os.path.exists(f):
            f = f"{WORK}/tiles/pts_{tile}.npz"
        _PTS.clear()
        _PTS[tile] = dict(np.load(f)) if os.path.exists(f) else {}
    z = _PTS[tile]; out = {}
    for ep in (2020, 2025):
        if f"id{ep}" in z:
            m = z[f"id{ep}"] == cid
            out[ep] = (z[f"x{ep}"][m], z[f"y{ep}"][m], z[f"h{ep}"][m].astype(np.float32), z[f"axis{ep}"][m])
    return out


def outline(ax, geom, cx, cy, color="#ffffff", lw=1.2):
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for p in polys:
        xs, ys = p.exterior.xy
        ax.plot(np.asarray(xs) - cx + HALF, np.asarray(ys) - cy + HALF, color=color, lw=lw)


def render(row, geom, out_png, cache_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cx, cy, tile, cid = row.cx, row.cy, row.tile, int(row.crownID)
    panels = {}
    try:
        panels["rgb2023"] = fetch_2023(cx, cy, cache_dir)
    except Exception:
        panels["rgb2023"] = None
    panels["rgb2025"] = ecw_chip(cx, cy, "RGB", tile, cid)
    panels["cir2025"] = ecw_chip(cx, cy, "CIR", tile, cid)
    panels["chm2020"] = chm_crop(tile, 2020, cx, cy); panels["chm2025"] = chm_crop(tile, 2025, cx, cy)
    sp = side_points(tile, cid)
    np.savez_compressed(out_png.replace(".png", ".npz"), **{k: v for k, v in panels.items() if v is not None})
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.4))
    fig.patch.set_facecolor(SURFACE)
    ext = (0, 2 * HALF, 0, 2 * HALF)
    def img(ax, a, t):
        ax.set_title(t, fontsize=10, color=INK2, loc="left")
        if a is None:
            ax.text(0.5, 0.5, "not available", ha="center", va="center", color=INK3, transform=ax.transAxes)
        else:
            ax.imshow(a, extent=ext, origin="upper")
            outline(ax, geom, cx, cy)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 2 * HALF); ax.set_ylim(0, 2 * HALF)
    img(axs[0, 0], panels["rgb2023"], "2023-11 RGB 0.15 m (ACTmapi)")
    img(axs[0, 1], panels["rgb2025"], "2025 RGB (75 mm source, 0.15 m)")
    img(axs[0, 2], panels["cir2025"], "2025 CIR (NIR/R/G)")
    vmax = np.nanmax([np.nanmax(p) if p is not None else 0 for p in (panels["chm2020"], panels["chm2025"])] + [5])
    for ax, k, t in ((axs[0, 3], "chm2020", "CHM 2020 (m)"), (axs[1, 0], "chm2025", "CHM 2025 (m)")):
        ax.set_title(t, fontsize=10, color=INK2, loc="left")
        if panels[k] is not None:
            im = ax.imshow(panels[k], extent=ext, origin="upper", cmap="viridis", vmin=0, vmax=vmax)
            outline(ax, geom, cx, cy, color="#ffffff"); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_xticks([]); ax.set_yticks([])
    ax = axs[1, 1]; ax.set_title("CHM 2025 − 2020 (m)", fontsize=10, color=INK2, loc="left")
    if panels["chm2020"] is not None and panels["chm2025"] is not None:
        im = ax.imshow(panels["chm2025"] - panels["chm2020"], extent=ext, origin="upper", cmap="RdBu", vmin=-5, vmax=5)
        outline(ax, geom, cx, cy, color=INK); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax.set_xticks([]); ax.set_yticks([])
    for ax, axis, t in ((axs[1, 2], 0, "side view W→E (3 m strip)"), (axs[1, 3], 1, "side view S→N (3 m strip)")):
        ax.set_title(t, fontsize=10, color=INK2, loc="left")
        for ep, col in ((2020, C20), (2025, C25)):
            if ep in sp:
                x, y, h, a = sp[ep]; m = a == axis
                ax.scatter((x if axis == 0 else y)[m], h[m], s=1.2, color=col, alpha=0.55, lw=0, label=str(ep))
        ax.set_xlim(-HALF, HALF); ax.set_xlabel("m from centroid", fontsize=9); ax.set_ylabel("height (m)", fontsize=9)
        ax.legend(loc="upper right", fontsize=8, markerscale=6)
    fig.suptitle(f"{row.treatment.upper()}  ·  crown {cid}  ·  {row.label}", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "10 m grid ticks omitted; chip = 60 × 60 m, north up; white/black line = 2020 crown polygon. "
             "2023-11 imagery CC BY ACT Government & Aerometrex.", fontsize=8, color=INK3)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out_png, dpi=80, facecolor=SURFACE); plt.close(fig)


_G = None


def _one(args):
    r, out, gpath = args
    global _G
    import geopandas as gpd
    if _G is None:
        _G = gpd.read_file(gpath).set_index("crownID").geometry
    d = f"{out}/{r['treatment']}"; os.makedirs(d, exist_ok=True)
    tag = r.get("fname_tag", "")
    png = f"{d}/{r['treatment']}_{int(r['crownID'])}{'_' + str(tag) if isinstance(tag, str) and tag else ''}.png"
    if os.path.exists(png):
        return 0
    try:
        render(pd.Series(r), _G.loc[int(r["crownID"])], png, f"{WORK}/chip_cache"); return 1
    except Exception as ex:
        print("chip failed", r["crownID"], repr(ex), flush=True); return 0


def cmd_chips(a):
    from multiprocessing import Pool
    s = pd.read_csv(a.sample)
    if a.limit:
        s = s.head(a.limit)
    os.makedirs(f"{WORK}/chip_cache", exist_ok=True)
    jobs = [(r, a.out, a.geoms) for r in s.to_dict("records")]
    n = 0
    with Pool(a.procs) as p:
        for k in p.imap_unordered(_one, jobs, chunksize=2):
            n += k
            if n and n % 50 == 0:
                print(f"{n} chips", flush=True)
    print(f"done: {n} new chips", flush=True)


def _precache(r):
    try:
        fetch_2023(r["cx"], r["cy"], f"{WORK}/chip_cache")
        ecw_chip(r["cx"], r["cy"], "RGB", r["tile"], int(r["crownID"]))
    except Exception as ex:
        print("precache failed", r["crownID"], repr(ex), flush=True)
    return 1


def cmd_review(a):
    """Blind review pages: 6 crowns per page, 4 panels each (2023 RGB, 2025 RGB, CHM change, side view).
    Titles carry only the blind id, so the rater cannot see the stratum."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, geopandas as gpd
    from multiprocessing import Pool
    s = pd.read_csv(a.sample)
    os.makedirs(f"{WORK}/chip_cache", exist_ok=True)
    with Pool(a.procs) as p:
        p.map(_precache, s.to_dict("records"), chunksize=1)
    geoms = gpd.read_file(a.geoms).set_index("crownID").geometry
    cache = f"{WORK}/chip_cache"; os.makedirs(cache, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    per = 6
    for pi in range(0, len(s), per):
        page = s.iloc[pi:pi + per]
        fig, axs = plt.subplots(len(page), 4, figsize=(13, 3.25 * len(page)), squeeze=False)
        for row_i, (_, r) in enumerate(page.iterrows()):
            cid = int(r.crownID); g = geoms.loc[cid]
            try:
                a23 = fetch_2023(r.cx, r.cy, cache)
            except Exception:
                a23 = None
            a25 = ecw_chip(r.cx, r.cy, "RGB", r.tile, cid)
            c20, c25 = chm_crop(r.tile, 2020, r.cx, r.cy), chm_crop(r.tile, 2025, r.cx, r.cy)
            sp = side_points(r.tile, cid)
            ext = (0, 2 * HALF, 0, 2 * HALF)
            for k, (arr, t) in enumerate(((a23, "2023-11 RGB"), (a25, "2025 RGB"))):
                ax = axs[row_i, k]
                if arr is not None:
                    ax.imshow(arr, extent=ext); outline(ax, g, r.cx, r.cy)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{r.blind_id}  {t}", fontsize=9, loc="left")
            ax = axs[row_i, 2]
            if c20 is not None and c25 is not None:
                ax.imshow(c25 - c20, extent=ext, cmap="RdBu", vmin=-5, vmax=5); outline(ax, g, r.cx, r.cy, color=INK)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title("CHM 2025 − 2020 (±5 m)", fontsize=9, loc="left")
            ax = axs[row_i, 3]
            for ep, col in ((2020, C20), (2025, C25)):
                if ep in sp:
                    x, y, h, axis = sp[ep]; m = axis == 0
                    ax.scatter(x[m], h[m], s=1, color=col, alpha=0.6, lw=0, label=str(ep))
            ax.set_xlim(-HALF, HALF); ax.set_title("side view W→E", fontsize=9, loc="left"); ax.legend(fontsize=7, markerscale=5)
        fig.tight_layout()
        fig.savefig(f"{a.out}/review_p{pi // per + 1:02d}.png", dpi=72); plt.close(fig)
        print("page", pi // per + 1, flush=True)


def cmd_sheets(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, glob
    s = pd.read_csv(a.sample)
    for trt, grp in s.groupby("treatment"):
        files = []
        for _, r in grp.iterrows():
            f = glob.glob(f"{a.out}/{trt}/{trt}_{int(r.crownID)}*.npz")
            if f:
                files.append((int(r.crownID), f[0], r.get("sheet_tag", "")))
        for key, title, cmap in (("rgb2025", "2025 RGB 75 mm", None), ("chmdiff", "CHM 2025 − 2020 (±5 m)", "RdBu")):
            per = 100
            pages = [files[i:i + per] for i in range(0, len(files), per)] or [[]]
            for pi, page in enumerate(pages):
                ncol = 10; nrow = max(1, math.ceil(len(page) / ncol))
                fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 1.9, nrow * 2.05), squeeze=False)
                for ax in axs.ravel():
                    ax.axis("off")
                for ax, (cid, f, tag) in zip(axs.ravel(), page):
                    z = np.load(f)
                    if key == "chmdiff" and "chm2020" in z and "chm2025" in z:
                        ax.imshow(z["chm2025"] - z["chm2020"], cmap=cmap, vmin=-5, vmax=5)
                    elif key in z:
                        ax.imshow(z[key])
                    ax.set_title(f"{cid}{' ' + tag if isinstance(tag, str) and tag else ''}", fontsize=7, color=INK2)
                fig.suptitle(f"{trt.upper()} — {title} — page {pi + 1}/{len(pages)} ({len(files)} trees)", x=0.01, ha="left", fontsize=12)
                fig.tight_layout(rect=(0, 0, 1, 0.97))
                fig.savefig(f"{a.out}/contact_{trt}_{key}_p{pi + 1:02d}.png", dpi=90); plt.close(fig)
        print(trt, len(files), "trees on contact sheets", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["chips", "sheets", "ortho", "review"])
    ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--geoms", default=None); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NCPUS", 4)))
    a = ap.parse_args()
    if a.cmd == "ortho":        # --sample is a comma list of tiles here
        for t in a.sample.replace("+", ",").split(","):
            for prod in ("RGB", "CIR"):
                print(t, prod, prep_tile_ortho(t, prod), flush=True)
        return
    {"chips": cmd_chips, "sheets": cmd_sheets, "review": cmd_review}[a.cmd](a)


if __name__ == "__main__":
    main()
