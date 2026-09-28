"""prompt5 long chips — the full ACTmapi aerial record (2004 -> 2026) for every sample crown, as one
row per tree: the earliest capture that covers it, then one capture per year from 2015, then the
LiDAR canopy-height change 2015 -> 2020 and 2020 -> 2025.

Imagery (skills/knowledge/ACT_IMAGERY_ENDPOINTS.md): 24 ImageServers on data4.actmapi (2004-05 ->
2023-09, exportImage) and 10 hosted tile caches on tiles.arcgis.com (2023-11 -> 2026-05, EPSG:7855
tiles). Every capture is fetched at 0.15 m for a 60 x 60 m box on the crown centroid and cached, so
the column choice can be changed without re-fetching. All services share one 0.0746 m grid, so the
series is co-registered; radiometry is NOT consistent between captures (different contractors and
seasons), so each thumbnail gets its own linear stretch and colour differences between dates mean
nothing.

Coverage is tested, not assumed from the service name ("urban" captures reach well into the rural
ACT): a 404 tile, or a chip that is mostly one flat fill colour, counts as "no capture here".

Column rule: earliest = oldest capture with data; year Y (2015..2026) = the LATEST capture in Y with
data (the end-of-year state). Dates are printed on every thumbnail.

Needs internet — run `fetch` on a login / copyq node, not a compute node.

Usage:
  python -m treespec.p5_longchips fetch  --sample output/euc_sample/sample_chips.csv [--threads 8]
  python -m treespec.p5_longchips render --sample output/euc_sample/sample_chips.csv --out output/euc_sample/chips
"""
import argparse, io, json, math, os, time
import numpy as np, pandas as pd

WORK = os.environ.get("P5_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/euc_sample")
CACHE = f"{WORK}/long_cache"
IMG = "https://data4.actmapi.act.gov.au/arcgis/rest/services/ACT_IMAGERY_MGA2020/{}/ImageServer/exportImage"
TIL = "https://tiles.arcgis.com/tiles/E5n4f1VY84i0xSjy/arcgis/rest/services/{}/MapServer"
IMAGESERVERS = ["2004_05_urban_150mm", "2006_09_urban_150mm", "2009_03_urban_100mm", "2012_04_full_100mm",
                "2014_04_urban_100mm", "2015_03_urban_200mm", "2016_03_urban_100mm", "2017_05_full_100mm",
                "2018_03_urban_100mm", "2019_02_urban_50mm", "2019_06_urban_50mm", "2019_10_full_50mm",
                "2020_01_urban_50mm", "2020_04_full_100mm", "2020_06_urban_75mm", "2020_11_urban_75mm",
                "2021_02_full_75mm", "2021_04_urban_100mm", "2021_12_full_75mm", "2022_02_urban_75mm",
                "2022_07_urban_75mm", "2022_12_urban_75mm", "2023_05_urban_75mm", "2023_09_urban_75mm"]
TILESERVICES = ["2023_11_full_75mm", "2024_02_urban_75mm", "2024_09_urban_75mm", "2024_11_full_75mm",
                "2025_03_urban_75mm", "2025_05_urban_75mm", "ACT_Aerial_Imagery_202508",
                "ACT_Aerial_Imagery_202512", "ACT_Aerial_Imagery_202603", "2026_05_urban_75mm"]
HALF = 30.0                  # fetched box half-width (m)
RES = 0.15                   # m; 400 px chips
SHOW = 20.0                  # displayed half-width (m): 40 m thumbnails, the crown fills them
YEARS = list(range(2015, 2027))
INK, INK2, INK3, SURFACE = "#0b0b0b", "#52514e", "#8a8a85", "#fcfcfb"


def cap_date(svc):
    """'2019_10_full_50mm' -> '2019-10'; 'ACT_Aerial_Imagery_202512' -> '2025-12'."""
    if svc.startswith("ACT_Aerial_Imagery_"):
        s = svc.rsplit("_", 1)[1]; return f"{s[:4]}-{s[4:6]}"
    return svc[:7].replace("_", "-")


CAPTURES = sorted(IMAGESERVERS + TILESERVICES, key=cap_date)


def _get(url, params=None, tries=4):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code in (200, 404):
                return r
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    return None


def is_fill(a):
    """True when a chip is mostly one flat colour (outside the capture footprint)."""
    flat = a.reshape(-1, 3)
    vals, cnt = np.unique(flat[:: 7], axis=0, return_counts=True)
    return cnt.max() / cnt.sum() > 0.30 or a.std() < 3


_TI = {}


def tileinfo(svc):
    if svc not in _TI:
        f = f"{CACHE}/_tileinfo_{svc}.json"
        if not os.path.exists(f):
            r = _get(TIL.format(svc), dict(f="json"))
            j = r.json() if r is not None and r.status_code == 200 else {}
            os.makedirs(CACHE, exist_ok=True)
            with open(f + ".tmp", "w") as fh:
                json.dump(j, fh)
            os.replace(f + ".tmp", f)
        _TI[svc] = json.load(open(f))
    return _TI[svc]


def fetch_tiles(svc, cx, cy):
    from PIL import Image
    ti = tileinfo(svc).get("tileInfo")
    if not ti:
        return None
    lod = min(ti["lods"], key=lambda l: abs(l["resolution"] - RES))
    res, L, px = lod["resolution"], lod["level"], ti["rows"]
    ox, oy = ti["origin"]["x"], ti["origin"]["y"]
    span = px * res
    x0, x1, y0, y1 = cx - HALF, cx + HALF, cy - HALF, cy + HALF
    c0, c1 = int((x0 - ox) // span), int((x1 - ox) // span)
    r0, r1 = int((oy - y1) // span), int((oy - y0) // span)
    mos = np.zeros(((r1 - r0 + 1) * px, (c1 - c0 + 1) * px, 3), np.uint8)
    got = 0
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            d = f"{CACHE}/_tiles/{svc}"; f = f"{d}/{L}_{r}_{c}"
            if not (os.path.exists(f + ".jpg") or os.path.exists(f + ".404")):
                os.makedirs(d, exist_ok=True)
                resp = _get(f"{TIL.format(svc)}/tile/{L}/{r}/{c}")
                if resp is None:
                    raise RuntimeError(f"tile fetch failed {svc} {L}/{r}/{c}")
                if resp.status_code == 404 or len(resp.content) < 100:
                    open(f + ".404", "w").close()
                else:
                    tmp = f"{f}.{os.getpid()}.{np.random.randint(1e9)}.tmp.jpg"
                    Image.open(io.BytesIO(resp.content)).convert("RGB").save(tmp, quality=95); os.replace(tmp, f + ".jpg")
            if os.path.exists(f + ".jpg"):
                mos[(r - r0) * px:(r - r0 + 1) * px, (c - c0) * px:(c - c0 + 1) * px] = np.asarray(Image.open(f + ".jpg"))
                got += 1
    if not got:
        return None
    mx0, my1 = ox + c0 * span, oy - r0 * span
    i0, j0 = int(round((my1 - y1) / res)), int(round((x0 - mx0) / res))
    n = int(round(2 * HALF / res))
    a = mos[i0:i0 + n, j0:j0 + n]
    if abs(res - RES) > 1e-3:                       # resample to the common 0.15 m chip
        a = np.asarray(Image.fromarray(a).resize((int(2 * HALF / RES),) * 2, Image.BILINEAR))
    return a


def fetch_image(svc, cx, cy):
    from PIL import Image
    n = int(round(2 * HALF / RES))
    p = dict(bbox=f"{cx - HALF},{cy - HALF},{cx + HALF},{cy + HALF}", bboxSR=7855, imageSR=7855,
             size=f"{n},{n}", format="png", interpolation="RSP_BilinearInterpolation", f="image")
    r = _get(IMG.format(svc), p)
    if r is None:
        raise RuntimeError(f"exportImage failed {svc}")
    if r.status_code == 404 or not r.headers.get("content-type", "").startswith("image"):
        return None
    im = Image.open(io.BytesIO(r.content))
    a = np.asarray(im.convert("RGBA"))
    if (a[..., 3] == 0).mean() > 0.3:
        return None
    return a[..., :3]


def fetch_one(job):
    from PIL import Image
    cid, cx, cy, svc = job
    d = f"{CACHE}/{cid}"; os.makedirs(d, exist_ok=True)
    f = f"{d}/{svc}"
    if os.path.exists(f + ".jpg") or os.path.exists(f + ".none"):
        return "cached"
    try:
        a = fetch_tiles(svc, cx, cy) if svc in TILESERVICES else fetch_image(svc, cx, cy)
    except Exception as ex:
        return f"error {cid} {svc} {ex!r}"
    if a is None or is_fill(a):
        open(f + ".none", "w").close(); return "none"
    tmp = f"{f}.{os.getpid()}.tmp.jpg"
    Image.fromarray(a).save(tmp, quality=92); os.replace(tmp, f + ".jpg")
    return "ok"


def cmd_fetch(a):
    from concurrent.futures import ThreadPoolExecutor
    s = pd.read_csv(a.sample)
    for svc in TILESERVICES:
        tileinfo(svc)
    jobs = [(int(r.crownID), r.cx, r.cy, svc) for r in s.itertuples() for svc in CAPTURES]
    t0, cnt = time.time(), {}
    with ThreadPoolExecutor(a.threads) as ex:
        for i, res in enumerate(ex.map(fetch_one, jobs), 1):
            k = res.split()[0]; cnt[k] = cnt.get(k, 0) + 1
            if k == "error":
                print(res, flush=True)
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} {cnt} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("done", cnt, flush=True)


# ---------------------------------------------------------------- selection + coverage

def available(cid):
    d = f"{CACHE}/{cid}"
    return [c for c in CAPTURES if os.path.exists(f"{d}/{c}.jpg")]


def columns(cid):
    av = available(cid)
    cols = [("earliest", av[0] if av else None)]
    for y in YEARS:
        inyr = [c for c in av if cap_date(c).startswith(str(y))]
        cols.append((str(y), inyr[-1] if inyr else None))
    return cols


def cmd_coverage(a):
    s = pd.read_csv(a.sample)
    rows = []
    for r in s.itertuples():
        d = f"{CACHE}/{int(r.crownID)}"
        rows.append({"crownID": int(r.crownID), "treatment": r.treatment,
                     **{c: ("data" if os.path.exists(f"{d}/{c}.jpg") else "none" if os.path.exists(f"{d}/{c}.none") else "missing")
                        for c in CAPTURES}})
    cov = pd.DataFrame(rows)
    cov.to_csv(f"{a.out}/long_coverage.csv", index=False)
    summ = pd.DataFrame({c: cov[c].value_counts() for c in CAPTURES}).T.fillna(0).astype(int)
    print(summ.to_string())
    ea = pd.Series([columns(int(c))[0][1] for c in cov.crownID]).map(lambda v: cap_date(v) if v else "none")
    print("earliest capture per tree:", ea.value_counts().sort_index().to_dict())


# ---------------------------------------------------------------- rendering

def load_chip(cid, svc):
    from PIL import Image
    return np.asarray(Image.open(f"{CACHE}/{cid}/{svc}.jpg"))


def stretch(a):
    lo, hi = np.percentile(a, (1, 99))
    return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def crop_img(a):
    n = a.shape[0]; k = int(round((HALF - SHOW) / (2 * HALF) * n))
    return a[k:n - k, k:n - k]


def chm_window(f, tile, cx, cy):
    """SHOW-half-width window of a 0.5 m tile CHM (row 0 = north)."""
    if not os.path.exists(f):
        return None
    c = np.load(f).astype(np.float32)
    e, n = (int(v) for v in tile.split("_"))
    j, i, h = int((cx - e) / 0.5), int((n + 1000 - cy) / 0.5), int(SHOW / 0.5)
    out = np.full((2 * h, 2 * h), np.nan, np.float32)
    ii0, jj0 = max(i - h, 0), max(j - h, 0); ii1, jj1 = min(i + h, c.shape[0]), min(j + h, c.shape[1])
    out[ii0 - (i - h):ii1 - (i - h), jj0 - (j - h):jj1 - (j - h)] = c[ii0:ii1, jj0:jj1]
    return out


def chm_diffs(tile, cx, cy):
    t15, tseg, tt = f"{WORK}/tiles_2015", f"{WORK}/tiles_seg", f"{WORK}/tiles"
    def pick(ep):
        f = f"{tseg}/chm_{tile}_{ep}.npy"
        return f if os.path.exists(f) else f"{tt}/chm_{tile}_{ep}.npy"
    a15, b15 = chm_window(f"{t15}/chm15_{tile}_2015.npy", tile, cx, cy), chm_window(f"{t15}/chm15_{tile}_2020.npy", tile, cx, cy)
    a20, b25 = chm_window(pick(2020), tile, cx, cy), chm_window(pick(2025), tile, cx, cy)
    return (None if a15 is None or b15 is None else b15 - a15), (None if a20 is None or b25 is None else b25 - a20)


def outline(ax, geom, cx, cy, color="#ffffff", lw=0.8):
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    for p in polys:
        xs, ys = p.exterior.xy
        ax.plot(np.asarray(xs) - cx + SHOW, np.asarray(ys) - cy + SHOW, color=color, lw=lw)


def draw_row(axs, r, geom):
    cid = int(r.crownID); ext = (0, 2 * SHOW, 0, 2 * SHOW)
    for ax, (lab, svc) in zip(axs, columns(cid)):
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 2 * SHOW); ax.set_ylim(0, 2 * SHOW)
        for sp in ax.spines.values():
            sp.set_color("#d8d8d4")
        if svc is None:
            ax.text(0.5, 0.5, f"{lab}\nno capture", ha="center", va="center", fontsize=6, color=INK3, transform=ax.transAxes)
            continue
        ax.imshow(stretch(crop_img(load_chip(cid, svc))), extent=ext)
        outline(ax, geom, r.cx, r.cy)
        ax.text(0.03, 0.97, cap_date(svc), ha="left", va="top", fontsize=6.5, color="#ffffff", transform=ax.transAxes,
                bbox=dict(boxstyle="square,pad=0.15", fc="#000000", ec="none", alpha=0.55))
    d1520, d2025 = chm_diffs(r.tile, r.cx, r.cy)
    im = None
    for ax, d, lab in ((axs[-2], d1520, "CHM 2015→20"), (axs[-1], d2025, "CHM 2020→25")):
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 2 * SHOW); ax.set_ylim(0, 2 * SHOW)
        if d is None:
            ax.text(0.5, 0.5, f"{lab}\nno LiDAR", ha="center", va="center", fontsize=6, color=INK3, transform=ax.transAxes)
            continue
        im = ax.imshow(d, extent=ext, cmap="RdBu", vmin=-5, vmax=5)
        outline(ax, geom, r.cx, r.cy, color=INK)
        ax.text(0.03, 0.97, lab, ha="left", va="top", fontsize=6.5, color=INK, transform=ax.transAxes,
                bbox=dict(boxstyle="square,pad=0.15", fc="#ffffff", ec="none", alpha=0.7))
    return im


def row_label(r):
    vr = r.visual_rating if isinstance(getattr(r, "visual_rating", None), str) else "not reviewed"
    return (f"{int(r.crownID)}\n{vr}\nrel LAIe {r.r_laie:.2f}\nΔp95 {r.d_p95:+.1f} m\nloss {r.loss_composite:+.1f}")


NCOL = 1 + len(YEARS) + 2


def cmd_render(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, geopandas as gpd
    chips = pd.read_csv(a.sample)
    full = pd.read_csv(a.full)[["crownID", "visual_rating", "r_laie", "d_p95", "loss_composite"]]
    s = chips.merge(full, on="crownID", how="left")
    geoms = gpd.read_file(a.geoms).set_index("crownID").geometry
    heads = ["earliest"] + [str(y) for y in YEARS] + ["ΔCHM 2015→20", "ΔCHM 2020→25"]
    for trt, grp in s.groupby("treatment"):
        grp = grp.sort_values("loss_composite")
        done = grp.crownID.map(lambda c: all(os.path.exists(f"{CACHE}/{int(c)}/{v}.jpg") or os.path.exists(f"{CACHE}/{int(c)}/{v}.none")
                                             for v in CAPTURES))
        if not done.all():
            print(f"{trt}: {(~done).sum()} trees not fully fetched yet — skipped", flush=True)
            grp = grp[done]
        d = f"{a.out}/{trt}_long"; os.makedirs(d, exist_ok=True)
        # one strip per tree
        for r in grp.itertuples():
            png = f"{d}/{trt}_{int(r.crownID)}_long.png"
            if os.path.exists(png) and not a.overwrite:
                continue
            fig, axs = plt.subplots(1, NCOL, figsize=(NCOL * 1.35, 1.9))
            fig.patch.set_facecolor(SURFACE)
            im = draw_row(axs, r, geoms.loc[int(r.crownID)])
            for ax, h in zip(axs, heads):
                ax.set_title(h, fontsize=7, color=INK2)
            fig.suptitle(f"{trt.upper()} · crown {int(r.crownID)} · {r.label}", x=0.005, ha="left", fontsize=8, color=INK)
            fig.subplots_adjust(left=0.005, right=0.995, top=0.72, bottom=0.03, wspace=0.04)
            fig.savefig(png, dpi=110, facecolor=SURFACE); plt.close(fig)
        # contact sheets: rows = trees
        per = a.rows
        pages = [grp.iloc[i:i + per] for i in range(0, len(grp), per)]
        for pi, page in enumerate(pages):
            fig, axs = plt.subplots(len(page), NCOL + 1, figsize=((NCOL + 1) * 1.3, len(page) * 1.32 + 0.9), squeeze=False,
                                    gridspec_kw=dict(width_ratios=[1.25] + [1] * NCOL))
            fig.patch.set_facecolor(SURFACE)
            for k, h in enumerate(heads):
                axs[0, k + 1].set_title(h, fontsize=8, color=INK2)
            for i, r in enumerate(page.itertuples()):
                axs[i, 0].axis("off")
                axs[i, 0].text(0.0, 0.5, row_label(r), ha="left", va="center", fontsize=6.8, color=INK, transform=axs[i, 0].transAxes)
                draw_row(axs[i, 1:], r, geoms.loc[int(r.crownID)])
            fig.suptitle(f"{trt.upper()} — aerial record 2004→2026 and LiDAR height change — page {pi + 1}/{len(pages)} "
                         f"({len(grp)} trees, most loss first)", x=0.005, y=1 - 0.08 / (len(page) * 1.32 + 0.9), ha="left", va="top", fontsize=11, color=INK)
            fig.text(0.005, 0.003, "40 × 40 m, north up; white line = 2020 crown polygon. Each thumbnail stretched on its own — "
                     "colour is not comparable between dates. Year column = latest ACTmapi capture that year. "
                     "ΔCHM: blue gain, red loss, ±5 m. Imagery CC BY 4.0 ACT Government & survey contractors.",
                     fontsize=7, color=INK3)
            fig.subplots_adjust(left=0.005, right=0.998, top=1 - 0.75 / (len(page) * 1.32 + 0.9),
                                bottom=0.25 / (len(page) * 1.32 + 0.9), wspace=0.04, hspace=0.06)
            fig.savefig(f"{a.out}/contact_{trt}_long_p{pi + 1:02d}.png", dpi=140, facecolor=SURFACE); plt.close(fig)
        print(trt, len(grp), "trees,", len(pages), "pages", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "coverage", "render"])
    ap.add_argument("--sample", required=True)
    ap.add_argument("--full", default="output/euc_sample/sample.csv")
    ap.add_argument("--geoms", default=f"{WORK}/sample_geoms.gpkg")
    ap.add_argument("--out", default="output/euc_sample/chips")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.limit:
        tmp = f"{WORK}/_sample_limit.csv"; pd.read_csv(a.sample).head(a.limit).to_csv(tmp, index=False); a.sample = tmp
    {"fetch": cmd_fetch, "coverage": cmd_coverage, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
