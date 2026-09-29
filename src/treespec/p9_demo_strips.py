"""prompt9 feasibility — demonstration strips: what the free, national imagery record looks like for a
handful of sequenced trees outside the ACT (per-tree GPS, focus species).

Per tree, one row: every distinct Esri Wayback satellite capture (tile mosaic at the finest zoom that
release serves over the tree: z19 ~0.3 m, z18 ~0.6 m, z17 ~1.2 m), then the current NSW Spatial
Services best-available aerial image (sixmaps/LPI_Imagery_Best export, ~0.1-0.5 m). 80 x 80 m window,
north up, red cross = the sample's GPS point. No georeferencing beyond the services' own.

Output: output/prompt9_feasibility/figures/demo_strips.png, demo_trees.csv
Usage: python -m treespec.p9_demo_strips [--n-per-species 1] [--seed 3]
"""
import argparse, io, math, os
import numpy as np, pandas as pd, requests
from PIL import Image
from treespec import p9_offsite_probe as P

OUT = "output/prompt9_feasibility"
WB_TILE = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{r}/{z}/{y}/{x}"
NSW_BEST = "https://maps.six.nsw.gov.au/arcgis/rest/services/sixmaps/LPI_Imagery_Best/MapServer/export"
HALF = float(os.environ.get("P9_HALF", 75))          # m, half window (150 m chip by default)
SPECIES = ["Eucalyptus melliodora", "Eucalyptus sideroxylon", "Eucalyptus dalrympleana", "Eucalyptus rubida"]
R = 6378137.0


def merc(lon, lat):
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def wb_chip(release, z, lon, lat):
    """Stitch the tiles of one release covering the window; return (image, metres per pixel)."""
    mx, my = merc(lon, lat)
    k = math.cos(math.radians(lat))                   # web-mercator scale factor at this latitude
    res = 2 * math.pi * R / (256 * 2 ** z)            # mercator metres per pixel
    hw = HALF / k                                     # half window in mercator metres
    x0, x1 = mx - hw, mx + hw
    y0, y1 = my - hw, my + hw
    tx = lambda x: (x + math.pi * R) / (256 * res)
    ty = lambda y: (math.pi * R - y) / (256 * res)
    c0, c1, r0, r1 = int(tx(x0)), int(tx(x1)), int(ty(y1)), int(ty(y0))
    canvas = Image.new("RGB", ((c1 - c0 + 1) * 256, (r1 - r0 + 1) * 256))
    got = 0
    for c in range(c0, c1 + 1):
        for r in range(r0, r1 + 1):
            # a missing tile is a normal 404 here; P.get() would retry it with back-off, so fetch directly
            try:
                resp = P.S.get(WB_TILE.format(r=release, z=z, y=r, x=c), timeout=60)
            except requests.RequestException:
                resp = None
            if resp is not None and resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image"):
                canvas.paste(Image.open(io.BytesIO(resp.content)).convert("RGB"), ((c - c0) * 256, (r - r0) * 256))
                got += 1
    if not got:
        return None, None
    px0 = (tx(x0) - c0) * 256; px1 = (tx(x1) - c0) * 256
    py0 = (ty(y1) - r0) * 256; py1 = (ty(y0) - r0) * 256
    return canvas.crop((int(px0), int(py0), int(px1), int(py1))), res * k


def nsw_best(lon, lat, size=400):
    mx, my = merc(lon, lat)
    hw = HALF / math.cos(math.radians(lat))
    r = P.get(NSW_BEST, params=dict(bbox=f"{mx-hw},{my-hw},{mx+hw},{my+hw}", bboxSR=3857, imageSR=3857,
                                    size=f"{size},{size}", format="jpg", f="image"))
    if r is None or not r.headers.get("content-type", "").startswith("image"):
        return None
    return Image.open(io.BytesIO(r.content)).convert("RGB")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-per-species", type=int, default=1); ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    f = pd.read_csv(f"{OUT}/tables/focus_samples_precision.csv")
    f = f[f.per_tree & f.state.eq("NewSouthWales") & f.species_binomial.isin(SPECIES)]
    trees = pd.concat([f[f.species_binomial == s].sample(a.n_per_species, random_state=a.seed) for s in SPECIES]).reset_index(drop=True)
    cfg = P.get(P.WB_CONFIG).json()
    import re
    rels = sorted(((int(k), dict(date=re.search(r"(\d{4}-\d{2}-\d{2})", v["itemTitle"]).group(1),
                                 metadataLayerUrl=v["metadataLayerUrl"])) for k, v in cfg.items()),
                  key=lambda kv: kv[1]["date"], reverse=True)
    rows = []
    for t in trees.itertuples():
        caps = pd.DataFrame(P.wayback(dict(site=t.fastq_sample_name, lon=t.lon, lat=t.lat), rels)).dropna(subset=["src_date"])
        caps = caps.sort_values("layer").drop_duplicates("src_date").sort_values("src_date")
        chips = []
        for c in caps.itertuples():
            z = {4: 19, 5: 18, 6: 17, 7: 16}[int(c.layer)]
            img, mpp = wb_chip(int(c.release), z, t.lon, t.lat)
            if img is not None:
                chips.append((str(int(c.src_date)), f"{mpp:.2f} m/px · src {c.src_res} m", img))
        best = nsw_best(t.lon, t.lat)
        if best is not None:
            chips.append(("NSW best (current)", f"{2*HALF/best.size[0]:.2f} m/px", best))
        rows.append((t, chips))
        print(t.species_binomial, t.fastq_sample_name, len(chips), "chips", flush=True)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = max(len(c) for _, c in rows)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(ncol * 2.1, len(rows) * 2.45), squeeze=False)
    for i, (t, chips) in enumerate(rows):
        for j in range(ncol):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
            if j >= len(chips):
                ax.axis("off"); continue
            d, sub, img = chips[j]
            ax.imshow(img, extent=(-HALF, HALF, -HALF, HALF))
            ax.plot(0, 0, "+", color="red", ms=9, mew=1.5)
            ttl = d if not d[0].isdigit() else f"{d[:4]}-{d[4:6]}-{d[6:]}"
            ax.set_title(f"{ttl}\n{sub}", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{t.species_binomial.replace('Eucalyptus ', 'E. ')}\n{t.fastq_sample_name}", fontsize=8)
    fig.suptitle("Sequenced trees outside the ACT: free dated imagery (Esri Wayback satellite captures + current NSW aerial). "
                 f"{int(2*HALF)} × {int(2*HALF)} m, north up, red + = sample GPS", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/figures/demo_strips.png", dpi=130)
    trees.to_csv(f"{OUT}/tables/demo_trees.csv", index=False)
    print("wrote", f"{OUT}/figures/demo_strips.png")


if __name__ == "__main__":
    main()
