"""Stage A5 driver — cut 75 mm RGB/CIR chips for the pre-registered extreme classes.

Sampling is stratified on the CLASS assigned by a pre-registered threshold, never on the
magnitude of the change, so the adjudication sample cannot be steered toward the most
convincing examples. A stable control group is included for the same reason: without it,
an adjudicator only ever sees crowns the pipeline already thinks are odd.

Band order in the CIR product is not readable from the files and was determined
empirically — see `treespec.lidar_chips` for the evidence. The NDVI written here is a
LOOKING aid computed from 8-bit visually balanced mosaics, not a calibrated index.

Usage: python -m treespec.lidar_a5 [--n-per-class 25] [--out output/figures/chips]
"""
import argparse, os, json
import numpy as np, pandas as pd

from treespec.lidar_chips import extract_chip, false_colour_ndvi, stratified_sample

STRUCT_CSV = "output/lidar/crown_structure_2020_2025.csv"


def _outline(ax, geom, transform):
    """Draw the crown polygon in pixel coordinates of the chip.

    Without this the sheet is unadjudicable: a 60 m box in an urban street contains
    several trees and the reader cannot tell which one the pipeline is talking about.
    """
    from rasterio.transform import rowcol
    if geom is None:
        return
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        xs, ys = p.exterior.coords.xy
        rr, cc = rowcol(transform, list(xs), list(ys))
        ax.plot(list(cc) + [cc[0]], list(rr) + [rr[0]], color="#ffd400", lw=1.6)


def contact_sheet(rows, out_png, title, geoms=None):
    """One row per crown: RGB, CIR, qualitative NDVI, with the crown outlined."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    n = len(rows)
    if not n:
        return
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.6 * n), squeeze=False)
    for i, r in enumerate(rows):
        g = (geoms or {}).get(int(r["lab"]))
        for j, (kind, path) in enumerate((("RGB", r["rgb"]), ("CIR", r["cir"]))):
            ax = axes[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            if path and os.path.exists(path):
                with rasterio.open(path) as f:
                    a = np.dstack([f.read(b) for b in (1, 2, 3)])
                    tr = f.transform
                ax.imshow(a)
                _outline(ax, g, tr)
                ax.set_xlim(0, a.shape[1]); ax.set_ylim(a.shape[0], 0)
            else:
                ax.text(0.5, 0.5, "no imagery", ha="center", va="center", fontsize=8)
            if i == 0:
                ax.set_title(kind, fontsize=9)
        ax = axes[i][2]
        ax.set_xticks([]); ax.set_yticks([])
        if r["cir"] and os.path.exists(r["cir"]):
            import rasterio as _rio
            nd = false_colour_ndvi(r["cir"])
            ax.imshow(nd, cmap="RdYlGn", vmin=-0.1, vmax=0.6)
            with _rio.open(r["cir"]) as f:
                _outline(ax, g, f.transform)
            ax.set_xlim(0, nd.shape[1]); ax.set_ylim(nd.shape[0], 0)
            if i == 0:
                ax.set_title("qualitative NDVI (not calibrated)", fontsize=8)
        axes[i][0].set_ylabel(f"{r['cls']}\nlab {r['lab']}\nd_p95 {r['d_p95']:+.2f} m\n"
                              f"{str(r['sp_list'])[:18]}", fontsize=7, rotation=0,
                              ha="right", va="center", labelpad=42)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, weight="semibold")
    fig.tight_layout(rect=(0.06, 0, 1, 0.98))
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=25)
    ap.add_argument("--out", default="output/figures/chips")
    ap.add_argument("--sheet-rows", type=int, default=8, help="crowns per contact sheet")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import geopandas as gpd
    from treespec import paths as _paths
    g = gpd.read_file(os.path.join(_paths.CROWNS_DIR, "singles_2020_32755.gpkg")).to_crs("EPSG:7855")
    if "lab" not in g.columns:
        a_ = pd.read_csv(os.path.join(_paths.CROWNS_DIR, "singles_2020_attrs.csv"),
                         usecols=["crownID", "lab"])
        g = g.merge(a_, on="crownID", how="left")
    geoms = {int(l): geom for l, geom in zip(g.lab, g.geometry) if pd.notna(l)}

    w = pd.read_csv(STRUCT_CSV, low_memory=False)
    s = stratified_sample(w, n_per_class=a.n_per_class)
    print(f"[a5] {len(s)} crowns to adjudicate: {s.cls.value_counts().to_dict()}", flush=True)

    recs = []
    for _, r in s.iterrows():
        lab = int(r.lab)
        rgb = f"{a.out}/chip_{lab}_RGB.tif"
        cir = f"{a.out}/chip_{lab}_CIR.tif"
        srgb = extract_chip(r.cx, r.cy, rgb, product="RGB") if not os.path.exists(rgb) else rgb
        scir = extract_chip(r.cx, r.cy, cir, product="CIR") if not os.path.exists(cir) else cir
        recs.append({"lab": lab, "crownID": r.get("crownID"), "cls": r.cls,
                     "sp_list": r.sp_list, "d_p95": float(r.d_p95),
                     "p95_2020": float(r.p95_2020), "p95_2025": float(r.p95_2025),
                     "cx": float(r.cx), "cy": float(r.cy),
                     "rgb": rgb if srgb else "", "cir": cir if scir else "",
                     "adjudication": ""})
        print(f"  lab {lab:7d} {r.cls:12s} d_p95 {r.d_p95:+6.2f} "
              f"{'ok' if srgb and scir else 'MISSING IMAGERY'}", flush=True)

    idx = pd.DataFrame(recs)
    idx.to_csv(f"{a.out}/adjudication_index.csv", index=False)

    for cls in idx.cls.unique():
        sub = idx[idx.cls == cls].to_dict("records")
        for k in range(0, len(sub), a.sheet_rows):
            part = sub[k:k + a.sheet_rows]
            contact_sheet(part, f"{a.out}/sheet_{cls}_{k // a.sheet_rows + 1}.png",
                          f"A5 adjudication — {cls} (sheet {k // a.sheet_rows + 1})",
                          geoms=geoms)
    print(f"[a5] wrote {len(idx)} chip pairs + contact sheets to {a.out}", flush=True)


if __name__ == "__main__":
    main()
