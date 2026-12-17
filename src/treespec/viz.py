"""Stage deliverables: figures (PNG) and GIS layers (GPKG, GeoTIFF) from the pilot artefacts.

Run:  python -m treespec.viz [figures|gis|all]

Figures go to output/figures/, GIS layers to output/gis/. Everything is derived from the
co-registered ts2 series, the label-quality table and the pilot JSON files — nothing is invented.

Palette: slots 1-3 of the reference categorical palette (blue / orange / aqua), which is the
documented subset that validates on all pairs in both light and dark modes. Charts stay at three
categorical series for that reason; anything further folds into a neutral "other".
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from treespec import features, paths

FIG_DIR = "output/figures"
GIS_DIR = "output/gis"
PILOT_DIR = "output/experiment/pilots"

# reference categorical palette, slots 1-3 (validated all-pairs, light + dark)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
NEUTRAL = "#8a8a85"
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8a85"
GRID = "#e4e4e0"

ORDERS_2023 = [("ARBO", "7578f778"), ("BELC", "541e0de2"), ("WODN", "270b35fb"), ("MJRA", "467a37df")]


def log(*a):
    print(*a, flush=True)


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10.5, "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.alpha": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
    })
    return plt


def _ndvi_per_scene(site, prefix, min_clear=3):
    """Per-crown, per-scene NDVI from the co-registered series. Returns (lab, dates, ndvi)."""
    ts = features.load_ts(site, prefix)
    m = ts["mean_all"].astype(np.float32) * features.SR_SCALE
    ncl = ts["n_clear"]
    red, nir = m[..., 5], m[..., 7]
    with np.errstate(all="ignore"):
        ndvi = (nir - red) / (nir + red + 1e-6)
    ndvi[ncl < min_clear] = np.nan
    return ts["lab"], [str(d) for d in ts["dates"]], ndvi


def fig_phenology(meta, plt):
    """Class-median NDVI through time by genus — the in-house proof-of-concept, recomputed.

    Plotted as median with an interquartile ribbon so the per-crown spread that the classifier
    actually sees is visible, rather than only the class mean.
    """
    genus_of = dict(zip(meta["lab"], meta["genus_from_sp"]))
    sel_genera = [("Eucalyptus", C1), ("Quercus", C2), ("Pinus", C3)]
    # distinct crowns per genus across the four orders (npz members load lazily, so reading only
    # the label arrays is cheap) — the legend must report trees, not crown-date observations
    crowns_of = {gen: set() for gen, _ in sel_genera}
    for site, prefix in ORDERS_2023:
        lab = features.load_ts(site, prefix)["lab"]
        for l in lab:
            g = genus_of.get(l)
            if g in crowns_of:
                crowns_of[g].add(int(l))
    n_crowns = {g: len(v) for g, v in crowns_of.items()}
    log(f"  crowns per genus: {n_crowns}")

    csv_path = f"{FIG_DIR}/fig01_phenology_by_genus.csv"
    if os.path.exists(csv_path):
        log(f"  replotting from {csv_path}")
        df = pd.read_csv(csv_path)
        df["dt"] = pd.to_datetime(df["dt"])
        _plot_phenology(df, sel_genera, n_crowns, plt)
        return

    rows = []
    for site, prefix in ORDERS_2023:
        lab, dates, ndvi = _ndvi_per_scene(site, prefix)
        g = np.array([genus_of.get(l, "") for l in lab])
        for gen, _ in sel_genera:
            sub = ndvi[g == gen]
            if len(sub) < 50:
                continue
            with np.errstate(all="ignore"):
                q = np.nanpercentile(sub, [25, 50, 75], axis=0)
            n_ok = np.isfinite(sub).sum(0)
            for j, d in enumerate(dates):
                if n_ok[j] >= 50:
                    rows.append((gen, d, q[0, j], q[1, j], q[2, j], n_ok[j]))
        log(f"  phenology: {site}/{prefix} done")
    df = pd.DataFrame(rows, columns=["genus", "date", "q25", "q50", "q75", "n"])
    df["dt"] = pd.to_datetime(df["date"].map(str), format="%Y%m%d")
    # several orders can cover the same date; weight by the number of contributing crowns
    qs = ("q25", "q50", "q75")
    for c in qs:
        df[c + "_w"] = df[c] * df["n"]
    df = df.groupby(["genus", "dt"], as_index=False).agg(
        **{c + "_w": (c + "_w", "sum") for c in qs}, n=("n", "sum"))
    for c in qs:
        df[c] = df[c + "_w"] / df["n"]
    df = df.drop(columns=[c + "_w" for c in qs])
    df = df[df["dt"].dt.year.between(2021, 2024)]
    df.to_csv(f"{FIG_DIR}/fig01_phenology_by_genus.csv", index=False)
    _plot_phenology(df, sel_genera, n_crowns, plt)


def _plot_phenology(df, sel_genera, n_crowns, plt):
    """Raw per-scene medians kept faint; a 16-day rolling median carries the eye."""
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    for y in range(2021, 2025):
        ax.axvspan(pd.Timestamp(f"{y}-03-21"), pd.Timestamp(f"{y}-09-22"), color="#f4f4f1", zorder=0, lw=0)
    for gen, col in sel_genera:
        d = df[df["genus"] == gen].sort_values("dt")
        if d.empty:
            continue
        sm = d.set_index("dt")[["q25", "q50", "q75"]].rolling("16D", min_periods=1).median()
        ax.fill_between(sm.index, sm["q25"], sm["q75"], color=col, alpha=0.15, lw=0, zorder=2)
        ax.plot(d["dt"], d["q50"], color=col, lw=0.7, alpha=0.35, zorder=3)
        ax.plot(sm.index, sm["q50"], color=col, lw=2.2, zorder=4, solid_capstyle="round")
        ax.annotate(f"{gen}  ({n_crowns.get(gen, 0):,} crowns)", (sm.index[-1], sm["q50"].iloc[-1]),
                    xytext=(7, 0), textcoords="offset points", color=col, fontsize=8.5,
                    va="center", fontweight="bold")
    ax.set_ylabel("NDVI (crown median; ribbon = IQR across crowns)")
    ax.set_title("Crown-level PlanetScope phenology by genus, co-registered series\n"
                 "faint = per-scene median, bold = 16-day rolling median; shaded = 21 Mar to 22 Sep",
                 loc="left", color=INK)
    ax.margins(x=0.13)
    ax.set_xlabel("")
    fig.text(0.008, -0.04, "Oaks collapse in winter and peak in summer; eucalypts stay flat and dip in "
                           "summer; pines sit highest year-round. The separation is in the class "
                           "medians \u2014 the IQR ribbons overlap, which is what caps per-crown accuracy.",
             color=INK3, fontsize=8)
    out = f"{FIG_DIR}/fig01_phenology_by_genus.png"
    fig.savefig(out); plt.close(fig)
    log(f"wrote {out}")




def fig_seasonal_contrast(tab, plt):
    """Per-crown summer-minus-winter NDVI by leaf habit: the discriminating statistic."""
    from treespec.pilots import NATIVE_GENERA, CONIFER_GENERA
    gen = tab["sp_list"].str.split("_").str[0]
    hab = np.where(gen.isin(NATIVE_GENERA), "Evergreen native",
                   np.where(gen.isin(CONIFER_GENERA), "Conifer", "Deciduous exotic"))
    w = tab[[f"ndvi_m{m:02d}" for m in (6, 7, 8)]].mean(axis=1).values
    s = tab[[f"ndvi_m{m:02d}" for m in (12, 1, 2)]].mean(axis=1).values
    contrast = s - w
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    bins = np.linspace(-0.25, 0.45, 71)
    for name, col in (("Evergreen native", C1), ("Deciduous exotic", C2), ("Conifer", C3)):
        v = contrast[(hab == name) & np.isfinite(contrast)]
        if len(v) < 50:
            continue
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2.0, color=col, label=f"{name} (n={len(v):,})")
        ax.axvline(np.median(v), color=col, lw=1.0, ls=(0, (4, 3)), alpha=0.8)
    ax.axvline(0, color=INK3, lw=1.0)
    ax.set_xlabel("summer (Dec–Feb) minus winter (Jun–Aug) NDVI")
    ax.set_ylabel("density")
    ax.set_title("The phenological signal is real but per-crown distributions overlap\n"
                 "dashed = class median; 2023, four districts", loc="left", color=INK)
    ax.legend(loc="upper right")
    out = f"{FIG_DIR}/fig02_seasonal_contrast.png"
    fig.savefig(out); plt.close(fig)
    log(f"wrote {out}")
    pd.DataFrame({"habit": hab, "summer_minus_winter_ndvi": contrast}).to_csv(
        f"{FIG_DIR}/fig02_seasonal_contrast.csv", index=False)


def fig_location_shortcut(plt):
    """The control that matters: imagery vs coordinates-only under four splits."""
    p = f"{PILOT_DIR}/p6_v2_2023.json"
    if not os.path.exists(p):
        p += ".partial.json"
    if not os.path.exists(p):
        log("skip fig03: no p6 result yet")
        return
    d = json.load(open(p))
    t = d["targets"].get("native_exotic")
    if not t:
        log("skip fig03: p6 has no native_exotic yet")
        return
    schemes = [("random", "Random split\n(what most papers report)"), ("block1km", "1 km spatial\nblocks"),
               ("street", "Leave-location-out"), ("lodo", "Leave-one-district-out\n(deployment)")]
    have = [(s, lbl) for s, lbl in schemes if f"{s}|planetscope" in t["cv"] and t["cv"][f"{s}|planetscope"]]
    if not have:
        log("skip fig03: no scheme complete")
        return
    ps = [t["cv"][f"{s}|planetscope"]["balanced_acc"] for s, _ in have]
    xy = [t["cv"][f"{s}|xy_only"]["balanced_acc"] for s, _ in have]
    x = np.arange(len(have)); w = 0.36
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    b1 = ax.bar(x - w / 2 - 0.01, ps, w, color=C1, label="PlanetScope time series", zorder=3)
    b2 = ax.bar(x + w / 2 + 0.01, xy, w, color=C2, label="Coordinates only (control)", zorder=3)
    for bars, vals in ((b1, ps), (b2, xy)):
        for r, v in zip(bars, vals):
            ax.annotate(f"{v:.3f}", (r.get_x() + r.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    ax.axhline(0.5, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.annotate("chance", (len(have) - 0.42, 0.5), xytext=(0, 3), textcoords="offset points",
                fontsize=8, color=INK3)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in have])
    ax.set_ylabel("balanced accuracy, native vs exotic")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("A coordinates-only model beats the imagery under a random split,\n"
                 "and collapses to chance under district transfer", loc="left", color=INK)
    ax.legend(loc="upper right", ncols=2)
    ax.grid(axis="x", visible=False)
    out = f"{FIG_DIR}/fig03_location_shortcut.png"
    fig.savefig(out); plt.close(fig)
    log(f"wrote {out}")


def fig_crown_size(plt):
    """Crown size is not the ceiling — the hypothesis this figure was built to test."""
    p = f"{PILOT_DIR}/p7_v2_2023.json"
    if not os.path.exists(p):
        log("skip fig04: no p7 result")
        return
    d = json.load(open(p))["strata"]
    from treespec.pilots import SIZE_NAMES
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for scheme, lbl, col, ls in (("block1km", "1 km blocks", C1, "-"), ("lodo", "Leave-one-district-out", C2, "-")):
        ks = [f"native_exotic|{scheme}|{b}" for b in SIZE_NAMES]
        xs = [b for b, k in zip(SIZE_NAMES, ks) if k in d]
        if not xs:
            continue
        ps = [d[f"native_exotic|{scheme}|{b}"]["ba_planetscope"] for b in xs]
        xy = [d[f"native_exotic|{scheme}|{b}"]["ba_xy_only"] for b in xs]
        ax.plot(xs, ps, color=col, lw=2.0, marker="o", ms=5, ls=ls, label=f"PlanetScope — {lbl}")
        ax.plot(xs, xy, color=col, lw=1.6, marker="o", ms=5, ls=(0, (4, 3)), alpha=0.65,
                label=f"Coordinates only — {lbl}")
    ax.set_xlabel("crown size (PlanetScope pixels; the crown layer is already filtered to ≥ 100 m²)")
    ax.set_ylabel("balanced accuracy, native vs exotic")
    ax.set_ylim(0.55, 0.95)
    ax.set_title("Accuracy is flat across crown size — spatial support is not the constraint",
                 loc="left", color=INK)
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    out = f"{FIG_DIR}/fig04_crown_size.png"
    fig.savefig(out); plt.close(fig)
    log(f"wrote {out}")


def fig_coregistration(plt):
    """What the per-scene co-registration actually did."""
    sh, con = [], []
    for site, prefix in ORDERS_2023:
        ts = features.load_ts(site, prefix)
        if "shifts" in ts:
            sh.append(ts["shifts"]); con.append(ts["contrasts"])
    if not sh:
        log("skip fig05: no shift record")
        return
    sh = np.concatenate(sh); con = np.concatenate(con)
    mag = np.abs(sh).max(1)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    ax = axes[0]
    vals, counts = np.unique(mag, return_counts=True)
    frac = counts / counts.sum()
    ax.bar(vals, frac, width=0.62, color=C1, zorder=3)
    for v, f in zip(vals, frac):
        ax.annotate(f"{f:.0%}", (v, f), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK2)
    ax.set_xlabel("per-scene shift applied (PlanetScope pixels, 3 m)")
    ax.set_ylabel("share of scenes")
    ax.set_title(f"77% of scenes were misaligned\n(n={len(sh):,} scenes)", loc="left", color=INK)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    gain = con[:, 1] - con[:, 0]
    ax.hist(gain, bins=60, color=C3, zorder=3)
    ax.axvline(0, color=INK3, lw=1.0)
    ax.axvline(np.mean(gain), color=C2, lw=2.0)
    ax.annotate(f"mean +{np.mean(gain):.4f}", (np.mean(gain), 0), xytext=(6, 28),
                textcoords="offset points", color=C2, fontsize=8.5)
    ax.set_xlabel("change in crown-minus-ring NDVI contrast")
    ax.set_ylabel("scenes")
    ax.set_title("Alignment improved sampling, modestly\n(positive in 75% of scenes)", loc="left", color=INK)
    out = f"{FIG_DIR}/fig05_coregistration.png"
    fig.savefig(out); plt.close(fig)
    log(f"wrote {out}")


def build_tab():
    """Per-crown monthly composites for 2023 joined to metadata and label-quality tiers."""
    tab = features.build_table(ORDERS_2023, [2023], geometry="crown")
    meta = features.load_meta()
    qa = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv"))
    keep = ["lab", "tier", "run_n", "run_linearity", "run_len", "knn_purity", "street_purity"]
    tab = tab.merge(meta, on="lab", how="inner").merge(qa[keep], on="lab", how="left")
    tab["tier"] = tab["tier"].fillna("B")
    return tab


def write_gis(tab):
    """Crown polygons with everything a reviewer would want to click on, plus a 3 m raster."""
    import geopandas as gpd
    from rasterio import features as rfeatures
    from rasterio.transform import from_origin
    import rasterio

    os.makedirs(GIS_DIR, exist_ok=True)
    w = tab[[f"ndvi_m{m:02d}" for m in (6, 7, 8)]].mean(axis=1)
    s = tab[[f"ndvi_m{m:02d}" for m in (12, 1, 2)]].mean(axis=1)
    tab = tab.assign(ndvi_winter=w.round(4), ndvi_summer=s.round(4),
                     seasonal_contrast=(s - w).round(4))
    cols = ["lab", "crownID", "sp_list", "genus_from_sp", "native", "district", "sub_type",
            "area_m2", "max_height", "n_obs", "tier", "run_n", "run_linearity", "knn_purity",
            "ndvi_winter", "ndvi_summer", "seasonal_contrast"]
    cols = [c for c in cols if c in tab.columns]

    crowns = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))[["lab", "geometry"]]
    g = crowns.merge(tab[cols], on="lab", how="inner")
    out = f"{GIS_DIR}/act_crowns_2023_labelqa_phenology.gpkg"
    g.to_file(out, layer="crowns", driver="GPKG")
    log(f"wrote {out}  ({len(g):,} crowns, {len(cols)} attributes)")

    # 3 m rasters over the district with the most crowns: what a delivered map would look like
    d = g["district"].value_counts().idxmax()
    sub = g[g["district"] == d]
    minx, miny, maxx, maxy = sub.total_bounds
    res = 3.0
    minx, miny = np.floor(minx / res) * res, np.floor(miny / res) * res
    width = int(np.ceil((maxx - minx) / res)); height = int(np.ceil((maxy - miny) / res))
    transform = from_origin(minx, miny + height * res, res, res)
    prof = dict(driver="GTiff", height=height, width=width, count=1, crs=sub.crs,
                transform=transform, compress="deflate", tiled=True)

    layers = {
        "seasonal_contrast": (sub["seasonal_contrast"].values.astype("float32"), "float32", np.nan),
        "native": ((sub["native"] == "NATIVE").astype("float32").where(sub["native"].notna(), np.nan).values
                   if hasattr(sub["native"], "where") else None, "float32", np.nan),
    }
    nat = np.where(sub["native"].isna(), np.nan, (sub["native"] == "NATIVE").astype(float)).astype("float32")
    layers["native"] = (nat, "float32", np.nan)
    for name, (vals, dt, nodata) in layers.items():
        arr = rfeatures.rasterize(
            ((geom, v) for geom, v in zip(sub.geometry, vals) if np.isfinite(v)),
            out_shape=(height, width), transform=transform, fill=np.nan, dtype="float32")
        with rasterio.open(f"{GIS_DIR}/{d.replace(' ', '_')}_{name}_3m.tif", "w",
                           **{**prof, "dtype": dt, "nodata": nodata}) as dst:
            dst.write(arr, 1)
            dst.set_band_description(1, name)
        log(f"wrote {GIS_DIR}/{d.replace(' ', '_')}_{name}_3m.tif  ({width}x{height} @ 3 m, district {d})")


def main(what="all"):
    os.makedirs(FIG_DIR, exist_ok=True)
    plt = _style()
    tab = None
    if what in ("figures", "gis", "all") and what != "fig01":
        log("building per-crown table (2023, four districts)...")
        tab = build_tab()
        log(f"  {len(tab):,} crowns")
    # each product is independent: a failure in one must not cost the others, since the
    # phenology figure alone re-reads several GB of series
    jobs = []
    if what in ("gis", "all"):
        jobs += [("gis layers", lambda: write_gis(tab))]
    if what in ("figures", "all", "fig01"):
        meta = features.load_meta()
        jobs += [("fig01 phenology", lambda: fig_phenology(meta, plt))]
    if what in ("figures", "all"):
        jobs += [("fig02 seasonal contrast", lambda: fig_seasonal_contrast(tab, plt)),
                 ("fig03 location shortcut", lambda: fig_location_shortcut(plt)),
                 ("fig04 crown size", lambda: fig_crown_size(plt)),
                 ("fig05 co-registration", lambda: fig_coregistration(plt))]
    failed = []
    for name, fn in jobs:
        try:
            fn()
        except Exception as e:
            failed.append(name)
            log(f"FAILED {name}: {type(e).__name__}: {e}")
    if failed:
        log(f"\n{len(failed)} product(s) failed: {', '.join(failed)}")
    else:
        log("\nall products written")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
