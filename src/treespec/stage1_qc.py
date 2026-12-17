"""Pilot stage 1 - characterise the existing crown-median dataset before reprocessing anything.

Answers, from the assembled per-crown/per-scene series (ts2_*.npz) and the crown attribute tables:
  (a) sample size by species, genus, functional type, crown size, location, year, acquisition date
      and PlanetScope satellite;
  (b) completeness - how many clear scene-level observations each crown actually has, per year, and
      how much of the monthly-composite matrix is missing;
  (c) reflectance distributions per band, and whether they shift with year, satellite or season;
  (d) temporal / sensor discontinuities - the thing that would otherwise be mistaken for phenology.

Writes output/pilot/stage1/*.csv + *.png and a SUMMARY.md. No modelling, no new extraction.

Usage: python -m treespec.stage1_qc [--out output/pilot/stage1]
"""
import argparse, collections, json, os, sys, time
import numpy as np, pandas as pd
from treespec import features, paths, viz

BANDS = features.BANDS


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------------------------------------
# scene inventory: one row per (order, scene)
# ------------------------------------------------------------------------------------------------
def scene_inventory(orders):
    rows = []
    for site, prefix in orders:
        p = os.path.join(paths.FEATURES_DIR, f"{features.TS_PREFIX}_{site}_{prefix}.npz")
        if not os.path.exists(p):
            log(f"  missing {p}")
            continue
        d = np.load(p, allow_pickle=False)
        dates, sat, stems = d["dates"], d["sat"], d["stems"]
        ncl = d["n_clear"]
        shifts = d["shifts"] if "shifts" in d.files else np.zeros((len(dates), 2), np.int8)
        n_crowns_clear = (ncl >= 3).sum(axis=0)
        for s in range(len(dates)):
            rows.append(dict(site=site, order=prefix, stem=str(stems[s]), date=str(dates[s]),
                             year=int(str(dates[s])[:4]), month=int(str(dates[s])[4:6]),
                             sat=str(sat[s]), n_crowns_clear=int(n_crowns_clear[s]),
                             shift_x=int(shifts[s][0]), shift_y=int(shifts[s][1])))
        del d
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# per-crown observation counts by year (drives which crowns stage 4 can use at all)
# ------------------------------------------------------------------------------------------------
def crown_year_counts(orders, years, geometry="crown", min_clear=3):
    n_lab = int(pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"), usecols=["lab"])["lab"].max()) + 1
    cnt = np.zeros((n_lab, len(years)), np.int32)
    ndates = collections.defaultdict(set)
    for site, prefix in orders:
        p = os.path.join(paths.FEATURES_DIR, f"{features.TS_PREFIX}_{site}_{prefix}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=False)
        yr = np.array([int(s[:4]) for s in d["dates"]])
        _, ncl = features._select_geometry(d, geometry)
        lab = d["lab"].astype(np.int64)
        for j, y in enumerate(years):
            sel = yr == y
            if sel.any():
                np.add.at(cnt[:, j], lab, (ncl[:, sel] >= min_clear).sum(1).astype(np.int32))
                ndates[y] |= {str(s) for s in d["dates"][sel]}
        del d
    df = pd.DataFrame(cnt, columns=[f"n_{y}" for y in years])
    df.insert(0, "lab", np.arange(n_lab))
    return df[df["lab"] > 0].reset_index(drop=True), {y: len(v) for y, v in ndates.items()}


# ------------------------------------------------------------------------------------------------
# reflectance distributions and discontinuities, sampled over crowns to keep memory flat
# ------------------------------------------------------------------------------------------------
def reflectance_by_scene(orders, sample=4000, seed=0):
    """Per-scene median crown reflectance over a fixed random crown sample: the statistic that shows
    a radiometric step if one exists, without being confounded by which crowns a scene covers."""
    rng = np.random.default_rng(seed)
    rows = []
    for site, prefix in orders:
        p = os.path.join(paths.FEATURES_DIR, f"{features.TS_PREFIX}_{site}_{prefix}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=False)
        C = d["lab"].shape[0]
        idx = np.sort(rng.choice(C, size=min(sample, C), replace=False))
        m = d["mean_all"][idx].astype(np.float32) * features.SR_SCALE
        ncl = d["n_clear"][idx]
        m[ncl < 3] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(m, axis=0)                      # (S, 8)
            nir, red = m[..., 7], m[..., 5]
            ndvi = np.nanmedian((nir - red) / (nir + red + 1e-6), axis=0)
            n_used = np.isfinite(m[..., 0]).sum(0)
        for s in range(med.shape[0]):
            r = dict(site=site, order=prefix, date=str(d["dates"][s]), sat=str(d["sat"][s]),
                     year=int(str(d["dates"][s])[:4]), month=int(str(d["dates"][s])[4:6]),
                     n_crowns=int(n_used[s]), ndvi=float(ndvi[s]))
            r.update({b: float(med[s, i]) for i, b in enumerate(BANDS)})
            rows.append(r)
        del d
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# tables
# ------------------------------------------------------------------------------------------------
SIZE_BINS = [0, 25, 50, 100, 200, 400, 1e9]
SIZE_LAB = ["<25", "25-50", "50-100", "100-200", "200-400", ">400"]


def crown_tables(meta, yc, years, out):
    m = meta.merge(yc, on="lab", how="left")
    for y in years:
        m[f"n_{y}"] = m[f"n_{y}"].fillna(0).astype(int)
    m["n_total"] = m[[f"n_{y}" for y in years]].sum(1)
    m["n_years_ge10"] = (m[[f"n_{y}" for y in years]] >= 10).sum(1)
    m["size_class"] = pd.cut(m["area_m2"], SIZE_BINS, labels=SIZE_LAB, right=False)
    m["genus"] = m["sp_list"].astype(str).str.split("_").str[0]
    tabs = {}
    for key, cols in [("species", ["sp_list"]), ("genus", ["genus"]), ("district", ["district"]),
                      ("size_class", ["size_class"]), ("native", ["native"])]:
        g = m.groupby(cols, observed=True, dropna=False).agg(
            n_crowns=("lab", "size"), median_area_m2=("area_m2", "median"),
            median_height_m=("max_height", "median"), median_obs=("n_total", "median"),
            n_districts=("district", "nunique"), n_with_2plus_years=("n_years_ge10", lambda s: int((s >= 2).sum())))
        for y in years:
            g[f"median_obs_{y}"] = m.groupby(cols, observed=True, dropna=False)[f"n_{y}"].median()
        tabs[key] = g.sort_values("n_crowns", ascending=False).reset_index()
    tabs["crown_year"] = m[["lab", "sp_list", "genus", "district", "area_m2", "max_height", "size_class",
                            "n_total", "n_years_ge10"] + [f"n_{y}" for y in years]]
    return tabs, m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orders", default=",".join(f"{s}/{x}" for s, x in paths.CANBERRA_ORDERS))
    p.add_argument("--years", default="2020,2021,2022,2023,2024,2025")
    p.add_argument("--out", default="output/pilot/stage1")
    a = p.parse_args()
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]
    years = [int(y) for y in a.years.split(",")]
    os.makedirs(a.out, exist_ok=True)

    log("scene inventory")
    inv = scene_inventory(orders)
    inv.to_csv(f"{a.out}/scene_inventory.csv", index=False)
    log(f"  {len(inv)} scene-order rows, {inv['date'].nunique()} distinct dates, {inv['sat'].nunique()} satellites")

    log("per-crown observation counts by year")
    yc, ndates = crown_year_counts(orders, years)
    log(f"  distinct acquisition dates per year: {ndates}")

    log("crown attribute tables")
    meta = features.load_meta()
    tabs, m = crown_tables(meta, yc, years, a.out)
    for k, t in tabs.items():
        t.to_csv(f"{a.out}/by_{k}.csv", index=False)
    m.to_csv(f"{a.out}/crown_master.csv", index=False)

    log("per-scene reflectance distributions")
    refl = reflectance_by_scene(orders)
    refl.to_csv(f"{a.out}/scene_reflectance.csv", index=False)

    summary = dict(
        n_crowns_labelled=int(len(meta)),
        n_crowns_with_any_obs=int((m["n_total"] > 0).sum()),
        n_crowns_ge10_obs_in_2plus_years=int((m["n_years_ge10"] >= 2).sum()),
        n_species=int(meta["sp_list"].nunique()), n_genera=int(m["genus"].nunique()),
        n_districts=int(meta["district"].nunique()),
        scene_rows=int(len(inv)), distinct_dates=int(inv["date"].nunique()),
        distinct_satellites=int(inv["sat"].nunique()),
        dates_per_year=ndates,
        scenes_per_year={int(k): int(v) for k, v in inv.groupby("year").size().items()},
        obs_per_crown_quantiles={q: float(m["n_total"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        coreg_shift_px={"zero": float((np.hypot(inv.shift_x, inv.shift_y) == 0).mean()),
                        "ge2": float((np.hypot(inv.shift_x, inv.shift_y) >= 2).mean())},
    )
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2)
    log(json.dumps(summary, indent=2))
    log("stage 1 tables done -> figures are drawn by treespec.stage1_fig")


if __name__ == "__main__":
    main()
