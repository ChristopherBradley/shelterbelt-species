"""Figures for pilot stage 1: dataset composition, completeness, and sensor/acquisition diagnostics.

Reads only the CSVs treespec.stage1_qc wrote, so it can be re-run to restyle without recomputing.
"""
import argparse, os
import numpy as np, pandas as pd
from treespec.pilotlib import plt_, titled, C1, C2, C3, C4, INK2, INK3, GRID, MONTHS, log
from treespec import features

BANDS = features.BANDS


def fig_composition(out, by_sp, by_gen, master):
    plt = plt_()
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    s = by_sp.head(25).iloc[::-1]
    ax[0, 0].barh(s["sp_list"].str.replace("_", " "), s["n_crowns"], color=C1, height=0.72)
    ax[0, 0].set_xlabel("labelled crowns"); ax[0, 0].set_title("25 most common species")
    ax[0, 0].tick_params(labelsize=7)
    g = by_gen.head(18).iloc[::-1]
    ax[0, 1].barh(g["genus"], g["n_crowns"], color=C3, height=0.72)
    ax[0, 1].set_xlabel("labelled crowns"); ax[0, 1].set_title("genera")
    ax[0, 1].tick_params(labelsize=7)
    sc = master.groupby("size_class", observed=True).size()
    ax[1, 0].bar(sc.index.astype(str), sc.values, color=C2, width=0.68)
    ax[1, 0].set_xlabel("crown area (m$^2$)"); ax[1, 0].set_ylabel("crowns"); ax[1, 0].set_title("crown size")
    d = master.groupby("district").size().sort_values(ascending=False).head(10).iloc[::-1]
    ax[1, 1].barh(d.index, d.values, color=C4, height=0.72)
    ax[1, 1].set_xlabel("crowns"); ax[1, 1].set_title("district")
    ax[1, 1].tick_params(labelsize=7)
    titled(fig, "Stage 1 — what the labelled crown set contains",
           f"{len(master):,} labelled single-species crowns; ACT Government 2020 mature-tree inventory joined to LiDAR crown polygons")
    fig.tight_layout(); fig.savefig(f"{out}/fig1_1_composition.png"); plt.close(fig)


def fig_completeness(out, master, years):
    plt = plt_()
    ycols = [f"n_{y}" for y in years]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ax[0].hist(np.clip(master["n_total"], 0, 600), bins=60, color=C1)
    ax[0].set_xlabel("clear scene-level observations per crown (all years)"); ax[0].set_ylabel("crowns")
    ax[0].set_title("observation depth")
    med = master[ycols].median()
    frac = (master[ycols] >= 10).mean()
    ax[1].bar([str(y) for y in years], med.values, color=C3, width=0.62)
    ax[1].set_ylabel("median clear observations"); ax[1].set_title("depth by year")
    a2 = ax[1].twinx(); a2.plot([str(y) for y in years], frac.values * 100, "o-", color=C2, lw=1.4, ms=4)
    a2.set_ylabel("% of crowns with $\\geq$10 obs", color=C2); a2.grid(False)
    nyr = (master[ycols] >= 10).sum(1)
    v = nyr.value_counts().sort_index()
    ax[2].bar(v.index.astype(str), v.values, color=C4, width=0.62)
    ax[2].set_xlabel("years with $\\geq$10 clear observations"); ax[2].set_ylabel("crowns")
    ax[2].set_title("how many crowns can support a repeatability test")
    titled(fig, "Stage 1 — completeness",
           "a crown needs several years of adequate depth before stage 4 can ask whether its deviation from the species mean persists")
    fig.tight_layout(); fig.savefig(f"{out}/fig1_2_completeness.png"); plt.close(fig)


def fig_sensor(out, refl, inv):
    """The diagnostic the pilot actually asks for: does anything step with year, satellite or date?"""
    plt = plt_()
    refl = refl.copy()
    refl["dt"] = pd.to_datetime(refl["date"], format="%Y%m%d")
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.2))
    for b, c in zip(("blue", "red", "nir"), (C1, C2, C3)):
        ax[0, 0].plot(refl["dt"], refl[b], ".", ms=2.0, alpha=0.5, color=c, label=b)
    ax[0, 0].set_ylabel("scene median crown reflectance"); ax[0, 0].legend(markerscale=4, ncols=3)
    ax[0, 0].set_title("per-scene level through time")
    ax[0, 1].plot(refl["dt"], refl["ndvi"], ".", ms=2.0, alpha=0.5, color=C3)
    ax[0, 1].set_ylabel("scene median crown NDVI"); ax[0, 1].set_title("NDVI — seasonal cycle should dominate")
    # satellite effect: residual of each scene from the seasonal (month) mean, grouped by satellite
    for j, (col, c) in enumerate((("nir", C1), ("ndvi", C3))):
        mm = refl.groupby("month")[col].transform("median")
        refl[f"res_{col}"] = refl[col] - mm
    sats = refl.groupby("sat").agg(n=("res_nir", "size"), nir=("res_nir", "median"), ndvi=("res_ndvi", "median"))
    sats = sats[sats["n"] >= 8].sort_values("nir")
    ax[1, 0].bar(range(len(sats)), sats["nir"], color=C1, width=0.85)
    ax[1, 0].set_xlabel(f"{len(sats)} SuperDove satellites (≥8 scenes), sorted")
    ax[1, 0].set_ylabel("median NIR residual from month mean")
    ax[1, 0].set_title("satellite offsets")
    yr = refl.groupby("year").agg(nir=("res_nir", "median"), ndvi=("res_ndvi", "median"), n=("res_nir", "size"))
    ax[1, 1].bar(yr.index.astype(str), yr["ndvi"], color=C2, width=0.6)
    ax[1, 1].set_xlabel("year"); ax[1, 1].set_ylabel("median NDVI residual from month mean")
    ax[1, 1].set_title("year offsets (after removing season)")
    sd_sat = float(sats["ndvi"].std()); sd_yr = float(yr["ndvi"].std())
    titled(fig, "Stage 1 — acquisition and sensor diagnostics",
           f"season-removed NDVI residual sd: {sd_sat:.4f} between satellites, {sd_yr:.4f} between years "
           f"(deciduous–evergreen seasonal contrast is ≈0.18 for scale)")
    fig.tight_layout(); fig.savefig(f"{out}/fig1_3_sensor.png"); plt.close(fig)
    return dict(sat_ndvi_sd=sd_sat, year_ndvi_sd=sd_yr,
                sat_nir_range=float(sats["nir"].max() - sats["nir"].min()),
                n_sats_scored=int(len(sats)))


def fig_bands(out, refl):
    plt = plt_()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    vals = [refl[b].dropna().values for b in BANDS]
    bp = ax[0].boxplot(vals, labels=[b.replace("_", "\n") for b in BANDS], showfliers=False, patch_artist=True)
    for p in bp["boxes"]:
        p.set_facecolor("#dce8f8"); p.set_edgecolor(C1)
    for p in bp["medians"]:
        p.set_color(C2)
    ax[0].set_ylabel("scene median crown reflectance"); ax[0].set_title("band distributions")
    ax[0].tick_params(labelsize=7)
    m = refl.groupby("month")[list(BANDS)].median()
    for b in BANDS:
        ax[1].plot(m.index, m[b], lw=1.3, label=b)
    ax[1].set_xticks(range(1, 13)); ax[1].set_xticklabels(MONTHS)
    ax[1].set_ylabel("median reflectance"); ax[1].set_title("seasonal cycle of the scene-level median")
    ax[1].legend(ncols=2, fontsize=7)
    titled(fig, "Stage 1 — reflectance distributions",
           "medians over a fixed random sample of crowns per scene, so scene footprint cannot drive the level")
    fig.tight_layout(); fig.savefig(f"{out}/fig1_4_bands.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage1")
    a = p.parse_args()
    o = a.out
    master = pd.read_csv(f"{o}/crown_master.csv")
    years = sorted(int(c[2:]) for c in master.columns if c.startswith("n_") and c[2:].isdigit())
    refl = pd.read_csv(f"{o}/scene_reflectance.csv")
    inv = pd.read_csv(f"{o}/scene_inventory.csv")
    fig_composition(o, pd.read_csv(f"{o}/by_species.csv"), pd.read_csv(f"{o}/by_genus.csv"), master)
    fig_completeness(o, master, years)
    stats = fig_sensor(o, refl, inv)
    fig_bands(o, refl)
    from treespec.pilotlib import save_json
    save_json(f"{o}/sensor_stats.json", stats)
    log("stage 1 figures written")


if __name__ == "__main__":
    main()
