"""Build notebooks/explore_core_products.ipynb (prompt3 Stage C).

The notebook is generated rather than hand-written so it stays in version control as
readable source and can be regenerated when the data products change.

Design rules, from prompt3 §6: every path is a named constant in the first cell; no
hidden state between cells; each cell runnable on its own after the setup cell; and the
known caveats travel WITH the data, because the numbers are easy to misuse — the 0.089 m
noise floor is for hard surfaces, not for an individual tree.

Usage: python notebooks/build_explore_notebook.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(t):
    C.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    C.append(nbf.v4.new_code_cell(t.strip()))


md("""
# ACT tree species — core data products

An entry point for exploring the products, without running any of the pipeline.

**Run with:** the project environment plus the `laspy` path —
`/g/data/xe2/John/geospatenv` with `PYTHONPATH=src:/g/data/xe2/jb5097/pylibs`.

## The three numbers to keep in your head

| | |
|---|---|
| **0.089 m** | stable-surface noise floor of the LiDAR height change. **This is for roofs and pavement, not trees.** |
| **1.47 m** | per-crown residual spread. This is the one that applies to an individual tree. |
| **2021–2023** | the only PlanetScope years with full autumn coverage. 2020 is sparse, 2025 is effectively absent. |

## Caveats that travel with the data

- **Population, not individuals.** Medians, species means and distribution tails are
  solid. A single crown's Δ is not its growth — see the 1.47 m above.
- **The two LiDAR epochs were flown in different seasons.** 2020 in mid-autumn
  (DOY 104–127), 2025 in late summer (DOY 48–52). Deciduous crowns are partly bare in
  2020 and full in 2025. Confirmed effect: +0.0103 m of apparent growth per day that a
  species' leaf-drop precedes the flight (p = 0.0018). Canopy-density columns
  (`cover`, `gapfrac`, `strat_*`) are affected about 2.6× more than apex height.
  Evergreens — eucalypts, casuarinas, conifers — are unaffected and are the clean group.
- **The `dieback` class is contaminated by land-use change.** 26.7% of those crowns have
  a 2025 hard-surface return structure against 0.6% of stable crowns: tree removed, site
  built on. Treat 5,567 as an upper bound on biological decline. The `removal` class
  (n = 187) is clean.
- **Coordinates beat imagery within eucalypts.** `xy_only` reaches macro-F1 0.314 for
  eucalypt species under 1 km blocking, against 0.174 for the best real feature set. Make
  within-eucalypt claims under leave-district-out only.
- **Species labels are not perfectly accurate.** `agree`, `n_sp` and `tier` describe label
  provenance. `tier` measures how far a label is determined by *location*, not whether it
  is right — and tier C crowns are spectrally *cleaner*, not dirtier.
""")

md("## Setup — every path lives here")

code("""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

REPO      = Path("/g/data/xe2/cb8590/repos/tree-species-full-nora-opus")
STRUCTURE = REPO / "output/lidar/crown_structure_2020_2025.csv"   # 118,375 crowns x 107 cols
SUMMARY   = REPO / "output/lidar/delta_summary.json"
IMPORTANCE= REPO / "output/lidar/feature_importance.csv"
LEAFDROP  = REPO / "output/figures/fig06_oak_leafdrop_per_tree.csv"
CROWNS_GPKG = Path("/scratch/xe2/cb8590/tree-species-full-nora/crowns/singles_2020_32755.gpkg")
CHIPS     = REPO / "output/figures/chips"
LIDAR_CRS = "EPSG:7855"     # GDA2020 / MGA zone 55 — both LiDAR epochs and the 75 mm imagery

pd.set_option("display.width", 160, "display.max_columns", 60)
print("structure table:", STRUCTURE.exists(), "| importance:", IMPORTANCE.exists())
""")

md("""
## 1. Crown structure and change, 2020 → 2025

One row per crown. Columns are `<metric>_2020`, `<metric>_2025` and `d_<metric>` for the
change. `core_panel` marks the pre-registered high-quality subset (single-stem, isolated,
area ≥ 150 m², register-agreeing, away from tile edges).
""")

code("""
w = pd.read_csv(STRUCTURE, low_memory=False)
print(f"{len(w):,} crowns x {w.shape[1]} columns")
print("\\nchange columns:", [c for c in w.columns if c.startswith("d_")][:12], "...")
w[["lab", "sp_list", "genus", "leaf_habit", "district", "tier", "core_panel",
   "p95_2020", "p95_2025", "d_p95", "cls"]].head()
""")

md("### The growth distribution — start here")

code("""
fig, ax = plt.subplots(figsize=(8, 4))
for name, m, col in [("all crowns", w.index.notna(), "#8a8a85"),
                     ("core panel", w.core_panel.astype(bool), "#2a78d6")]:
    ax.hist(w.loc[m, "d_p95"].dropna(), bins=np.arange(-8, 5, 0.1),
            histtype="step", lw=1.6, color=col, label=name, log=True)
ax.axvline(0, color="#52514e", lw=1)
ax.axvspan(-0.267, 0.267, color="#e4e4e0", zorder=0)     # +/- 3 sigma, the noise floor
ax.set_xlabel("change in p95 height, 2025 - 2020 (m)"); ax.set_ylabel("crowns (log)")
ax.legend(frameon=False); ax.set_title("Grey band = +/- 3 sigma of the stable-surface noise floor")
plt.show()

print(w.groupby(w.core_panel.astype(bool))["d_p95"]
       .agg(["size", "mean", "median", "std"]).round(3))
""")

md("""
### Growth by genus

Evergreens are the group to trust for cross-species comparison — deciduous species carry
the flight-season artefact.
""")

code("""
g = (w[w.core_panel.astype(bool)]
     .groupby(["genus", "leaf_habit"])["d_p95"]
     .agg(n="size", mean="mean", median="median")
     .query("n >= 100").sort_values("median", ascending=False))
g.round(3)
""")

md("""
## 2. Filtering to where the signal should be strong

The core panel is the pre-registered version. For a bespoke question, build your own —
but fix the rule before looking at the outcome.
""")

code("""
strong = w[(w.core_panel.astype(bool))
           & (w.leaf_habit == "evergreen")          # no flight-season artefact
           & (w.genus == "Eucalyptus")
           & (w.area_m2 >= 234)                     # >= 26 PlanetScope pixels
           & (w.cls == "stable")]                   # exclude removals and land-use change
print(f"{len(strong):,} large isolated evergreen eucalypt crowns")
strong.groupby("sp_list")["d_p95"].agg(["size", "median"]).query("size >= 50").round(3)
""")

md("""
## 3. Spotting the data failures

Worth doing before trusting any subset. Hard surface returns about one echo per pulse;
a canopy returns more — which is how the `dieback` contamination was found.
""")

code("""
w["hard_surface_2025"] = w.mean_returns_per_pulse_2025 < 1.2
print(w.groupby("cls").agg(n=("lab", "size"),
                           hard_surface_share=("hard_surface_2025", "mean"),
                           returns_per_pulse_2025=("mean_returns_per_pulse_2025", "median"),
                           p95_2025=("p95_2025", "median")).round(3))
print("\\n^ 'dieback' crowns on hard surface are almost certainly removal-then-construction.")
""")

md("""
## 4. Leaf-drop timing per tree

Day of year at which a crown's NDVI crosses the midpoint of its summer maximum and winter
minimum. One row per crown per year. Repeatability of one tree within its species is
ICC ≈ 0.30, so this is a population measure too.
""")

code("""
ld = pd.read_csv(LEAFDROP)
print(f"{len(ld):,} crown-year estimates, {ld.lab.nunique():,} crowns, years {sorted(ld.year.unique())}")
ok = ld[ld.autumn_months == 8]        # only fully covered years: 2021, 2022, 2023
(ok.groupby("sp_list")["doy"].agg(n="size", mean_doy="mean", sd="std")
   .query("n >= 100").sort_values("mean_doy").round(1))
""")

md("""
## 5. Classifier feature importance

One row per target × CV scheme × feature set. `perm_importance...` columns are the
out-of-fold macro-F1 drop when a whole feature block is shuffled.
""")

code("""
imp = pd.read_csv(IMPORTANCE)
piv = imp[imp.scheme == "block1km"].pivot_table(index="feature_set", columns="target",
                                                values="macro_f1")
order = ["xy_only", "size_only", "structural_arch", "structural",
         "spectral", "spectral+arch", "spectral+structural"]
print("macro F1, block1km:")
print(piv.reindex([o for o in order if o in piv.index]).round(3))

cols = [c for c in imp.columns if c.startswith("perm_importance")]
print("\\ngrouped permutation importance:")
print(imp.dropna(subset=cols)[["target", "scheme"] + cols].round(4).to_string(index=False))
""")

md("""
## 6. Pull the 75 mm imagery for any crown

Needs the ECW-capable GDAL build. **The CIR band order is NIR/Red/Green**, determined
empirically — GDAL reports it as Red/Green/Blue and is wrong. An index from these 8-bit
visually balanced mosaics is for looking at, never for reporting.
""")

code("""
import sys
sys.path.insert(0, str(REPO / "src"))
from treespec.lidar_chips import extract_chip, false_colour_ndvi

row = w[w.cls == "removal"].iloc[0]           # try .iloc[n] for others, or pick by lab
out = Path("/scratch/xe2/jb5097/nb_chips"); out.mkdir(exist_ok=True, parents=True)
rgb, cir = out / f"{int(row.lab)}_RGB.tif", out / f"{int(row.lab)}_CIR.tif"
extract_chip(row.cx, row.cy, str(rgb), product="RGB")
extract_chip(row.cx, row.cy, str(cir), product="CIR")

import rasterio
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
with rasterio.open(rgb) as f:
    axes[0].imshow(np.dstack([f.read(b) for b in (1, 2, 3)])); axes[0].set_title("RGB 75 mm")
with rasterio.open(cir) as f:
    axes[1].imshow(np.dstack([f.read(b) for b in (1, 2, 3)])); axes[1].set_title("CIR (NIR/R/G)")
axes[2].imshow(false_colour_ndvi(str(cir)), cmap="RdYlGn", vmin=-0.1, vmax=0.6)
axes[2].set_title("qualitative NDVI - not calibrated")
for a in axes: a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"lab {int(row.lab)}  {row.sp_list}  d_p95 {row.d_p95:+.2f} m  [{row.cls}]")
plt.show()
""")

md("""
Pre-cut adjudication sheets from Stage A5, with the crown outlined, are in
`output/figures/chips/` — `sheet_<class>_<n>.png`, indexed by `adjudication_index.csv`.
That CSV has an empty `adjudication` column to write verdicts into.

## 7. Crown polygons, if you want to map

The GeoPackage is in EPSG:32755; the LiDAR and 75 mm imagery are in EPSG:7855. Reproject
before joining or everything lands about 1.5 m out.
""")

code("""
import geopandas as gpd
gdf = gpd.read_file(CROWNS_GPKG).to_crs(LIDAR_CRS)
gdf = gdf.merge(w[["crownID", "d_p95", "cls", "genus", "core_panel"]], on="crownID", how="inner")
print(f"{len(gdf):,} crowns with geometry and change")

sub = gdf[gdf.cls.isin(["removal", "dieback"])].head(2000)
ax = sub.plot(column="d_p95", cmap="RdYlGn", legend=True, figsize=(7, 7),
              vmin=-6, vmax=2, markersize=2)
ax.set_title("removal and dieback candidates (first 2,000)"); ax.set_axis_off()
plt.show()
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
with open("notebooks/explore_core_products.ipynb", "w") as f:
    nbf.write(nb, f)
print(f"wrote notebooks/explore_core_products.ipynb ({len(C)} cells)")
