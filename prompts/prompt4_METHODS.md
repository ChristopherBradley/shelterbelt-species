# Prompt 4 — Methods

**Leaf-on duration, canopy trait, and structural growth in Canberra's oaks**

This document is written so that a person with access to the same raw data can rebuild every
processed dataset, refit every model, and regenerate every number and figure quoted in
`prompts/prompt4_RESULTS.md`. Section 11 is an index mapping each reported result to the exact
command that produces it. Section 12 lists the places where that chain is incomplete.

Companion documents: `prompt4_PROPOSAL.md` (why), `prompt4_RUNBOOK.md` (the agent instructions
this run followed), `PREREGISTRATION_LEAFON_GROWTH.md` (the frozen design and its three dated
amendments), `FEATURE_ENGINEERING_LOG.md` (per-variable derivation notes and bugs found).

---

## 1. Design in one paragraph

The unit of analysis is the individual tree crown, held fixed across all three LiDAR epochs by
its ACTGOV 2020 polygon. The **response** is structural growth, measured only from airborne
LiDAR. The **predictors** are phenological and canopy-spectral, measured only from PlanetScope.
The two never share an instrument, so no predictor can be arithmetically implicated in its own
response. Models are fitted to individual crowns, never to species means; predictors that vary
only at species level are given species-many degrees of freedom explicitly and that is stated
in the output. Everything model-shaped was written down and frozen in the pre-registration
before any growth or phenology value existed.

---

## 2. Computing environment

| Component | Value |
|---|---|
| Machine | NCI Gadi, `normalbw` queue, project `xe2` |
| Python | 3.11.13, virtualenv `/g/data/xe2/John/geospatenv` |
| `PYTHONPATH` | `src:/g/data/xe2/jb5097/pylibs` |
| Repository | `/g/data/xe2/cb8590/repos/tree-species-full-nora-opus` |
| Deliverables | `output/growth_phenology/` (not in git; final reports mirrored to `prompts/`) |
| Bulk / intermediate | `/scratch/xe2/jb5097/tree-species-full-nora/growth/` (referred to below as `$W`) |
| Compute used | ~80–150 SU against a 1 KSU ceiling; ≤ 40 concurrent jobs |

Package versions actually used:

```
numpy 1.26.3   pandas 2.2.2      geopandas 0.14.2   shapely 2.0.2
scipy 1.13.0   statsmodels 0.14.2 patsy 0.5.6       scikit-learn 1.4.0
xarray 2025.6.1 netCDF4 1.6.4    rasterio 1.3.9     matplotlib 3.8.2
laspy 2.7.0 (from /g/data/xe2/jb5097/pylibs — the parallel-LAZ build; the one in the
             virtualenv is absent, so PYTHONPATH order matters)
```

Standard preamble for every batch job:

```bash
source /g/data/xe2/John/geospatenv/bin/activate
cd /g/data/xe2/cb8590/repos/tree-species-full-nora-opus
export PYTHONPATH=src:/g/data/xe2/jb5097/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=${NCPUS:-1}
```

Two environment rules that were learned the hard way and are not optional:

- **Never process a 2 km 2015 tile on a login node.** It OOMs at ~14M points and is killed with
  exit 137. Worse, inside a shell pipeline that kill is masked and the job reports exit 0. Every
  PBS script therefore logs `python exit=$?` on its own line, and that line is what should be
  checked, not the job's exit status.
- `set +e` rather than `set -euo pipefail` in the post-processing jobs, so that one failing step
  leaves a diagnosis in the log instead of silently stranding the steps after it.

---

## 3. Input data

All sources are read-only. Nothing below is modified by this pipeline.

### 3.1 Crown polygons and species labels

| Item | Path |
|---|---|
| Crown polygons + labels | `/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID_singles.gpkg` |
| 2015 register (labels only) | `/g/data/xe2/John/Data/ACTtrees/ACT_Urban_Mature_Trees_2015_sppID.gpkg` |
| Tree asset register | `/g/data/xe2/John/Data/ACTtrees/ACTGOV_Tree_Assets_0.csv` |
| CRS | **EPSG:7855** (GDA2020 / MGA zone 55) for all ACT layers |

The crown layer carries 118,375 labelled crowns of which **11,096 are *Quercus*** across 20
taxa. The key is `lab`. Species labels are **known to be imperfect** and are treated as noisy
throughout: the core panel requires the arborist register and the crown layer to agree
(`agree`) and the crown to contain a single stem (`n_stem == 1`), and any species-keyed result
is reported on both the core and the full panel side by side.

### 3.2 Airborne LiDAR — three epochs

| Epoch | Path | Tiling | Measured pulse density |
|---|---|---|---|
| 2015 | `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2015/*.laz` | 2 km, GPS-week time | ~14 pts/m² |
| 2020 | `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2020/*.laz` | 1 km | ~19 pts/m² |
| 2025 | `/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ/**/*.laz` | 1 km | ~42 pts/m² |

Nominal epoch times used for the three-epoch slope are **2015.7, 2020.3, 2025.1**.

**The 2015 tiles must be located by LAS header, never by filename.** The 740-tile 4 ppm
territory layer encodes its south-west corner correctly, but of the 79 city-centre 8 ppm tiles
**three do not** — e.g. a tile named `...6826100...` actually sits at E 658000 / N 6066000.
Globbing by name silently returns the wrong tile, after which the extent mask discards every
point and the cell ends up with no 2015 data *and no error*. A header-derived spatial index
ships with the pipeline at `$W/act2015_tile_index.csv` (819 rows) so a re-run does not have to
open 819 headers. This bug caused omission, never contamination — the extent mask is what
protected the data.

### 3.3 PlanetScope

Per-scene 8-band surface-reflectance statistics were extracted upstream of this study (project
Stage B) into `ts2_*.npz` files under
`/scratch/xe2/cb8590/tree-species-full-nora/features/`. Each file holds, per crown per scene,
the mean reflectance over three geometries — **crown**, **ring** (an annulus around the crown,
measuring the ground the tree sits in), and **interior** (an eroded crown) — plus clear-pixel
counts. Orders are keyed `SITE/PREFIX`; the two relevant to this study are the ARBO and WODN
order families.

Coverage is not assumed anywhere — `python -m treespec.coverage_report` recomputes it from
whatever orders are on disk and writes `COVERAGE_REPORT.md` plus `fig13_coverage.png`. Re-run
it whenever new imagery lands. It reports **structural holes** (a contiguous stretch with no
imagery) and never ordinary sparseness, because only a hole corresponds to an order that could
be placed.

**The imagery has a hole, and it drives the whole sampling story.** `WODN_dbee3e21` ends
2021-03-15; `WODN_270b35fb` contributes one scene on 2022-07-03 and then resumes in January
2023. Double-logistic fitting needs both limbs of the seasonal curve, so three analysis seasons
break across that footprint (Woden / Weston Creek / Tuggeranong) and **5,156 oaks (46%) yield no
usable phenology fit.** This is a purchasing artefact, not a property of the trees, and the
resulting loss is phylogenetically non-random — see §10.

---

## 4. Stage 0 — pre-registration, and pre-flight

The pre-registration (`prompts/PREREGISTRATION_LEAFON_GROWTH.md`) was written and committed
**before any growth or phenology value was computed**. It fixes the unit, the two panels, all
five response forms, the null-model form, the error-budget gate and its thresholds, the
phenology fitting rules, the season convention, and the full list of models for H1–H4.
Anything not in it is labelled `claim = "exploratory"` in the output and can never be promoted.

Six pre-flight checks run on the login node and must all pass; results land in
`output/growth_phenology/preflight.json`.

| Check | What it verifies | Result |
|---|---|---|
| P1 | 11,096 *Quercus* crowns load with `lab`, `sp_list`, geometry; no duplicate `lab` | pass, 20 species |
| P2 | 100% of oak crowns fall inside the 2015, 2020 **and** 2025 tile sets | pass (819 / 3,376 / 3,380 tiles) |
| P3 | PlanetScope scene coverage per season | **amended** — see below |
| P4 | Every oak-bearing 2 km cell has a 2015 leaf-state class | **amended** — see below |
| P5 | Tree-asset join | pass (100%), but the covariate is degenerate — see below |
| P6 | `laspy` reads one tile per epoch; `gdalinfo` runs under `gdal-ecw` | pass |

**Season convention.** A season year runs **1 July → 30 June** and is **labelled by the calendar
year of its January**. Day-of-season (DOS) counts from 1 July. Southern-hemisphere phenology
otherwise straddles the calendar-year boundary and every seasonal statistic is split in half.

Three amendments were raised at pre-flight and approved before compute:

- **A1.1** — P3's each-season rule failed at 57.1% because of the WODN gap. Rule relaxed to
  **≥ 25 clear scenes in any two of seasons 2021–2023**, which 98.3% of oaks meet.
- **A1.2** — 7 cells (59 oaks) could not be assigned a 2015 leaf state; assigned *unresolved*.
- **A1.3** — `WATERING_COIL` joins at 100% but **exactly 1 of 11,096 oaks has a coil**. The
  covariate is degenerate and is dropped from every model. This matters later: it is why the
  irrigation confound cannot be tested directly from the register (§9.2).

**The 2015 leaf-state rule**, fixed empirically before use, since the 2015 survey has no flight
date per tile. For each 2 km cell compute *r* = median canopy cover (returns ≥ 2 m ÷ all
returns) of deciduous crowns ÷ the same for evergreen crowns, on the raw 2015 cloud. Then:
*r* < 0.80 → **leaf-off (winter)**; *r* ≥ 1.00 → **leaf-on**; otherwise **autumn** if the
early-dropper *r* (*macrocarpa*, *bicolor*) sits ≥ 0.08 below the late-dropper *r*
(*canariensis*, *lusitanica*, *robur*, *cerris*), else **unresolved**. Calibrated against the
two epochs whose season is known: 2020 (Apr–May) *r* = 1.03, 2025 (Feb) *r* = 1.09, single-season
per-tile spread ≈ ±0.05. Result: 8 leaf-off, 10 leaf-on, 9 autumn, **49 unresolved** across 76
oak-bearing cells → `output/growth_phenology/act2015_leafstate_by_tile.csv`. Any analysis using
the 2015 epoch is restricted to `leaf-on` or `autumn` cells.

---

## 5. Stage 1 — the tree table

```bash
python -m treespec.growth_trees          # login node is fine; ~2 min
```

Produces `output/growth_phenology/oaks.gpkg` (layer `oaks`, 11,096 rows, EPSG:7855) with one
row per oak crown: the register label, geometry centroid `x`/`y`, Stage A quality fields
(`agree`, `n_stem`, `area_m2`, `knn_d_med`), the watering coil, and four **literature priors** —
`section`, `provenance`, `phenology_control`, `native_lat_min/max`. The priors are hard-coded
lookups from published oak phylogenetics and provenance climate; they are **not measurements**
and are labelled as such wherever they appear.

**Core panel** (`core_panel_stage1`):

```python
agree == True  &  n_stem == 1  &  area_m2 >= 150  &  knn_d_med >= 36
```

with three further per-epoch criteria applied in Stage 2 (≥ 500 canopy returns per epoch,
≥ 10 m from a tile edge, no polygon overlap). `tier` and `watering_coil` are covariates, never
filters. Core = 2,804 crowns after Stage 2; full = 11,096.

Also writes `$W/intermediate/evergreen_controls.gpkg` — every evergreen crown on an oak-bearing
cell, 58,669 of them. This is **not a deliverable**; three internal steps need it (the 2015
leaf-state reference, the cross-genus null model, and the flight-season artefact check).

> **Bug recorded.** The first run produced a 22,100-row union instead of 11,096. A Series
> derived *before* `merge()` was combined with the re-indexed frame *after* it and pandas
> aligned on index. Fix: recompute derived Series after the merge and combine on `.values`.

---

## 6. Stage 2 — three-epoch LiDAR

### 6.1 Per-cell processing

Work is organised in **2 km cells**, because that is the 2015 tiling. A cell takes one 2015
tile plus the four 1 km tiles each from 2020 and 2025 that cover it. 62 cells carry oaks.

```bash
# build the cell list and split into shards of 8 cells
python -m treespec.lidar_epochs index --out $W --per-shard 8     # -> $W/shards/cells_*.txt (13)

# one PBS job per shard; 8 CPUs, 96 GB, 6 h
for f in $W/shards/cells_*.txt; do
  qsub -v SHARD=$(basename $f) $W/stage2.pbs
done
```

Every epoch receives **identical treatment, in this order**, so that no step can introduce a
between-epoch offset into a height difference:

1. **Own ground model** from that epoch's class-2 returns — minimum Z on a 0.5 m grid, holes
   filled. Each epoch gets its own; no epoch is normalised against another's DTM.
2. **Height normalisation** against that ground model.
3. **Pulse-density matching.** Realised pulse density is measured per epoch as unique
   `gps_time` values, then every epoch is thinned **by whole pulses** to the sparsest one — in
   practice 2015. Thinning by points rather than pulses would bias return-ratio statistics.
   Without this step the denser survey reports a systematically taller tree for the same tree.
4. **Per-crown statistics** from the points, for **every** crown polygon in the cell — oaks and
   all other genera, because the null model in §6.3 is fitted across genera — plus a 0.5 m CHM.
   Canopy threshold 2.0 m.
5. **Stable-surface samples** written per cell per epoch, so the pairwise error budget can be
   computed later without re-reading any point cloud.

Outputs per cell: `$W/stats/stats_<cell>_<epoch>.parquet`, `$W/stable/stable_<cell>_<epoch>.npz`,
`$W/chm/`, `$W/diag/`.

### 6.2 Error budget — the pre-registered gate

Computed from the stable-surface samples for all three epoch pairs, on two surface types:

- **open ground (DTM)** — 0.5 m cells that had ground returns and nothing above 2 m in *both*
  epochs. A registration and datum check.
- **roof-like planar cells** present in both epochs — a normalised-height stability check.
  (Buildings are unclassified in the 2015 survey, so this had to be derived geometrically
  rather than from class 6.)

`bias` = median difference, `σ` = 1.4826 × MAD. Gate: pass if |bias| < 0.15 m and σ < 0.25 m;
qualified to 0.40 / 0.50; otherwise write `CONTRACT_VIOLATION.md` and stop.

**All six pair-surface combinations passed**, including the ten-year arm:

| Pair : surface | bias (m) | σ (m) | cells | verdict |
|---|---|---|---|---|
| 2020–2025 : open ground | −0.004 | 0.044 | 62 | PASS |
| 2020–2025 : roof-like | −0.005 | 0.088 | 20 | PASS |
| 2015–2020 : open ground | −0.023 | **0.092** | 61 | PASS |
| 2015–2020 : roof-like | −0.031 | 0.191 | 9 | PASS |
| 2015–2025 : open ground | −0.019 | 0.094 | 61 | PASS |
| 2015–2025 : roof-like | −0.013 | 0.197 | 13 | PASS |

σ = 0.092 m on the 2015 arm compares with Geoscience Australia's 0.3 m vertical specification.

> **Performance note.** The first implementation took hours: ~9M ground cells, `np.intersect1d`
> at ~3 s per pair per cell, and the `.npz` re-decompressed on each access. Fixed by
> materialising each array once and subsampling every 17th ground cell
> (`GROUND_SUBSAMPLE = 17`), which brings 62 cells to ~6 minutes with no material change to the
> estimates.

### 6.3 Increments, allometry, and the null model

```bash
qsub $W/post.pbs      # or run the module directly:
python -m treespec.lidar_growth3 --work $W --out output/growth_phenology
```

**Allometry.** Above-ground biomass follows Jucker et al. (2017):

```
AGB = (0.016 + a) · (H · CD)^(2.013 + b) · exp(0.204² / 2)
```

with *a* = *b* = 0 for angiosperms. *H* is `p95`, *CD* is derived from the fixed 2020 crown
polygon area. **The trailing `exp(σ²/2)` is the log-normal back-transformation** and was
initially missing, which made every biomass value 2.1% low; the coefficients and the correction
were verified against the CRAN package `itcSegment` (`R/agb.R`) on 2026-09-22.

Because crown diameter is held fixed at the 2020 polygon, AGB varies only through *H*, so
`d_agb ∝ area · Δ(H²)`. **This makes the four response forms algebraically related, not four
independent measurements** — a fact that matters for inference and is easy to forget (§8.3).

**Response forms** (all computed and all reported): `d_p95_*`, Δcrown-volume,
`d_agb_jucker_*`, `growth_efficiency` (ΔAGB ÷ crown area), and `growth_residual`. Three-epoch
least-squares slopes (`growth_p95_slope`) are fitted at *t* = 2015.7, 2020.3, 2025.1.

**Null model** — the pre-registered primary response is the residual from an expected-growth
model fitted across **all genera** on stable crowns:

```python
_nm_response ~ bs(p95_2020, df=5) + bs(log_area, df=5) + C(genus) + C(leaf_habit)
# n = 87,966 stable crowns, R² = 0.331
growth_residual = observed − predicted
```

So `growth_residual` is already adjusted for tree size, height and functional type. That is
what makes it the right response for a predictor that correlates modestly with size.

> **Bug recorded, and it is instructive.** `null_model()` originally assigned its response to
> `d["y"]`. The frame already carried the crown **northing** in `y`, so the assignment silently
> overwrote it, producing an `edge_dist_m` of about −6.1 million and emptying the core panel to
> zero rows. Renamed to `_nm_response`, and a guard now prints the pass count of every core-panel
> clause whenever the panel comes out empty.

**Change classification** applied per crown: `removal` < −3.0 m, `dieback` < −1.5 m,
`implausible` > +5.0 m, plus a **hard-surface criterion** — 2025 returns-per-pulse < 1.2 flags
removal-then-construction. Result on 11,096 oaks: 10,817 stable, 268 dieback, 7 removal,
4 implausible.

Output: **`output/growth_phenology/oak_lidar_features.csv`** (11,096 rows; per-epoch statistics
for 2015/2020/2025, increments, slopes, allometry, QC flags) and
`error_budget_by_pair.csv` / `error_budget_verdicts.json`.

---

## 7. Stages 3–4 — PlanetScope time series and phenology

### 7.1 Stage 3 — raw per-scene series

```bash
qsub $W/stage3.pbs     # python -m treespec.growth_timeseries --out .../oak_timeseries.nc
```

**`oak_timeseries.nc`** (1.41 GB) holds one record per crown per clear scene with **no binning
and no gap-filling** — dimensions `(tree, time)`, 11,096 × 1,923 scenes. `time` is the
acquisition instant parsed from the scene id (`YYYYMMDD_HHMMSS`), so scenes from different
orders never collide. Variables (all float32): 8 reflectance bands × 3 geometries, and
8 indices (`ndvi kndvi evi2 ndre gndvi ndyi cire psri`) as `_crown`, `_ring` and `_cmr`, plus
clear-pixel counts.

**`cmr` = crown-minus-ring** is `index(crown) − index(ring)`: the ring measures the ground the
tree was planted into, and its greenness has to be removed from the crown's. It is an index
difference, **not** an index computed from differenced reflectances.

### 7.2 Stage 4 — phenology fitting

```bash
for i in $(seq 0 19); do qsub -v SHARD=$i,NSHARDS=20 $W/stage4.pbs; done
qsub -W depend=afterany:<all shard ids> $W/post.pbs      # runs `growth_phenology collect`
```

20 shards, one CPU and 16 GB each. Per crown × season on the crown-minus-ring series:

- **Fit** — double logistic in the Beck et al. (2006) form to `ndvi_cmr` (primary) and
  `kndvi_cmr` (saturation-robust sensitivity), by bounded least squares with a `soft_l1` loss
  (`f_scale = 0.05`, `max_nfev = 400`). Parameters `[base, amplitude, sos, k_up, eos, k_down]`,
  bounds `([-1,-1,0,0.005,120,0.005], [1.5,1.5,240,1.0,400,1.0])`. **Minimum 25 observations per
  season with both limbs sampled.** Bootstrap standard errors.
- **Timing** — `sos`/`eos`/`los` by **50%-amplitude threshold** (White et al. 1997/2009;
  *primary*) and by **curvature-change rate** (Zhang et al. 2003; secondary). Seasons where the
  two disagree by more than the fit SE are flagged.
- **Size** — `amplitude`, `peak_value`, `baseline_min`, `greenness_integral_fit` (fitted curve
  above baseline), `greenness_integral_raw` (trapezoid over observations), `greenup_rate`,
  `senescence_rate`, `gpp_proxy_lue`, and the peak red-edge indices `ndre_peak` / `cire_peak`.

Seasons fitted: 2020–2024. **Analysis seasons: 2021, 2022, 2023.**

**Amendment A2 — `los_par_weighted`.** Season length in *equivalent peak days*: the sum of daily
PAR while in leaf, divided by peak daily PAR. A day in leaf is not a day of carbon gain — at
35.3°S daily PAR spans 2.89× between solstices, and at the median green-up (DOS 98) a marginal
day is worth 77% of a solstice day while at median leaf-off (DOS 319) it is worth only 42%.
Because between-tree variation here sits mostly in the **autumn** limb, unweighted season length
systematically over-credits the cheapest days. Computed deterministically from the fitted
transition dates, so no refit is needed. **Secondary predictor only** — it weights by light
alone, and Canberra's highest-PAR days are also its driest.

Output: **`output/growth_phenology/oak_phenology_features.csv`** (crown × season).

> **Bug recorded.** All 20 shards initially exited 1 on a kNDVI shape mismatch: `idx["kndvi"]`
> was indexed with the *unfiltered* array against a *filtered* `dos`. Fixed by subsetting with
> the same `ok` mask.

### 7.3 Per-tree aggregation used by the tests

Stage 7 reduces crown × season to one row per crown by removing the **season fixed effect**
first — the between-season shift is about 16 days and is not between-tree variation:

```python
adj = value − season_mean(value) + grand_mean(value)     # then mean over analysis seasons
```

---

## 8. Stages 5–7 — validation, gate, hypothesis tests

### 8.1 Stage 6 — validation and the gate

```bash
python -m treespec.growth_validate --out output/growth_phenology
```

Checks, in order: **V1** join integrity across all four datasets (identical `lab` sets, no
orphans, no duplicates — passed, 11,096 everywhere); **V2** growth distributions per response
and panel with the noise floor drawn; **V3** the error budget and its verdict; **V4** whether
the 2015 leaf-state flag behaves as it should; **V5** phenology fit diagnostics; **V6**
predictor separability. Writes `VALIDATION.md`, `validation.json` and `output/figures/fig09_*.png`.

**The gate was not met.** It required 80% retention; measured convergence was **63.7% core** and
**54.1% full**, because of the WODN imagery gap. Under the stop conditions Stage 7 should not
have run.

**Amendment A3** (2026-09-22, explicit authorisation) suspended that stop condition for this
pass only, on the condition that **every test that the sample cannot defend is flagged
everywhere it appears** — not collected in a caveats section. This is implemented mechanically
rather than editorially:

```python
def defensibility(n_used, n_eligible, group_retention=None, differential=False):
    # no         retention < 0.50, or any compared group < 0.40, or the loss is differential
    # qualified  retention < 0.80
    # yes        otherwise
```

The verdict and its reason become **columns in the results CSV** (`sample_retention`,
`sample_defensible`, `sample_caveat`), are rendered into **every figure subtitle**, and are
repeated inline at every estimate in the report. Of 144 fitted models, **72 are flagged `no`**.

### 8.2 Stage 7 — the pre-registered tests

```bash
qsub $W/stage7.pbs     # python -m treespec.growth_tests --out output/growth_phenology
```

144 models, one row each, to `hypothesis_tests.csv`, with full statsmodels summaries under
`model_summaries/` and figures `fig10_*.png`. Every model is either listed in the
pre-registration or carries `claim = "exploratory"`.

| Hypothesis | Form |
|---|---|
| **H1** between species | `growth_residual ~ los_species_mean`, species random intercept |
| **H2** within species | `growth_residual ~ los_thr_tree + z_knn + C(district)`, species random slope; plus one OLS per species with n ≥ 300, HC1 errors, standardised slopes, covariates `greenness_integral_fit_tree + ndre_peak_tree` |
| **H3** mechanism | `... ~ los × control2` where `control2` ∈ {photoperiod, temperature, red_oak} |
| **H4** wet → dry | response to the 2023 minus mean(2021, 2022) change in LOS |

Each model reports the estimate, SE, CI, p, residual **Moran's I** (k = 8, 99 permutations),
spatially blocked **CV R²** (1 km blocks), and its defensibility verdict. Responses are run in
all four forms. Pre-registered sensitivity arms: radiation-weighted LOS, *lusitanica* merged
into *canariensis*, kNDVI-based LOS, curvature-based LOS, raw integral, McPherson allometry.

> **Bug recorded.** H1's species random-intercept variance sits on the boundary, so `.resid`
> raised and aborted the whole stage. Fixed with `safe_resid()`, which falls back to marginal
> residuals, plus guards on H1 and each per-species H2, and a cluster-robust OLS fallback
> labelled `exploratory`.

### 8.3 Three inference corrections that are part of the method

These are not incidental; each changes a headline conclusion, and each is reproducible.

**(a) Small-cluster correction.** With 15–17 species clusters, the cluster-robust sandwich
estimator is sharply downward-biased. The Stage 7 fallback OLS reported H1 at p = 0.0001; a
**restricted wild cluster bootstrap** (Cameron, Gelbach & Miller 2008 — Rademacher weights,
null imposed, 9,999 replicates, clustering on species) moves it to p = 0.014–0.42, and the
species-mean regression gives p = 0.34–0.91. The apparent effect was an artefact.

**(b) The four responses are not four tests.** Because crown diameter is fixed, all four are
functions of (`p95_2020`, `p95_2025`, `area`). Effective N is **6 species**, so a sign test on
5 positive / 1 null gives **p = 0.109** — not the p ≈ 2 × 10⁻⁶ that treating 20/24 models as
independent would imply.

**(c) A placebo test needs a time-varying predictor.** `ndre_peak` predicts 2015–2020 growth
slightly *better* than 2020–2025 growth, which looks like confounding — but only if the
predictor varies over time. It does not: **ICC = 0.904**, cross-year r = 0.89–0.93. For a stable
trait, a genuinely causal driver *should* predict the outcome in every window, so the placebo
cannot discriminate. What it does establish is narrower: the association is not specific to the
2020–2025 window, and so cannot be attributed to the 2023–24 drought. Measuring predictor
stability **before** interpreting a placebo is now a standing step.

---

## 9. Stage 8 — robustness and interpretation

```bash
PYTHONPATH=src python -m treespec.ndre_robustness       # ~35 min; writes 6 CSVs
```

Six analyses, all reproducible from one command:

| Analysis | Output | What it does |
|---|---|---|
| A | `ndre_wild_cluster_bootstrap.csv` | Restricted wild cluster bootstrap, 9,999 reps, clusters = species |
| B | `ndre_site_control_ladder.csv` | Coefficient under progressively finer site fixed effects: none → district → 1 km → 250 m → 100 m blocks (blocks with < 4 crowns dropped) |
| C | `ndre_placebo_preperiod.csv` | NDRE vs growth that **precedes** its measurement, paired on identical crowns, 2015 leaf-state filter applied |
| D | `predictor_temporal_stability.csv` | ICC per predictor: variance components with a tree random intercept and a **season fixed effect**, plus cross-year correlations and Spearman-Brown reliability of the 3-season mean |
| E | `h1_wild_cluster_bootstrap.csv` | The H1 small-cluster correction — same bootstrap, clustering on species, with the species-mean regression alongside |
| F | `stage8_derived_quantities.csv` | The standardised effect sizes, partial R², and the duration bound, so no reported number is computed inline |

**Read C only alongside D.** That is the whole point of §8.3(c).

Analysis B is the substitute for a direct irrigation test, which is impossible because the
register's watering covariate is degenerate (§4, A1.3). Trees within 250 m of one another
largely share watering regime, soil and microclimate, so absorbing site at that scale tests the
zone-scale version of the confound. The coefficient is flat from species-only to 250 m
(+0.201 → +0.197 on apex height, 369 blocks) and attenuates ~35% at 100 m, where ~5 crowns per
block leaves little identifying variance.

Figures:

```bash
python -m treespec.fig_duration_vs_intensity      # fig12 — the duration/intensity contrast
python -m treespec.oak_phylogeny_fig              # fig11 — study oaks on the oak phylogeny
```

`fig11` is a **schematic cladogram**, not an inferred tree: topology after Hipp et al. (2020)
and Denk & Grimm (2010), branch lengths carry no information, and node colour is a **literature
prior** from provenance climate, not a measurement.

---

## 10. The sample, stated plainly

Any reproduction will land on the same numbers, and they should be reported the same way.

| Panel | Eligible | In primary models | Retention | Verdict |
|---|---|---|---|---|
| core | 2,804 | 1,785 | 63.7% | `no` |
| full | 11,078 | 5,991 | 54.1% | `no` |

Per-species retention is **strongly unequal**, which is why H3 in particular is flagged for
*differential* loss across exactly the groups it compares:

| Species | Crowns with growth | With a phenology fit | Retention |
|---|---|---|---|
| *Q. lobata* | 113 | 105 | 0.93 |
| *Q. cerris* | 866 | 711 | 0.82 |
| *Q. lusitanica* | 2,153 | 1,471 | 0.68 |
| *Q. palustris* | 3,997 | 1,715 | **0.42** |
| *Q. borealis* | 766 | 266 | **0.35** |
| *Q. macrocarpa* | 331 | 83 | **0.25** |

> **Flagging bug, found in external review and fixed.** Per-species retention was originally
> computed against a denominator **already filtered to crowns carrying a phenology fit**, so the
> flag could only ever see survivors — it reported *Q. cerris* at 99.6% against a true 81.8%,
> and *Q. palustris* at 99.0% against a true **42.4%**. All 32 rows previously marked `yes` were
> circular. Fixed at `src/treespec/growth_tests.py:291` by scoping the denominator to the panel
> rather than the filtered frame. Re-running Stage 7 regenerates the corrected column.

---

## 11. Results index — every reported number to its command

| Result in `prompt4_RESULTS.md` | Artefact | Command |
|---|---|---|
| Crown counts, species table, priors | `oaks.gpkg`, `stage1_summary.json` | `python -m treespec.growth_trees` |
| Error budget, all six combinations | `error_budget_by_pair.csv`, `error_budget_verdicts.json` | `python -m treespec.lidar_growth3 --work $W` |
| Growth distributions, noise floor | `VALIDATION.md` §V2, `fig09_growth_distributions.png` | `python -m treespec.growth_validate` |
| Retention, defensibility, the 80% gate | `validation.json`, `VALIDATION.md` | `python -m treespec.growth_validate` |
| H1–H4 primary estimates (§5 table) | `hypothesis_tests.csv` rows with `claim == "primary"` | `python -m treespec.growth_tests` |
| Per-species H2, 24 models (§3.1) | `hypothesis_tests.csv`, `label` starts `per-species`, `panel == "full"` | `python -m treespec.growth_tests` |
| Moran's I 16/24, CV R² −0.025 | `hypothesis_tests.csv` `moran_p`, `cv_r2_block1km` | `python -m treespec.growth_tests` |
| H1 small-cluster correction (§5.1) | `h1_wild_cluster_bootstrap.csv` | `python -m treespec.ndre_robustness` (E) |
| NDRE bootstrap p = 0.0027 / 0.0039 | `ndre_wild_cluster_bootstrap.csv` | `python -m treespec.ndre_robustness` (A) |
| Site ladder +0.201 → +0.197 | `ndre_site_control_ladder.csv` | `python -m treespec.ndre_robustness` (B) |
| Placebo +0.254 vs +0.204 | `ndre_placebo_preperiod.csv` | `python -m treespec.ndre_robustness` (C) |
| **ICC 0.904, reliability 0.966** | `predictor_temporal_stability.csv` | `python -m treespec.ndre_robustness` (D) |
| Effect sizes 0.125 / 0.188 SD, partial R² | `stage8_derived_quantities.csv` | `python -m treespec.ndre_robustness` (F) |
| Duration bound +3.54 kg per SD, CI | `stage8_derived_quantities.csv` | `python -m treespec.ndre_robustness` (F) |
| fig09_* (validation) | `output/figures/` | `python -m treespec.growth_validate` |
| fig10_* (H1–H4) | `output/figures/` | `python -m treespec.growth_tests` |
| fig11 (phylogeny) | `output/figures/` | `python -m treespec.oak_phylogeny_fig` |
| fig12 (duration vs intensity) | `output/figures/` | `python -m treespec.fig_duration_vs_intensity` |
| **Coverage statistics, gaps, fig13** | `COVERAGE_REPORT.md`, `coverage_by_month.csv`, `coverage_by_season.csv`, `coverage_gaps.csv` | `python -m treespec.coverage_report` |

### Full rebuild, in order

```bash
source /g/data/xe2/John/geospatenv/bin/activate
cd /g/data/xe2/cb8590/repos/tree-species-full-nora-opus
export PYTHONPATH=src:/g/data/xe2/jb5097/pylibs
W=/scratch/xe2/jb5097/tree-species-full-nora/growth

python -m treespec.growth_trees                                    # Stage 1   ~2 min, login
python -m treespec.lidar_epochs index --out $W --per-shard 8       # Stage 2   index
for f in $W/shards/cells_*.txt; do qsub -v SHARD=$(basename $f) $W/stage2.pbs; done
qsub $W/stage3.pbs                                                 # Stage 3   ~2 h
for i in $(seq 0 19); do qsub -v SHARD=$i,NSHARDS=20 $W/stage4.pbs; done
qsub -W depend=afterany:<shard ids> $W/post.pbs                    # Stages 4-collect, 2-post, 6
qsub $W/stage7.pbs                                                 # Stage 7   ~40 min
python -m treespec.ndre_robustness                                 # Stage 8   ~35 min
python -m treespec.fig_duration_vs_intensity
python -m treespec.oak_phylogeny_fig
python -m treespec.coverage_report                                 # coverage, gaps, fig13
```

Stage-2 shards and Stage-4 shards are independent and run 40-wide. `post.pbs` is chained with
`-W depend=afterany` rather than `afterok`, so one bad shard cannot strand the chain.

---

## 12. Where the reproducibility chain is incomplete

Stated rather than papered over. Two gaps present in the first draft of this document — the
H1 bootstrap and the derived quantities living in ad-hoc scripts — have since been folded into
`treespec.ndre_robustness` as analyses E and F, and the values they emit reproduce the reported
numbers exactly. What follows is what remains.

1. **`act2015_leafstate_by_tile.csv` was produced by `probe/season_probe_v3.py` on scratch**
   (job 179569986), which is not in the repository. The decision rule is fully specified in §4
   and the output file is preserved, but the script should be committed.
2. **Three pre-registered diagnostics never ran, and their absence was not reported at the
   time**: `cv_r2_lodo` (empty in all 144 rows), the Moran remediation refits, and the McPherson
   allometry sensitivity arm — the last because `mcpherson_coeffs.csv` was never supplied, which
   the output records as an explicit error string rather than a silent skip.
3. **`output/` is not under version control.** Code, prompts, the pre-registration and the final
   reports are; the datasets and figures are reproduced from the commands above. Module versions
   at the time of each stage are recorded as commit hashes in `FEATURE_ENGINEERING_LOG.md`.

---

## 13. Deviations from the pre-registration

Every one is dated and was approved before the affected compute ran.

| # | Date | Change | Why |
|---|---|---|---|
| A1.1 | 2026-09-22 | Coverage rule relaxed from each of 3 seasons to **any 2 of 3** | WODN imagery gap; each-season rule passed only 57.1% |
| A1.2 | 2026-09-22 | 7 uninferred 2015 cells (59 oaks) assigned *unresolved* | Too few early + late droppers on those cells to date them |
| A1.3 | 2026-09-22 | `watering_coil` dropped from all models | Degenerate: 1 of 11,096 crowns |
| A2 | 2026-09-22 | `los_par_weighted` added as a **secondary** predictor | A day in leaf is not a day of carbon gain; variation is autumn-limb |
| A3 | 2026-09-22 | 80% retention gate suspended **for this pass only** | Provisional feasibility read, on condition of universal flagging |

The pre-registration is what makes the two subsequent corrections to the interpretation legible
rather than invisible: the primary null is a *pre-registered* null, and the peak-NDRE result is
labelled exploratory throughout because it entered the H2 models as a covariate, not as a
hypothesis.

---

## 14. Key references for the methods

- Beck, P.S.A. et al. (2006) Improved monitoring of vegetation dynamics at very high latitudes. *Remote Sensing of Environment* 100: 321–334. — double-logistic form
- Cameron, A.C., Gelbach, J.B. & Miller, D.L. (2008) Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics* 90: 414–427. — wild cluster bootstrap
- Denk, T. & Grimm, G.W. (2010) The oaks of western Eurasia. *Taxon* 59: 351–366.
- Hipp, A.L. et al. (2020) Genomic landscape of the global oak phylogeny. *New Phytologist* 226: 1198–1212.
- Jucker, T. et al. (2017) Allometric equations for integrating remote sensing imagery into forest monitoring programmes. *Global Change Biology* 23: 177–190. — AGB allometry
- White, M.A. et al. (1997, 2009) — 50%-amplitude transition threshold
- Zhang, X. et al. (2003) Monitoring vegetation phenology using MODIS. *Remote Sensing of Environment* 84: 471–475. — curvature-change transitions
