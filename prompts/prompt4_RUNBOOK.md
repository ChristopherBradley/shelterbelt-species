# Prompt 4 — RUNBOOK: leaf-on season and structural growth in Canberra oaks

**Status: awaiting John's go.** Do not execute until he says so. This is the agent-facing
instruction set; the science is argued in `prompts/prompt4_PROPOSAL.md`, and the design
history is in `prompts/prompt4.md`. All three are tracked in git; `output/` is not, so every
report written under `output/` is also copied to `prompts/` when it is final.

The deliverable of this run is **four analysable datasets plus their engineering log**, not
the hypothesis tests. John runs the analysis. The agent runs a validation pass to prove the
datasets join, are complete, and carry signal — nothing more.

---

## 0. Settings (inherited from prompt3 unless stated)

| Setting | Value |
|---|---|
| Compute ceiling | 1 KSU. Halt and report if projected spend exceeds it. Estimate for this run: 80–150 SU. |
| Concurrent jobs | 20 |
| Code | `src/treespec/` in this repo; every new module has a docstring stating what it produces and why |
| Bulk / intermediate | `/scratch/xe2/jb5097/tree-species-full-nora/growth/` |
| Deliverables | `output/growth_phenology/` (mirrored to `prompts/` for tracked reports) |
| Python | `/g/data/xe2/John/geospatenv` + `PYTHONPATH=src:/g/data/xe2/jb5097/pylibs` (laspy 2.7 with parallel LAZ) |
| LiDAR | 2015 `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2015/*.laz` (2 km, GPS week time); 2020 `.../ACT2020/*.laz` (1 km); 2025 `/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ/**/*.laz` (1 km) |
| PlanetScope | raw per-scene `ts2_*.npz` under `/scratch/xe2/cb8590/tree-species-full-nora/features/` |
| Commits | code, runbook, proposal, engineering log, final reports — locally, never push |
| Autonomy | `AUTO_PROCEED: true`, `HUMAN_CHECKPOINT: false`, `EXTERNAL_REVIEW: true` |
| Reporting | update to John every hour; **stop and report** on any coverage shortfall, any gate failure, any input that cannot be read |
| Never | use coordinates as predictors; derive any growth quantity from a PlanetScope index; use native/exotic anywhere; process a 2 km 2015 tile on the login node (OOM) |
| Always | log `python exit=$?` explicitly in every PBS job; report results on the core panel and the full set side by side |

## 1. Pre-flight (no compute beyond the login node; all must pass)

| Check | Pass condition | Output |
|---|---|---|
| P1 Crown layer | 11,096 *Quercus* crowns load with `lab`, `sp_list`, geometry | `preflight.json` |
| P2 LiDAR coverage | 100% of oak crowns inside 2015, 2020 and 2025 tile sets (established 2026-09-22; re-verify) | `preflight.json` |
| P3 PlanetScope | ≥ 95% of oak crowns have ≥ 25 clear scenes in each of seasons 2021, 2022, 2023 | `preflight.json` |
| P4 2015 leaf state | **Done 2026-09-22** (`output/growth_phenology/act2015_leafstate_by_tile.csv`, 76 tiles, job 179569986): leaf-off (winter) 8 · leaf-on 10 · autumn (dated by species contrast) 9 · **unresolved 49** (0.80–1.00 band, too few early+late droppers to date). Re-verify the file loads and every oak-bearing tile has a class. Note the majority is unresolved: 2015 deciduous increments are flagged out of validation on 57 of 76 tiles | `preflight.json` |
| P5 Tree assets | `WATERING_COIL` joins to ≥ 60% of oak crowns by point-in-polygon after reprojection to EPSG:7855 | `preflight.json` |
| P6 Environment | laspy reads one tile per epoch; `gdal-ecw` runs `gdalinfo` | `preflight.json` |

If any fails: stop, write the failure to `preflight.json`, report to John.

## 2. Stage 0 — Pre-registration (write first, freeze, commit)

`prompts/PREREGISTRATION_LEAFON_GROWTH.md`, written before any growth or phenology value is
computed. Amendments go in a dated appendix only. Contents:

- **Unit:** individual crown, fixed ACTGOV 2020 polygon in all three epochs.
- **Panels:** Full (all 11,096 oaks) and Core (Stage A rules: `agree`, `n_stem == 1`,
  `area_m2 ≥ 150`, `knn_d_med ≥ 36`, ≥ 500 canopy returns per epoch, ≥ 10 m from tile edge, no
  polygon overlap). `tier` and `watering_coil` are covariates, never filters.
- **Response forms (all reported):** raw Δp95, Δcrown-volume, ΔAGB (Jucker and McPherson),
  growth residual from the null model, growth efficiency (ΔAGB / crown area). Primary =
  growth residual on ΔAGB (Jucker).
- **Null model form:** `increment ~ s(H₀) + s(area) + species + interval`, fitted on stable
  crowns of all genera, predicting expected increment; residual = observed − expected.
- **Error-budget gate per epoch pair** on **ground/pavement** (buildings are unclassified in
  2015): pass if |bias| < 0.15 m and σ < 0.25 m after density-matching to 14 pts/m²;
  qualified to 0.40 / 0.50; fail otherwise → `CONTRACT_VIOLATION.md`. Thresholds for the
  2015 pairs are **derived here**, not inherited from Stage A.
- **Classification thresholds** (removal / decline / implausible) as Stage A, plus the new
  **hard-surface criterion**: 2025 returns-per-pulse < 1.2 flags removal-then-construction.
- **Phenology fitting rules:** double logistic on crown-minus-ring NDVI; ≥ 25 observations
  per season with both limbs sampled; transitions by 50%-amplitude threshold (primary) and
  curvature-change (secondary); flag seasons where they disagree by > fit SE; kNDVI as the
  saturation-robust sensitivity index.
- **Season convention:** season year 1 Jul → 30 Jun, DOS from 1 Jul, labelled by the
  January's calendar year (confirmed by John 2026-09-22).
- **2015 leaf-state rule (empirical, fixed 2026-09-22):** per-tile deciduous/evergreen canopy
  cover ratio *r*, calibrated on the known-season epochs (leaf-on 1.09, autumn 1.03, single-
  season spread ≈ ±0.05). *r* < 0.80 → **leaf-off (winter)**; *r* ≥ 1.00 → **leaf-on**;
  otherwise **autumn** if early droppers (*macrocarpa*, *bicolor*) sit ≥ 0.08 below late
  droppers relative to evergreens, else **partial (unresolved)**. Confidence from crown
  counts; ratios < 0.5 flagged for verification. Across the 76 oak-bearing tiles the ratio
  spreads sd 0.15 (three times a single-season survey), is spatially coherent (ρ with
  northing −0.46: the northern block was flown in winter), and the eucalypt-only control sits
  at 0.995. 2015→2020 increments for deciduous crowns on *leaf-off* or *partial* tiles are
  delivered flagged and excluded from validation statistics; canopy-density metrics from
  2015 are not compared across leaf habits at all.
- **Analyses not performed by the agent:** H1–H4 hypothesis tests. The agent stops at
  dataset validation.

## 3. Stage 1 — Tree table → `oaks.gpkg`

**Module:** `src/treespec/growth_trees.py`. **Input:** ACTGOV singles layer, register QA, tree
assets. **Output:** `output/growth_phenology/oaks.gpkg` (EPSG:7855), one row per oak crown,
plus `evergreen_controls.gpkg` — all evergreen crowns (*Eucalyptus*, *Casuarina*, conifers)
on oak-bearing tiles, needed as the within-tile control for leaf state and for the null model.

| Column | Definition |
|---|---|
| `lab`, `crownID` | keys (integer) |
| `sp_list`, `genus` | register label |
| `section` | *Quercus* / *Lobatae* / *Cerris* / *Ilex* (literature) |
| `provenance` | continental N America / oceanic Europe / Mediterranean / E Asia (literature) |
| `phenology_control` | photoperiod / temperature / evergreen — **a literature prior, flagged as such** |
| `native_lat_min/max` | degrees N (literature) |
| `x`, `y`, `geometry`, `area_m2`, `n_stem`, `district`, `tier`, `agree`, `knn_d_med` | as Stage A |
| `watering_coil` | present / absent / unmatched, from tree assets |
| `core_panel` | bool |
| `label_confidence` | high if `agree` and species not *lusitanica*; note that *lusitanica* is probably *canariensis*-type stock |

**Acceptance:** row count 11,096; zero duplicate `lab`; every species has section and
provenance; join rate for `watering_coil` reported.

## 4. Stage 2 — LiDAR structure and growth → `oak_lidar_features.csv`

**Modules:** extend `lidar_chm.py` for 2015 (2 km tiles, GPS week time ignored, class-6 absent),
new `lidar_growth3.py` for the three-epoch fit, allometry and null model. **All PBS**: 4–8
cpus, 48 GB, one job per ~10 tiles; ~110 oak-bearing 2 km cells → ~330 tile-epochs.

Processing per tile per epoch, identical across epochs: own ground model from class-2
returns; height normalisation; **pulse-thin every epoch to the 2015 realised density
(≈ 14 pts/m²)**; per-crown statistics from points; 0.5 m CHM.

| Block | Columns (per epoch `_2015`, `_2020`, `_2025`) |
|---|---|
| structure | `p50, p95, p99, hmean, hsd, cover, gapfrac, rumple, crown_volume, crown_depth, n_returns, returns_per_pulse, density` |
| QC | `density_flag` (crown > 3 MAD-σ from epoch median), `tile_density_flag` (pre-thin tile density anomalous), `hard_surface_flag` (returns/pulse < 1.2), `edge_flag`, `n_epochs_valid` |
| 2015 context | `leafstate_2015` (leaf-on / leaf-off / uncertain), `leafstate_conf`, `season_2020 = autumn`, `season_2025 = summer` |
| allometry | `agb_jucker_<ep>`, `agb_mcpherson_<ep>` (kg), with the crown-diameter definition logged |
| increments | `d_p95_1520, d_p95_2025, d_vol_1520, d_vol_2025, d_agb_j_1520, d_agb_j_2025, d_agb_m_*` |
| slopes | `growth_p95_slope, growth_vol_slope, growth_agb_slope` (m or kg per yr, LS through 3 epochs), each with `_se`, `_r2` |
| null model | `expected_agb_growth`, `growth_residual`, `growth_efficiency` (Δagb_j / area) |
| class | `cls` per pair as Stage A rules |

**Error budget:** `error_budget_by_pair.csv` — bias, σ, n, spatial structure, for 2015↔2020,
2020↔2025, 2015↔2025, on ground/pavement. **Gate applied before increments are released.**

**Acceptance:** 11,096 rows; all three epochs valid for ≥ 95% of core-panel crowns; error
budget passes or the run stops; per-epoch density medians reported; leaf-state class present
for every crown.

## 5. Stage 3 — Time series → `oak_timeseries.nc`

**Module:** `src/treespec/growth_timeseries.py`. **Input:** `ts2_*.npz` (per-scene means for
crown, interior, ring, ring_veg), scene dates, satellite id. **Output:** NetCDF4, chunked by
season, dims `(tree, time)`.

| Coordinate / variable | Definition |
|---|---|
| `lab` (tree) | integer key |
| `time` | datetime64 acquisition |
| `season_year`, `dos` | per §2 convention |
| `satellite_id` | PlanetScope instrument id |
| `n_clear_px` | clear pixels in crown |
| `<band>_crown`, `<band>_ring`, `<band>_cmr` | 8 bands × 3 geometries; `cmr` = crown − ring |
| `<index>_crown/_ring/_cmr` | NDVI, kNDVI, EVI2, NDRE, GNDVI, NDYI, CIRE, PSRI |

No binning, no gap filling. Crowns seen in several orders keep all scenes (the order id is a
coordinate). **Acceptance:** every oak `lab` present; ≥ 25 observations per crown in each of
seasons 2021–2023 for ≥ 95% of core-panel crowns; a random 20 crowns re-derived from the
`.npz` match to float precision.

## 6. Stage 4 — Phenology and physiology → `oak_phenology_features.csv`

**Module:** `src/treespec/growth_phenology.py`. One row per crown × season (2020–2024; 2020
and 2024 carried with `coverage_flag`). Fitted on **`ndvi_cmr`** (primary) and **`kndvi_cmr`**
(sensitivity).

| Group | Columns |
|---|---|
| timing (DOS) | `sos_thr, eos_thr, los_thr` (50% amplitude), `sos_cur, eos_cur, los_cur` (curvature), `peak_dos`, each `_se` |
| magnitude | `amplitude, peak_value, baseline_min, greenness_integral_fit, greenness_integral_raw, gpp_proxy_lue, greenup_rate, senescence_rate` |
| physiology | `ndre_peak, cire_peak, psri_onset_dos, ndyi_max, ndyi_max_dos, summer_dip_depth, red_edge_slope_peak` |
| stability (per tree, across 2021–2023) | `los_sd, sos_sd, eos_sd, integral_cv` |
| QC | `n_obs, fit_converged, rmse, limbs_sampled, methods_disagree, coverage_flag` |

`gpp_proxy_lue` = Σ_season ε · fAPAR(NDVI_cmr) · PAR, with ε constant across trees and PAR
from a daily climatology — a predictor, never a response.

**Acceptance:** fits converge for ≥ 80% of core-panel crown-seasons in 2021–2023; threshold
and curvature EOS agree within fit SE for ≥ 70%; summary of within-tree `los_sd` reported.

## 7. Stage 5 — `FEATURE_ENGINEERING_LOG.md`

Written **as features are built**, one entry per derived column: definition, formula, source
columns, parameters, literature basis, module and commit hash. Plus the season-convention
helper (`dos ↔ date`), the allometry equations and coefficients used, the density-matching
target, and the leaf-state classification rule. Copied to `prompts/` at the end.

## 8. Stage 6 — Validation pass (not the hypothesis tests)

`output/growth_phenology/VALIDATION.md` + figures `fig09_*`:

- join integrity across the four files (same `lab` set, no orphans);
- growth distributions per response form, Full vs Core, with the noise floor drawn;
- error budget per pair; 2015 leaf-state map and its effect on deciduous 2015→2020 Δ;
- phenology-fit diagnostics (convergence, method agreement, example fits);
- **the one sanity relationship the study depends on:** greenness integral vs LOS per crown,
  to show the predictors are not degenerate;
- explicit statement that no H1–H4 test was run.

Update `notebooks/explore_core_products.ipynb` with a section loading the four files.

## 9. Required outputs (the checklist John signs off)

```
prompts/PREREGISTRATION_LEAFON_GROWTH.md          frozen before compute
output/growth_phenology/preflight.json
output/growth_phenology/oaks.gpkg                  11,096 rows
output/growth_phenology/evergreen_controls.gpkg
output/growth_phenology/oak_lidar_features.csv     11,096 rows, 3 epochs, growth, QC
output/growth_phenology/error_budget_by_pair.csv
output/growth_phenology/act2015_leafstate_by_tile.csv
output/growth_phenology/oak_timeseries.nc          raw per-scene, crown/ring/cmr
output/growth_phenology/oak_phenology_features.csv crown x season
output/growth_phenology/FEATURE_ENGINEERING_LOG.md (also prompts/)
output/growth_phenology/VALIDATION.md + output/figures/fig09_*.png
notebooks/explore_core_products.ipynb              updated
output/PROJ_NOTES.md, output/EXPERIMENT_LOG.md, handoff.json
```

## 10. Order, gates, and estimate

P1–P6 → Stage 0 (commit) → Stage 1 → Stage 2 (error-budget **gate**) → Stage 3 → Stage 4
(convergence **gate**) → Stage 5 continuous → Stage 6 → report. Stages 1, 3 and 4 do not
depend on Stage 2 and may run concurrently once Stage 0 is committed.

Compute: Stage 2 ≈ 60–100 SU (330 tile-epochs at 2 km, 48 GB jobs); Stage 3 ≈ 5 SU; Stage 4
≈ 10–20 SU (≈ 100k double-logistic fits); total well under the ceiling. Wall-clock ≈ one
overnight run plus a morning for validation.

## 11. Stop conditions

Any pre-flight failure; error-budget fail on any pair whose increments would be delivered;
phenology convergence < 80% on the core panel; any dataset short of its acceptance row count;
projected spend > 1 KSU; any quantity that turns out to need a filter chosen after seeing an
outcome.
