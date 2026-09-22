# Prompt 4 — RUNBOOK: leaf-on season and structural growth in Canberra oaks

**Status: GO given by John 2026-09-22 — executing.** This is the agent-facing
instruction set; the science is argued in `prompts/prompt4_PROPOSAL.md`, and the design
history is in `prompts/prompt4.md`. All three are tracked in git; `output/` is not, so every
report written under `output/` is also copied to `prompts/` when it is final.

The deliverables of this run are **four analysable datasets with their engineering log, the
pre-registered tests of H1–H4, and a report interpreting the results against the proposal
and the literature.** Because the agent now runs the tests, every model form is fixed in the
Stage 0 pre-registration before any growth or phenology value exists; anything not written
there is exploratory and labelled so. The datasets are still delivered on their own so John
can re-analyse independently.

---

## 0. Settings (inherited from prompt3 unless stated)

| Setting | Value |
|---|---|
| Compute ceiling | 1 KSU. Halt and report if projected spend exceeds it. Estimate for this run: 80–150 SU. |
| Concurrent jobs | 40 (raised from 20 by John, 2026-09-22) |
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
| P3 PlanetScope | **Amended A1.1:** ≥ 95% of oak crowns have ≥ 25 clear scenes in **any two of** seasons 2021–2023 (measured 98.3%; the each-season rule failed at 57.1% from an imagery-order gap over Woden/Weston Creek/Tuggeranong in season 2022) | `preflight.json` |
| P4 2015 leaf state | **Done 2026-09-22; A1.2 assigns the 7 uninferred cells (59 oaks) to *unresolved*** (`output/growth_phenology/act2015_leafstate_by_tile.csv`, 76 tiles, job 179569986): leaf-off (winter) 8 · leaf-on 10 · autumn (dated by species contrast) 9 · **unresolved 49** (0.80–1.00 band, too few early+late droppers to date). Re-verify the file loads and every oak-bearing tile has a class. Note the majority is unresolved: 2015 deciduous increments are flagged out of validation on 57 of 76 tiles | `preflight.json` |
| P5 Tree assets | `WATERING_COIL` joins (100%) — but **A1.3:** 1 crown in 11,096 has a coil, so the covariate is dropped from all models | `preflight.json` |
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
- **Pre-registered model forms for Stage 7** (exact formulas, link functions, covariate sets,
  panels, CV schemes, and the one *primary* test per hypothesis — everything else is
  exploratory and labelled so). Written here in full before any value is computed; §8 below
  is the template. **Primary response:** growth residual on Jucker ΔAGB, 2020→2025 interval
  (known seasons). **Primary predictor:** `los_thr` averaged over seasons 2021–2023 after
  removing the season fixed effect. Secondary predictors (`greenness_integral_fit`,
  `gpp_proxy_lue`, `ndre_peak`) are pre-listed, not added later.
- **Multiplicity rule:** one primary test per hypothesis at α = 0.05; secondary predictors and
  sensitivity arms reported with effect sizes and CIs, not as additional significance claims.

## 3. Stage 1 — Tree table → `oaks.gpkg`

**Module:** `src/treespec/growth_trees.py`. **Input:** ACTGOV singles layer, register QA, tree
assets. **Output:** `output/growth_phenology/oaks.gpkg` (EPSG:7855), one row per oak crown.

*Intermediate, not a deliverable:* `growth/intermediate/evergreen_controls.gpkg` on scratch —
all evergreen crowns (*Eucalyptus*, *Casuarina*, conifers) on oak-bearing tiles. Three internal
steps need it: the 2015 leaf-state inference (evergreens are the within-tile reference), the
expected-growth null model (fitted across all genera so a species is judged against the
population), and the flight-season artefact check (evergreens are the unaffected group). It is
kept on scratch and documented in the engineering log; John can promote it if he wants it.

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

## 8. Stage 6 — Validation pass (gate before Stage 7)

`output/growth_phenology/VALIDATION.md` + figures `fig09_*`:

- join integrity across the four files (same `lab` set, no orphans);
- growth distributions per response form, Full vs Core, with the noise floor drawn;
- error budget per pair; 2015 leaf-state map and its effect on deciduous 2015→2020 Δ;
- phenology-fit diagnostics (convergence, method agreement, example fits);
- **the one sanity relationship the study depends on:** greenness integral vs LOS per crown,
  to show the predictors are not degenerate;
- **Gate:** Stage 7 runs only if every acceptance criterion in §3–§6 is met and the error
  budget passed on the 2020→2025 pair.

Update `notebooks/explore_core_products.ipynb` with a section loading the four files.

## 8a. Stage 7 — Hypothesis tests (pre-registered forms only)

**Module:** `src/treespec/growth_tests.py`. **Input:** the four datasets joined on `lab`.
**Common preparation:** phenology predictors are per-tree means over seasons 2021–2023 after a
season fixed effect is removed (the year effect is ≈ 16 days and must not enter as
between-tree variation); the response is the Stage 2 growth residual (primary) with raw ΔAGB,
Δp95 and growth efficiency reported alongside; `H₀` and crown area are already in the null
model; `watering_coil`, `knn_d_med`, `district` and `tier` are covariates. Every model is fitted
on the Core panel (primary) and the Full panel. Individual crowns are the unit throughout.

| Test | Pre-registered form | What is reported |
|---|---|---|
| **H1 between species** | `growth_residual ~ los_species_mean + (1 \| species)`, crowns as rows | slope, SE, CI, p; **n species as the df**; species-means regression as cross-check only; repeated with `greenness_integral_fit` |
| **H2 within species** | per species with ≥ 300 crowns: `growth_residual ~ los + integral + ndre_peak + watering + knn_d_med + district`; then pooled `growth_residual ~ los + (los \| species)` (random slopes) | standardised slopes with CIs per species; pooled slope and its between-species SD; **block-1 km CV and leave-district-out R²** for any predictive claim |
| **H3 mechanism** | `growth_residual ~ los × phenology_control + (1 \| species)`; plasticity check `los_sd ~ phenology_control + (1 \| species)` | interaction term with CI; whether photoperiod species have lower `los_sd` (the premise) |
| **H4 between years** | within species: `growth_residual_2025 ~ Δlos_wet→dry + Δintegral_wet→dry + covariates`, where Δ = season 2023 − mean(2021, 2022); interval contrast `d_agb_1520` vs `d_agb_2025` with `leafstate_2015` as covariate, evergreen-tile-dated crowns only | slopes with CIs; interval difference by species with the leaf-state flag honoured |

**Sensitivity arms (all pre-listed):** *lusitanica* merged with *canariensis*; kNDVI in place of
NDVI; curvature transitions in place of threshold; raw integral in place of fitted;
McPherson allometry in place of Jucker; Full vs Core. **Spatial diagnostics:** Moran's I on
every model's residuals; any model whose residuals are spatially autocorrelated at p < 0.05
is refitted with a district random effect and both versions are reported.

**Outputs:** `output/growth_phenology/hypothesis_tests.csv` (one row per fitted model:
hypothesis, panel, response, predictors, n crowns, n species, estimate, SE, CI, p, R², CV R²,
Moran's I), `model_summaries/` (full tables), figures `fig10_*` (partial-residual plots per
hypothesis; species-slope forest plot for H2; interaction plot for H3; wet→dry change vs growth
for H4). **Acceptance:** every pre-registered model fitted or its failure documented; no model
present that was not pre-registered unless labelled exploratory.

## 8b. Stage 8 — Interpretation report

**Re-scoped by Amendment 3 (John, 2026-09-22).** This pass runs on an incomplete sample, so the
report is a **feasibility assessment**, not the analysis the paper reports. Its job is to answer
one question for John — *is this study worth carrying through to publication?* — and every
estimate in it is marked PROVISIONAL with its sample retention and defensibility verdict, at the
point the estimate appears rather than in a caveats section.

**Output:** `output/growth_phenology/RESULTS_INTERPRETATION.md`, copied to
`prompts/prompt4_RESULTS.md` and rendered to `.docx`. Structure fixed in advance:

1. **Results by hypothesis**, each read against the proposal's §6 outcome matrix — which row
   of the matrix did the data land in, and how confidently.
2. **The source–sink reading.** What the pattern across H1–H4 says about whether season
   length or canopy intensity predicts increment, and whether that differs between
   photoperiod-fixed and temperature-plastic species.
3. **Against the literature.** Explicit comparison with Dow et al. 2022 (no growth gain from
   earlier spring), Keenan et al. 2014 (ecosystem uptake gain), Körner 2015 (sink
   limitation), Zohner et al. 2023 (autumn timing), Stephenson et al. 2014 (size and growth),
   Way & Montgomery 2015 (photoperiod constraint) — agreement, disagreement, and why.
4. **Robustness.** Which conclusions survive every sensitivity arm and which do not; the
   spatial diagnostics; Core vs Full.
5. **Limitations, honestly.** The 2015 leaf-state coverage (deciduous 2015 increments valid
   on 19 of 76 tiles); per-crown growth noise; label provenance; unknown planting dates;
   the flight-season artefact; anything that turned out to be a filter chosen after the fact.
6. **Implications** for carbon models, allocation, individual phenology, urban provenance
   choice; and **what the paper would claim**.
7. **The go / no-go verdict.** Open with an explicit token on its own line — **GO**, **NO-GO**,
   **UNDETERMINED**, or odds such as **30/70** (read as: 30% continue, 70% stop) — repeated
   identically in the report summary and in the message to John. A verdict buried in balanced
   prose makes the reader do the judging, which is the work being asked for; state the call
   first, then the reasoning. Prefer stated odds to refusing to judge. Then cover:
   - is there a detectable phenology-growth relationship at all, on the sample that *can*
     defend a test;
   - which hypotheses the backfilled imagery would actually rescue, and which would still be
     underpowered afterwards (H1 and H3 carry species-many degrees of freedom whatever the
     imagery does — more crowns do not buy more species);
   - what a publishable version would need beyond the WODN backfill;
   - an honest statement of the strongest reason **not** to continue.
8. **Next steps**, including the field validation survey and the eucalypt extension.

**External review:** per `EXTERNAL_REVIEW: true`, the `peer-reviewer` subagent scores the report
on the five NORA dimensions in a fresh context. The writer does not score its own work. Score
and response are appended; up to two revision rounds.

## 9. Required outputs (the checklist John signs off)

```
prompts/PREREGISTRATION_LEAFON_GROWTH.md          frozen before compute
output/growth_phenology/preflight.json
output/growth_phenology/oaks.gpkg                  11,096 rows
output/growth_phenology/oak_lidar_features.csv     11,096 rows, 3 epochs, growth, QC
output/growth_phenology/error_budget_by_pair.csv
output/growth_phenology/act2015_leafstate_by_tile.csv
output/growth_phenology/oak_timeseries.nc          raw per-scene, crown/ring/cmr
output/growth_phenology/oak_phenology_features.csv crown x season
output/growth_phenology/FEATURE_ENGINEERING_LOG.md (also prompts/)
output/growth_phenology/VALIDATION.md + output/figures/fig09_*.png
output/growth_phenology/hypothesis_tests.csv       one row per pre-registered model
output/growth_phenology/model_summaries/           full model tables
output/figures/fig10_*.png                         H1-H4 figures
output/growth_phenology/RESULTS_INTERPRETATION.md  + prompts/prompt4_RESULTS.md + .docx
output/growth_phenology/EXTERNAL_REVIEW.md         peer-reviewer scores and responses
notebooks/explore_core_products.ipynb              updated

Intermediate (scratch, documented, not sign-off items):
/scratch/.../growth/intermediate/evergreen_controls.gpkg, per-tile CHMs, per-tile stats
output/PROJ_NOTES.md, output/EXPERIMENT_LOG.md, handoff.json
```

## 10. Order, gates, and estimate

P1–P6 → Stage 0 (commit) → Stage 1 → Stage 2 (error-budget **gate**) → Stage 3 → Stage 4
(convergence **gate**) → Stage 5 continuous → Stage 6 (validation **gate**) → Stage 7 → Stage 8
→ external review → report to John. Stages 1, 3 and 4 do not depend on Stage 2 and may run
concurrently once Stage 0 is committed. Stage 7 starts only after Stage 6 passes.

Compute: Stage 2 ≈ 60–100 SU (330 tile-epochs at 2 km, 48 GB jobs); Stage 3 ≈ 5 SU; Stage 4
≈ 10–20 SU (≈ 100k double-logistic fits); Stage 7 ≈ 5 SU (mixed models on ~11k rows, CV
folds); total well under the ceiling. Wall-clock ≈ one overnight run for Stages 1–6, then
half a day for Stages 7–8 and review.

## 11. Stop conditions

Any pre-flight failure; error-budget fail on any pair whose increments would be delivered;
phenology convergence < 80% on the core panel; any dataset short of its acceptance row count;
projected spend > 1 KSU; any quantity that turns out to need a filter chosen after seeing an
outcome; **any Stage 7 model not present in the Stage 0 pre-registration** (it is dropped or
labelled exploratory — never promoted to a primary claim).
