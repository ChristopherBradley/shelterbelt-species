# Prompt 3 — LiDAR structural change, LiDAR features for the classifier, and an exploratory notebook

Written 2026-09-21 by agreement between John Burley and the NORA agent, after the oak
leaf-drop repeatability exercise and a data-availability audit. This file is the
authoritative instruction set for the next experiment. Read it with `CLAUDE.md` and
`output/reports/LEAFDROP_REPEATABILITY_NOTE.md`.

---

## 0. What changed since prompt2

Three things have changed the shape of the project.

**The LiDAR is here and it is complete.** Both epochs cover every labelled crown:

| Epoch | Path | Tiles | Density (measured) | Format |
|---|---|---|---|---|
| 2020 | `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2020/*.laz` | 3,376 × 1 km | **19.4 pts/m²** | LAS 1.x fmt 1, classified |
| 2025 | `/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ/**/*.laz` | 3,380 × 1 km | **42.3 pts/m²** | fmt 7, classified |

377 of 377 crown-bearing 1 km cells are covered in **both** epochs; 118,375 of 118,375
labelled crowns have point cloud in both. Also available: `DTM/DTM_fullACT.tif` (85 GB,
2025 ground model) and `ecwimagery/` — 75 mm RGB and CIR orthos (4 mosaics each,
GDA2020 / MGA55), readable with `/g/data/xe2/cb8590/gdal-ecw/gdal-ecw`.

**No further PlanetScope can be obtained.** The usable spectral record is fixed:
2021–2024, with full autumn coverage only in 2021–2023. 2020 is sparse (230 scenes) and
2025 is effectively absent (70 scenes, one order). Any design requiring 2025 spectra is
dead; the 2025 *structural* measurement replaces it.

**Native versus exotic is retired as a target.** The prompt2 line "Our funders are most
interested in natives vs exotics" is withdrawn by John: they are not our funders, and
the distinction is artificial with no necessary biological basis. Do not use
native/exotic as a classification target, a headline metric, or a framing device. Where
older results are carried forward for continuity, drop the native/exotic numbers. The
defensible targets are functional type / leaf habit, genus, species, and within-genus
contrasts (especially the eucalypts).

---

## 1. Operating settings

| Setting | Value |
|---|---|
| Compute budget | 1 KSU total (as prompt1). Halt and report if projected spend exceeds it. |
| Concurrent jobs | 20 maximum |
| Code | this repo (`src/treespec/`), now group-writable |
| Intermediate + bulk data | `/scratch/xe2/jb5097/tree-species-full-nora/` — create it; the cb8590 equivalent is not writable by this user |
| Final artefacts | `output/` in the repo (figures, gis, reports, lidar) |
| Python | `/g/data/xe2/John/geospatenv` with `PYTHONPATH=/g/data/xe2/jb5097/pylibs` for `laspy` 2.7.0 (parallel LAZ backend). No laspy, PDAL or lidR exists anywhere else on the system — do not assume one appears. |
| ECW reader | `/g/data/xe2/cb8590/gdal-ecw/gdal-ecw <gdal command>` |
| Commits | commit code and reports locally; **never push** |
| Autonomy | `AUTO_PROCEED: true`, `HUMAN_CHECKPOINT: false`, `EXTERNAL_REVIEW: true` |
| Reporting | **an update to John every hour**, and raise any blocking issue immediately rather than working around it |
| Every stage ships | PNG + GeoTIFF + GPKG (standing request from prompt2) |

---

## 2. Cross-cutting methodology rules

These apply to every stage and exist because the pilot violated them at least once each.

1. **The individual crown is the replication unit.** Never aggregate to species means and
   then analyse the means. Where a predictor varies only between species, handle it with
   a grouping structure (species as a random effect, or precision-weighted means), not by
   treating thousands of crowns as independent.
2. **Fix quality filters before looking at any outcome.** The pilot's "performance scope"
   of seven genera was chosen because those genera classified well, which made the number
   optimistic. Write the filter rules down first, then run. Report results on the filtered
   panel *and* the full set so the cost of filtering is visible.
3. **Spatial blocking is mandatory.** Report `block1km` as the headline and leave-district-out
   (`lodo`) as the transfer test. A random split is diagnostic only and must be labelled as
   optimistic wherever it appears.
4. **No coordinates as features.** x/y, suburb, street and district are controls and
   stratification axes, never predictors. Keep the `xy_only` arm as the shortcut control.
5. **Background-reference the spectra.** Use crown-minus-ring features. Stage 6 showed the
   background ring alone classifies at 97% of crown skill at the coarsest level and is the
   most temporally repeatable footprint of the six — raw crown spectra partly measure the
   ground a tree was planted in.
6. **Report errors-in-variables honestly.** When both axes of a comparison are noisy
   estimates of the same quantity, quote the symmetric (major-axis) slope and an ICC, not
   the OLS slope.
7. **Stop rather than lower a criterion.** If a pass/fail threshold cannot be met, write
   `output/CONTRACT_VIOLATION.md` and report; do not quietly relax it.

---

## 3. The phenology confound — read before designing anything

The two LiDAR epochs were flown in **different seasons**, confirmed from GPS time in the
tile headers:

- **2020: 13 April – 6 May** (DOY ~104–127) — mid-autumn.
- **2025: 17–21 February** (DOY ~48–52) — late summer.

Cross-referencing our own per-species leaf-drop estimates (`output/figures/
fig06_oak_leafdrop_per_tree.csv`, the NDVI summer/winter half-decline date):

| Species | Leaf-drop DOY | State during the 2020 flight |
|---|---|---|
| *Q. macrocarpa* | 114 | at or past half-decline — substantially defoliated |
| *Q. bicolor* | 123 | at half-decline |
| *Q. borealis* | 137 | senescing, mostly in leaf |
| *Q. palustris* | 145 | mostly in leaf |
| *Q. cerris* / *robur* / *lusitanica* / *canariensis* | 152–162 | in leaf |

In February 2025 every deciduous tree is in full leaf. So the 2020 epoch catches
deciduous crowns **partly defoliated, by an amount that differs between species**, while
2025 catches them full. Evergreens — eucalypts, *Casuarina*, conifers — are unaffected
and are the internal control.

**Consequences that must be designed around, not discovered later:**

- Any canopy *density* measure (cover fraction, gap fraction, crown volume, point count)
  will show a spurious increase for deciduous species, largest for the earliest droppers.
- Apex metrics (p95, p99) are more robust but not immune: a leafless crown returns fewer
  points from fine twigs, so even the apex can sit low in 2020.
- This gives a **falsifiable prediction**: apparent structural "growth" should correlate
  with the gap between each species' leaf-drop DOY and the flight date. Test it. If it
  holds, it quantifies the artefact and lets us correct or bound it. This is the most
  elegant available use of the leaf-drop work, and it ties the two studies together.
- For the classifier (Stage B), the autumn flight means structural features partly encode
  *phenological state*, not just architecture. That will help accuracy, but for a reason
  that would not transfer to a summer-flown LiDAR elsewhere. Say so explicitly, and
  separate phenology-sensitive features (cover, gap fraction, density profile) from
  architectural ones (rumple, height-percentile shape, crown depth ratio) so the gain can
  be attributed.

---

## 4. Stage A — structural change 2020 → 2025

The first study is deliberately **structural only**. Characterise the growth signal on
its own before it meets any spectral data.

### A0 — Pre-registration (do first, then freeze)

Write `output/reports/PREREGISTRATION_LIDAR_GROWTH.md` containing, before any Δ is
computed: the core-panel filter rules, the removal and outlier thresholds, the
error-budget pass criterion, and the decision gates. Commit it. Do not edit it afterwards
— amendments go in a dated appendix.

Proposed core panel (fix exact values in A0): single species and single stem, register
agreement true, crown area above a floor, crown isolation above a floor (`knn_d_med`),
not touching a tile edge, polygon not overlapping another crown, and a minimum point
count in **both** epochs. Carry `tier` as a covariate, never as a filter — the pilot
showed tier C crowns are spectrally *cleaner*, not dirtier, because they sit among
conspecifics.

### A1 — Index and environment

Build the tile↔crown mapping with a one-tile edge buffer; pin the laspy environment in a
PBS-reproducible form; smoke-test on three tiles before submitting anything wide.

### A2 — Density-matched CHMs and per-crown structure

Per 1 km tile, per epoch: build a ground model (2020 from its own ground returns — do
**not** mix the 2025 `DTM_fullACT.tif` with 2020 points, since different ground models
inject a systematic offset straight into Δ), normalise heights, **random-thin the denser
epoch to the local density of the sparser one**, then produce both a 0.5 m CHM and
per-crown statistics computed directly from the points (so nothing depends on raster
resampling).

Per-crown metrics, both epochs: height percentiles p10/25/50/75/90/95/99, mean, sd, skew,
kurtosis; canopy cover (fraction of returns above 2 m); gap fraction; vertical density
profile in strata (0–2, 2–5, 5–10, 10–15, 15–20, >20 m) as proportions; rumple (CHM
surface area ÷ planar area); crown volume; crown depth; point count and realised density;
mean returns per pulse; intensity mean and sd (with the caveat that intensity is not
calibrated between surveys).

### A3 — Error budget on stable surfaces (**gate**)

Measure apparent Δ on surfaces that cannot have changed — buildings (class 6) and
pavement/ground — inside the same tiles. Report bias, noise floor, and whether bias has
spatial structure (by tile, by district, by flight line where recoverable).

**Gate:** if the noise floor is comparable to plausible five-year growth of a mature
tree, stop and report. Do not proceed to interpret growth.

### A4 — Growth distribution

Per-crown Δ metrics; the distribution itself; the negative tail as removal and dieback
candidates; the positive tail as error candidates; QC flags throughout. Break down by
leaf habit and by species, and run the phenology test from §3.

### A5 — Visual adjudication

Extract 75 mm RGB and CIR chips via `gdal-ecw` for a stratified sample of extremes
(removal candidates, impossible growth, large negative Δ in evergreens). **Verify the CIR
band order against the `.ERS` header before computing any index** — the ECW driver labels
all bands Red/Green/Blue/Alpha generically, and getting NIR and Red backwards would
silently invert everything.

### What we expect, and how to read it

A growth distribution centred slightly positive with a long negative tail. Mature urban
trees put on little apex height in five years, so the mode may sit close to the noise
floor — which is precisely why A3 comes first. The negative tail should be bimodal: a
soft shoulder of dieback and pruning, and a hard spike of removals where the crown has
gone to ground level. Deciduous species should show an upward bias relative to evergreens
that scales with the phenology gap; if that is absent, the confound is smaller than
feared and should be reported as such. Positive outliers are almost certainly errors —
co-registration failure, ground-model error, or a 2020 polygon that captured a different
object in 2025 — and the 75 mm imagery adjudicates them.

If removals are identifiable at scale, that is a result in its own right: an urban-forest
attrition layer for the ACT, independent of any spectral modelling.

### Future directions

Mortality and removal as a binary response is far more robust to CHM noise than a growth
increment, and would support a survival analysis if the 2015 epoch is ever staged.
Crown-volume change is likely a better growth proxy than apex height for mature trees,
once the phenology bias is bounded. Later, growth becomes the response variable for the
drought design: spectral trajectory through the wet 2021–2022 and dry 2023–2024 period
predicting structural outcome at 2025.

---

## 5. Stage B — LiDAR structural features for the classifier

The 2020 LiDAR matches the ACT survey epoch, so it is the right one for labels.

### Why this is not a repeat of "Idea B"

The pilot dropped LiDAR-as-predictor after finding structure added ≤ 0.5 pp and
structure-only macro-F1 was 0.04. **That test used two scalars — crown `max_height` and
`area`.** It is not evidence about a real structural feature set. Say so plainly in the
write-up, and do not cite the old result as if it settled the question.

### Method

Compute the A2 feature set from the **2020** point cloud for every labelled crown. Then
re-run the core classifier comparisons with feature blocks:

- `spectral` — crown-minus-ring PlanetScope temporal features (the current best)
- `structural` — LiDAR only
- `spectral + structural`
- `xy_only` — the shortcut control

Targets: functional type / leaf habit, genus, species, eucalypt-only species. **Not
native/exotic.** CV: `block1km` headline, `lodo` transfer, `random` diagnostic only.

Feature importance is the primary interest, so report: permutation importance on
held-out blocked folds; **grouped** importance for the spectral and structural blocks as
wholes, which is what answers "does LiDAR help on top of spectra"; and per-feature
importance within the structural block, separated into phenology-sensitive and
architectural groups per §3. Also report the accuracy gain per target level, not just
overall, because the gain is likely to be concentrated at the leaf-habit level.

Additionally test the deliverability framing that actually matters: can spectra predict
the structural features that carry the gain? If yes, LiDAR is useful as a *training-time*
signal (privileged information) and the deliverable map stays spectral-only. If no, then
a LiDAR-dependent map is a different and less general product, and that should be stated
rather than glossed.

### What we expect, and how to read it

Structural features should help most where architecture differs most: conifer versus
broadleaf, and eucalypt versus dense-crowned exotic. Eucalypts have open, irregular,
pendulous crowns; oaks, planes and elms are dense and rounded — rumple, gap fraction and
the height-percentile shape should carry that. Expect a real but modest gain on genus, a
larger gain on leaf habit, and little at species level, where the pilot's ceiling is set
by label and spectral limits rather than by structure.

The critical interpretive caution is the autumn flight. If the gain is concentrated in
cover and gap-fraction features, it is substantially a phenology signal that a
differently-timed survey would not reproduce. If it is concentrated in rumple and
percentile-shape features, it is architecture and should generalise. Report which.

### Future directions

If structure helps, the natural next step is a multi-task model that predicts structure
from spectra as an auxiliary target, and a distillation arm that uses LiDAR at training
time only. The 75 mm imagery is a third, untouched modality — at that resolution
individual branches and crown texture are resolved, which is a different kind of
information again.

---

## 6. Stage C — exploratory notebook for John

Deliver `notebooks/explore_core_products.ipynb` that loads the core data products and
gets a human to a plot in a few cells, without needing the pipeline:

- per-crown structure and Δ table (both epochs, QC flags)
- crown polygons with attributes joined
- per-crown spectral-temporal features and the leaf-drop DOY table
- feature-importance results from Stage B
- a helper to pull a 75 mm RGB/CIR chip for any crown ID
- a few worked examples: growth distribution, filtering to the core panel, one species
  versus another, one crown's full trajectory

Requirements: runs in `/g/data/xe2/John/geospatenv` with the pylibs path; every path a
named constant in the first cell; no hidden state; each cell independently runnable;
markdown explaining what each product is and its known caveats. **Documented caveats must
travel with the data** — coverage per year, the phenology confound, the noise floor.

---

## 7. Deliverables

```
output/reports/PREREGISTRATION_LIDAR_GROWTH.md     frozen before compute
output/reports/LIDAR_GROWTH_STAGE1.md              Stage A findings
output/reports/LIDAR_FEATURES_CLASSIFIER.md        Stage B findings, feature importance
output/lidar/crown_structure_2020_2025.csv         per-crown metrics, both epochs, QC
output/lidar/error_budget_stable_surfaces.csv      bias and noise floor
output/lidar/feature_importance.csv                grouped + per-feature
output/figures/fig07_*.png                         growth distribution, error budget,
                                                   phenology test, removals
output/figures/fig08_*.png                         feature importance, block comparison
output/figures/chips/                              75 mm chips for adjudication
output/gis/crown_growth_2020_2025.gpkg             polygons + Δ + flags
output/gis/chm_delta_<district>.tif                0.5 m Δ raster
notebooks/explore_core_products.ipynb              Stage C
src/treespec/lidar_chm.py                          CHM build, density matching
src/treespec/lidar_features.py                     per-crown structural metrics
src/treespec/lidar_growth.py                       Δ analysis, error budget
output/PROJ_NOTES.md, output/EXPERIMENT_LOG.md, handoff.json
```

---

## 8. Stop conditions

Halt and report to John rather than working around it if: the A3 noise floor swallows
plausible growth; projected SU spend approaches 1 KSU; a required input is unreadable or
incomplete; a pre-registered threshold cannot be met; or any result depends on a filter
chosen after seeing an outcome.

## 9. Order of work

A0 → A1 → A2 → A3 (gate) → A4 → A5 → B → C, with the Stage A report written before B
starts. B reuses the A2 features, so nothing is computed twice.
