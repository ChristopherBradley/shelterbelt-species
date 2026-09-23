# Prompt 5 — RUNBOOK: find a LiDAR-defined sample of declining and healthy eucalypts

**Status: GO given by John 2026-09-23 ~23:45; EXECUTED 2026-09-24 00:00–05:50. Verdict READY WITH LIMITS (86 affected, 500 healthy): see `prompt5_SAMPLE_REPORT.md`. Species prediction (§4b) not run.** Amended the same evening: species
prediction with the best model (§4b), every processed crown stored in the database (§5), a
segmentation check with re-segmentation if needed (§3b), and no 2020 imagery for this run (D4).
This replaces the first prompt5 draft, which is now `prompts/prompt6_RUNBOOK_draft.md` and will
be rewritten to test spectra on the sample this run produces. The house style follows
`prompts/prompt4_RUNBOOK.md`.

**The job is to FIND THE SAMPLE, not to test anything.** The run finds large, stand-alone
eucalypts on the densest LiDAR tiles. It predicts their genus where no label exists. It
measures how each crown's canopy structure changed between the 2020 and 2025 point clouds,
and keeps those measurements in a per-crown database until their distributions are
understood. It then selects **~500 affected trees** and **≥ 500 healthy or excellent
performers**, arranged in space so that prompt6 can later test whether their spectral
trajectories differ. Every selected tree gets high-resolution image chips, filed in one folder
per treatment, plus contact sheets so John can scan each treatment at a glance.

**No spectral analysis.** Candidates, treatments and the spatial design are defined from
LiDAR alone. PlanetScope enters in exactly two places:

- the order **footprints**, which say where imagery exists;
- the **inputs to the pre-trained species model** (§4b). Its output is a recorded attribute
  only, never used for selection or matching.

No PlanetScope value is summarised, plotted or compared by treatment. That is what makes it
legitimate to choose thresholds from the LiDAR distributions: the selection cannot be tuned,
even unconsciously, to the outcome prompt6 will test.

---

## A. What is already known (measured 2026-09-23, before this run)

| Fact | Value | Source |
|---|---|---|
| Tree polygons, whole ACT | **4,990,784** LiDAR-segmented crowns in EPSG:7855, with `crownID`, `max_height`/`crownHeight` and `district`. 118,375 carry a register species (the "singles"); the rest are unlabelled, including every paddock and woodland tree | `/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg` |
| LiDAR tiles with both 2020 and 2025 | 3,376 × 1 km. First-return density (≈ pulse density) p75 is **26.7 /m² (2020)** and **32.5 /m² (2025)** | `output/reports/lidar_tile_density.csv` |
| Tiles ≥ p75 in **both** epochs | **223**, of which **48** lie inside a PlanetScope order footprint (599 km²) | `output/report_interim1/tables/p5_highdensity_tiles.gpkg` |
| Vegetation map | ACT Vegetation Map 2023, 20,314 polygons, downloaded. grassyStructure: Woodland 25,015 ha, Grassland 8,431 ha, Other derived 5,926 ha. tecACT "Potential Yellow Box – Blakely's Red Gum Grassy Woodland" 24,152 ha. Dominant tree species in grassy woodland (treesp1): *E. blakelyi* 5,514 ha, *E. melliodora* 4,844 ha, *E. bridgesiana* 2,414 ha | `data/external/act_vegmap_2023/ACTGOV_Vegetation_Map_2023.gpkg` (ACTmapi FeatureServer, CC BY) |
| **Tier-1 candidate pool** | 21 dense tiles inside a PlanetScope footprint with ≥ 10 ha of grassy vegetation hold 34,128 crowns. 14,677 are large (≥ 12 m, ≥ 150 m²), **6,577 of those lie in grassy woodland or derived grassland**, and only 170 are register-labelled. Community dominants of those 6,577: *melliodora* 3,200, *bridgesiana* 1,910, *blakelyi* 1,248, *Allocasuarina verticillata* 168 | measured |
| Outside PlanetScope footprints | A further 41 dense tiles with ≥ 10 ha grassy vegetation hold 3,563 large grassy crowns. **They have no PlanetScope imagery, so they are usable only if John extends the orders** | measured |
| Expected yield | Among large, stand-alone register eucalypts, 5–8% lost ≥ 25% of effective LAI over 2020→2025. Tier 1 alone therefore gives roughly 300–500 affected trees **before** the stand-alone filter, so **the search must be allowed to widen** (§3) | `prompts/prompt6_RUNBOOK_draft.md` §A |
| Point formats | 2020 LAZ has **no RGB** (format 1); 2025 LAZ has RGB (format 7); 2015 has none | laspy headers |
| High-resolution imagery | 2025 75 mm RGB and CIR ECW, on disk. ACTmapi hosted 75 mm captures from **2023-11 (full ACT)** to 2026-05, served as tile services. **No public 2020 aerial imagery was found.** Chips have a slot for it if John obtains it | `lidar_chips.py`; `tiles.arcgis.com/.../2023_11_full_75mm/MapServer` |
| LiDAR noise per flight, eucalypts, upper bounds | p95 ≤ 0.19 m; cover ≤ 0.032; LAIₑ ≤ 0.08. Reliability of a single crown's 5-yr change: ≥ 0.64 for p95, ≥ 0.40 for LAIₑ, ≥ 0.29 for cover | `output/report_interim1/tables/q1_lidar_reliability.csv` |
| Known traps | Height-loss classes are contaminated by removal-then-construction (25% hard-surface returns in 2025). Street trees are pruned. The 2015 epoch is GDA94 stored as GDA2020 (≈ 1 m E, 1 m N). Crown labels are register-derived | PROJ_NOTES |

## B. Decisions for John before GO

| # | Decision | Default |
|---|---|---|
| **D1** | Search tiers (§3) | **Tier 1**: tiles ≥ p75 density in both epochs, inside a PlanetScope footprint, with ≥ 10 ha grassy vegetation. Widen to **tier 2** (≥ p50 in both) and then **tier 3** (all such tiles) **only as needed** to reach the targets under the spatial design. Record the tier on every tree |
| **D2** | Pools | **W, primary:** trees in mapped grassy woodland, derived grassland and paddocks. These are unlabelled, so genus is predicted. **U, supplementary:** register-labelled eucalypts in urban open space and reserves (not street trees, which get pruned), including *E. mannifera*. U is drawn on only if W cannot meet a target, and the `pool` column records which is which |
| **D3** | Features for genus prediction | **LiDAR structure plus the 2025 point RGB** (airborne imagery colour carried on the 2025 points). **No PlanetScope**, so the sample stays independent of prompt6's predictor |
| **D4** | 2020 aerial imagery | **Settled: none for this run** (John, 2026-09-23). He may supply a capture tomorrow if it is needed; it would become chip panel 1. The "before" view is the 2020 CHM and the cross-section |
| **D5** | "Excellent performers" | Tagged within the healthy treatment: the top 20% of the canopy-gain composite, with filename suffix `_EX`. They are not a separate folder |
| **D6** | Species | **Three separate fields, never merged into one:** (1) `species_register` for U trees; (2) `species_prior` = treesp1–3 of the mapped vegetation community (a prior, not an identification); (3) **`species_pred`** from the project's best species model (§4b), with its top-3 probabilities. METHODS names the model and summarises its test accuracy. *E. mannifera* comes mostly from U; woodland trees will mostly be *melliodora / blakelyi / bridgesiana* |
| **D7** | Segmentation | The 2020 polygons are checked against 0.5 m CHMs of both epochs (§3b). **If they are poor, re-segment** from the denser point clouds and analyse each tree inside the union of its 2020 and 2025 segments, so crown lost *and* crown gained both fall inside the footprint |
| **D8** | PlanetScope extraction for new crowns | Species prediction needs PlanetScope series for unlabelled crowns, which have never been extracted. Extract them (§4b) **with the background-ring bug fixed** (extraction v3). The series are used **only** as model inputs here; prompt6 inherits them. **No spectral summary by treatment is computed or plotted in this run** |

---

## 0. Settings

| Setting | Value |
|---|---|
| Compute ceiling | 1 KSU project cap. Estimate **60–150 SU**, dominated by the point-cloud pass and the PlanetScope extraction v3. Halt and report if the projection exceeds 200 |
| Concurrent jobs | 40. The prompt4 backfill re-run (`p4_bf_C2` shards, `p4_bf_D2`) may still be running; disjoint outputs |
| Code | `src/treespec/p5_*.py`, each with a docstring stating what it produces and why |
| Bulk / intermediate | `/scratch/xe2/jb5097/tree-species-full-nora/euc_sample/` |
| Deliverables | `output/euc_sample/`; this runbook's final report is mirrored to `prompts/prompt5_SAMPLE_REPORT.md` |
| Python | `/g/data/xe2/John/geospatenv` + `PYTHONPATH=src:/g/data/xe2/jb5097/pylibs`; laspy with parallel LAZ |
| LiDAR | as `lidar_epochs.LAZ`: 2020 `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2020`, 2025 `/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ`, 2015 `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2015` (optional, **reproject from GDA94**) |
| PBS | every job exits with python's own exit code; dependents use `afterok`; per-tile outputs are written atomically and **merged only when the expected tile set is complete** |
| Never | summarise, plot or compare PlanetScope values (they are only inputs to the species model, §4b); use `species_pred` for selection or matching; use coordinates as predictors; derive condition from height alone; treat a community prior as a species identification; process a 2 km 2015 tile on the login node |
| Always | the crown is the unit; foliage and profile metrics lead, with apex height secondary; every threshold is logged with the distribution it was read from; stop and report on any coverage shortfall |
| **Document as you go** | Every step is written into `METHODS.md` **while it runs**, detailed enough for a person to re-run the whole study from the raw inputs without asking anyone. That means the exact command, the module and git commit, the input paths and their versions or download dates, every parameter value, the PBS resources, the output paths, row counts, and runtime. Anything decided by hand (a threshold, a QA rule, an exclusion) is recorded with its reason and the evidence it was read from. `prompts/prompt4_METHODS.md` is the model |

## 1. Pre-flight (login node; all must pass)

| Check | Pass condition |
|---|---|
| P1 Polygons | The full 2020 layer opens; bbox reads by tile return crowns; `crownID` is unique |
| P2 Tiles | The density table joins to LAZ paths for 2020 and 2025 for every tier-1 tile; both files read |
| P3 Vegetation map | The GPKG loads (20,314 polygons); every tier-1 tile intersects its grassy polygons as in §A |
| P4 PlanetScope footprints | Build them from the **scene footprints in each order's metadata**, not raster bounds. Report the footprint area and the share of each tier-1 tile inside it. **Values are not opened** |
| P5 Imagery | A 60 m chip decodes from the 2025 RGB and CIR ECW; one tile fetch from `2023_11_full_75mm` succeeds, and its licence text is recorded |
| P6 Register | Singles and register join for pool U; nomenclature pairs (*Fraxinus oxycarpa* ↔ *F. angustifolia*, *Platanus occidentalis* ↔ *P. × acerifolia*) count as agreeing |

## 2. Stage 0 — Selection protocol (written first, committed)

`prompts/PROTOCOL_EUC_SAMPLE.md`, committed before any canopy-change value is computed.

**Fixed in advance:**
- the metric list (§5);
- the QA rules;
- the noise method (split-half, §5);
- the spatial-design rules (§7);
- the target counts;
- the rule that thresholds are read from the LiDAR distributions **and from nothing else**.

**Chosen from the data, then logged:**
- the numeric thresholds for "affected", "healthy" and "excellent";
- the tier at which the search stops.

Every such choice is appended with the distribution plot it was read from, *before* the final
chips are rendered.

## 3. Stage 1 — Candidate pool → `candidates.gpkg`

**Module:** `p5_candidates.py`.

- **Tiles, by tier.**
  - Tier 1 = both epochs ≥ p75 first-return density, inside a PlanetScope footprint, ≥ 10 ha
    grassy vegetation (21 tiles).
  - Tier 2 = both ≥ p50.
  - Tier 3 = all such tiles.

  Process tier 1, then widen only if §7 cannot be met.
- **Crowns:** from the full 2020 layer, those whose centroid falls in the tile, read by bbox.
  - Pool W: centroid inside a vegetation-map polygon with grassyStructure ∈ {Woodland,
    Grassland, Other derived}, or in rural paddock land (outside the urban footprint, not in a
    mapped forest).
  - Pool U: register open-space and reserve eucalypts on the same tiles.
- **Large:** 2020 height ≥ 12 m and crown area ≥ 150 m². **Preferred:** ≥ 15 m and ≥ 250 m²,
  recorded as `large_pref`.
- **Stand-alone:** from the 0.5 m CHMs of **both** epochs, the share of the 0–6 m annulus
  outside the polygon with CHM > 2 m must be ≤ 0.10, and the same annulus must hold no other
  crown polygon's centroid. Neighbour-free is what makes a crown's own change unambiguous.
- **Exclusions:**
  - within 10 m of a tile edge (unless the neighbour tile is processed);
  - within 5 m of 2025 building returns (class 6);
  - polygons overlapping another polygon;
  - 2020 canopy returns < 500.
- **Columns:**
  - `crownID`, `pool`, `tier`, `tile`, `block_1km`, `ps_order_region`;
  - vegetation-map fields (`vegCommunity`, `tecACT`, `treesp1–3`, `grassyStructure`,
    `canopyCover`);
  - `sub_type` (U), `height_2020`, `area_m2`, `ring_canopy_frac_2020/2025`, and the QA flags.

**Acceptance:** tier-1 counts reproduce §A to ±5%; every candidate has a tier, pool and block.

### 3b. Segmentation check (and re-segmentation if needed)

For every crown on a processed tile:
- the IoU between the 2020 polygon and the connected CHM > 2 m segment containing its apex, in
  2020 and in 2025;
- the number of CHM local maxima ≥ 0.5·H more than 3 m apart inside the polygon (several trees
  merged into one polygon);
- the share of CHM > 2 m canopy lying 0–3 m outside the polygon but connected to it (polygon
  too small);
- whether two polygons share one apex segment (a tree split in two).

A crown **fails** if its IoU is < 0.6, or it has ≥ 2 separated apices, or two polygons share
one apex.

**If > 20% of candidates fail:** re-segment all crowns on processed tiles with a
marker-controlled watershed on the smoothed 0.5 m CHM of **each** epoch. Markers are local
maxima, with a window scaled to height, and heights below 2 m are masked. Match the 2020 and
2025 segments by overlap, and take each tree's analysis footprint as the **union** of its
matched segments. Keep the original `crownID` (and any register label) by maximum overlap, and
record `seg_source = original | resegmented`. Check 50 re-segmented crowns by eye on chips,
and report the before/after agreement. Otherwise keep the original polygons and exclude the
failing crowns from the candidate pool, reporting how many.

## 4. Stage 2 — Genus prediction → `genus_pred.parquet`

**Module:** `p5_genus.py`.

- **Training:** register-labelled crowns, all genera, target *Eucalyptus* vs not (and 17-class
  genus for information). Features are computed **identically** to the candidates, from
  pulse-thinned clouds at the common target density (§5).
- **Features:**
  - LiDAR structure: percentile *ratios*, crown depth, rumple, skew and kurtosis, vertical
    profile, returns per pulse, within-crown intensity ratios;
  - 2025 point RGB: per-crown mean and SD of r, g, b; excess-green; brightness; within-crown
    colour texture.
  - **No PlanetScope.**
- **Validation:**
  - 1 km block CV and leave-district-out;
  - eucalypt precision and recall, and calibration;
  - a **domain-shift check** comparing the feature distributions of urban training crowns
    with pool-W candidates;
  - accuracy on the 170 labelled crowns that sit inside grassy polygons.
- **Rule:** keep W candidates with P(eucalypt) at or above the threshold that gives estimated
  precision ≥ 0.95 under the woodland prior. Every selected tree is still checked by eye on its
  chip (§8).

### 4b. Species prediction with the best available model → `species_pred.parquet`

- **Model choice.** Take the project model with the highest **1 km-blocked balanced accuracy**
  at eucalypt species level. Measured before this run:
  - pilot stage 3 `eucalyptus_only` **1-D CNN** over the ordered 12-month × 15-signal cube of
    2023 whole-crown composites: BA 0.327, macro-F1 0.220 (1 km blocked); BA 0.156 (leave one
    district out); 11 species;
  - `xgb_composites` on the same inputs: BA 0.270, F1 0.244;
  - Stage B crown-minus-ring + LiDAR: BA 0.181.

  The CNN is primary and XGBoost is reported alongside. Retrain both on all labelled
  eucalypts with the identical code and settings (`stage3_taxonomy.py`), and save the fitted
  models.
- **Inputs:** 2023 whole-crown monthly composites for the new crowns, from a **PlanetScope
  extraction of the processed tiles only**. This is extraction v3:
  - per-scene windowed reads over the tile windows;
  - the per-scene co-registration shifts already accepted;
  - crown rasters built from the full 2020 layer (or the §3b segments);
  - **the all-crown ring exclusion actually applied** (the `cache.clear()` bug fixed).

  Output goes to scratch. It is only a model input here; prompt6 inherits it.
- **Record:**
  - `species_pred`, `p_top1..3`, `model_id`, and the model's per-species recall;
  - agreement with `species_prior`;
  - for the 170 register-labelled woodland crowns, predicted vs register.
- **METHODS must name the model**, its training set, its features and its test accuracy:
  blocked CV and leave-district-out, BA, macro-F1, per-species recall, and the confusion
  matrix. It must state plainly that
  - accuracy is low (per-species recall ranges from 0.11 for *bridgesiana* to 0.47 for
    *blakelyi*);
  - woodland trees are outside the training domain;
  - species absent from training (e.g. *E. macrorhyncha*, *E. rossii*) cannot be predicted.
- **Firewall:** `species_pred` is never used for candidate selection, treatment assignment or
  matching (the community prior and the register are used for matching). **prompt6 must not
  use it as a covariate in a spectral test**, because it is derived from spectra.

## 5. Stage 3 — Canopy-change metrics database → `euc_canopy.gpkg`

**Module:** `p5_canopy.py`, run as PBS array jobs over tiles.

**Common processing, per tile pair:**
- own ground model per epoch, normalised heights;
- **pulse-thin both epochs to a common target**: the minimum realised pulse density of the
  pair, floored at 12 /m²;
- crowns clipped by the fixed 2020 polygon plus a 2 m buffer, to catch lateral change;
- 0.5 m CHMs.

**Metrics per crown and epoch, then change (2025 − 2020, and 2025 / 2020 where multiplicative):**

| Family | Metrics | Why |
|---|---|---|
| **Foliage density (lead)** | LAIₑ = −ln(gap fraction); cover (> 2 m); first-return canopy fraction; returns per pulse | Dieback is leaf loss, and pulses pass through a thinning crown |
| **Profile** | returns in 5 layers relative to p95₂₀₂₀; upper/lower ratio (≥ 0.5·H over 2 m–0.5·H); upper-crown share; profile centroid (hmean / p95) | Top-down thinning, and epicormic regrowth that shifts foliage down |
| **Voxel occupancy** | 1 m voxels occupied in 2020 but not 2025 (**loss**), and the reverse (**gain**), overall and in the upper crown | The most direct "canopy lost" measure |
| **CHM crown** | area > 2 m and area > 0.5·H inside the polygon + buffer; gap area inside the crown; rumple; count of local maxima | Crown shrinkage, holes, stag-headed tops |
| **Apex (secondary)** | p95, p99, hmax | Kept, but never the definition |
| **QA** | realised pulse density per crown per epoch; mean \|scan angle\| (gap fraction depends on view angle); hard-surface returns; building proximity; split across tiles |

**Noise, per metric and per crown:** split each epoch's pulses into two halves by GPS-time
parity and compute every metric on both. Half the variance of the half-difference estimates
the measurement noise at the thinned density. Changes are also expressed as **z = Δ / noise
SD**, and relative to the tile median over all candidates (absorbing sensor, season and tile
offsets).

**Scope: every crown on every processed tile**, labelled or not, candidate or not. They
validate the genus and species models, and they allow a later analysis to use condition as a
continuous response instead of the extremes. **Chips are made only for candidates** (§8,
§6's tail draws).

**Database:** `euc_canopy.gpkg`.
- `crowns`: geometry plus every metric for both epochs, the changes, the z-scores, QA,
  context, genus prediction, species fields, `seg_source`, `candidate` and pool.
- `noise`: per metric, per tile.
- `iterations`: a log of each pass.

A Parquet mirror serves fast reads. **2015**, as an optional third epoch, is reprojected from
GDA94 and used only as a descriptive trajectory check.

## 6. Stage 4 — Know the distribution (iterate) → `DISTRIBUTIONS.md`, `fig_p5_dist_*.png`

Repeat until both stopping conditions hold. Each pass is logged in `iterations`.

1. Plot every change metric and its z-score by tier, pool, community prior, context and tile.
   Plot the correlations among the metrics and a PCA of the change metrics. Is there one
   "canopy-loss" axis, or several?
2. Draw **50 random crowns from each tail** of the leading loss axis, plus 50 from the middle,
   render their chips (§8) and **classify blind** against: *foliage thinning / dieback,
   dead or stag, pruned, storm limb loss, removed or built, segmentation error, neighbour
   intrusion, fine*.
3. Turn every recurring non-biological mode into a QA rule, recompute, and repeat.

**Stop when** (a) blind tail purity ≥ 80% (share rated thinning, dieback or dead), and (b)
the loss-axis quantiles move < 5% when the next batch of tiles is added. If purity plateaus
below 80%, **stop and report** the dominant contaminant rather than lowering the bar.

## 7. Stage 5 — Treatments and spatial design → `sample.gpkg`

**Treatments**, with thresholds read from Stage 4's distributions and logged:

- **Affected:** the composite canopy-loss index beyond the chosen threshold, **and** at least
  two component families (foliage density, profile, voxel loss) each beyond −2 noise SD. The
  tree must be still standing in 2025. Dead or stag trees are kept but tagged `severity =
  dead`.
- **Healthy:** every loss metric within ±1 noise SD, or gaining. **Excellent** = the top 20%
  of the gain composite (voxel gain, crown-area expansion, apex growth), tagged `_EX`.
- **Targets:** ~500 affected; ≥ 500 healthy, including excellent.

**Spatial design**, so that prompt6 can test spectral trajectories:
1. Every selected tree lies inside a PlanetScope order footprint.
2. **Blocking:** every 1 km block holding an affected tree also holds healthy trees (1:1 to
   1:3). No block holds more than 5% of either treatment. Treatments are therefore
   interspersed, not segregated by site.
3. **Spacing:** ≥ 30 m (10 PlanetScope pixels) between any two selected crowns' edges, so no
   two trees share pixels or background rings.
4. **Balance:** across order regions, and so across imagery end dates. Size (height, area)
   and pool matched within blocks, with SMD < 0.1 reported.
5. The block, tile and order-region ids are carried for cluster-robust inference in prompt6.
6. A **map figure** of both treatments over the footprints.

If the targets cannot be met under these rules at tier 3, **stop and report** the best
achievable counts and the binding rule. Do not relax the design silently.

## 8. Stage 6 — Chips and contact sheets → `output/euc_sample/chips/`

- **Folders:** `chips/affected/` and `chips/healthy/` (excellent trees inside `healthy/`
  with the suffix `_EX`). One PNG per tree:
  `<treatment>_<crownID>_<speciesprior>_<tier>.png`.
- **Panels:** each is 60 × 60 m, centred on the crown, with the 2020 polygon outlined, a 10 m
  scale bar and north up:
  1. **2020 aerial**, if John supplies it; otherwise omitted;
  2. **2023-11 75 mm RGB** (ACTmapi tiles, mid-interval, within the 2023–24 dry period);
  3. **2025 75 mm RGB**, and 4. **2025 75 mm CIR** (local ECW; CIR band order NIR/Red/Green,
     hard-coded);
  5. **CHM 2020**, 6. **CHM 2025**, and 7. **CHM difference** (shared colour scale, and a
     diverging scale for the difference);
  8. **side-view section**: 2020 and 2025 points within ±2 m of the crown's E–W and N–S
     axes, overlaid in two colours.

  A caption strip gives the crownID, the species evidence, and the key changes (ΔLAIₑ,
  voxel loss, Δp95) with their z-scores.
- **Contact sheets**, per treatment:
  - `contact_<treatment>_rgb2025.png`: every tree's 2025 RGB panel in a grid, 100 per
    page, with an ID under each;
  - `contact_<treatment>_chmchange.png`: the CHM-difference panels in the same order, so
    scanning one sheet then the other shows the before/after structure of the same trees;
  - `contact_<treatment>_overview.png`: all trees on one sheet at thumbnail size.
- **Blind review sheet:** 100 trees mixed across treatments, shuffled and unlabelled, with an
  answer key kept separately, so John can check purity himself.

## 9. Stage 7 — Write-up: Methods, Results, Discussion, and a one-page summary

There are four markdown documents, each detailed and able to stand alone. Each is copied to
`prompts/` (as `prompt5_METHODS.md` etc.) and rendered to `.docx` when final. **No spectral
statement of any kind** appears in any of them.

**`METHODS.md` — reproducible, step by step.** Built up during the run (§0), then finished.
It must let a person re-run the study from the raw inputs:

1. data sources, with paths, versions, download URLs and dates, licences, CRS and any
   reprojection (the vegetation map from the ACTmapi FeatureServer; the 2023-11 imagery tile
   service; the LiDAR epochs and their density tables);
2. software environment: the Python environment, the key package versions, the git commit;
3. each stage as numbered steps, each with its command, parameters, inputs → outputs, PBS
   resources and runtime:
   - tile tiers;
   - candidate rules, with each filter's attrition count;
   - the genus model's features, training set, CV scheme and threshold;
   - point-cloud processing: ground model, thinning target, polygon buffer, voxel size;
   - the formula for every metric;
   - the split-half noise method;
   - the Stage 4 iterations, each with the QA rule it added and why;
   - the treatment thresholds, and the distribution each was read from;
   - the spatial-design algorithm;
   - chip rendering;
4. a **reproduction checklist**: the ordered list of commands that regenerates every output
   in §10, with the expected row counts to verify against.

**`RESULTS.md` — what was found, with numbers and figures.**
1. The candidate pool and its attrition by filter and tier.
2. Genus-prediction accuracy: CV, the domain-shift check, the 170 labelled woodland crowns.
3. **The distribution of every canopy-change metric:** shape, noise, the correlations among
   metrics, the PCA loss axis, how they differ by pool, community and context, and how the
   tails moved across iterations.
4. Blind tail purity and the contaminants found.
5. The final treatments: counts by treatment, pool, tier, species evidence, context and
   order region.
6. The spatial design: the map and the balance table.
7. The chip and contact-sheet index.

Every number traces to a file in §10.

**`DISCUSSION.md` — what it means, and how far to trust it.**
- Is LiDAR canopy loss a credible dieback signal at crown scale? Compare it with the
  eucalypt dieback and crown-condition literature, compiled with `lit-review`.
- What the treatments probably contain, and what they probably miss.
- Where the woodland and urban pools differ.
- The limitations, stated where they bite:
  - no 2020 imagery;
  - thinning to a common density;
  - scan-angle effects on gap fraction;
  - the community prior is not a species identification;
  - the 2015 datum;
  - the imagery ending before the 2025 flight in three PlanetScope regions, which prompt6
    must handle.
- What prompt6 should do with this sample.
- What would strengthen it: 2020 aerial imagery, a field condition survey of a subsample,
  an extension of the PlanetScope orders.

**`SAMPLE_REPORT.md` — one page for John.** It opens with a **verdict token on its own
line**: **READY** (the sample supports prompt6 as designed), **READY WITH LIMITS** (state
them), or **NOT READY** (state the binding constraint). Then the headline counts, the map,
and links into the three documents and the contact sheets.

**External review:** the `peer-reviewer` subagent reads METHODS and RESULTS in a fresh
context and answers two questions: could a person re-run this from METHODS alone, and does
every result trace to a file? Its findings are fixed before the report goes to John.

## 10. Required outputs

```
prompts/PROTOCOL_EUC_SAMPLE.md                    committed before metrics
output/euc_sample/preflight.json
output/euc_sample/candidates.gpkg                 pool, tier, context, isolation, QA
output/euc_sample/genus_pred.parquet + GENUS_PREDICTION.md
output/euc_sample/species_pred.parquet + fitted models on scratch
output/euc_sample/segmentation_qa.csv + figures/fig_p5_segmentation.png
output/euc_sample/euc_canopy.gpkg (+ .parquet)    ALL crowns on processed tiles: metrics, noise, iteration log
output/euc_sample/DISTRIBUTIONS.md + figures/fig_p5_dist_*.png
output/euc_sample/sample.gpkg + sample.csv        treatments, excellent tag, blocks, design ids
output/euc_sample/figures/fig_p5_design_map.png
output/euc_sample/chips/affected/*.png, chips/healthy/*.png
output/euc_sample/chips/contact_*.png, chips/blind_review_sheet.png (+ key, kept apart)
output/euc_sample/METHODS.md                      reproducible step by step, + reproduction checklist
output/euc_sample/RESULTS.md
output/euc_sample/DISCUSSION.md
output/euc_sample/SAMPLE_REPORT.md                one page, verdict token
prompts/prompt5_{METHODS,RESULTS,DISCUSSION,SAMPLE_REPORT}.md + .docx
```

## 11. Order, gates and estimate

P1–P6 → Stage 0 (commit) → Stage 1 (tier 1) → Stage 2 → Stage 3 (tier 1) → **Stage 4 loop**,
adding tiers 2 and 3 through Stages 1–3 only if §7 cannot be met → Stage 5 → Stage 6 →
Stage 7 → report to John.

Compute: the point-cloud pass is about 2–3 CPU-min per 1 km tile pair with voxels, split-half
and CHMs. Tier 1 (21 tiles) ≈ 2 SU; tiers 2–3 (≈ 100–200 tiles) ≈ 10–25 SU. Genus model ≈ 5
SU. Chips ≈ 1,000 trees × 2 ECW decodes plus ACTmapi tile fetches (rate-limited, ~1 s
apart). PlanetScope extraction v3 over the processed tile windows ≈ 20–60 SU (windowed reads; all 12 orders). **Total ≈ 60–150 SU. Wall-clock: overnight, with species prediction possibly landing last.**

## 12. Stop conditions

- Any pre-flight failure.
- Tier-1 counts off by > 5% from §A.
- Genus precision < 0.90 in the woodland domain even after the domain-shift check.
- Blind tail purity plateauing below 80%.
- Targets unreachable under §7 at tier 3.
- Projected spend > 200 SU.
- **Any PlanetScope value summarised, plotted or compared by treatment**, or `species_pred` used in selection (a protocol breach, reported as such).
- Any threshold that turns out to have been chosen after looking at the final chips.
