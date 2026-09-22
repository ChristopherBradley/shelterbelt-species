# Prompt 4 — Does a longer leaf-on season buy faster growth? Oaks in the Canberra common garden

Drafted 2026-09-22 with John Burley. This is a **proposal and a data-generation specification**,
not yet an execution instruction: the analysis is John's; the agent's job is to produce four
analysable datasets, a reproducible feature-engineering log, and the supporting checks. Read
with `CLAUDE.md`, `prompts/prompt3.md` (settings and standing rules carry over) and
`output/reports/LIDAR_GROWTH_STAGE1.md`.

---

## 0. The unknowns John asked about — resolved

**(1) Crown polygons with species labels.** Yes. 11,096 *Quercus* crowns in the fixed ACTGOV
2020 single-species layer; 2,774 in the pre-registered core panel. Eight named species have
≥ 300 crowns (*palustris* 4,009, *lusitanica* 2,155, *cerris* 867, *borealis* 766, *robur*
710, *canariensis* 626, *bicolor* 424, *macrocarpa* 331), plus 853 unnamed *Quercus sp.*

**(2) PlanetScope time series — raw or binned?** Both exist, and the raw one is what this
study needs. `ts2_*.npz` holds **one value per crown per scene per band, with the acquisition
date** — 8 surface-reflectance bands, plus the 2-px background ring and the interior/edge
geometries, for every clear scene 2020–2025 (120–500 scenes per order). Indices (NDVI, NDRE,
GNDVI, NDYI, CIRE, PSRI) are derived from those bands on the fly. The monthly-composite
`store/` used by the pilot is a downstream product of the same data. Phenology fitting must
run on the raw per-scene series.

**(3) 2015 LiDAR — do we have it?** Yes: `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2015/`,
819 × 2 km classified tiles, **14.2 pts/m²** measured (nominal "4 ppm"), **100% of oaks and
100% of all 118,375 crowns covered**. Chris has also already built per-tile CHMs, ITD crowns
and percent-cover rasters (`/scratch/xe2/cb8590/ACT2015_products/`, 3,331 files). Three
caveats, two of them material:

- **The "2015" survey was flown over eleven months, spanning every season.** The tiles store
  GPS *week* time (`gps_time_type = 0`), so the date is not recoverable per tile from the
  files — a naive decode gives September 2011, an artefact — and the local ELVIS catalogue,
  the ACTmapi record and the LAS headers carry no capture date. Geoscience Australia's eCat
  record *ACT Elevation Acquisition 2015* does: **acquisition 21 May 2015 → 5 April 2016**,
  Trimble AX60 at 930 m AGL, 1,187 flight runs plus 20 cross runs, 4 pts/m² nominal,
  **0.3 m vertical / 0.8 m horizontal accuracy**, ICSM Level 3 classification. So unlike 2020
  (mid-autumn) and 2025 (late summer), **the 2015 epoch has no single season: some tiles were
  flown leaf-off in winter 2015, others in full leaf in summer 2015–16, and which is which
  is not recorded per tile.** That is a worse version of the phenology confound Stage A
  quantified for 2020→2025 (+0.0103 m per day of leaf-drop lead), because it varies
  spatially. **Resolution:** infer each 2015 tile's leaf state empirically from the point
  cloud — the canopy-return fraction of known deciduous crowns relative to evergreen crowns
  in the same tile drops sharply when the tile was flown leaf-off, and evergreens are the
  within-tile control. The 2020 and 2025 epochs, whose seasons are known, calibrate what a
  leaf-on and a partly-leaf-off ratio look like. The inferred per-tile leaf state becomes a
  covariate on every 2015-based increment, and 2015→2020 growth for deciduous species is
  interpreted only where it is favourable or explicitly modelled. Evergreen oaks (*Q. ilex*,
  *Q. suber*) and all non-oak evergreens are unaffected. GA's 0.3 m vertical specification
  also bounds the 2015 error budget a priori: it is coarser than the 0.089 m Stage A measured
  between 2020 and 2025, so any pair involving 2015 will have a wider noise floor and the
  pre-registered gate must be re-derived for it, not inherited.
- **Buildings are effectively unclassified in 2015** (class 6 ≈ 500 points per tile against
  millions of ground). The stable-surface error budget for any pair involving 2015 must use
  ground/pavement, not roofs, and the return-structure hard-surface test from Stage A5 will
  need a 2015-specific calibration.
- Densities are 14 / 19 / 42 pts/m² across the three epochs. All three must be pulse-thinned
  to the 2015 density before any height is compared, or the densest survey will report the
  tallest trees for the same tree.

So the three-epoch growth fit John asked for is feasible. The 2015 flight *window* is closed;
the per-tile *season* is an inference step that runs before any 2015 increment is read.

---

## 1. The hypothesis

**H1 (between species).** Oak species with a longer leaf-on season in Canberra grow faster,
measured as structural increment per year from repeat LiDAR.

**H2 (within species).** Among individuals of a single species, those with a longer leaf-on
season, or stronger crown-level signals of in-season physiological activity, grow faster.

**H3 (mechanism, the sharp version).** The phenology→growth relationship differs between
species whose autumn senescence is **photoperiod-controlled** and those in which it is
**temperature-driven**. In photoperiod-controlled species — the continental North American
oaks, *Q. macrocarpa* and *Q. bicolor* above all — senescence date is fixed by provenance
genotype, so among-individual variation in leaf-on duration is largely heritable, and any
growth relationship is a genotype effect. In temperature-driven species — the Mediterranean
and Atlantic white oaks *Q. canariensis*, *Q. lusitanica*, *Q. robur*, and *Q. cerris* —
variation is plastic, tracking each tree's microsite. If a longer season buys growth only in
the plastic group, growth is tracking site quality, not season length. If it buys growth in
the photoperiod group, the season itself is doing the work.

**Corollary being tested against the literature.** The default in vegetation and carbon models
is that a longer growing season means more carbon uptake means more growth — source
limitation. The best individual-tree evidence (Dow et al. 2022, *Nature*: warmer springs
advanced leaf-out but did not increase annual wood growth across temperate deciduous forests;
Körner's sink-limitation argument; Zohner et al. 2023 on the post-solstice reversal of autumn
warming effects) says otherwise: growth is sink-limited and phenology is decoupled from
increment. **This study tests that decoupling at the individual-tree scale, across 14 oak
species, in a common garden, with growth measured structurally rather than from cores.**

## 2. Why this is a *New Phytologist* / *Current Biology* question

1. **It is the source-versus-sink debate, measured where it has not been measured.** Every
   previous individual-scale test rests on tree cores or dendrometer bands at a few sites
   with a few dozen trees. This has thousands of trees, three structural epochs, and
   daily-cadence phenology on every one of them.

2. **Canberra is an inadvertent provenance trial.** Fourteen oak species from four continents
   and from continental, oceanic and Mediterranean climates are growing under one climate,
   on a comparable urban substrate. Differences between species and provenances in
   phenology and growth are therefore genetic and provenance-driven, not climatic. Natural
   forests cannot offer that separation; deliberate provenance trials rarely reach this
   scale or age.

3. **The photoperiod/temperature contrast gives a mechanism, not just a correlation.** The
   oak leaf-drop dates already measured in this project order by provenance climate — the
   continental white oaks drop first (adjusted DOY 118, 126), the Mediterranean/Atlantic
   white oaks last (155–163) — not by latitude and not cleanly by section. That is the
   photoperiod-versus-temperature signature, and it makes H3 a test rather than a fishing
   expedition.

4. **Structural growth from repeat LiDAR is a different measurement from radial increment.**
   Height and crown-volume increment integrate the whole tree's carbon allocation, not one
   stem cross-section. If height growth and radial growth respond differently to season
   length, that is itself a finding about allocation.

5. **It has a direct model consequence.** If a longer leaf-on season does not translate to
   growth even in a common garden that removes site climate, the phenology-driven
   productivity gains in ESMs are overstated for mature trees.

## 3. What could go wrong, stated up front

- **Species-level predictors carry species-many degrees of freedom.** H1 has ~8–10 usable
  species. Between-species tests must be mixed models on individual crowns with species as a
  random intercept — never regressions on species means — and reported with that df honestly.
  H2, within species, is where individual replication actually buys power.
- **Growth is noisy per crown.** Δp95 2020→2025 has a per-crown residual sd of 1.47 m
  against a 0.089 m hard-surface floor. The 2015 epoch is what makes this tractable: three
  points give a per-tree slope with an error estimate, and the signal accumulates over 10
  years rather than 5.
- **Height increment slows with size.** Mature trees add crown volume laterally more than
  apex height. Growth should be measured as both apex increment and crown-volume increment,
  with 2020 size as a covariate.
- **The current leaf-drop metric is contaminated by background grass.** It is computed from
  raw crown NDVI, and the 16-day year effect between 2021 and 2023 has the wrong sign for
  biology (dry year later) and the right sign for a winter-grass-floor artefact. Every
  phenology feature in this study is computed from **crown-minus-ring** series.
- **Flight-season confounds the increment for deciduous species** (Stage A). All three
  epochs' seasons must be established and the phenology-lead test re-run for 2015→2020.
- **Planting date is unknown**, so tree age is unknown; size at 2020 is the only proxy.
- **Irrigation.** `ACTGOV_Tree_Assets.WATERING_COIL` is usable: 31,630 oak asset records,
  2,321 (7.3%) with a coil present. The asset layer is in geographic coordinates and must be
  reprojected to EPSG:7855 and joined to crowns by point-in-polygon. Watered street trees
  and unwatered park trees differ in both phenology and growth.
- **The *lusitanica* label** is probably *canariensis*-type nursery stock. Treat the two as
  one taxon in a sensitivity arm.
- **Coordinates predict within-oak species identity better than imagery does** (Stage B:
  `xy_only` 0.314 vs 0.174). Within-species analyses must carry spatial blocking and district
  as a covariate, or the phenology→growth relation will be a planting-scheme map.

---

## 4. Handling the Southern Hemisphere season

The growing season crosses 1 January, so calendar DOY splits every season in two. Adopt one
convention and use it everywhere:

**Season year runs 1 July → 30 June. Day-of-season (DOS) = days since 1 July.** Leaf-out
falls around DOS 60–120 (Sept–Oct), peak greenness DOS 150–240 (Dec–Feb), senescence DOS
270–360 (Apr–Jun). **Label each season by the calendar year of its January** — season 2022 =
July 2021 to June 2022 — so that "season 2022" and "PlanetScope coverage in 2022" refer to
overlapping periods rather than disjoint ones.

Every phenology feature is reported in DOS with its season label. A helper converts
DOS ↔ calendar date and is part of the feature-engineering log. Seasons 2021, 2022 and 2023
have full autumn coverage and are the analysis seasons; 2020 and 2024 are partial and are
carried with a coverage flag; 2025 is absent.

## 5. The four datasets to generate

All keyed on `lab` (integer crown label) and `crownID`; identical row sets across files.

### 5.1 `oaks.gpkg` — the trees
`lab, crownID, sp_list, genus, section (Quercus / Lobatae / Cerris / Ilex), provenance
(continental N America / oceanic Europe / Mediterranean / E Asia), phenology_control
(photoperiod / temperature / evergreen, from literature, flagged as prior not measurement),
native_lat_min, native_lat_max, x, y (EPSG:7855), geometry, area_m2, n_stem, agree, tier,
knn_d_med, district, watering_coil, core_panel, label_confidence`.

### 5.2 `oak_lidar_features.csv` — structure and growth
Per crown, per epoch (2015, 2020, 2025), on **density-matched** clouds and the **fixed 2020
polygon**: `p50, p95, p99, hmean, hsd, cover, gapfrac, rumple, crown_volume, crown_depth,
n_returns, returns_per_pulse, hard_surface_flag`. Then the growth block:
`growth_p95_slope_m_per_yr` and `growth_volume_slope` fitted by least squares through the
three epochs with `growth_se` and `growth_r2`; `d_p95_2015_2020, d_p95_2020_2025` separately;
`n_epochs_valid`; the Stage A `cls`; and the per-epoch-pair error-budget sigma so John can
weight. Include `season_2015` once the ELVIS metadata is read.

### 5.3 `oak_timeseries.nc` — the raw series
An xarray Dataset, NetCDF4, dims `(tree, time)`, coords `lab`, `time` (datetime64),
`season_year`, `dos`, `satellite_id`. Variables: the 8 bands and 6 indices for `crown`,
`ring` and `crown_minus_ring` geometries, plus `n_clear_px` and `interior` NDVI. One record
per crown per scene; no binning. Expect ~11k trees × ~1,500 timestamps, mostly NaN — store
sparse or chunked by season.

### 5.4 `oak_phenology_features.csv` — the derived phenology
Per crown × season, from crown-minus-ring NDVI (and a second index as sensitivity — see §6):

- **Season timing:** `sos` (start of season), `eos` (end), `los` (length = eos − sos),
  `peak_dos`, all in DOS; each with a fit standard error.
- **Season magnitude:** `amplitude`, `peak_value`, `baseline_min`, `greenness_integral`
  (area under the fitted curve above baseline — the closest remote-sensing proxy for
  seasonal carbon gain), `greenup_rate`, `senescence_rate`.
- **In-season physiology:** `ndre_peak`, `cire_peak` (chlorophyll), `psri_onset_dos`
  (carotenoid/senescence onset), `ndyi_max` and its date, `summer_dip_depth` (the Dec–Jan
  NDVI depression eucalypts show; test whether oaks show it under heat), `red_edge_slope`.
- **Stability:** `los_sd_across_seasons`, `sos_sd`, `eos_sd` per tree over the three
  analysis seasons — the within-tree repeatability, which is the direct test of H3's
  "fixed vs plastic" premise.
- `n_obs_season`, `fit_converged`, `coverage_flag`.

### 5.5 `FEATURE_ENGINEERING_LOG.md`
Every derived column: definition, formula, source columns, parameters, literature basis,
and the commit hash of the code that produced it. Written as the features are built, not
afterwards.

## 6. Phenology extraction — method, from the literature

Fit a **double-logistic** curve to each crown × season series (Beck et al. 2006 *RSE*; Elmore
et al. 2012 *GCB*; the Zhang et al. 2003 MODIS lineage), which is the standard for
high-frequency vegetation index series and handles the asymmetric greenup/senescence shape.
Derive transitions **two ways and report both**: the **amplitude-threshold** method (date the
curve crosses 50% of amplitude on each limb; White et al. 1997, 2009 — robust, directly
comparable with the existing oak leaf-drop dates) and the **curvature-change-rate** method
(Zhang et al. 2003 — parameter-free, sensitive to fit quality). Where they disagree by more
than the fit SE, flag the season.

Apply to **crown-minus-ring NDVI** as the primary index, and to **kNDVI or EVI2** as a
saturation-robust sensitivity index, because urban oak crowns can saturate NDVI at peak.
Require ≥ 25 clear observations per season and both limbs sampled; bootstrap the fit for
standard errors. This is consistent with what Bolton et al. 2020 and Moon et al. 2021 did
for HLS/Landsat–Sentinel phenology, adapted to the ~daily PlanetScope cadence.

The **greenness integral** is the feature that connects to the hypothesis most directly: it
is the seasonal sum of photosynthetically active canopy, the remote-sensing analogue of
gross primary production, and the quantity that source-limitation says should predict
growth.

## 7. Analysis sketch — for John, not the agent

Growth = per-tree slope of p95 and of crown volume across 2015/2020/2025, with size-at-2020
as covariate. Phenology = season-mean LOS, greenness integral, and physiology features over
seasons 2021–2023, **year-adjusted**. H1: mixed model, individual crowns, species random
intercept, species-mean LOS as fixed effect (~8–10 species df; report the cross-check on
means alongside, never instead). H2: within each of the eight well-sampled species,
growth ~ LOS + integral + size + isolation + district + watering, block-1 km folds,
leave-district-out as the transfer test. H3: the H2 slope as a function of
`phenology_control`, and within-tree `los_sd` as the empirical check that photoperiod
species really are less plastic. Sensitivity arms: *lusitanica* merged with *canariensis*;
core panel vs full; NDVI vs kNDVI; threshold vs curvature transitions.

## 8. Pre-registered gates before any growth is interpreted

- Per-tile 2015 leaf state inferred and recorded; 2020 and 2025 seasons recorded from GPS time.
- Error budget on ground/pavement for 2015↔2020 and 2015↔2025 passes at the Stage A
  thresholds (sigma < 0.25 m, |bias| < 0.15 m) after density-matching to 14 pts/m².
- Phenology fits converge for ≥ 80% of core-panel crown-seasons in 2021–2023.
- Within-tree LOS repeatability is estimable (≥ 3 seasons for ≥ 1,000 crowns).

## 9. Settings

As prompt3: 1 KSU ceiling, 20 concurrent jobs, bulk output to
`/scratch/xe2/jb5097/tree-species-full-nora/`, deliverables into `output/growth_phenology/`,
commit locally never push, `AUTO_PROCEED: true`, hourly updates, stop and report on any
coverage shortfall. Native/exotic is not a variable anywhere in this study.

## 10. Open items to close before execution

1. ~~2015 flight window~~ — closed: 21 May 2015 → 5 April 2016 (GA eCat). Replaced by:
   **per-tile 2015 leaf-state inference** from deciduous-vs-evergreen canopy return fraction,
   calibrated on the known-season 2020 and 2025 epochs; feasibility probe in
   `/scratch/xe2/jb5097/tree-species-full-nora/act2015_season_probe.csv`.
2. ~~Confirm `WATERING_COIL` availability~~ — done: 2,321 of 31,630 oak assets have a coil.
   The crown-level join rate is measured at execution.
3. Decide whether the greenness integral uses the fitted curve or the raw observations
   (recommend fitted, with raw as sensitivity).
4. John to confirm the season-year labelling convention in §4.
