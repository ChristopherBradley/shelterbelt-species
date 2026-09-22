# Feature engineering log — Prompt 4 (leaf-on season and structural growth)

Written **as features are built**, one entry per derived column or rule: definition, formula,
source, parameters, literature basis, module and commit. Entries are appended, never edited;
a correction is a new entry that names the one it supersedes. Copied to `prompts/` when final.

Conventions used throughout:

- **Key:** `lab` (integer crown label) = `crownID` in the ACTGOV 2020 singles layer. All four
  datasets carry the same 11,096 `lab` values.
- **CRS:** EPSG:7855 (GDA2020 / MGA zone 55) for everything. The crown GeoPackage is stored in
  EPSG:32755 and reprojected on load (≈ 1.5 m shift if forgotten).
- **Season year** = calendar year of the season's January (1 Jul → 30 Jun). **DOS** = days
  since 1 July of the season start. Helper: `dos = (date − Timestamp(f"{season_year−1}-07-01")).days`.
- **Panels:** Full = all oaks; Core = pre-registration §2. Everything is reported on both.

---

## Stage 1 — tree table (`oaks.gpkg`) — `src/treespec/growth_trees.py` @ `24c12ed`+fix

| Column | Definition | Source / basis |
|---|---|---|
| `lab`, `crownID` | integer keys, identical | ACTGOV singles layer |
| `sp_list`, `genus` | register species label; genus = "Quercus" | ACT tree register via crown layer |
| `section` | *Quercus* / *Lobatae* / *Cerris* / *Ilex* from the species epithet | **literature prior**, mapping in `SECTION` |
| `provenance` | continental N America / oceanic Europe / Mediterranean / Mediterranean (California) / Mediterranean–Pontic / E Asia | **literature prior**, `PROVENANCE` |
| `phenology_control` | photoperiod / photoperiod-leaning (red oaks) / temperature / temperature (drought-cued, Californian) / semi-evergreen / evergreen | **literature prior** (Way & Montgomery 2015; Fracheboud 2009); `CONTROL`. Red oaks are given their own class because their control is less clearly photoperiodic than the continental white oaks; Stage 7 H3 uses photoperiod vs temperature and reports red oaks separately |
| `native_lat_min/max` | degrees N of the native range | **literature prior**, `NATIVE_LAT` |
| `x`, `y` | polygon centroid, EPSG:7855 | geometry |
| `area_m2`, `max_height`, `n_stem`, `district` | as the crown layer | ACTGOV |
| `tier`, `agree`, `knn_d_med`, `knn_purity`, `run_n` | Stage A label-QA fields | `singles_2020_labelqa.csv` (`labelqa.py`) |
| `watering_coil` | present / absent / unmatched: any asset point inside the polygon with `WATERING_COIL == "WATERING COIL PRESENT"` | `ACTGOV_Tree_Assets_0.csv`, lon/lat → EPSG:7855, `sjoin(predicate="within")`. **Result: 1 present / 11,095 absent → degenerate; dropped from all models (Amendment A1.3).** Kept as a descriptive field |
| `tree_grate`, `maintained_by`, `n_assets` | mode of the asset field over points inside the polygon; count of points | same join; descriptive only, not in any model |
| `core_panel_stage1` | `agree & n_stem == 1 & area_m2 ≥ 150 & knn_d_med ≥ 36` | pre-registration §2; the per-epoch return-count and tile-edge criteria are applied in Stage 2 to give the final `core_panel` |
| `label_confidence` | high if `agree` and species ≠ *lusitanica*; "taxon uncertain" for *lusitanica* (probably *canariensis*-type nursery stock); else medium | project finding (confusion matrices, leaf-drop dates) |

**Run:** 11,096 rows, 0 duplicate `lab`, 20 species; `core_panel_stage1` = 2,890; sections
Lobatae 4,853 / Quercus 4,420 / Cerris 920 / Ilex 50 / unknown 853 (*Quercus sp.*).

**Intermediate (not a deliverable):** `growth/intermediate/evergreen_controls.gpkg` — 58,669
evergreen crowns (genera in `EVERGREEN_GENERA`) on the 62 oak-bearing 2 km cells. Used by the
2015 leaf-state inference, the expected-growth null model, and the flight-season artefact check.

**A bug and its fix, recorded:** the first run failed with a 22,100-row shape mismatch. Cause:
a Series derived before `merge()` was combined with the re-indexed frame after it, and pandas
aligned on index. Fix: recompute derived Series after the merge, combine on `.values`.

## Stage 0 inputs recorded (not features, but rules that features depend on)

- **2015 leaf state per 2 km cell** (`act2015_leafstate_by_tile.csv`, 83 rows incl. the 7
  uninferred cells added under A1.2): *r* = median canopy cover (returns ≥ 2 m ÷ all returns)
  of deciduous crowns ÷ same for evergreen crowns in the cell, on the raw 2015 cloud. Rule:
  *r* < 0.80 leaf-off; *r* ≥ 1.00 leaf-on; else autumn if (early-dropper *r*) < (late-dropper
  *r*) − 0.08 with early = {*macrocarpa*, *bicolor*}, late = {*canariensis*, *lusitanica*,
  *robur*, *cerris*}; else unresolved. Calibration on known-season epochs: 2020 (Apr–May) *r* =
  1.03, 2025 (Feb) *r* = 1.09; single-season per-tile spread ≈ ±0.05. Module
  `probe/season_probe_v3.py` (scratch), job 179569986.
- **PlanetScope coverage rule** (A1.1): a crown is usable for a season if it has ≥ 25 clear
  scenes (`n_clear > 0` in `ts2_*.npz`) in that season; a crown enters Stage 7 if it has ≥ 2 such
  seasons among 2021–2023. Measured: 98.3% of oaks.

*(Stage 2–4 entries follow as those stages complete.)*

## Stage 3 — raw time series (`oak_timeseries.nc`) — `src/treespec/growth_timeseries.py` @ `24c12ed`, PBS 179577068

**Structure.** NetCDF4, dims `(tree=11,096, time=1,923)`. `time` = scene acquisition instant parsed
from the scene id (`YYYYMMDD_HHMMSS`, UTC); `season_year` and `dos` per the §4 convention;
`scene_id`, `satellite_id` per instant. One record per crown per clear scene; **no binning, no
gap-filling, no smoothing.** Crowns covered by two overlapping orders keep the first order's value
for a given scene (identical scene, identical value). 1.41 GB, zlib level 4, chunks (512, 1923).

| Variable family | Definition |
|---|---|
| `<band>_{crown,ring,interior}` | mean surface reflectance of clear pixels in the geometry, **SR ÷ 10,000 → 0–1**; bands in `features.BANDS` order (coastal_blue, blue, green_i, green, yellow, red, red_edge, nir) |
| `<index>_{crown,ring}` | ndvi = (nir−red)/(nir+red); kndvi = tanh(ndvi²) (Camps-Valls et al. 2021); evi2 = 2.5(nir−red)/(nir+2.4·red+1) on 0–1 reflectance; ndre = nd(nir, red_edge); gndvi = nd(nir, green); ndyi = nd(green, yellow); cire = nir/red_edge − 1; psri = (red−blue)/red_edge |
| `<index>_cmr` | **index(crown) − index(ring)**, the project's crown-minus-ring form (Stage B, leaf-drop work). Not an index of differenced reflectances |
| `n_clear_px`, `n_ring_px` | clear pixel counts behind the crown and ring values |

**Coverage.** 20.1% of (tree, time) cells hold a crown value (each crown sees only its orders'
scenes). Acceptance (A1.1 rule, ≥ 25 `ndvi_cmr` obs in any 2 of seasons 2021–2023): **core panel
98.55% (rule ≥ 95%, PASS); full panel 94.37%.** The 625 full-panel crowns that fail are smaller
(median 156 vs 188 m²) and more crowded (neighbour distance 29.9 vs 37.2 m): their 2-px ring is
masked by adjacent canopy (`n_ring_px = 0`), so no cmr value exists. They carry NaN cmr and are
absent from Stage 7, which needs cmr predictors — a documented exclusion. Crown-only NDVI passes
at 98.3% / 98.9%.

## Stage 2 (in progress) — facts established by the smoke cell, `src/treespec/lidar_epochs.py` @ `3df9ee8`

- **The 2015 survey is two layers with different filenames:** `ACT2015_4ppm-…` (740 tiles,
  territory-wide) and `ACT2015_8ppm-…` (79 tiles, the city centre — which is where most oaks
  are). The first tile lookup assumed `4ppm` and silently produced no 2015 outputs for the smoke
  cell; the lookup now globs the density token. Per-cell pulse-density matching means the 8 ppm
  cells are thinned to the same target as everything else, so the two layers do not enter the
  features differently; they may differ in flight date, which the per-tile leaf state already
  carries.
- **Pulse density (unique `gps_time`) differs from return density.** Smoke cell 682000_6100000:
  2020 = 30.8 pulses/m², 2025 = 26.2 pulses/m² — 2025 has *fewer pulses* but far more returns per
  pulse (multi-return sensor). Every epoch is thinned to the cell minimum (26.2 here), by pulse.
- **Cost:** one 2 km cell, two epochs, 2,044 crowns = 19 min, 25 GB. Three epochs ≈ 25 min.
  11 shards × 6 cells ≈ 2.5 h wall-clock in parallel.

## Stage 4 (in progress) — what the 20-crown smoke established, `src/treespec/growth_phenology.py` @ `a26e6c0`

- Converged fits: RMSE median 0.025 (NDVI units), leaf-on median **210 d**, SOS median **DOS 98**
  (≈ 6 Oct), EOS median **DOS 319** (≈ 15 May) — biologically sensible for Canberra oaks.
- Non-convergence is **observation-limited, not fit failure**: every non-converged crown-season had
  a median of 10 observations and unsampled limbs, so the fit was never attempted (`rmse` NaN).
  Season 2020 converges for none of the smoke crowns (sparse imagery, expected). The acceptance
  rule (≥ 80% convergence) is defined on the **core panel in 2021–2023**, not on this smoke.
- **Threshold vs curvature transitions disagree by > 20 d in ~54% of converged fits.** This is
  structural — curvature-change dates mark green-up onset and senescence end, which sit outside
  the 50%-amplitude dates by construction — so the runbook's "≥ 70% agreement" criterion will
  likely read as a fail. It is non-blocking in the validation and will be reported as a property
  of the two definitions rather than a defect. Threshold dates remain primary, as pre-registered.
- Cost: 16 s per crown (40-fit bootstrap × up to 5 seasons); 28 shards of ~400 crowns.

## Amendment A2 feature — `los_par_weighted` (radiation-weighted season length)

| Column | Definition |
|---|---|
| `los_par_weighted` | Σ PAR(dos) for dos in [sos_thr, eos_thr) ÷ max PAR, in **equivalent peak days**. Deterministic function of the fitted transitions; no refit |
| `par_per_leafon_day` | `los_par_weighted / los_thr` — the average radiative worth of a leaf-on day for that crown-season |
| `los_par_weighted_sd` | its between-season sd over the analysis seasons |

PAR climatology: clear-sky extraterrestrial radiation at −35.3° latitude (FAO-56 form), × 0.75
atmospheric transmissivity × 0.48 PAR fraction × 0.7 cloud factor — **identical for every tree**, so
it rescales the season without creating between-tree variation of its own. Spans 3.90–11.20
MJ m⁻² d⁻¹ (2.89×) between solstices; daylength 9.6–14.4 h.

Marginal worth of one extra leaf-on day: **77%** of a solstice day at the median green-up (DOS 98,
7 Oct), **42%** at the median leaf-off (DOS 319, 16 May), 100% at DOS 174. Ten days added at
leaf-off = 4.0 equivalent peak days; at green-up = 7.4.

Relation to raw LOS: r = 0.96; relative spread compressed by ~25% (CV 0.064 → 0.048 at
transition-date sd of 10 d). Secondary predictor only — `los_thr` stays primary. Weights light
alone; see Amendment 2 for the water-limitation caveat.

## Coverage constraint discovered at Stage 4 — the WODN imagery gap

The A1.1 rule (≥ 25 clear scenes in any 2 of seasons 2021–2023) is a **count** rule and 98.3% of
oaks pass it. Fitting a double logistic additionally needs **both limbs sampled** (≥ 5 obs at
DOS < 150 and ≥ 5 at DOS > 250), and that is where the WODN gap bites:

| | Season 2021 | Season 2022 | Season 2023 |
|---|---|---|---|
| WODN-served oaks, total obs | 40 | **0** | 70 |
| — spring limb (DOS < 150) | 14 | 0 | **0** |
| — autumn limb (DOS > 250) | **1** | 0 | 39 |

`WODN_dbee3e21` ends 2021-03-15 (DOS 257, so the autumn limb of season 2021 is unsampled);
`WODN_270b35fb` has one scene on 2022-07-03 and then resumes in January 2023 (so the spring limb
of season 2023 is unsampled). **5,156 oaks (46%) can produce no usable fit in any season.**
Usable for phenology: full panel 54.9%, core panel 64.3%.

This is a property of what imagery was ordered, not of the trees or the method. Any crown-level
phenology statistic in this study is therefore computed on a sample that is spatially biased
toward Canberra Central, Belconnen, Hall and Majura, and that bias must be stated wherever a
phenology number appears. Requested fill: WODN, 2021-03-16 → 2022-12-31.

## Stage 2 — LiDAR processing complete, `src/treespec/lidar_epochs.py` @ `3df9ee8`

62 of 62 oak-bearing 2 km cells, **zero failures**, 11 shards all exit 0. One cell
(682000_6100000, 2 oaks) initially lacked 2015 because its shard started between the tile-suffix
fix and the 8 ppm fix; re-run separately and re-chained. Per-epoch pulse densities and the
per-cell thinning target are recorded in `diag/diag_<cell>.csv` and carried into the feature
table as `pulse_density_pre_<epoch>` / `pulse_density_post_<epoch>`, so any later question about
whether a result is a density artefact can be answered from the delivered data.

## 2015 tile lookup — a fragile method, corrected; and a genuine coverage hole

**The method was unsound.** 2015 tiles were located by parsing their filename for a SW corner.
That works for all 740 of the 4 ppm territory tiles, but **three of the 79 city-centre 8 ppm tiles
carry names that do not encode their position** — `ACT2015_8ppm-...6826100...` sits at
E 658000 / N 6066000, some 24 km from the 682000 / 6100000 its name implies. A name glob returned
one of those for cell 682000_6100000; `read_epoch()`'s extent mask then discarded every point, and
the cell ended with no 2015 data and no error raised.

**The delivered data is nevertheless correct.** The extent mask guarantees that only points inside
the requested cell are ever used, so a mislocated tile can cause *omission* but never
*contamination*. All 61 cells that produced 2015 statistics produced the right ones.

**Corrected** (`49d5b20`): tiles are now indexed on LAS header bounds, shipped as
`src/treespec/act2015_tile_index.csv` (819 rows: path, ppm layer, xmin/xmax/ymin/ymax, point
count) so a re-run need not reopen 819 headers.

**A real hole remains, and it is the survey's, not the code's.** Under the header index, cell
**682000_6100000 is covered by no 2015 tile at all** — neither layer. It holds **2 oaks**, which
therefore have 2020 and 2025 structure but no 2015, and fall back to a two-epoch slope
(`n_epochs_valid_p95 = 2`). Reported, not silently dropped.

**Layer composition of the oak cells**, which matters because the two layers differ in density:
**15 of 62 cells sit on the 4 ppm layer, 46 on the 8 ppm layer, and the layers nowhere overlap.**
Measured 2015 pulse density is correspondingly bimodal (median 10.2 /m², p10 4.3, p90 14.3). Since
every epoch is thinned to the per-cell minimum this is handled by construction, but any 2015
statistic should be read with the layer in mind.
