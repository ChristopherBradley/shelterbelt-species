# Idea brainstorm (raw) — shelterbelt species composition

Generated 2026-09-25 from `BRIEF.md`, `output/LIT_REVIEW_REPORT.md` (§2, §3, §5, §6) and
`CLAUDE.md` (deliverables, environment, compute budget, data on disk). Divergent set: 12 ideas,
4 method / 5 empirical–diagnostic / 3 data. No code was run to produce this file beyond `ls`/`head`
inspection of the data already on disk.

## 0. Grounding facts used by every idea (verified on disk, 2026-09-25)

| Fact | Value | Where |
|---|---|---|
| Target population | 148 national 2°×2° tiles × 9 years (2017–2025) | `/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_<year>/indices/` |
| ACT + surrounding NSW | 21 tiles: `lat_{30,32,34,36,38}_lon_{144..152}` | same |
| Canberra tile | `lat_36_lon_148`, **153,271 patches** | `..._patch_metrics.csv` |
| Patch attributes (free features) | `ellipse_length, ellipse_width, ellipse len/width, perimeter, area, orientation_degrees, skeleton_width, skeleton_length, skeleton len/width, category_id, category_name` | CSV header |
| Category mix (Canberra tile) | Non-linear Patches 69,633; **Trees in Gullies 51,062**; **Trees next to Roads 21,982**; Linear Patches 4,648; Patch Core 3,339; Patch Edge 2,607 | `uniq -c` on CSV |
| Centrelines | `..._centrelines.gpkg`, **EPSG:3857**, same attributes + LineString | dir listing |
| LiDAR | **383** `x*_y*_merged_chm_crowns_res1_uint8.tif` (1 m CHM/crowns) **+ 383** `..._percentcover_res10_height2m.tif` (10 m % cover), EPSG:3577 | `lidar_merged/` |
| Sentinel-2 | DEA STAC, `download_ds2_bbox()` in `~/Projects/shelterbelts/src/shelterbelts/classifications/sentinel_dea.py` | `CLAUDE.md` |
| VHR | ACTmapi `exportImage` GeoTIFF 2004→2023 (0.05–0.24 m, ≤2000 px/side), tile cache 2023→2026; Esri Wayback 196 releases, 0.24 m Canberra / 0.49 m rural, **no API key** | `ACT_IMAGERY_ENDPOINTS.md`, `ESRI_WAYBACK_IMAGERY.md` |
| Env | rasterio, geopandas, xarray/rioxarray, dask, sklearn 1.9, **xgboost 3.2**, scipy, scikit-image, laspy/pdal, odc.stac, pystac_client. **No torch, no lightgbm.** | `CLAUDE.md` |
| Budget | 2,000 SU hard; normal = 2 SU/core-hour; login/copyq download = effectively 0–small; gpuvolta ≈36 SU/GPU-hour and ~2,600 jobs queued | `CLAUDE.md` |

**Three shortcuts every idea should exploit.** (i) `..._merged_percentcover_res10_height2m.tif` is
an on-disk, pixel-aligned **tree-fraction** layer — the mixing coefficient for a 10 m belt pixel is
already computed, no LiDAR processing needed. (ii) `category_name` already separates roadside belts
(21,982 in one tile) from gully remnants and plantation cores — a free stratification and a free
natural experiment for street-level imagery. (iii) `skeleton_width` is belt width in metres, i.e.
**belt width in Sentinel-2 pixels is a column in a CSV already on disk** — the width-stratified
analyses cost nothing to set up.

**Pilot geography for every MVE tonight.** Two ~20 × 20 km boxes inside `lat_36_lon_148`: (A) a
pine box spanning Kowen / Majura / Stromlo / Uriarra plantation margins and the adjacent farmland,
(B) an agricultural box (Gundaroo / Murrumbateman / Yass) dominated by eucalypt remnants, gully
lines and planted native belts. Two boxes give an honest spatial split from the first hour.
2,000 × 2,000 px at 10 m per box is ~16 MB per band-date — fits login-node RAM with dask.

**A download shortcut worth 30 seconds of checking first.** Before pulling raw S2 scenes, do one
`pystac_client` call against `https://explorer.dea.ga.gov.au/stac` for an annual/seasonal geomedian
collection (e.g. `ga_s2_gm_cyear_3` or the `ga_s2ls_*` geomedian family). If a 10 m geomedian +
MAD-triplet product is catalogued, it collapses the download volume by roughly an order of
magnitude and gives per-year features for 2017–2024 directly. If it is not there, fall back to
`download_ds2_bbox()` with monthly medians. **Verify — do not assume it exists.**

---

# NEW-METHOD IDEAS

## Idea 1 — Pasture-mixture deconvolution inside linear woody features

**1. Title**: Pasture-mixture deconvolution: recovering pure-tree spectra inside belts

**2. One-sentence summary**: Use the on-disk 10 m percent-cover layer as a per-pixel tree fraction
to algebraically strip the pasture endmember out of each shelterbelt pixel's reflectance, then
classify species on the recovered pure-tree spectrum rather than the mixed observation.

**3. Core hypothesis**: Every S2 species paper in the review (Grabska 2019; Hemmerling 2021;
Blickensdörfer 2024; Grabska-Szwagrzyk 2024) works on closed stands where the observed spectrum is
the species' spectrum. A 10–30 m wide belt puts 30–70 % pasture in every pixel, and pasture has a
violently seasonal signal (green winter–spring, senescent brown summer) that is *larger in
amplitude* than the evergreen tree signal it contaminates. I expect the mixed-pixel pasture
component, not the tree component, to dominate the seasonal variance of belt pixels — so
deconvolution should help most exactly where the literature would predict failure (narrow belts,
low cover). Klehr et al. 2025 (*RSE*) showed the inverse operation (synthesising mixtures to train
an ANN for sub-pixel fractions) works with few pure samples; nobody has run it forward as a
*correction* for linear features. Counter-hypothesis that makes the result interesting either way:
if `f` (tree fraction) is noisy, the division `(ρ_obs − (1−f)ρ_bg)/f` amplifies noise faster than
it removes bias, and the honest answer becomes "pass `f` to the classifier as a feature and let
the trees split on it" — which is itself a clean, citable negative for the linear-feature regime.

**4. Minimum viable experiment tonight**:
- *Data on disk*: patch polygons/centrelines for `lat_36_lon_148`; `..._merged_percentcover_res10_height2m.tif` (EPSG:3577) reprojected/sampled to the S2 grid; `..._merged_predicted.tif` binary tree mask for background selection.
- *Download (login node, ~60–90 min)*: monthly S2 median composites for 2024 over pilot boxes A and B, bands B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12 via `download_ds2_bbox()`.
- *Background endmember*: for each belt pixel, the median spectrum of pasture pixels (tree mask = 0, percent-cover < 5 %) within a 200 m radius, computed per date — a local, date-specific ρ_bg, not a global one.
- *Features*: three parallel feature blocks — (a) NAIVE: per-patch median of ρ_obs per band per month + `f`; (b) DECONV: same statistics on ρ_tree = (ρ_obs − (1−f)ρ_bg)/f, computed only where f > 0.3, with per-patch fraction-of-valid-pixels reported; (c) RESIDUAL: ρ_obs − ρ_bg (the cheap linear alternative).
- *Labels*: ABARES/`Forests of Australia` plantation polygons (softwood → pine) + NSW SVTM PCT-name keyword mapping (eucalypt / acacia-dominated) + ~150 agent photo-interpreted gold patches (Idea 10).
- *Classifier*: XGBoost 3.2 (`hist`, 400 trees, depth 6), identical hyper-parameters across the three blocks.
- *Split*: GroupKFold on 10 km × 10 km EPSG:3577 blocks; ACT-trained / NSW-tested secondary split.
- *Decision number*: **DECONV wins if macro-F1 exceeds NAIVE by ≥ 0.05 with non-overlapping 1,000-sample bootstrap CIs, and the gain is monotonically larger in the narrow-belt bins (skeleton_width ≤ 20 m).** If the gain is < 0.02, or is negative in the low-`f` bins, the finding flips to "mixing is not the binding constraint" and the paper reports the `f`-threshold curve instead.

**5. Contribution type**: method

**6. Risk**: MEDIUM — most likely failure: the 10 m percent-cover layer and the S2 grid disagree
enough after reprojection (EPSG:3577 → the S2 UTM/4326 grid) that `f` is misregistered by half a
pixel, which in a 2-pixel-wide belt is catastrophic. `shelterbelts2/memory/MEMORY.md` already
records that reprojection artefacts can dominate small accuracy gaps. Mitigation: do all zonal
work in a single CRS chosen once (EPSG:3577), resample S2 with nearest-neighbour, and report a
registration sensitivity test (shift `f` by ±1 pixel, re-run).

**7. Effort**: MVE 4–5 h (of which ~1.5 h is the S2 download). Paper-grade 8–12 days (all 21 tiles,
multiple years, endmember-selection ablation, synthetic-mixture validation à la Klehr).

**8. Compute**: MVE ~0–10 SU (login node + one 4-core × 1 h `normal` job for the zonal pass = 8 SU).
Full version: S2 features for 21 tiles ≈ 48 cores × 8 h = **768 SU**.

**9. Closest prior work + delta**: Klehr et al. 2025 (*RSE*) — synthetic spectral mixtures to
estimate sub-pixel species *fractions* in closed mixed forest. **Delta**: we run the mixture model
*backwards* as a pre-classification correction for linear features, using a measured rather than
assumed fraction, and test whether the correction's benefit scales with narrowness.

---

## Idea 2 — Row periodicity as a planted-vs-remnant species prior

**1. Title**: Planted rows versus remnant scatter: periodicity as species prior

**2. One-sentence summary**: Extract a one-dimensional power spectrum of canopy height (1 m LiDAR
CHM) and VHR brightness along each belt's centreline, and test whether the presence of a 3–6 m
planting-row periodicity is a spectrum-free discriminator of *Pinus radiata* from remnant eucalypt.

**3. Core hypothesis**: *P. radiata* windbreaks and plantation margins in south-eastern Australia
are machine-planted at regular in-row spacing with uniform conical crowns; remnant eucalypt gully
and roadside belts are irregular in spacing, height and crown size. Marais et al. 2022 (*AEE*)
demonstrated in the Tasmanian Midlands that exactly these compositions (*E. nitens*, *P. radiata*,
mixed native) differ systematically in height and porosity, and Schumacher et al. 2019 (*Forests*)
argued structure alone cannot resolve broadleaf/conifer proportion — but nobody has tested the
*frequency-domain* version of the argument, which is the one that fits a linear object with a
natural axis. I expect a sharp autocorrelation/FFT peak at 3–6 m in pine belts and a flat spectrum
in eucalypt belts, giving a single scalar with AUC in the 0.75–0.85 range — enough to carry the
classification where S2 is swamped. The interesting negative: if remnant *and* planted native belts
(Landcare/Greening Australia tube-stock plantings are also rowed) both show periodicity, then the
feature separates *planted vs remnant*, not *pine vs eucalypt* — which is a different, arguably
more useful, map layer and a genuinely publishable reframing.

**4. Minimum viable experiment tonight**:
- *Data on disk, zero download*: `lidar_merged/x*_y*_merged_chm_crowns_res1_uint8.tif` (383 tiles, 1 m, EPSG:3577) intersected with `lat_36_lon_148` centrelines reprojected 3857 → 3577.
- *Feature extraction*: for each patch with LiDAR coverage, sample the CHM along the centreline at 0.5 m spacing (and along 3 parallel offset lines at ±2 m), detrend, Welch power spectrum via `scipy.signal`; record (i) peak wavelength in 2–10 m, (ii) peak prominence / spectral flatness (Wiener entropy), (iii) height CV, (iv) crown-count density and mean crown area from `skimage.feature.peak_local_max` on the CHM, (v) fraction of patch above 15 m.
- *VHR extension if time allows*: 120 m Esri Wayback chips (0.24 m ACT / 0.49 m rural, no key) for 200 sampled patches; same 1-D spectrum on the green band along the centreline.
- *Labels*: plantation polygons (pine) + SVTM eucalypt PCTs + agent gold set.
- *Classifier*: (a) single-feature logistic on spectral flatness alone → AUC; (b) XGBoost on the full structural block; (c) structural block added to the S2 block from Idea 1.
- *Split*: spatially blocked GroupKFold, plus an explicit "planted native vs remnant native" subset check using Landcare/LLS planting records or, failing that, agent photo-interpretation of row visibility.
- *Decision number*: **success if spectral flatness alone gives AUC ≥ 0.75 for pine vs eucalypt AND the structural block adds ≥ 0.03 macro-F1 on top of S2-only.** If periodicity separates planted-from-remnant better than pine-from-eucalypt (AUC gap ≥ 0.10 in favour of the former), pivot the claim rather than discard it.

**5. Contribution type**: method

**6. Risk**: LOW — most likely failure: 1 m CHM is too coarse relative to 3 m row spacing (only
~3 samples per period), so the FFT peak is aliased/unresolvable. Detectable in 20 minutes; the
0.24 m Wayback/ACT imagery is the fallback sampling rate and resolves 3 m comfortably.

**7. Effort**: MVE 3 h. Paper-grade 6–8 days (all LiDAR tiles, VHR spectra, planted/remnant subset,
row-spacing-vs-age analysis against `tree_change_2017_2025`).

**8. Compute**: MVE **0 SU** (login node; LiDAR is local). Full version: 383 LiDAR tiles zonal pass
≈ 24 cores × 3 h = **144 SU**.

**9. Closest prior work + delta**: Jiang et al. 2024 (*Forests*) — UAV RGB + hyperspectral + LiDAR
individual-tree-crown delineation for dominant species in Chinese shelter forests. **Delta**: we
replace per-tree delineation (which needs UAV) with a per-belt frequency-domain descriptor that
works at 1 m from existing open ALS and at 0.24–0.49 m from a keyless global imagery archive, so it
scales to 150k patches instead of one farm.

---

## Idea 3 — Multi-year self-agreement as a free label audit and test-time ensemble

**1. Title**: Species is time-invariant: multi-year agreement as free audit

**2. One-sentence summary**: Predict species independently from each of the nine annual products
(2017–2025), then use cross-year modal voting as a test-time ensemble and cross-year disagreement
entropy as a zero-cost detector of bad labels and unreliable patches.

**3. Core hypothesis**: Verhulst et al. 2024 (*RS*) show species models lose accuracy across years,
and Ball et al. 2026 (*Sci. Remote Sens.*) measure a −15 % weighted-F1 cost for AlphaEarth
transferred 2018→2019 — both treat temporal instability purely as a problem. But species
composition of a shelterbelt is essentially constant over 2017–2025 (mortality and replanting
aside), so nine independent predictions of the same invariant quantity are nine noisy measurements.
If the errors are *stochastic* (weather, cloud, phenological timing), modal voting should recover
several points of F1 for free and entropy should predict error. If the errors are *systematic*
(a eucalypt belt that always looks like pine), voting gains nothing and entropy is uninformative —
and that negative is the stronger scientific statement, because it localises the failure to
phenological confusion rather than noise, and tells the field that the multi-temporal ensemble
trick that works for crops does not work for evergreen genera. Either outcome is publishable, and
the experiment costs one extra inference pass.

**4. Minimum viable experiment tonight**:
- *Data on disk*: all nine `barra_trees_s4_ag_noxy_df_4326_<2017..2025>/indices/lat_36_lon_148_*` products. **Note the real complication and treat it as part of the contribution**: patch `label` ids are per-year connected components, so patches must be matched across years geometrically (centroid within 15 m + IoU of the 10 m rasterised mask ≥ 0.3). Report the matched fraction — it is itself a useful statistic about the stability of the national product.
- *Features*: the cheapest year-specific block that still works — per-patch seasonal S2 medians for each year over pilot box A+B (or annual geomedian if `ga_s2_gm_cyear_3` exists), plus the year-invariant geometry columns.
- *Labels*: as Idea 1.
- *Classifier*: one XGBoost trained on year Y, applied to all nine years; repeated for three choices of Y (2018, 2021, 2024).
- *Evaluation*: (a) macro-F1 of the modal vote vs the median single-year model on the spatially held-out gold set; (b) AUC of prediction-disagreement entropy as a binary predictor of "this patch is misclassified"; (c) the cross-year confusion matrix of the model against itself (a label-free stability measure computable on all 153k patches).
- *Decision number*: **success if modal vote ≥ +0.03 macro-F1 over the median single year AND entropy-as-error-predictor AUC ≥ 0.65.** If both fail, report the systematic-error finding with the self-confusion matrix as evidence.

**5. Contribution type**: method (with a strong empirical component)

**6. Risk**: LOW — most likely failure: cross-year patch matching succeeds for < 50 % of patches
because the underlying tree mask shifts year to year, shrinking the analysable set. Mitigate by
falling back to a fixed 2025 patch geometry and only varying the *features* by year (which answers
the same scientific question with cleaner geometry).

**7. Effort**: MVE 3–4 h. Paper-grade 5–7 days (all 21 tiles × 9 years, plus a genuine change
analysis separating disagreement-from-noise from disagreement-from-harvest using
`tree_change_2017_2025`).

**8. Compute**: MVE ~8 SU. Full version: 9 years × 21 tiles inference ≈ 48 cores × 10 h = **960 SU**
— the single most budget-hungry idea here; trim to 4 years (2018, 2021, 2023, 2025) for ~430 SU.

**9. Closest prior work + delta**: Verhulst et al. 2024 (*RS*) — cross-year transfer degradation for
5 species in Flanders. **Delta**: we invert the framing, using time-invariance of the target as a
*resource* (free ensemble + free label audit on 150k unlabelled objects) rather than reporting
temporal transfer as a loss, and we test whether the residual error is stochastic or systematic.

---

## Idea 4 — Conformal abstention for a 150k-patch weakly supervised product

**1. Title**: Conformal shelterbelt maps: which of 150k labels can be trusted

**2. One-sentence summary**: Wrap the classifier in class-conditional split-conformal prediction so
the delivered national product carries a statistically guaranteed high-confidence subset, and
measure how badly that guarantee degrades under spatial shift and under noisy calibration labels.

**3. Core hypothesis**: The brief demands a species label for *every* patch, including tens of
thousands of gully remnants and roadside scatter where no honest classifier can be confident — the
`other/unknown` class in the brief is really a request for calibrated abstention. Conformal
prediction gives a distribution-free coverage guarantee, but that guarantee assumes exchangeability
between calibration and test data, which is violated twice here: spatially (ACT calibration →
western NSW deployment) and in label quality (calibration labels are themselves weak). I expect
in-domain empirical coverage to land within ±0.03 of nominal, and the ACT→NSW transfer to lose
0.05–0.15 coverage — i.e. **the guarantee does not travel**, which is a concrete, quantified caution
for every weakly supervised continental mapping product, not just ours. If coverage *does* transfer
intact, that is an equally strong positive result: it licenses shipping the national product with a
trust stamp attached. Ma et al. 2026 (*JAG*) flag exactly this "lacks stability" concern for
foundation-model features without quantifying it; conformal coverage is the way to quantify it.

**4. Minimum viable experiment tonight**:
- *Data*: whatever feature block the chosen primary idea produces (this idea is a 1–2 h add-on to any of the others, and should probably be bolted onto the winner rather than run alone).
- *Method*: split-conformal with Mondrian (class-conditional) calibration on the softmax scores from XGBoost; non-conformity score = 1 − p̂(y); nominal coverage 0.90 and 0.95. Pure numpy, no dependencies.
- *Three calibration/test regimes*: (i) in-domain random split within ACT; (ii) spatial shift: calibrate in ACT blocks, test in NSW blocks ≥ 50 km away; (iii) label-quality shift: calibrate on VLM/weak labels, test on agent gold photo-interpretation.
- *Reporting*: empirical coverage vs nominal, average prediction-set size, and the abstention curve — accuracy of the singleton-prediction subset as a function of the fraction abstained. Ship the national GeoTIFF with a companion `confidence` band.
- *Decision number*: **success if in-domain empirical coverage is within ±0.03 of nominal AND the abstention curve reaches ≥ 0.95 accuracy while retaining ≥ 40 % of patches.** The headline research number is the coverage drop under regime (ii) — report it whatever it is.

**5. Contribution type**: method

**6. Risk**: LOW — most likely failure: the gold set is too small (< 150 patches) for conformal
calibration to be stable at 0.95 nominal, giving coverage estimates with ±0.08 CIs that cannot
distinguish the regimes. Mitigation: run at 0.90 nominal, report CIs honestly, and prioritise
getting the gold set to ≥ 300 patches (Idea 10).

**7. Effort**: MVE 1.5–2 h as an add-on. Paper-grade 3–4 days (add a proper spatial-conformal
variant and a label-noise-aware coverage correction).

**8. Compute**: **0 SU** — post-hoc on saved prediction scores.

**9. Closest prior work + delta**: Burgert et al. 2022 (*TGRS*) — characterising how thematic and
crowdsourced label noise distorts multi-label RS classifiers. **Delta**: instead of characterising
the distortion descriptively, we attach a finite-sample coverage guarantee to the delivered map and
measure empirically how much of that guarantee survives spatial and label-provenance shift.

---

# DIAGNOSTIC / EMPIRICAL IDEAS

## Idea 5 — How narrow is too narrow?

**1. Title**: How narrow is too narrow? Width-stratified species separability curve

**2. One-sentence summary**: Measure species-classification F1 as a continuous function of belt
width in Sentinel-2 pixels, to find the width at which 10 m species attribution of linear woody
features stops working.

**3. Core hypothesis**: Section 2.1 of the lit review states the central gap plainly — "every study
works on closed-canopy stands ≥ several pixels wide" (Grabska 2019; Hemmerling 2021;
Blickensdörfer 2024; Alonso 2023). Nobody has published the *degradation curve*. I expect
pine-vs-eucalypt F1 to be ≥ 0.90 for patches wider than ~5 pixels (50 m), to fall through a knee
between 3 and 2 pixels, and to be near-chance at 1 pixel where no pure-tree pixel exists at all.
The width w* at which F1 crosses 0.70 is a single transferable number that tells the whole
narrow-feature remote-sensing community (hedgerows in Europe, farm windbreaks in North America,
riparian strips) whether 10 m data is fit for purpose — and it is *the* number that determines what
fraction of the 150k patches in each tile can be honestly labelled. **`skeleton_width` is already a
column in `patch_metrics.csv`, so the stratification is free.**

**4. Minimum viable experiment tonight**:
- *Data*: `patch_metrics.csv` for `lat_36_lon_148` (153,271 rows) → bin by `skeleton_width` into {≤10, 10–20, 20–30, 30–50, 50–100, >100} m, i.e. {≤1, 1–2, 2–3, 3–5, 5–10, >10} S2 pixels. Note the population is strongly weighted to non-linear patches (69,633) and gullies (51,062), so wide bins will be well populated by `Patch Core` (3,339) and `Non-linear Patches`.
- *Features*: the S2 seasonal block from Idea 1 (NAIVE variant), plus tree fraction `f`.
- *Labels*: plantation polygons + SVTM + gold set, **stratified so each width bin has ≥ 100 labelled patches** — actively over-sample the narrow bins when building the gold set.
- *Classifier*: one XGBoost trained on *all* widths (the deployment-realistic model) and, separately, one per width bin (the ceiling model). The gap between them tells you whether a single national model is adequate or width-specific models are needed.
- *Split*: spatially blocked GroupKFold; F1 reported per bin with 1,000-sample bootstrap CIs.
- *Decision number*: **success is a resolvable curve — ≥ 5 bins with ≥ 100 labelled patches each and bootstrap CIs narrower than ±0.05, sufficient to detect a 0.10 F1 difference between the narrowest and widest bin.** Report w* (the width where F1 crosses 0.70) as the headline. Failure is < 100 labelled patches in the ≤ 2-pixel bin, which forces a targeted photo-interpretation top-up.

**5. Contribution type**: diagnostic

**6. Risk**: LOW — most likely failure: label sources are themselves width-biased (ABARES polygons
give only *wide* pine, SVTM gives only *wide* native), so the narrow bins are labelled only by the
agent's photo-interpretation and the curve confounds width with label provenance. Mitigation:
report the curve separately per label source (this is a cross-cutting requirement anyway), and
deliberately photo-interpret a width-balanced gold set.

**7. Effort**: MVE 2.5 h given the Idea-1 feature block already exists. Paper-grade 4–5 days
(all 21 tiles, multiple sensors, and the same curve for LiDAR-only and VHR-only feature blocks so
the knee can be compared across resolutions — that cross-resolution figure is the paper's money shot).

**8. Compute**: MVE ~4 SU. Full version ≈ **200 SU** on top of whichever feature block is built.

**9. Closest prior work + delta**: Alonso et al. 2023 (*ISPRS JPRS*) — S2 vs WorldView-3 vs LiDAR for
two eucalypt species in *fragmented* Galician plantations. **Delta**: Alonso compares sensors at
fixed object size; we hold the sensor fixed and sweep object width continuously down to one pixel,
producing the degradation curve the narrow-feature literature is missing.

---

## Idea 6 — Plantation interiors to farm belts: the domain-shift tax

**1. Title**: Plantation interiors to farm belts: measuring and correcting domain shift

**2. One-sentence summary**: ABARES plantation polygons give thousands of high-confidence pine
labels but at plantation scale, so quantify the accuracy cost of training on stand interiors and
deploying on 2-pixel belts, and test three cheap corrections.

**3. Core hypothesis**: This is the single most consequential practical question in the project,
because the abundant label source and the target objects are *not the same kind of object*. A model
trained on plantation interiors learns a closed-canopy conifer signature; a 20 m belt of the same
species presents a different reflectance (pasture mixing), a different structure (edge trees with
asymmetric crowns, more light, faster growth) and a different spatial context. Blickensdörfer et al.
2024 (*RSE*) handled NFI plot-location noise explicitly for closed forest; Pires et al. 2025 (*JAG*)
showed operational labels transfer within one object class. Nobody has measured the tax for
transferring *across* object geometry. I expect a gap Δ ≥ 0.15 macro-F1 between interior-test and
belt-test, and I expect **training on plantation *edge* pixels only** — the free, obvious
correction — to recover more than half of it, because plantation edges are physically the same
object as a wide belt. If Δ is small (< 0.05), that is a very useful positive: the field can mine
national plantation inventories worldwide for linear-feature labels without correction.

**4. Minimum viable experiment tonight**:
- *Download (login node, minutes)*: ABARES *Australia's plantations* / *Forests of Australia* spatial (softwood vs hardwood), Forestry Corporation NSW estate from the ArcGIS open-data portal.
- *Object construction*: rasterise plantation polygons at 10 m; define INTERIOR = ≥ 3 px inside the polygon, EDGE = the 1–2 px rind, BELT = shelterbelt patches with `skeleton_width` ≤ 30 m whose species is known from the gold set or from being a plantation-adjacent windbreak.
- *Features*: Idea-1 S2 block (identical for all three object types — this is essential, the comparison is about objects not features).
- *Four training regimes*: (T1) interiors only; (T2) edges only; (T3) interiors with importance weights matched to the belt width/fraction distribution; (T4) interiors with CORAL-style feature alignment (mean/covariance whitening of the belt feature distribution onto the interior distribution — ~20 lines of numpy).
- *Test*: the same spatially held-out BELT set for all four; plus an interior-test control to establish the upper bound.
- *Decision number*: **report Δ = F1(interior-test) − F1(belt-test) under T1; success for the correction claim is that the best of T2/T3/T4 recovers ≥ 0.5 × Δ.** Δ itself is the headline number and is publishable at any value.

**5. Contribution type**: diagnostic

**6. Risk**: MEDIUM — most likely failure: too few *verified* pine belts (as opposed to pine
plantations) to make the BELT test set statistically meaningful. Pine windbreaks are common around
Canberra but not mapped. Mitigation: the agent gold set (Idea 10) must deliberately hunt pine belts
— plantation-adjacent farm boundaries are the high-yield search area — and target ≥ 60 pine-belt
positives.

**7. Effort**: MVE 3–4 h. Paper-grade 6–8 days (add a proper unsupervised domain-adaptation
baseline, and repeat for the eucalypt direction using SVTM native-vegetation polygons → remnant belts).

**8. Compute**: MVE ~6 SU. Full version ≈ **150 SU** on top of an existing feature block.

**9. Closest prior work + delta**: Pires et al. 2025 (*JAG*) — auto-annotating ALS trees with
harvester production reports to train species CNNs without field work. **Delta**: Pires' operational
labels and targets are the same object type; we quantify and correct the transfer penalty when the
free label source (plantation polygons) has a systematically different geometry from the target
(linear belts), which is the generic obstacle to using inventories for agroforestry mapping.

---

## Idea 7 — What LiDAR structure adds, and what its absence costs

**1. Title**: What LiDAR structure adds, and what its absence costs nationally

**2. One-sentence summary**: Quantify the marginal F1 contribution of 1 m LiDAR crown/height
descriptors over Sentinel-2 alone, and — the operationally decisive half — the accuracy penalty
paid across the 21-tile region where LiDAR does not exist.

**3. Core hypothesis**: Schumacher et al. 2019 (*Forests*) concluded that broadleaf/conifer
proportion cannot come from structural point clouds alone and must come from S2 time series;
Lv 2021, Mielczarek 2022, Hartling 2019 and Wan 2021 all show structure is a useful *auxiliary*.
Marais et al. 2022 (*AEE*) measured the specific structural differences between *P. radiata*,
*E. nitens* and mixed-native belts in Tasmania. So I expect structure-only macro-F1 around 0.55–0.65
(clearly above chance, clearly below S2), and a +0.03 to +0.08 gain when fused — concentrated in
narrow belts where S2 is mixed and structure is not. The second, under-asked half is the one that
decides whether the national product can use structure at all: **383 LiDAR tiles is generous
coverage but not complete**, so the paper must state what fraction of the 21-tile ACT/NSW patch
population has LiDAR and what the F1 is for the rest. A result of "LiDAR adds 0.06 F1 over 18 % of
patches" is a very different recommendation from "0.06 over 80 %".

**4. Minimum viable experiment tonight**:
- *Data on disk, zero download*: 383 CHM/crown tiles + 383 percent-cover tiles, EPSG:3577.
- *Coverage audit first (30 min, high value)*: reproject all 21 ACT/NSW tiles' patch centroids to 3577, intersect with LiDAR tile footprints, report the covered fraction by tile and by `category_name`. This number goes in the abstract.
- *Structural features per patch*: mean / P95 / max height; height CV; skewness and kurtosis of the height histogram; fraction of area > 5 m, > 15 m; crown count density and mean/SD crown area from `peak_local_max` + watershed on the CHM; CHM rugosity (SD of local gradient); plus the Idea-2 periodicity descriptors if that idea is also run.
- *Three feature blocks*: S2-only, LiDAR-only, S2+LiDAR — identical XGBoost hyper-parameters, identical spatially blocked splits, identical gold set.
- *Decision number*: **success if S2+LiDAR beats S2-only by ≥ 0.03 macro-F1 with non-overlapping bootstrap CIs, AND LiDAR-only exceeds 0.55 macro-F1 (i.e. structure carries real genus information).** The coverage-weighted expected national gain (= Δ F1 × covered fraction) is the number that decides whether LiDAR goes into the production pipeline; report it explicitly.

**5. Contribution type**: empirical

**6. Risk**: LOW — most likely failure: the `uint8` CHM/crown rasters are quantised or have a
crown-id band rather than metric height, requiring a decode step; and ALS capture dates (2015 /
2020 / 2025) do not match the S2 year, so height is measured at a different time than reflectance.
Both are handled by reading the raster metadata and by restricting to the closest-in-time pairing,
and the date mismatch should be reported as a sensitivity test, not hidden.

**7. Effort**: MVE 3 h. Paper-grade 5–6 days (add the ACT 2015/2020/2025 multi-date LiDAR to test
whether *growth rate* separates fast pine from slow eucalypt — an extra, cheap, and quite original
discriminator using `crown_change_2020_2025` already in `/scratch`).

**8. Compute**: MVE **0–4 SU** (all local). Full version ≈ **144 SU**.

**9. Closest prior work + delta**: Alonso et al. 2023 (*ISPRS JPRS*) — S2 vs WorldView-3 vs airborne
LiDAR for eucalypt species in Galicia. **Delta**: Alonso compares sensors where all are available;
we report the *coverage-weighted* marginal value of LiDAR across a real 21-tile deployment region
where it is available for only part of the population, which is the form of the answer an
operational mapping programme actually needs.

---

## Idea 8 — Finding the wattle window

**1. Title**: Finding the wattle window: date-wise acacia separability across the year

**2. One-sentence summary**: Systematically scan every 10-daily Sentinel-2 composite and a battery
of yellowness/pigment indices to locate the date and index that maximally separate mixed
eucalypt–acacia belts from pure eucalypt belts, and test whether the answer coincides with acacia
flowering.

**3. Core hypothesis**: Masemola et al. 2020a (*ISPRS JPRS*) / 2020b (*JAG*) identified an optimal
S2 time window for discriminating invasive Australian *Acacia mearnsii/dealbata* from native trees
in KwaZulu-Natal, driven by flowering and leaf-flush phenology — on *Australian* species, but in
South Africa, in stands. In their native range, *A. dealbata* and *A. baileyana* flower July–September
with dense cream-yellow canopies, and I expect a yellowness index — NDYI, (green − blue)/(green +
blue), borrowed from canola-flowering detection — to peak in separability in August. The result
matters either way and bounds the whole `mixed` class: if peak AUC ≥ 0.70 in Jul–Oct, there is a
specific, transferable, one-date recommendation for mapping acacia in Australian agroforestry. If
the date × index heatmap is flat, the honest conclusion is that acacia is too small a canopy
fraction of a 10 m belt pixel to register, which *justifies collapsing `mixed` into `eucalypt`* —
and that is a defensible, evidence-backed simplification of the brief's class scheme rather than a
silent one.

**4. Minimum viable experiment tonight**:
- *Download (login node, ~90 min)*: 10-daily or monthly S2 medians for a full year (2024, plus 2022 as replication) over pilot boxes A and B — this is the same download Idea 1 needs, so the two ideas share the expensive step.
- *Index battery*: NDVI, EVI, NDYI = (B3−B2)/(B3+B2), PSRI, CIre = (B7/B5 − 1), NDRE, NBR, plus the raw 10 bands.
- *Labels*: acacia presence from ALA/GBIF occurrence records (`Acacia dealbata`, `A. baileyana`, `A. mearnsii`, `A. melanoxylon`) within 30 m of a patch, SVTM PCT names containing "Acacia", and agent photo-interpretation of pale/yellow canopy in winter Wayback chips — note the beautiful check available here: **Wayback captures are dated, so a winter capture over a wattle belt should show the flowering directly at 0.24–0.49 m**, giving independent confirmation of the phenological interpretation.
- *Analysis*: for every (date, index) pair, compute the AUC and Jeffries–Matusita distance between mixed-acacia and pure-eucalypt patch medians; plot as a heatmap; bootstrap the peak location to give a CI on the optimal date.
- *Decision number*: **success if at least one (date, index) pair reaches AUC ≥ 0.70 with a bootstrap CI excluding 0.60, and the peak date falls in July–October.** Flat heatmap (max AUC < 0.60) → report the class-collapse recommendation with the evidence.

**5. Contribution type**: empirical

**6. Risk**: MEDIUM — most likely failure: too few confidently *mixed* patches. ALA occurrences are
road-biased points, not belt attributions, and "mixed eucalypt–acacia" is the hardest class to
label from any source. This is the class that could sink the whole project's three-way scheme, so
finding out tonight is valuable even if the answer is bad.

**7. Effort**: MVE 3 h (given the shared download). Paper-grade 5–6 days (multi-year replication of
the window, and a sub-pixel acacia-fraction regression à la Klehr 2025).

**8. Compute**: MVE ~4 SU. Full version ≈ **250 SU**.

**9. Closest prior work + delta**: Masemola et al. 2020a/b — optimal S2 time window for
Acacia-vs-native in South African stands using PROSAIL-retrieved biophysical variables. **Delta**:
native range, agricultural landscape, 1–3-pixel-wide objects, and a purely empirical date × index
scan cross-validated against dated sub-metre imagery of the flowering event itself.

---

## Idea 9 — Do foundation-model embeddings survive two-pixel shelterbelts?

**1. Title**: Do foundation-model embeddings survive two-pixel-wide shelterbelts?

**2. One-sentence summary**: Test whether annual 10 m geospatial foundation-model embeddings
(AlphaEarth / Tessera) retain species-discriminative information inside 1–3-pixel-wide linear
features, and compare object-level aggregation operators for pooling embeddings over a belt.

**3. Core hypothesis**: This is gap #1 in the lit review (score 8.10). Ball et al. 2026
(*Sci. Remote Sens.*) reach near-asymptotic species F1 with ≤ 5 % of labels on 43,834 Trentino
*parcels*; Ryan et al. 2026 (*RS*) get OA 0.985 at Narran Lake, NSW; Ma et al. 2026 (*JAG*) warn of
instability and opacity. All of them operate on objects many pixels across. An AlphaEarth embedding
is produced by a model with spatial context, so a 10 m cell centred on a 20 m belt encodes a
*neighbourhood* that is mostly pasture — I expect the embedding to be **more** degraded by narrowness
than raw spectral features are, because the contamination happens inside the frozen encoder where
no unmixing correction can reach. If that is right, it is a first-order caution for everyone
applying GeoFM embeddings to hedgerows, riparian strips, roads and other linear features, and it
inverts the field's current expectation. If it is wrong and embeddings hold up, we get a
label-efficient classifier for free and the paper's message flips to "GeoFMs are the answer for
narrow features too". Second sub-question nobody has asked: what is the right **aggregation
operator** over a linear object — mean, median, max-norm, the embedding of the centreline pixel
only, or a width-weighted mean excluding edge cells?

**4. Minimum viable experiment tonight**:
- *Access — the whole risk sits here, resolve it first*: attempt (a) Google Earth Engine from the login node (the user has a GEE account; a service-account key or a `--quiet` token paste avoids the browser flow) exporting `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` for pilot boxes A and B, 2021 and 2024; or (b) the public Tessera release. **Hard abort rule: if no embedding raster is on disk by T+90 min, drop to the fallback and do not spend more of the night on auth.**
- *Fallback that still answers a version of the question*: build a locally computable surrogate — a 32-component PCA (or a small sklearn MLP autoencoder, CPU, minutes) of the full 12-month × 10-band S2 stack — and compare that "compressed temporal embedding" against explicit phenological metrics. This tests the *compression* half of the hypothesis without the pretrained half, and is publishable as an ablation.
- *Aggregation comparison*: five operators (mean, median, centreline-pixel-only, core-only excluding the 1-px rind, width-weighted) over the same patches.
- *Classifier*: sklearn `MLPClassifier` (Ball et al. 2026 found a non-linear head is essential — logistic macro-F1 0.38 vs MLP 0.55) **and** XGBoost, both CPU.
- *Decision number*: **the headline is the embedding-vs-phenology macro-F1 gap as a function of belt width (shared axis with Idea 5).** Success for the "embeddings survive" hypothesis = embeddings within 0.03 macro-F1 of the S2 phenological block in the ≤ 2-pixel bin. A gap ≥ 0.10 in favour of phenology in the narrow bin, while embeddings win in the wide bin, is the interesting crossover result and the better paper.

**5. Contribution type**: empirical

**6. Risk**: **HIGH** — most likely failure: no authenticated route to GEE from a gadi login node at
02:00 with no human to click a consent screen, and the Tessera release turns out to be too large or
not served for Australia. The science question then cannot be asked at all, only its surrogate. This
is the highest-value and least-safe idea in the set; it should only be the primary if the access
check passes in the first 30 minutes, and should otherwise be demoted to a stretch goal.

**7. Effort**: MVE 4 h if access works, 2 h for the surrogate fallback. Paper-grade 6–8 days.

**8. Compute**: MVE ~0–10 SU (embeddings are precomputed; the classifier is trivial). Full version
≈ **100 SU** plus the bandwidth/storage cost of embedding rasters for 21 tiles (64 bands × 10 m ×
2°×2° is large — budget `/g/data` space deliberately).

**9. Closest prior work + delta**: Ball et al. 2026 (*Sci. Remote Sens.*) — AlphaEarth and Tessera
vs S1+S2 composites for 18 species groups over 43,834 Trentino parcels. **Delta**: we move the
target from multi-hectare parcels to 1–3-pixel-wide linear objects, where the encoder's own spatial
context becomes a contaminant rather than an asset, and we compare object-level aggregation
operators that a parcel study never needs.

---

# DATA / LABEL-SYNTHESIS IDEAS

## Idea 10 — Vision-model photo-interpretation of overhead chips: protocol and calibration

**1. Title**: Vision-model photo-interpretation of overhead chips: protocol and calibration

**2. One-sentence summary**: Build a documented, reproducible pipeline that renders dated sub-metre
chips for sampled shelterbelt patches, has a vision–language model assign species class and
confidence, and calibrates those labels against authoritative polygons to establish whether they
are training-grade or validation-grade only.

**3. Core hypothesis**: The brief's fallback is street-level imagery, but the far more abundant
resource here is *overhead* sub-metre imagery that exists everywhere in the study area with no API
key (Esri Wayback 0.24 m Canberra / 0.49 m rural; ACTmapi down to 0.05 m). Soltani et al. 2022
(*ISPRS Open J.*) showed CNNs trained on citizen-science *photographs* transfer to species ID in UAV
imagery, and Lake et al. 2026 (*ISPRS Open J.*) recovered 67 % of ground-truth street trees across
100 genera with strong genus-dependent variance. Pine at 0.24–0.49 m has an unmistakable overhead
signature — dark, small, tight conical crowns in rows, with long shadows relative to crown width —
against the open grey-green irregular canopies of eucalypt. So I expect VLM-vs-authoritative κ in
the 0.55–0.75 range overall, far higher for pine than for the eucalypt/acacia distinction, and I
expect a self-reported confidence rating to be genuinely informative (confidence-3 precision ≥ 0.90).
The contribution is not "an LLM labelled some chips" — it is **the calibration table**: per-class,
per-resolution, per-confidence precision of VLM photo-interpretation against independent
authoritative polygons, which tells the field exactly where this label source can and cannot be used.

**4. Minimum viable experiment tonight**:
- *Sampling design*: 400 patches from `lat_36_lon_148` + one NSW tile, stratified by `category_name` (roadside / linear / gully / non-linear / core) × `skeleton_width` bin × label-availability (has-ABARES / has-SVTM / neither). Over-sample narrow belts, which the other label sources cannot reach.
- *Chip rendering (login node)*: 120 m × 120 m at native resolution, two sources per patch where available — ACTmapi `exportImage` GeoTIFF (respect the ≤ 2000 px/side and ~20 MB response ceiling documented in `ACT_IMAGERY_ENDPOINTS.md`) and Esri Wayback (pick a summer capture and a winter capture — the winter one doubles as the acacia-flowering evidence for Idea 8). Render each chip twice: plain, and with the patch outline overlaid, to test whether the overlay helps or biases.
- *Labelling*: the agent reads chip PNGs and returns `{class ∈ pine|eucalypt|mixed|other|unsure, confidence ∈ 1..3, one-line rationale}`. **Record the exact prompt verbatim in `EXPERIMENT_LOG.md`** — the prompt is part of the method and must be publishable.
- *Calibration*: confusion matrix of VLM label vs ABARES softwood polygons (pine truth) and vs SVTM eucalypt-dominated PCTs, plus Cohen's κ, per class, per source resolution (0.24 vs 0.49 m), per confidence level, and with/without the outline overlay.
- *Decision number*: **κ ≥ 0.6 against authoritative polygons → VLM labels are training-grade and go into the training pool with a provenance weight; 0.4 ≤ κ < 0.6 → weak-prior only; κ < 0.4 → validation-grade nothing, and the paper reports the negative.** Independently: **confidence-3 precision ≥ 0.90 is required before any chip enters the gold evaluation set.**
- *Discipline*: chips used for calibration must never also serve as the held-out gold set — partition by spatial block before labelling anything.

**5. Contribution type**: data

**6. Risk**: MEDIUM — most likely failure: VLM overhead species ID is confidently wrong on the
eucalypt-vs-mixed distinction (the classes differ by understorey composition, which is invisible
from above), collapsing the three-way scheme to pine-vs-broadleaf. Secondary risk: ACTmapi or
Wayback rate-limits or changes endpoints (both were probed 2026-09-24, not today — re-probe first).

**7. Effort**: MVE 3–4 h (chip rendering dominates). Paper-grade 4–6 days (expand to ~1,500 chips,
add an inter-rater comparison between two independent VLM passes with different prompts, and a
human spot-check of 100).

**8. Compute**: **0 SU** — entirely login node plus model inference.

**9. Closest prior work + delta**: Lake et al. 2026 (*ISPRS Open J.*) — continental CV models
trained on Google Street View + iNaturalist for 100 genera across 23 cities. **Delta**: overhead
rather than street-level, rural agricultural rather than urban, no training of a bespoke model at
all, and the deliverable is a *calibration of the labeller* rather than a species map — making the
label source auditable and reusable by others.

---

## Idea 11 — Provenance-weighted fusion of five open label sources

**1. Title**: Provenance-weighted fusion of five open label sources

**2. One-sentence summary**: Build the species training set from five heterogeneous open sources
with wildly different reliability and geometry, estimate each source's empirical accuracy against a
common gold set, and test whether provenance-aware weighting beats naive pooling.

**3. Core hypothesis**: Lit-review gap #4 (score 7.65) says nobody combines *multiple* heterogeneous
open label sources with source-aware weighting for species mapping. Burgert et al. 2022 (*TGRS*)
show thematic-product and crowdsourced label noise distorts RS classifiers in structured,
source-specific ways — not as uniform random noise. So the sources here fail in *different
directions*: ABARES polygons are near-perfect for pine but geometrically wrong (plantation, not
belt); SVTM PCT names are ecologically authoritative but 5 m raster of *potential* native vegetation
that may not match a planted belt; ALA occurrences are spatially precise but road-biased points with
no extent; VLM chips are unbiased in geometry but uncertain in class. I expect naive pooling to be
*dominated by whichever source is most numerous* (probably SVTM) and provenance weighting to buy
+0.04 to +0.08 macro-F1. The genuinely valuable artefact is the **source-reliability matrix**: the
measured per-class accuracy of each open label source against a common gold set, which any future
Australian vegetation-mapping project can reuse directly.

**4. Minimum viable experiment tonight**:
- *Downloads (login node, minutes each, all keyless or free)*: ABARES *Forests of Australia* / plantation spatial; Forestry Corporation NSW estate (ArcGIS open data); NSW SVTM via SEED ArcGIS REST `query` clipped to the pilot bbox; ACT vegetation layers from `services1.arcgis.com/E5n4f1VY84i0xSjy`; ALA occurrence API for *Pinus radiata*, *Eucalyptus* spp., *Acacia* spp.
- *Label assignment rules* (each recorded as a provenance code on every training row): S1 plantation-polygon interior → pine; S2 SVTM PCT name keyword match → eucalypt or mixed; S3 ALA occurrence within 30 m of a patch, with ≥ 3 concordant records and no conflicting genus → that genus; S4 VLM chip label (Idea 10) with confidence ≥ 2; S5 agent gold photo-interpretation (held out).
- *Four fusion strategies*: (F1) naive pool; (F2) sample weights ∝ each source's measured accuracy against gold; (F3) two-stage self-training — fit on S1+S2, pseudo-label the rest, retain pseudo-labels with p̂ ≥ 0.9; (F4) iterative label cleaning — drop training rows whose out-of-fold prediction disagrees with their assigned label at high confidence, re-fit.
- *Evaluation*: all four on the same spatially held-out gold set (S5), with **metrics also reported separately per provenance code** — which is a deliverable requirement, not an optional extra.
- *Decision number*: **success if the best fusion strategy beats naive pooling by ≥ 0.04 macro-F1 with non-overlapping bootstrap CIs.** Regardless of outcome, publish the source-reliability matrix with per-class precision and sample counts.

**5. Contribution type**: data

**6. Risk**: MEDIUM — most likely failure: one or more source endpoints is down, changed, or
requires registration (SEED and ABARES both restructure periodically), leaving only two usable
sources and no interesting fusion question. Mitigate by attempting all five downloads in the first
hour and proceeding with whatever ≥ 3 succeed, recording the failures.

**7. Effort**: MVE 3–4 h (download and rule-writing dominate; the modelling is 30 min).
Paper-grade 5–7 days (add a proper probabilistic label model — e.g. Dawid–Skene style source
confusion estimation — and a label-noise sensitivity sweep).

**8. Compute**: **0–4 SU**.

**9. Closest prior work + delta**: Freudenberg et al. 2025 (*ESSD*) and Ahlswede et al. 2023
(*ESSD*, TreeSatAI) — national species-label datasets derived from a *single* authoritative
administrative inventory. **Delta**: no national forest inventory exists for Australian farm trees,
so we build the label set from five mutually inconsistent open sources and publish the measured
reliability of each, converting an absence of infrastructure into a reusable calibration artefact.

---

## Idea 12 — Is rural street-level imagery real? A coverage audit

**1. Title**: Is rural street-level imagery real? A coverage and viability audit

**2. One-sentence summary**: Quantify, for the first time, what fraction of Australian agricultural
shelterbelt patches are actually visible in open street-level imagery (Mapillary / KartaView), using
the product's existing "Trees next to Roads" category as a built-in natural experiment.

**3. Core hypothesis**: Lit-review §2.4 identifies the gap explicitly: every street-view species
paper (Branson 2018; Wang 2025; Lake 2026; Kim & Moghimi 2026) is urban and Google-Street-View
based, and "rural coverage of open street-level imagery (Mapillary/KartaView) in NSW is the untested
constraint". The whole SVI-labelling paradigm rests on an assumption nobody has checked outside
cities. The shelterbelt product hands us the perfect instrument: **21,982 patches in a single tile
are already classified as `Trees next to Roads`** — precisely the subpopulation a car-mounted camera
can see — against 69,633 non-linear patches and 51,062 gully patches that it cannot. I expect
overall coverage within 50 m to be low (1–5 %) and roadside coverage to be much higher but still
patchy (10–30 %), concentrated on highways rather than farm roads. Either number is a first
quantification, and a low number is the more useful publication: it tells the field that the
SVI-label paradigm does not transfer from cities to agricultural landscapes, and justifies the
overhead-chip alternative (Idea 10) on evidence rather than convenience.

**4. Minimum viable experiment tonight**:
- *Access*: Mapillary's coverage/tile endpoints require a free token (registration is a risk at 02:00 — attempt, but do not block on it); KartaView's API is open. OSM road geometry via Overpass as the denominator. **Query coverage at tile/sequence level, not image level** — 153k per-patch API calls is neither polite nor feasible.
- *Analysis*: for each patch in 3–5 ACT/NSW tiles, distance to the nearest SVI image point; report the cumulative coverage curve at 25 / 50 / 100 / 200 m, broken down by `category_name` and by `skeleton_width`; map coverage density against road class from OSM.
- *If coverage is non-trivial*: take the covered subset, retrieve the images, VLM-identify the species, snap to the nearest patch, and measure agreement against the Idea-10 overhead labels for the same patches — a direct street-view-vs-overhead label comparison that no paper has, because urban studies have no overhead alternative at sub-metre resolution.
- *Decision number*: **the SVI route is viable at scale if ≥ 5 % of all patches or ≥ 25 % of `Trees next to Roads` patches have an open street-level image within 50 m.** Below that, report the negative result with the coverage curve and the roadside/non-roadside contrast as the evidence, and close the question for the field.

**5. Contribution type**: data (with a strong diagnostic component)

**6. Risk**: LOW — most likely failure: Mapillary token registration is not completable
autonomously, halving the coverage estimate; KartaView alone would understate true open coverage.
Report whichever sources were reachable and label the estimate a lower bound. Second failure mode:
the answer is boring-but-unpublishable (coverage exactly at the threshold) — unlikely given how
sparse rural SVI is.

**7. Effort**: MVE 2–3 h. Paper-grade 3–4 days (extend the audit nationally across all 148 tiles —
which is cheap, since it is a spatial join against a coverage index — and produce a continental
"where can SVI labelling work" map, a genuinely reusable community artefact).

**8. Compute**: **0 SU** — login node, spatial joins only.

**9. Closest prior work + delta**: Wang et al. 2025 (*Geo-spatial Inf. Sci.*) — 8,681 SVI-derived
"virtual plots" combined with 866 inventory samples to train a satellite species model, OA 77.9 %.
**Delta**: Wang assumes SVI coverage; we *measure* it, in a rural agricultural landscape, against a
pre-existing 150k-object population with a built-in roadside/non-roadside stratification, and
report the viability boundary of the entire virtual-plot paradigm outside cities.

---

# Cross-cutting design requirements

Every idea above inherits all of the following. The pipeline should implement them once, in shared
code, rather than rediscovering them per experiment.

## Validation and statistics

1. **Spatially blocked cross-validation is mandatory.** Use `GroupKFold` (or `GroupShuffleSplit`)
   on 10 km × 10 km blocks in EPSG:3577. Random splits are meaningless here: belts on one farm are
   near-duplicates, and the same plantation contributes hundreds of adjacent patches. Additionally
   report one **ACT-train → NSW-test** geographic-extrapolation split, since the ancillary data
   differs sharply between the two.
2. **Bootstrap confidence intervals on every headline metric** (1,000 resamples, resampled at the
   *block* level, not the patch level). No accuracy difference below ~0.03 should be claimed without
   non-overlapping CIs — `shelterbelts2/memory/MEMORY.md` already records that reprojection
   artefacts can dominate small accuracy gaps.
3. **Metrics stratified three ways, always**: by **label provenance** (ABARES / SVTM / ALA / VLM /
   gold), by **belt width bin** (`skeleton_width` in S2 pixels), and by **`category_name`**
   (roadside / linear / gully / non-linear / core). A single pooled F1 hides everything that matters
   in this project.
4. **Report the full confusion matrix** (counts and row-normalised), per class precision / recall /
   F1, overall accuracy, macro-F1 and weighted-F1 — non-negotiable deliverable from `prompt.md`.
   Include the `other/unknown` class in the matrix rather than dropping abstentions.
5. **Class imbalance handled explicitly** and identically across compared conditions: report both
   macro-F1 (treats rare pine belts as important) and weighted-F1 (reflects the population). Mouret
   et al. 2025 (*RS*) is the reference for why imbalance changes which model wins.
6. **A trivial baseline must be beaten and reported**: (a) majority class, and (b) geometry-only
   XGBoost using nothing but the free `patch_metrics.csv` columns. If a fancy feature block cannot
   beat geometry-only, say so.

## Labels and provenance

7. **Every training and evaluation row carries a provenance code and a confidence value.** No
   unlabelled-provenance rows enter any model, ever.
8. **Calibration labels and gold evaluation labels must be spatially disjoint**, partitioned before
   any labelling happens — otherwise the VLM labeller's errors leak into its own evaluation.
9. **Record the exact VLM prompt, chip size, resolution, imagery capture date and source URL**
   for every interpreted chip in `EXPERIMENT_LOG.md`. The prompt is part of the method.
10. **Label-source date must be reconciled with feature date.** ABARES 2020-21, SVTM Dec 2025, ALA
    records spanning decades, ALS 2015/2020/2025, S2 2017–2025. Any patch whose tree cover changed
    (use `tree_change_2017_2025`) between label date and feature date is flagged and reported
    separately.

## Geometry and preprocessing

11. **Pick one analysis CRS — EPSG:3577 — and do all zonal statistics in it.** The inputs are a
    zoo (`centrelines.gpkg` 3857, indices rasters 3857, LiDAR 3577, product dirs named 4326, S2 in
    UTM). Reproject once, at the start, with nearest-neighbour for categorical/fraction layers, and
    record a **±1-pixel registration sensitivity test** for any result that depends on alignment.
12. **Erode or flag the patch rind.** For anything claiming to use "tree" spectra, report results
    with and without excluding the outermost 10 m ring, because for a 2-pixel belt the rind *is* the
    belt — that comparison is itself informative.
13. **Report the patch-matching rate across years** whenever multi-year data is used; per-year
    connected-component `label` ids are not stable identifiers.

## Compute and reproducibility

14. **Track SU after every PBS job** (`qstat -fx <jobid>` → `resources_used`) in `memory/MEMORY.md`.
    Hard stop at 2,000 SU. Plan the main experiment for ≤ 1.5 KSU.
15. **All downloads on the login node or `copyq`**; compute nodes have no internet. Stage every
    external file to `/g/data/xe2/cb8590/shelterbelt_species/` before submitting any `normal` job,
    and record it in `data/DATA_MANIFEST.md`.
16. **Report an accuracy-per-SU figure** for each feature block (geometry-only → +S2 seasonal →
    +LiDAR → +VHR texture → +embeddings). Scaling this to 148 national tiles is the real use case,
    so the cost frontier is a result, not an afterthought.
17. **Never `pip install` into the shared `shelterbelts` env**; if torch is needed, create
    `/g/data/xe2/cb8590/miniconda/envs/species-dl` and log it.
18. **Re-probe the imagery endpoints before relying on them** — `ACT_IMAGERY_ENDPOINTS.md` and
    `ESRI_WAYBACK_IMAGERY.md` were probed 2026-09-24, and both documents say so explicitly.

## Fixed deliverables (independent of which idea wins)

19. A species-group label for **every** patch in the target population, written as both a per-patch
    attribute (GeoPackage / Parquet joined to `tile`+`label`) and a rasterised GeoTIFF with an
    explicit CRS, plus a companion **confidence band**.
20. **QGIS-openable examples**: predicted-class raster and vector over at least one ACT tile and one
    NSW tile, PNG figures in `output/experiment/figures/`, GeoTIFFs in `output/experiment/data/`,
    and the VHR chips used as evidence alongside them.
21. **A failure gallery**, not just a success gallery: 12–20 chips of confidently misclassified
    patches with the model's probabilities, which is what a reviewer at ISPRS JPRS will look for
    and what makes the paper trustworthy.
