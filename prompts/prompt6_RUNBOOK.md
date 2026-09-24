# Prompt 6 — RUNBOOK: do crown time series differ between LiDAR-affected and healthy eucalypts?

**Status: GO given by John, 2026-09-24 ~10:40, with a 2-hour first-pass budget. Supersedes
`prompt6_RUNBOOK_draft.md` (kept for the record; its Arm B population test is deferred).**

This is an **information-gathering and hypothesis-generating** exercise, not a confirmatory
test. Its job is to find which spectral-temporal metrics, if any, track LiDAR-defined foliage
loss in individual eucalypts, and to say how strongly, so that a later confirmatory test (on a
larger sample, eventually the ~80K crown database) can be pre-registered around them.

---

## A. The question and the working hypothesis

**Question.** Across the prompt5 sample of large stand-alone eucalypts, do PlanetScope crown
time series differ between trees that LiDAR shows lost foliage over 2020→2025 ("affected") and
trees that did not ("healthy")?

**Working hypothesis (H1), from John.** The key metric is the **departure of the crown from
its background**: crown index − background-ring index. A healthy eucalypt holds green,
dense canopy above a grassy background, so it departs strongly from that background, above
all when the background dries. An affected tree, with thinner or dying canopy, shows **less
departure**, and the gap should be widest **when the population is under stress** (the
spring-2023 dry-down is the sharpest in the record).

**Secondary questions.** Which bands and indices carry any difference; whether it is a level
difference (always lower), a stress response (lower when dry) or a trajectory (declining over
time); whether the ring alone (site) or location separates the groups as well, which would
mean the "signal" is site; and whether unsupervised time-series clusters line up with
treatment.

**What it is not.** Not a test of the population-level growth relationship (old Arm B), not
species prediction, and not a pre-registered confirmatory test. Every p-value is descriptive.

## B. Scope decisions (John, 2026-09-24)

| # | Decision |
|---|---|
| B1 | Extract **only the prompt5 sample trees** (86 affected + 2 reserves + 500 healthy = 588). Design the extractor so the same code runs later on the whole crown database. |
| B2 | Use **the donut protocol we determined works**: the documented ring (1 < d ≤ 3 px, 3–9 m; nearest canopy must be this crown; exclude pixels within 2 px of this crown *and* other canopy) **with the all-canopy exclusion actually applied** — i.e. not the bugged v2 ring. |
| B3 | Time-series **clustering** of affected and healthy trees is a required output. |
| B4 | **First pass in ~2 hours** is acceptable; anything not done is listed as a next step, not dropped silently. |

## 0. Settings

| Item | Value |
|---|---|
| Sample | `output/euc_sample/sample.gpkg` / `sample.csv` (prompt5; EPSG:7855; re-segmented LiDAR crowns, footprint = union of 2020 and 2025 canopy patches) |
| Imagery | all 12 orders in `paths.CANBERRA_ORDERS` incl. the WODN backfill `a74286e6`; 8-band SR + UDM2 clear mask |
| Imagery end | ARBO 2025-03, MJRA 2024-07, BELC & WODN 2024-02. 83 of 86 affected trees lack the last 7–12 months before the Feb 2025 LiDAR |
| Co-registration | per-scene integer shift accepted by extract_ps v2, reused (read from `ps_extract_v2/<order>/<stem>.npz`) |
| Other-canopy mask | 0.5 m CHMs 2020 and 2025 from prompt5 (`$P5_WORK/tiles_seg`, `tiles`): canopy = CHM > 2 m in either epoch, outside the target crown dilated by 1 m; a 3 m pixel is "other canopy" if ≥ 25% canopy |
| Code | `src/treespec/p6_extract.py`, `src/treespec/p6_analyse.py`, PBS `jobs/p6_extract.pbs` |
| Outputs | `output/euc_dieback_ts/` (tables, figures, data, `numbers.json`, `RESULTS.md`) |
| Compute | ≈ 37 single-core shards, < 1 h each, ≈ 10–20 SU. Halt if projection > 60 SU |
| Never | look at spectra to change the sample; drop or re-label trees on spectral grounds; tune thresholds on the treatment contrast |

## 1. Extraction — `python -m treespec.p6_extract SITE PREFIX [--shard i/n]`

Per order (and scene shard), per scene, per sample crown whose window falls on the scene grid:

1. **Masks, once per scene grid.** Crown polygon reprojected with geopandas `to_crs(32755)`
   (the same path `prep_crowns` used, so the v2 shifts apply). Crown pixels = pixel centre inside
   the polygon (as extract_ps). Interior = crown pixels whose 4 neighbours are crown. Centre =
   pixel holding the crown's representative point. Other-canopy fraction per 3 m pixel from
   6 × 6 sub-points sampled on the 0.5 m canopy grid. **Ring** per B2. Also kept for comparison:
   `ringne`, the ring rule without exclusion, as v2 actually ran it.
2. **Per scene.** Read each crown's window offset by the scene's v2 shift, UDM2 band 1 = clear,
   exclude zero-fill; write clear-pixel means in 8 bands for crown, interior, centre, ring, ringne
   and rveg (ring pixels with NDVI ≥ 0.3 that scene), with pixel counts, the ring's residual
   other-canopy fraction, CHM coverage and the shift used.
3. Output: one Parquet per shard in `/scratch/xe2/jb5097/tree-species-full-nora/p6/extract/`.

**Checks.** Smoke test on 6 scenes before the wide run: ring ≈ 45 px, residual other-canopy in
the ring ≈ 0 (vs ≈ 6% for the old rule), reflectances in range.

**Scale-up note.** Cost is per crown window (≈ 0.05 s per crown-scene). For ~80K crowns switch
to a full-scene raster pass, as extract_ps does, with the same ring rule; the CHM-based
other-canopy raster then needs building once per 1 km tile.

## 2. Assembly and QC — `p6_analyse.load`

1. Concatenate shards; a scene held by two overlapping orders is kept once (most clear crown
   pixels).
2. Local date = UTC + 10 h; season = 1 Jul–30 Jun labelled by the January.
3. Keep a crown-scene if ≥ 90% of crown pixels are clear and ≥ 5 ring pixels are clear.
4. Indices for every footprint: NDVI, NDRE, GNDVI, CIre, NIRv, GRVI, brightness, and red, NIR,
   red-edge, blue reflectance. **Departure** `dep_* = crown − ring`; also `depv_*` (vs vegetated
   ring pixels) and `depne_*` (vs the old ring).
5. Outlier screen: drop crown-scenes whose crown NDVI lies beyond 3 IQR of that crown's season.
6. Monthly medians per crown.

## 3. Coverage gate (halt rule)

Report per crown: clear scenes in total and per season, first and last date, by region.
**If fewer than 90% of the 588 crowns have a series, stop and report** (structural hole).
Sparse months are expected and are not a reason to stop.

## 4. Characterise the signal before testing

- Coverage figure; distribution of scenes per crown.
- **Population context:** monthly median ring NDVI and crown NDVI across all crowns.
- **Stress months, defined from the data before any treatment contrast:** months where the ring
  NDVI anomaly (vs its month-of-year median, 2020–2025) is ≤ −0.75 SD *and* the crown NDVI
  anomaly ≤ −0.5 SD. These are the "times when the population shows signs of stress".

## 5. Positive control

Dead/stag trees (visual rating, n ≈ 25, all in the affected group) against healthy trees on the
same per-crown features. If even dead crowns do not separate on departure, per-crown tracking or
the ring is broken, and the treatment contrast cannot be read.

## 6. Tests (descriptive; hypothesis-generating)

1. **Monthly contrast.** For every month with ≥ 10 affected crowns and each main index: median
   departure by treatment, Hedges' g, AUC.
2. **Paired contrast.** For each affected tree with size-matched healthy partners in its 1 km
   block (prompt5 paired design), affected − mean(partners) per month; bootstrap 95% CI over pairs.
3. **Per-crown feature screen.** For each footprint (departure, crown, ring, vegetated-ring
   departure, centre) × index: mean, stress-month mean, **stress gap** (stress − non-stress mean),
   season means 2022–2024, spring-2023 dry-down (Oct–Nov minus Aug–Sep 2023), Theil–Sen trend,
   seasonal amplitude, residual instability, last-12 minus first-12 months. Univariate AUC
   (affected vs healthy), Hedges' g, Mann–Whitney p, Benjamini–Hochberg q; 1 km block-bootstrap
   CI on the top 25. **Ring-only features are the site control.**
4. **Purity sensitivity.** Top features re-scored on visually confirmed affected vs "excellent"
   healthy.
5. **Multivariate.** Gradient boosting (depth 3, balanced) with 5-fold CV grouped by 1 km block,
   5 repeats, per feature set: departure, crown only, ring only (site), centre pixel, all
   spectral, **xy only** and **size only** as controls. Out-of-fold AUC.

## 7. Time-series clustering

k-means on each crown's monthly departure series (NDVI and NDRE), window 2020-10 → 2024-02
(covered by every region). Gaps ≤ 2 months interpolated; crowns with > 25% missing months left
out and counted. Two representations: **level** (the departure itself) and **anomaly** (minus
the healthy-population median that month, which removes the shared seasonal and weather signal).
k = 2–6 scored by silhouette; report k = 2, 3, 4 and the best k: cluster sizes, share affected,
χ² test of cluster × treatment, centroid trajectories and a sorted heatmap with treatment marked.

## 8. Interpretation — `output/euc_dieback_ts/RESULTS.md`

1. Coverage and QC numbers, with the imagery-end limit stated where it applies.
2. Does the positive control pass?
3. H1: is departure lower in affected trees, and is the gap larger in stress months?
   Verdict token: **SUPPORTED / NOT SUPPORTED / UNDETERMINED**, with odds.
4. Which metrics separate the groups, how strongly (AUC with CI), and whether ring-only, xy or
   size do as well (site / location / size explanations).
5. What the clusters show.
6. Hypotheses to carry into a confirmatory test, and what sample would test them (n, imagery).
7. Next steps not done in this pass.

## 9. Required outputs

```
output/euc_dieback_ts/RESULTS.md                 interpretation (§8)
output/euc_dieback_ts/numbers.json               every quoted number
output/euc_dieback_ts/tables/*.csv               coverage, population_monthly, monthly & paired contrasts,
                                                 feature_screen (+ purity sensitivity), positive control,
                                                 classifier_auc, cluster_* (composition, centroids, members)
output/euc_dieback_ts/figures/fig1..fig8         coverage, context, departure, positive control, screen,
                                                 cluster centroids, cluster heatmap, classifier
output/euc_dieback_ts/data/                      crown_scene, crown_month, crown_features (Parquet)
```
