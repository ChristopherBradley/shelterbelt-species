# prompt6 — first pass: crown time series of LiDAR-affected vs healthy eucalypts

*Run 2026-09-24, 10:40–11:40, under `prompts/prompt6_RUNBOOK.md`. Hypothesis-generating: every
p-value is descriptive. Numbers are in `numbers.json` and `tables/`, and the code is
`src/treespec/p6_extract.py` and `p6_analyse.py`.*

**AUC convention.** Unless stated otherwise, AUC is P(affected tree scores higher than a healthy
tree). **Below 0.5 means affected trees are lower.** Where it helps, the "healthy-higher" AUC
(1 − AUC) is quoted in brackets.

---

## Verdicts

- **H1, level: affected trees depart less from their background. SUPPORTED, odds 85/15** that
  this is a real canopy signal and not an artefact of site, sensor or selection.
  - Mean NDVI departure: AUC 0.28 (healthy-higher 0.72), block-bootstrap 95% CI 0.22–0.36.
  - Paired against size-matched partners in the same 1 km block, the gap is negative in every
    year.
  - The dead/stag positive control separates almost perfectly: AUC 0.11 on the same metric,
    0.03 on the 2024 GNDVI departure.
- **H1, stress: the gap is widest when the population is stressed. UNDETERMINED, 35/65.**
  - In stress months, affected crowns lose more greenness than healthy crowns (crown NDVI
    stress gap AUC 0.34).
  - But their **backgrounds also dry harder** (ring stress gap AUC 0.38).
  - So the *departure* barely widens: stress gap AUC 0.43, q = 0.06.
  - The stress-linked contrast shows up best as **coupling**: affected crowns track their own
    background more closely (below).
- **The crown alone does not separate the groups.** Mean crown NDVI: AUC 0.50. **The signal
  exists only relative to the background**, which is the donut's whole purpose.

## 1. Data and coverage

| | |
|---|---|
| Extraction | 12 orders, 37 PBS shards, 2–8 min each; 281,311 crown-scene rows |
| After deduplication and QC | 262,467 rows. Rules: ≥ 90% of crown pixels clear, ≥ 5 clear ring pixels; 1,228 per-crown outliers dropped |
| Crowns with a series | **578 of 588**. The 10 without are 9 healthy and 1 affected tree just outside the order footprints (prompt5 used bounding boxes as footprints) |
| Scenes per crown | median 432 (affected 432, healthy 433); 98% have ≥ 10 clear scenes in every season 2021–2024 |
| Ring | ≈ 46 px per crown; residual other canopy ≈ 0 (the old rule held ≈ 6%) |
| Stress months (data-driven, §4 of the runbook) | 2021-01, 2023-02 to 04, **2023-10 to 11** (the spring dry-down), 2024-03 to 04 |

**Imagery reach.** The sample's paired design has 83 affected trees with partners. Every one of
them has data to Feb 2024, but only 25 continue past it (MJRA to Jul 2024, and ARBO). The
2024-Q2/Q3 paired values rest on those 25.

**Sensor change.** All of 2020 is Dove-R. SuperDove reaches about 70% of scenes in 2021 and
≥ 93% from 2022. Departure is lower for everyone in 2020, so **any across-year trend is partly
a sensor effect**. The monthly group contrasts are unaffected, because both groups see the
same scenes. See the sensitivity check in §3.

## 2. What the background does (population context, `fig2`)

Median ring NDVI falls well below crown NDVI in dry spells (early 2023, spring 2023, autumn
2024), so departure rises. **The canopy holds while the grass dries.** In wet 2020 the two are
nearly equal (departure ≈ 0), partly a Dove-R effect.

## 3. Affected vs healthy (`fig3`, `fig5`, `tables/feature_screen.csv`)

**Paired difference, affected − mean of its size-matched healthy partners, NDVI departure:**

| Year | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|---:|
| Mean difference | −0.007 | −0.010 | −0.013 | −0.018 | −0.029 |

- The gap is present from the start and **grows through time** in NDVI, NDRE, GNDVI and CIre.
- It falls to about −0.04 by mid-2024, on the 25 pairs with imagery that late.
- GRVI and brightness show nothing.

**Feature screen.** 413 per-crown features were screened and 240 have q < 0.05. They are
heavily correlated, so the q-values are not a count of independent findings. The strongest,
with 1 km block-bootstrap 95% CIs:

| Metric | AUC | 95% CI | Hedges' g | Reading |
|---|---:|---|---:|---|
| GNDVI departure, season 2024 | 0.22 | 0.16–0.29 | −0.85 | affected much lower |
| NDVI departure, season 2024 | 0.24 | 0.18–0.31 | −0.76 | |
| GNDVI departure trend (Theil–Sen) | 0.27 | 0.21–0.34 | −0.96 | affected declining |
| NDVI departure, mean of all months | 0.28 | 0.22–0.36 | −0.60 | lower at every level of aggregation |
| NDVI departure, stress months | 0.29 | 0.22–0.34 | −0.69 | |
| **Coupling: slope of crown on ring GNDVI anomalies** | **0.73** | 0.67–0.79 | +0.82 | **affected crowns follow their background** |
| Centre-pixel GNDVI instability (residual SD) | 0.74 | 0.68–0.79 | +0.91 | affected crowns noisier |
| Crown NDVI instability | 0.68 | | +0.66 | |
| Crown NDVI seasonal amplitude | 0.64 | | +0.45 | affected crowns swing with the grass |
| Spring-2023 dry-down in departure (Oct–Nov minus Aug–Sep) | 0.51 | | −0.02 | **no signal** |
| Ring NDVI mean (site) | 0.56 | | +0.24 | weak |

**GNDVI and NDVI carry the signal most strongly; NDRE and CIre follow.** Every signal lies in the
contrast with the background, or in how the crown co-varies with it.

**Robustness:**
- **Purity.** Visually confirmed affected trees (n = 71) against "excellent" healthy trees
  (n = 94): the top features strengthen slightly (2024 GNDVI departure AUC 0.21).
- **Sensor.** Restricted to SuperDove, Jul 2021 onwards (`tables/sensitivity_superdove_2021H2on.json`):
  - mean departure AUC 0.26 (NDVI), 0.26 (GNDVI), 0.30 (NDRE): **holds**;
  - trend AUC 0.35 / 0.32 / 0.40: **weaker, but still present**;
  - coupling 0.71: **holds**.
- **Ring rule.** With the old, un-excluded ring, mean departure gives AUC 0.25 against 0.28 with the
  fixed ring. For stand-alone trees the fix changes little.

**Multivariate** (gradient boosting, 5-fold CV grouped by 1 km block, 5 repeats; `fig8`):

| Feature set | Out-of-fold AUC |
|---|---:|
| All spectral (413) | **0.85** (0.85–0.87) |
| Departure only | **0.79** (0.78–0.82) |
| Crown only | 0.78 |
| Centre pixel only | 0.76 |
| Crown–ring coupling | 0.69 |
| Ring only (site) | 0.59 |
| Size only (p95, area) | 0.58 |
| Coordinates only | 0.46 |

**Location explains nothing, and site and size explain little.** The crown-only model reaches
0.78 by combining features: instability and amplitude separate even though the mean does not.

## 4. Time-series clustering (`fig6`, `fig7`, `tables/cluster_*`)

k-means on each crown's monthly NDVI departure, Oct 2020 – Feb 2024, 578 crowns (none dropped).
The share affected across the whole sample is 15%.

- **Level (the departure itself).** Silhouette favours k = 2. At k = 4 there is a **low-departure
  cluster (146 crowns, 30% affected)**, two high-departure clusters (4% and 9% affected) and a
  middle cluster (13%). χ² p = 7 × 10⁻⁹. At k = 2: 20% vs 6% affected. NDRE gives the same
  structure. The heatmap shows affected trees concentrated in the bottom, low-departure band,
  but with many healthy trees there too.
- **Change (relative to each crown's own 2020–21 baseline):** no association at any k (p ≥ 0.48).
- **Shape (z-scored deviation from the healthy median):** nothing at k = 2–3. At k = 4, one cluster
  is 28% affected (p = 2 × 10⁻⁴).
- **Reading.** Unsupervised structure is dominated by **how far a crown sits above its background**,
  and that is where affected trees collect. Trajectory shape alone, stripped of level, carries
  little. Clusters are weak (silhouette 0.11–0.29), so this is a gradient, not discrete types.

## 5. Interpretation

1. **The instrument sees foliage loss, but only against the background.** Dead crowns are separated
   almost perfectly. For affected trees overall the per-tree separation is moderate: best single
   metric healthy-higher AUC ≈ 0.78, combined model 0.85. That is useful for ranking and screening,
   not for calling individual trees.
2. **Most of the signal is a level difference already present in 2020, which grows over time.**
   There are two possible explanations, and this pass cannot tell them apart:
   - decline that began before the 2020 LiDAR flight (chronic thinning), then continued;
   - thinner-crowned trees, which are both lower in departure and more likely to lose foliage.

   The 2015 LiDAR epoch can separate these two.
3. **The stress hypothesis gets indirect support.** Affected crowns co-vary more with their
   background (coupling slope AUC 0.73) and swing more with it seasonally. They behave more like
   the ground they stand on, which is what a thin canopy over grass should do. But in stress
   months their backgrounds also dry harder. That raises a **new site hypothesis: affected trees
   stand on microsites that dry harder.** It is testable with terrain wetness, soil and
   aspect data.
4. **The spring-2023 dry-down itself shows nothing** (AUC 0.51). The sharpest event in the record
   does not separate the groups on its own window. The differences accumulate across seasons.

## 6. Hypotheses to carry into a confirmatory test

| # | Hypothesis | Metric | Effect here |
|---|---|---|---|
| C1 | Trees losing foliage depart less from their background | mean NDVI/GNDVI departure | AUC 0.28 / g −0.6 |
| C2 | Departure declines within declining trees | Theil–Sen trend of GNDVI departure, SuperDove only | AUC 0.32 (SuperDove) |
| C3 | Thin crowns track their background: higher crown-on-ring slope | coupling β on anomalies | AUC 0.73 / g +0.8 |
| C4 | Declining crowns are spectrally unstable | residual SD of crown or centre-pixel GNDVI | AUC 0.74 |
| C5 | Affected trees stand on backgrounds that dry harder (site exposure) | ring NDVI stress gap | AUC 0.38 |

**Pre-registering these on a new sample** (the rural paddock tiles, or all 80,989 crowns with the
continuous `loss_composite` as the response) would convert this pass into a test.

## 7. Limitations (each applies to every result above)

- **Sample purity is 77%** (one rater, the pipeline agent). John's chip review found "a few
  errors"; those trees should be re-scored.
- **Imagery ends Feb 2024** for 58 of the 83 paired affected trees. The last year of decline
  before the Feb 2025 LiDAR flight is unseen for most of them.
- **The crown footprint is the union of the 2020 and 2025 canopy.** Where canopy was lost, later
  scenes see ground inside the footprint. That is the dieback being observed, not an artefact,
  but it makes the crown and LiDAR metrics partly the same geometry.
- **The 2020 sensor change (Dove-R)** limits across-year trends.
- **413 correlated features and 12 clusterings** were examined, so every pattern here is
  exploratory.

## 8. Next steps not done in this pass

1. Re-score the purity-flagged trees with John's chip ratings.
2. Extend PlanetScope through Feb 2025 (BELC, WODN, MJRA), so that spectral change and LiDAR change
   cover the same window.
3. Add the 2015 LiDAR foliage metrics, to separate "already thin in 2020" from "declining".
4. Scale the extractor to all 80,989 re-segmented crowns (a full-scene pass, same ring rule) and
   use the continuous `loss_composite` as the response.
5. Add site covariates (TWI, aspect, soil) for C5.
6. Try DTW or shape-based clustering on the coupling residuals, and a per-scene (not monthly)
   analysis around the stress months.
