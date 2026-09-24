# Prompt 7 — PILOT RUNBOOK: do crown time series predict continuous LiDAR canopy change across all crowns?

**Status: GO given by John, 2026-09-24 ~12:05 ("another hour or two"). Pilot, hypothesis-refining.**

Follows prompt6, where crown-minus-background ("departure") metrics separated 86 LiDAR-affected
from 500 healthy stand-alone eucalypts (mean NDVI departure AUC 0.28, coupling AUC 0.73). The
difference here is that the **response is continuous** and the population is **every crown** in
the prompt5 re-segmented database: 80,989 crowns on 247 1 km tiles inside the PlanetScope
footprints.

## A. Question

Across all crowns, is continuous 2020 → 2025 LiDAR canopy change linearly related to the
time-series metrics prompt6 flagged? Which metrics carry the most, after size, site and tile are
controlled? Does the relationship hold outside the extreme-group design, and within eucalypts?

## B. Responses (prompt5 database, `output/euc_sample/euc_canopy.parquet`)

| Response | Meaning | Direction |
|---|---|---|
| `loss_composite` | peer-referenced foliage-loss composite (LAIe, upper-profile share, voxel loss; z vs 1 km tile peers) | lower = more loss |
| `rel_laie_ratio` | effective-LAI 2025/2020 ratio relative to tile peers | lower = more loss |
| `d_p95` | apex-height change, m | lower = height lost |

Each response is winsorised at the 0.5 and 99.5 percentiles, then standardised.

## C. Predictors (fixed from prompt6 before this data was seen)

- **C1:** mean departure (NDVI, GNDVI, NDRE).
- **C2:** GNDVI departure trend (all sensors, and SuperDove from Jul 2021).
- **C3:** crown-on-ring coupling β (GNDVI anomalies; NDVI).
- **C4:** crown and centre-pixel GNDVI instability.
- **Also:** crown NDVI amplitude, departure in stress months, departure stress gap.
- **C5:** ring stress gap.
- **Controls:** crown NDVI mean with no background, and ring NDVI mean (site).
- **Stress months:** the prompt6 set, held fixed.

## D. Extraction — `src/treespec/p7_extract.py`, PBS `jobs/p7_extract.pbs`

- **Grid.** All 12 orders share one 3 m UTM lattice, so masks are built **once per tile** (tile +
  30 m) and every scene is read as **one window per tile**, offset by its v2 co-registration shift.
  2,123 unique scenes.
- **Donut rule.** Same as prompt6: 1 < d ≤ 3 px; nearest canopy must be this crown; pixels near
  other canopy excluded; other canopy from the 0.5 m 2020/2025 CHMs.
- **QC and features.** Scene QC, indices, monthly medians and the per-crown features all come from
  `p6_analyse`, so the definitions match prompt6 exactly.
- **Jobs.** 50 jobs × 5 tiles, about 3 min per tile.

**Coverage rule.** Departure needs a background. A crown whose ring has fewer than 5 clear pixels
in a scene yields no departure for that scene. Crowns in closed canopy therefore get no series.
This is a property of the metric, not a data hole. **Coverage is reported by subset, and the
analysed population is described as "crowns with open background".**

## E. Models — `src/treespec/p7_analyse.py`

1. **QA.**
   - Keep: present in 2025.
   - Drop: hard surface; truncated at a tile edge; fewer than 100 clear scenes.
2. **Single-predictor models.** For each subset × response × predictor, OLS:
   `y ~ x + log(area) + p95_2020 + ring_canopy_frac_2020 + |Δscan| + merged + multi_tree + tile FE`,
   with SEs clustered by tile. Report the standardised β with 95% CI, the partial R² over the
   covariate model, the raw r, and Benjamini–Hochberg q across all fits.
   - Sensitivity: the same models without tile fixed effects.
3. **Joint model.** All predictors plus covariates, tile-demeaned. 5-fold CV grouped by tile,
   linear and boosted. Report within-tile CV R² against covariates only.
4. **Subsets.**
   - ALL;
   - EUC-likely: register Eucalyptus, or mapped community dominant Eucalyptus;
   - STAND-ALONE: alone, large, not merged, not multi-tree;
   - EUC stand-alone.
5. **Figures.**
   - response distributions;
   - coefficient forest plot (responses × subsets);
   - partial-R² heat table;
   - binned response vs the strongest predictors (shape);
   - joint CV R².

## F. Report — `output/euc_continuous_ts/PILOT_REPORT.md` (mirrored to `prompts/prompt7_PILOT_REPORT.md`)

1. Coverage and QA.
2. Which metrics predict which response, how strongly, and in which subsets.
3. Whether the relationship is linear or concentrated in the tail.
4. How much within-tile variance the time series explain jointly.
5. Verdict with odds.
6. Limitations, flagged wherever they apply.
7. Next steps.

**Never.** Change the predictor list after seeing results, or drop crowns on spectral grounds.
