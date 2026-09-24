# Pilot: do crown time series track continuous LiDAR canopy change across ~80,000 crowns?

*prompt7 pilot, run 2026-09-24 12:05–13:30 under `prompts/prompt7_RUNBOOK.md`.*
*Code: `src/treespec/p7_extract.py`, `p7_analyse.py`. Figures in `figures/`, tables in `tables/`,
numbers in `numbers.json`.*

---

## Summary

The prompt6 result **generalises from an extreme-group sample to a continuous response over all
crowns with open ground around them.** The time series add about **10 points of within-tile
cross-validated R²** to size and site covariates. For the foliage-loss composite that is
0.06–0.07 → 0.16–0.19; for the relative LAIe ratio, 0.12–0.16 → 0.22–0.27.

**The information is in the dynamics, not the level.** The strongest predictors are:

- how a crown's departure from its background **trends** over time;
- how **unstable** its greenness is;
- how closely it **tracks its background** (coupling);
- whether it **holds its departure in stress months** (the stress gap).

The mean level of departure, the prompt6 headline, is weak here (β ≈ 0.07 SD).

**Effects are largest for stand-alone eucalypts:** coupling β = −0.36 SD, 8.8% of within-tile
variance for that single metric.

**Verdicts:**

- **The association is real** (not a site, size, location or sensor artefact): **GO, 80/20.**
- **The metrics detect change as it happens:** supported.
- **They forecast change before it happens:** **undetermined**. Every predictor overlaps the
  response period in time; this is the main open question (§6).

## 1. Data and coverage

| | Crowns |
|---|---:|
| prompt5 re-segmented database (247 1 km tiles, all inside PlanetScope footprints) | 80,989 |
| With an open-background series (≥ 100 clear scenes, each with ≥ 5 clear ring pixels) | 42,134 (52%) |
| After QA: present 2025, no hard surface, not truncated at a tile edge — **ALL** | **36,436** |
| of which **EUC-likely** (register *Eucalyptus*, or mapped community dominant *Eucalyptus*) | 17,731 |
| **STAND-ALONE** (alone, large, not merged, not multi-tree) | 2,676 |
| **EUC stand-alone** | 1,657 |

**Extraction.** All 12 orders share one 3 m lattice, so masks were built once per tile and each of
the 2,123 unique scenes was read once per tile. 50 PBS jobs, about 3 min per tile. The donut rule,
co-registration shifts, QC and feature definitions are identical to prompt6.

**Coverage is a property of the metric, not a data hole.** Departure needs open ground around the
crown. **48% of crowns sit in closed canopy** and have no usable ring. Coverage is 80% for
stand-alone trees and 47% for the rest. The crowns without a series lost slightly less foliage:
median loss composite 0.21 against 0.15. **Every result below describes crowns with open
background, not the whole canopy.**

## 2. Responses (`fig1_responses.png`)

All three are 2020 → 2025, from the prompt5 LiDAR database. **Lower means more loss.**

- `loss_composite`: foliage loss relative to 1 km tile peers.
- `rel_laie_ratio`: LAIe 2025/2020 ratio relative to tile peers.
- `d_p95`: apex-height change.

Each is winsorised at 0.5/99.5% and standardised, so β is the change in response, in SD, per SD
of the predictor.

**How they are calculated.** Full formulas are in `prompts/prompt5_METHODS.md` §5d (code:
`p5_canopy`, `p5_db.main_seg`, `p5_robust`). The footprint is each crown's re-segmented 2020 ∪ 2025
canopy patch; both point clouds are thinned to equal pulse density; canopy = height > 2 m on a
0.5 m grid.

- **LAIₑ** = −ln(max(gap, 0.01)), where gap is the first-return gap fraction.
  r_laie = LAIₑ₂₀₂₅ / LAIₑ₂₀₂₀, defined where LAIₑ₂₀₂₀ > 0.05.
- **`rel_laie_ratio`** = r_laie ÷ the tile median r_laie over the peer set.
  - Peer set: crowns on the same 1 km tile with p95₂₀₂₀ ≥ 8 m and ≥ 200 canopy returns in 2020,
    all genera.
  - 1.0 = kept pace with tile peers; 0.5 = lost half its foliage relative to them.
- **`loss_composite`** = mean(rz_laie, rz_upper_share, rz_vox_loss), over three change families:
  ΔLAIₑ, Δ upper-canopy return share, and voxel loss (share of 2020 occupied 1 m voxels empty in
  2025). Each family is standardised in three steps:
  1. **Split-half z:** (Δ − tile median Δ) / σ, where σ is the robust spread of the difference
     between the two pulse split-halves. The sign is set so that loss is negative.
  2. **Scan angle:** where |ρ(z, Δscan)| ≥ 0.10, the dependence on scan-angle change is removed by
     within-tile OLS.
  3. **Peer-relative rz:** re-standardised by the tile median and MAD among all large crowns on
     the tile.
- **`d_p95`** = p95 return height 2025 − 2020, in metres.

## 3. Single-predictor models (`fig2_coefficients.png`, `fig3_partial_r2.png`, `tables/single_predictor_models.csv`)

**Model:** response ~ predictor + log crown area + 2020 height + ring canopy fraction + |Δ scan
angle| + merged + multi-tree + **1 km tile fixed effects**, with SEs clustered by tile. Partial R²
is the gain over the covariate model. Nearly every fit has q < 0.001, so read the **effect sizes**.

**Foliage-loss composite, ALL crowns** (n ≈ 36,100):

| Predictor (prompt6 label) | β (95% CI) | Partial R² |
|---|---|---:|
| C4 centre-pixel GNDVI instability | **−0.27** (−0.31, −0.24) | 4.3% |
| C2 GNDVI departure trend | **+0.21** (+0.19, +0.23) | 4.0% |
| C4 crown GNDVI instability | −0.27 (−0.30, −0.23) | 3.3% |
| NDVI departure stress gap | **+0.18** (+0.16, +0.19) | 2.5% |
| C2 GNDVI departure trend, SuperDove only | +0.17 (+0.15, +0.19) | 2.4% |
| NDVI departure in stress months | +0.16 (+0.14, +0.18) | 1.8% |
| C3 coupling β, GNDVI anomalies | −0.14 (−0.16, −0.11) | 1.6% |
| control: crown NDVI mean (no background) | +0.13 | 0.9% |
| C1 departure mean (NDVI / GNDVI / NDRE) | +0.07 | 0.4% each |
| control: ring NDVI mean (site) | +0.05 | 0.1% |
| C5 ring NDVI stress gap (site) | +0.05 | 0.1% |

**By subset, loss composite: the best single metric and its partial R²:**

| Subset | Best metric | β | Partial R² |
|---|---|---:|---:|
| ALL | centre-pixel GNDVI instability | −0.27 | 4.3% |
| EUC-likely | centre-pixel GNDVI instability | −0.32 | 5.0% |
| STAND-ALONE | GNDVI departure trend | +0.30 | 7.4% |
| **EUC stand-alone** | **coupling β, GNDVI anomalies** | **−0.36** | **8.8%** |

**Relative LAIe ratio** behaves the same way: the trend gives β +0.22 and partial R² 4.6%, and
instability gives β −0.23.

**Apex-height change** responds most to instability (β −0.20). Unusually, it also responds to the
crown-only NDVI mean (β +0.20): **greener crowns gained more height**, which a foliage-loss
response does not show.

**Without tile fixed effects** the effects are similar or slightly smaller: trend +0.20, instability
−0.17 (`tables/single_predictor_noFE.csv`). The associations are not a between-tile pattern.

**Reading the signs.** Canopy loss comes with:

- departure **falling over time** (trend);
- **erratic** greenness (instability);
- **closer tracking** of the background (coupling);
- a departure that **shrinks, not grows, in stress months** (stress gap).

The last point is John's stress hypothesis in continuous form. In prompt6's 86-vs-500 contrast it
was weak (AUC 0.43). Here, across about 36,000 crowns, it is clear: β +0.18, and +0.22 in
stand-alone eucalypts.

## 4. Shape of the relationships (`fig4_binned.png`)

Raw medians across ventiles of each predictor:

- **The departure trend and the stress gap are roughly linear across their whole range.**
- **Instability is a tail effect.** Canopy change is flat over the lower two-thirds of instability,
  then falls steeply in the top ~5 ventiles. That suits it as a **flag for the worst trees**, not as
  a linear predictor.

## 5. Joint prediction (`fig5_cv_r2.png`, `tables/joint_cv_r2.csv`)

Setup: all 15 predictors plus covariates, tile-demeaned, **5-fold CV grouped by tile**. The table
shows within-tile CV R², linear / boosted.

| Response | Subset | Covariates only | + time series |
|---|---|---|---|
| Loss composite | ALL | 0.06 / 0.07 | **0.16 / 0.19** |
| | EUC-likely | 0.06 / 0.07 | 0.16 / 0.18 |
| | STAND-ALONE | 0.04 / −0.01 | 0.16 / 0.18 |
| Relative LAIe ratio | ALL | 0.12 / 0.16 | **0.22 / 0.27** |
| | EUC-likely | 0.13 / 0.17 | 0.22 / 0.26 |
| Δ apex height | ALL | 0.06 / 0.07 | 0.13 / 0.14 |

**The time series add about 0.10 of within-tile R²,** the same in eucalypts as in all crowns. That is
modest per tree: 80%+ of individual variation in LiDAR change stays unexplained. Part of it is
LiDAR response noise (per-tree reliability of LAIe change ≥ 0.40 over 5 years), which caps any
achievable R².

## 6. Interpretation and limitations

1. **Detection, not yet early warning.** The trend, instability, coupling and stress-gap metrics are
   computed over 2020–2024, the same period as the LiDAR change. A crown that is losing foliage will
   mechanically show a falling departure and noisier greenness. This pilot shows the **crown series
   track canopy change as it happens**. **Whether they anticipate it is untested.** The test fits
   the same models with predictors from 2020–2022 only.
2. **Shared footprint.** The crown polygon is the union of the 2020 and 2025 canopy, so spectral and
   LiDAR metrics measure the same patch. The instruments are independent; the geometry is not.
3. **Open-background crowns only** (52% of crowns). Closed-canopy crowns need another reference,
   such as crown-only features or a neighbourhood reference.
4. **Genus is a prior, not an identification.** "EUC-likely" rests mostly on the mapped vegetation
   community (§ prompt5). The EUC-likely results match ALL, so label noise does not drive them.
5. **The 2020 sensor change (Dove-R)** affects trends. The SuperDove-only trend holds (β +0.17 against
   +0.21).
6. **Stress months** were fixed from prompt6, not re-derived.
7. **Imagery ends Feb 2024** in BELC and WODN, a year before the Feb 2025 LiDAR flight.
8. **Correlated predictors.** Fifteen overlapping metrics were fitted, so read single-predictor
   results as a ranking, not independent confirmations.

## 7. Next steps (in order of value)

1. **Early-warning test:** the same models with predictors from 2020-07 to 2022-06 only, against
   2020 → 2025 change. This is the one test that separates detection from prediction.
2. **Mixed model with genus/species random effects** and the per-crown species prediction
   (prompt6 draft 4b), to see whether the relationships differ among eucalypt species.
3. **Extend imagery through Feb 2025** so both instruments cover the same window.
4. **Closed-canopy crowns:** test crown-only instability and trend there.
5. **Pre-register** coupling, trend, stress gap and instability as the confirmatory set for the rural
   paddock-tree extension.
