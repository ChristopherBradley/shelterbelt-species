# prompt5 — Results: a LiDAR-defined sample of declining and healthy eucalypts

*Methods: `METHODS.md` (cited as M§). Protocol and amendments:
`prompts/PROTOCOL_EUC_SAMPLE.md`. Every number below carries its key in
`results_numbers.json` as [N:key]. That file is written by `scripts/p5_numbers.py`, which reads
only the files named in its docstring. **No PlanetScope value was read, summarised or
plotted.***

**Limits that apply wherever these results appear:**
- **One rater.** The blind ratings come from the pipeline agent, which also wrote the rules and
  knew each iteration's design (M§7.3).
- **Genus.** 27% of affected and 37% of healthy trees are pool P, genus unverified
  [N:genus_unverified_share].
- **Species** names are vegetation-community priors, not identifications.
- **Species prediction** was not run (M§10).
- **"Inside the footprints"** means inside the bounding boxes of the PlanetScope all-crown
  rasters (M§2).

---

## Summary

**The sample is 86 affected and 500 healthy large, stand-alone trees, taken to be
eucalypts.** Genus is by register, by community prior, or unverified (pool P).
- **Affected:** an LAIₑ ratio (2025/2020) of ≤ 0.75 relative to tile peers, with at least two
  of three LiDAR loss measures in the peers' lower tail. The flights were April–May 2020 and
  February 2025.
- **Healthy:** no loss measure below −0.75 robust SD of the peer spread. 97 are tagged
  excellent.
- **Pairing:** 241 healthy trees are matched in size to an affected tree in the same 1 km
  block, and 259 are spread across other blocks [N:sample].

**Against the targets:**
- **The healthy target is met.**
- **The affected target (~500) is not.** 90 crowns meet the affected rule after QA and scope
  [N:affected_rule_attrition_final]. Of the 4 not selected, 2 are reserves whose block has no
  healthy tree, and 2 were lost to the 30 m spacing rule (`sample_design.json`,
  `affected_not_selected`).
- **Purity misses its 80% target.** Rated blind, **77% (95% CI 66–85%)** of fresh
  affected-rule crowns show thinning, dieback or death [N:review.pooled_2_3_affected]. The main
  contaminant is limb loss (14%).

| Target (runbook / protocol) | Achieved | Status |
|---|---|---|
| ~500 affected | **86** (+2 reserves) | **not met.** 4.1% of QA-eligible crowns meet the rule [N:base_rate_affected_rule], and too few large stand-alone trees lie inside the footprints (R6) |
| ≥ 500 healthy or excellent | **500** (97 excellent) | met |
| Affected purity ≥ 80%, blind | **76.7%** out of sample (73 crowns); 80.0% excluding "cannot tell" | **not met**; recorded in `output/CONTRACT_VIOLATION.md` |
| Size matching (SMD < 0.1) | pooled over the paired set: p95₂₀₂₀ −0.09, area −0.08 (`sample_design.json`) | met on the pooled paired set, which is not a within-block test. Unpaired healthy are larger (area SMD −0.22) |
| Healthy per affected in each block, 1:1 to 1:3 | block ratio min 1.0, median 3.0, max 3.0. 2 affected trees have no partner of their own; their blocks have healthy trees paired with the block's other affected tree(s) | met at block level |
| ≤ 5% of either treatment per block | affected ≤ 4 of 86 (4.7%); healthy ≤ 12 of 500 | met |
| ≥ 30 m between selected crowns | enforced | met |
| Ideally *E. mannifera*, else *blakelyi / melliodora* | affected: no *mannifera*; mostly *blakelyi* or *melliodora* communities | *mannifera* **not met** (R5) |
| Species predicted with the best model | — | **not run** (M§10) |
| Chips per candidate, one folder per treatment, contact sheets | 588 chips, 2 folders, 12 sheets | met |
| Every processed crown in a geopackage | 80,989 crowns, 190+ columns [N:db_crowns] | met |

---

## R1. Large stand-alone trees inside the PlanetScope footprints are too few (M§5c)

Census of large (≥ 12 m, ≥ 100 m²), stand-alone (no canopy within 3 m in either epoch),
single-apex trees of any genus, from the 1 m CHM products [N:census_ps, census_act]:

| Where | Tiles (all readable) | Trees | Detail |
|---|---:|---:|---|
| Inside the footprints | 538 | **5,042** | median 8 per tile; 231 tiles hold ≥ 10 |
| All ACT tiles with both LiDAR epochs | 3,376 | **18,520** | |
| Outside the footprints | | **13,478 (73%)** | 169 tiles hold ≥ 20 each, 543 hold ≥ 10 |

**This limit comes from coverage, not from the trees.** The PlanetScope orders cover the
urban districts and their fringes, and most paddock trees lie beyond them (R6).

## R2. Measuring canopy change on single crowns (M§4–M§5d, M§7.1–7.2)

- **Segmentation.** The ACT 2020 crown polygons fail in woodland: 95.1% of large woodland
  crowns failed the segmentation check on the tier-1 polygon pass (M§5a). Crowns were
  re-segmented as connected canopy patches of the density-matched 0.5 m vegetation CHM, over
  the union of the 2020 and 2025 patches (M§5b).
- **Database.** `euc_canopy.gpkg`, layer `crowns`, holds 80,989 crowns ≥ 8 m on 247 tiles. There
  are 2,814 candidates (`candidate_attrition.csv`):
  - W 1,737 (eucalypt community);
  - P 1,018 (genus unverified);
  - U 59 (register eucalypts).
- **View geometry confounds the LAIₑ and voxel measures** [N:scan_angle_check]. Spearman ρ with
  Δ|scan angle| is **−0.49** for ΔLAIₑ z and **+0.41** for voxel-loss z (n = 6,089 provisional
  candidates). Both were residualised within tile (M§5d). Upper-crown share (ρ −0.10, n =
  6,044) was not.
- **Split-half σ is far smaller than the spread of change among crowns.**
  - The median split-half σ of ΔLAIₑ is 0.0145 [N:split_half_sigma_median]. The candidates'
    ΔLAIₑ runs from −0.17 to +0.35 (IQR; `dist_quantiles_iter1.csv`).
  - That spread mixes real change with error between flights, so it does not measure flight
    noise. But z against split-half σ ran from about −90 to +60, which is not usable as a
    threshold scale.
  - Metrics were therefore restated relative to tile peers, as robust z (M§5d). **rz is a spread
    among peers, not a noise estimate.**
- **One main loss axis.** PC1 carries 57.7% of the five loss z's, with near-equal loadings on
  LAIₑ, cover, upper-crown share and voxel loss (`dist_pca_iter1.csv`).
- **The relative LAIₑ ratio** has a 5th percentile of 0.53 and a median of 0.99
  (`dist_quantiles_iter1.csv`).

![distribution](../output/euc_sample/figures/fig_p5_dist_iter1.png)

## R3. The affected rule, and how pure it is (M§7.3–7.4)

![purity](../output/euc_sample/figures/fig_p5_purity.png)

**Iteration 1: half of the raw loss tail is dieback** [N:review.iter1_loss_tail,
iter1_by_stratum]. The bottom 5% of the loss composite was 52% thinning, dieback or dead
(26/50; CI 39–65%). Of the rest:
- 15 were removals or building;
- 4 were storm limb losses;
- 2 were pruned;
- 3 could not be judged.

The middle of the distribution was 76% fine and the gain tail 90% fine. Amendment 6 added four
QA rules, tuned on these same crowns:
- the tree still standing;
- ≥ 50 m from buildings;
- a single-crown shape;
- a relative-foliage requirement.

**Out of sample** (iterations 2 and 3: 73 affected-rule crowns never seen before)
[N:review.pooled_2_3_affected_shares]:

| Rating | Share |
|---|---:|
| **Thinning / dieback** | **49%** |
| **Dead / stag** | **27%** |
| Storm limb loss | 14% |
| Cannot tell | 4% |
| Fine | 3% |
| Segmentation error | 1% |
| Removed | 1% |

- **Purity is 76.7% (65.8–84.9%), or 80.0% (69.2–87.7%) excluding "cannot tell".**
  - Iteration 2 alone: 30/40, 75% (59.8–85.8%).
  - Iteration 3 alone: 26/33, 79% (62.3–89.3%).
- **Healthy-rule crowns: 80.0% fine (66.2–89.1%)** [N:review.pooled_2_3_healthy_fine]. The rest
  are 4 segmentation errors, 3 chronically thin crowns (sparse but not losing), 1 limb loss
  and 1 cannot tell.
- **These intervals are narrower than the truth.** They leave out rater variance, and they
  treat iteration 3, which was every remaining affected-rule crown, as a random sample.
- **Two separating rules were tried and rejected** (Amendment 7):
  - A sector-concentration metric removed 4 of 9 limb losses only by also removing 9 of 56
    dieback crowns [N:rejected_sector_rule].
  - The 2020 LAIₑ state did not separate chronically thin crowns from fine ones: median z
    0.00 vs −0.01 [N:rejected_state_rule].

## R4. The selected sample (M§8; `sample.gpkg`, `sample.csv`, `sample_design.json`)

![funnel](../output/euc_sample/figures/fig_p5_funnel.png)

Medians are from [N:medians].

| | Affected | Healthy, paired | Healthy, unpaired |
|---|---:|---:|---:|
| Trees | **86** (+2 reserves) | 241 | 259 |
| Excellent (top 20% of gain) | — | 97 across both healthy groups | |
| Median loss composite (rz) | −2.33 | +0.47 | +0.40 |
| Median relative LAIₑ ratio | 0.50 | 1.07 | 1.09 |
| Median Δp95 (m) | −0.56 | +0.36 | +0.46 |
| Median p95₂₀₂₀ (m) | 14.2 | 14.8 | 13.9 |
| Median footprint (m²) | 165 | 178 | 194 |
| Pool W / P / U | 63 / 23 / 0 | 312 / 184 / 4 across both healthy groups | |

![metrics](../output/euc_sample/figures/fig_p5_treatment_metrics.png)

**The groups differ most in relative LAIₑ and start at similar sizes.**
- Affected crowns' median relative LAIₑ ratio is 0.50, against about 1.08 in healthy.
- Height change also differs, but by about 1 m in the median: −0.56 m against +0.36 to
  +0.46 m. Most affected crowns kept most of their height.
- 2020 height and footprint are similar (pooled paired SMDs −0.09 and −0.08).
- **The ratio overstates foliage loss:** LAIₑ includes wood, it picks up lateral crown shrinkage,
  and the ratio was not scan-corrected (M§5d).

**Visual census of the 86 affected trees** [N:visual_affected, visual_affected_by_iteration]:

| Visual rating | Trees |
|---|---:|
| Thinning / dieback | 46 |
| Dead / stag | 24 |
| Storm limb loss | 10 |
| Removed | 1 |
| Cannot tell | 3 |
| Visually fine | 2 |

- **70 are confirmed (81%)**, but that census mixes in-sample and out-of-sample crowns:
  - 20 of the 86 were first rated in iteration 1, whose ratings tuned the rules (17 confirmed);
  - among the 66 first rated in iterations 2 and 3, 53 are confirmed (80%).
- These ratings are **flags, not filters** (Amendment 7).

**Flags for sensitivity analyses** (Amendment 9; none is a filter):
- **|Δscan| > 10°:** 22 affected and 153 healthy trees [N:dscan_gt10]. Excluding them leaves
  64 affected and 347 healthy. This is the count Amendment 4 step 3 asked for, reported late.
- **Grassy context:** 44 of 63 affected W trees and 220 of 312 healthy W trees are in grassy
  structure [N:grassy_context]. The rest are stand-alone trees in eucalypt forest communities.
- **Within 50 m of a tile edge,** where the building-distance and clearance tests cannot see
  the next tile: 8 affected and 73 healthy [N:near_tile_edge_50m].

## R5. Where the sample is, and what species it holds

![map](../output/euc_sample/figures/fig_p5_design_map.png)

**Location.** 57 blocks hold affected trees, and 171 blocks hold selected trees. The affected
trees fall in:

| Order region | Affected trees |
|---|---:|
| WODN | 38 |
| BELC | 25 |
| MJRA | 23 |
| ARBO | 3 |

A crown can lie in two footprint boxes. **83 of the 86 affected trees are not in ARBO**, so
their imagery ends in February 2024 [N:not_in_ARBO].

**Species priors of the 86 affected trees** (first-named species of the mapped community, not an
identification) [N:species_prior_top_affected]:

| Community prior | Trees |
|---|---:|
| *E. blakelyi* | 24 |
| *E. melliodora* | 16 |
| *E. polyanthemos* | 8 |
| *E. rossii* | 6 |
| *E. bridgesiana* | 3 |
| *E. macrorhyncha* | 3 |
| *Eucalyptus* spp. | 3 |
| Pool P, unmapped | 23 |

The first seven rows sum to 63, the W pool. Healthy trees are in similar proportions.

**No affected tree is a register *E. mannifera*.**
- Register eucalypts (pool U) are mostly urban, and nearly all fail "stand-alone" or "≥ 50 m
  from buildings".
- Only 4 healthy U trees remain: 3 *E. mannifera* and 1 *E. polyanthemos*
  [N:register_species_healthy].

**Genus scope (Amendment 8).** 21 QA-eligible pool P crowns lay in mapped *Casuarina*, *Pinus*,
*Salix* or *Populus* stands and were excluded [N:qa_attrition]. 23 affected and 184 healthy P
trees remain genus-unverified. The 98.3% eucalypt rate behind the W prior was measured only on
grassy polygons in the 21 tier-1 tiles (M§6).

## R6. Why the affected count stops near 90

**Attrition** (`candidate_attrition.csv`, [N:qa_attrition]):

| Step | Crowns |
|---|---:|
| Crowns in the database | 80,989 |
| Large | 44,320 |
| + stand-alone | 6,650 |
| + not excluded | 3,063 |
| + in an eucalypt pool | 2,814 |
| + QA and scope | 2,178 |
| **Meet the affected rule** | **90 (4.1%)** |

**The 4.1% is a prevalence relative to tile peers.**
- It is set partly by the thresholds, and it cannot see a decline that hits a whole tile.
- It is of the same order as the 7–9% per decade that Battison et al. (2024) found for severe
  decline of large eucalypts. Their criterion is different, so this is a scale comparison, not
  a validation.

**Loosening thresholds reaches 500 only if both agreement requirements go**
[N:threshold_table_final]. Counts on the same 2,178 crowns:

| Threshold | Full rule | No relative-foliage requirement | No two-family requirement | Loss composite alone |
|---:|---:|---:|---:|---:|
| −0.5 | 97 | 118 | 224 | 412 |
| −0.75 | 96 | 116 | 183 | 290 |
| **−1.0 (the rule)** | **90** | 110 | 141 | 203 |
| −1.5 | 76 | 91 | 89 | 112 |

The two-family requirement asks that two independent measures agree. That purity would fall
as rules are dropped is a prediction; it was not measured.

**More trees are the only route to 500** [N:rural_scaling]:
- **Rate on the processed tiles:** 90 affected-eligible per 3,681 census trees on the 247
  processed tiles, i.e. 0.024 per census tree.
- **Applied outside the footprints:**
  - the 10,107 census trees on the 543 outside tiles holding ≥ 10 would give **≈ 250 more**
    (≈ 340 in all);
  - all 13,478 outside trees would give ≈ 330 more (≈ 420 in all).
- **These assume** the same exclusion, pool and dieback rates outside, which is untested.
