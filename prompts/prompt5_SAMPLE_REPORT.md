# prompt5 — Sample report

**Verdict: READY WITH LIMITS.**
- **Odds the sample can support a decisive prompt6 test for a moderate spectral difference
  (≥ ~0.45 SD): 70/30.**
- **Odds it can "definitively reject" any spectral signal: 25/75.** At n = 86 affected and 77%
  purity, a null result bounds the effect below about half a standard deviation. It does not
  rule it out (DISCUSSION §3).

**Written 2026-09-24 ~05:10 by the pipeline agent. No PlanetScope data were read.**

---

## Blocking question for John: the affected group tops out at 86, against a target of ~500

**The shortfall is mostly coverage, not biology.**
- **Only about 90 stand-alone eucalypts inside the PlanetScope footprints meet the affected
  rule.** That is 4.1% of eligible trees over 2020–25. The rate is relative to tile peers
  and set partly by the thresholds.
  - It is of the same order as published severe-decline rates for large eucalypts. The
    criteria differ, so this is a scale comparison, not a validation.
- **73% of the ACT's large stand-alone trees (13,478) lie outside the footprints.** 169 rural
  1 km tiles hold ≥ 20 each.
- **Loosening thresholds reaches 500 only if both agreement requirements are dropped:** that
  two loss measures agree, and that relative foliage fell. Doing that at the loosest threshold
  gives 412 (RESULTS R6).

**Options (pick one):**

| Option | Affected (approx.) | What it takes |
|---|---:|---|
| **A. Order PlanetScope over the rural tiles** (list: census tiles outside the footprints, ≥ 20 stand-alone trees, `$P5_WORK/census_all_act_tiles.csv`) | ≈ 340 in all from the 543 outside tiles holding ≥ 10 stand-alone trees; ≈ 420 if every outside tile is imaged. Both assume the rates hold, which is untested (RESULTS R6) | A new order. The LiDAR, re-segmentation and selection code run as they are, about 60 SU per 250 tiles. |
| **B. Relax "stand-alone"** (3 m clear) to admit woodland-edge trees | more, not estimated | Mixed pixels from the neighbours' crowns. Needs a protocol amendment and re-review. |
| **C. Accept n = 86** and run prompt6 on the paired design | 86 | Powered for moderate effects only. |

**My recommendation: C now, A if prompt6's positive control works.** The positive control is
dead/stag against healthy (24 dead trees in the affected group). If that shows a clear
spectral separation, the extra power of option A becomes worth an order. If even dead crowns
don't separate at 3 m, more affected trees won't rescue the design.

## What is in the sample

**86 affected + 2 reserves; 500 healthy** (241 paired within block + 259 unpaired; 97 tagged
excellent). All are large (≥ 12 m, ≥ 100 m²), stand-alone, ≥ 50 m from buildings, inside a
PlanetScope footprint, and eucalypt by register or community prior, or genus-unverified
(pool P, flagged).

| | Affected | Healthy |
|---|---|---|
| **LiDAR definition** (peer-relative robust z, 2020 → 2025) | loss composite ≤ −1.0, ≥ 2 of 3 loss families ≤ −1.5, relative LAIₑ ratio ≤ 0.75 | all 3 loss families ≥ −0.75 |
| **Median relative LAIₑ ratio** | 0.50 | 1.08 |
| **Median Δp95** | −0.6 m | +0.4 m |
| **Blind visual rating** (one rater) | 46 thinning/dieback, 24 dead/stag, **10 limb loss, 1 removed**, 3 cannot tell, 2 fine | 40 of 45 reviewed are fine |
| **Pool** (genus basis) | W 63 (community prior), **P 23 (unverified)** | W 312, **P 184**, U 4 |

**Where each limit is flagged:**

| Limit | How it shows | Flagged in |
|---|---|---|
| **Purity** | 77% out of sample (CI 66–85%); the 80% target was not met | `output/CONTRACT_VIOLATION.md` |
| **Limb losses** (10) | still in the affected group | tag `LIMB` and `visual_flag = visual_structural` |
| **Genus** | pool P is unverified | `genus_flag = genus_unverified` |
| **Species** | community priors only; the species model was not run | METHODS §10 |
| **Rater** | one rater, the pipeline agent, who also wrote the rules and knew each iteration's design | every purity figure |
| **In-sample confirmations** | 20 of the 86 affected trees were first rated in iteration 1, which tuned the rules. Among the other 66, 80% are confirmed | RESULTS R4 |
| **View geometry** | 22 affected and 153 healthy trees have \|Δscan\| > 10° | `dscan_gt10` |
| **Grassy context** | 19 of 63 affected W trees are in eucalypt forest communities, not grassy ones | `grassy_context` |
| **Tile edge** | 8 affected and 73 healthy trees are within 50 m of a tile edge | `near_tile_edge_50m` |
| **Footprint** | "inside" means inside the bounding boxes of the all-crown rasters | METHODS §2 |

## What to look at first (about 15 minutes)

1. **`chips/contact_affected_rgb2025_p01.png` and `chips/contact_affected_chmdiff_p01.png`:**
   all 88 affected trees (86 + 2 reserves), crownID and tag under each thumbnail.
   - **Tags:**
     - `LIMB` storm limb loss;
     - `RMV` removed;
     - `VF` visually fine;
     - `CT` cannot tell;
     - `RES` reserve.
   - **An untagged tree** was rated thinning/dieback or dead by the blind rater.
2. **`chips/contact_healthy_*_p01–05.png`:** the 500 healthy trees; `EX` = excellent.
3. **Individual chips:** `chips/affected/affected_<crownID>[_TAG].png` and
   `chips/healthy/...`. Each has eight panels: 2023 and 2025 RGB, 2025 CIR, CHM 2020 and 2025,
   CHM change, and two side views.
4. **`figures/fig_p5_purity.png`, `fig_p5_design_map.png` and `fig_p5_treatment_metrics.png`.**

**A human pass over the affected sheet would be the most valuable check:**
- it replaces a single-rater purity estimate with an agreement estimate;
- genus can be checked on the 23 P trees in the same pass.

## Files

| File | What it is |
|---|---|
| `sample.gpkg` / `sample.csv` | The selected trees with every structural column, design fields (`treatment`, `role`, `block`, `pair_of`, `excellent`), visual fields (`visual_rating`, `visual_note`, `visual_flag`, `blind_id`), `genus_flag`, `species_register` and `species_prior` |
| `sample_design.json` | Counts, balance (SMD), caps, pools and regions |
| `euc_canopy.gpkg` (layer `crowns`) / `.parquet` | **All 80,989 processed crowns** with per-epoch and change metrics, candidate flags and sector metrics |
| `chips/` | 588 chips in `affected/` and `healthy/`, 12 contact sheets, and superseded renders kept in `_superseded_*/` |
| `review/iter1–3/`, `review_iter*_{KEY,ratings,table,score}` | The blind QA loop |
| `METHODS.md`, `RESULTS.md`, `DISCUSSION.md` | Re-runnable methods, results, and interpretation against the literature |
| `LITERATURE_BRIEF.md` | 24 verified references |
| `figures/` | Funnel, purity, design map, treatment metrics, distributions, diagnostics |
| `prompts/PROTOCOL_EUC_SAMPLE.md` | Protocol and Amendments 1–8, with commits |

### Runbook §10 outputs that are missing or named differently

| Runbook name | Status |
|---|---|
| `preflight.json` | **Not written.** Checks P1–P6 were run inline at the start of the run; their outcomes are in METHODS §2–§5 |
| `candidates.gpkg` | In `euc_canopy.gpkg` as the flags `candidate` / `candidate_final`, with pool and exclusion columns |
| `genus_pred.parquet` + `GENUS_PREDICTION.md` | `genus_pred.parquet` and `genus_prediction.json`; the write-up is METHODS §6 (the model was not used) |
| `species_pred.parquet` | **Not produced** (METHODS §10) |
| `segmentation_qa.csv` + `fig_p5_segmentation.png` | Segmentation columns (`seg_*`, `n_apex20`, `elongation`, `merged`, `multi_tree_suspect`) in `euc_canopy.gpkg`; figures `diag_segmentation_examples.png` and `diag_reseg_tile.png` |
| `DISTRIBUTIONS.md` | `dist_{quantiles,corr,pca}_iter1.csv`, `fig_p5_dist_iter1.png` and RESULTS R2–R3 |
| `chips/blind_review_sheet.png` | The blind pages are `review/iter1–3/`, with keys kept apart in `review_iter*_KEY.csv` |
