# Research Plan — Shelterbelt species prediction (direction set by the user, 2026-09-26 11:20 AEST)

**This file outranks `BRIEF.md` and every earlier framing in `output/`.** It replaces the
"label prevalence is the binding constraint" direction proposed by the overnight reviewer,
which the user has explicitly rejected.

## Goals, in the user's words
1. **Do not focus on a lack of data.** A shortage of labels is a task to be solved, not a finding to be reported.
2. **If labels are short, create more good labels.**
3. **When there are enough good labels, train a model.**
4. Deliver the original product: a species-group label for every patch in
   `/g/data/xe2/cb8590/shelterbelt_outputs`, with precision / recall / accuracy / F1, confusion
   matrices, and QGIS-ready PNG + GeoTIFF examples.

## What this changes
- **Dropped**: the "object-stratified random sampling cannot power the evaluation" claim; the
  "width threshold" claim as a headline; any framing whose result is a limitation.
- **Kept**: pre-registered honesty (thresholds are not relaxed after the fact; deviations are logged),
  spatially blocked validation, provenance-stratified metrics, conformal abstention for genuine unknowns.
- **New centre of gravity**: a multi-source open-label engine, then a trained classifier, then the product.

## Label sources (measured, 2026-09-26)
| Source | What it gives | Patches labelled | Status |
|---|---|---|---|
| ABARES plantations 2020-21 (softwood) | pine | 2,570 region + 1,590 pilot | in hand |
| NSW SVTM Extant PCT | broadleaf (eucalypt communities), other communities | 12,863 pilot; region query running | in progress |
| **ACT LiDAR crowns, single-species** (`ACTGOV_Mature_Trees_2020_sppID_singles.gpkg`) | **species-level**: pine / eucalypt / other-exotic / acacia | **4,282** patches at ≥2 crowns & ≥80 % purity (2,631 eucalypt, 1,523 other-exotic, 126 pine, 2 acacia) | **newly added** |
| **ACT tree register** (`ACTGOV_Tree_Assets.gpkg`, 553k points in region) | genus | **5,210** patches at ≥2 points & ≥80 % purity (3,132 eucalypt, 1,944 other-exotic, 133 pine) | **newly added** |
| **Targeted VLM overhead chips** (Esri Wayback 0.24–0.49 m) | pine / broadleaf / other, with confidence | 241 done (random draw); campaign to extend, prevalence-aware | expanding |
| **Mapillary street-level + VLM** (token supplied by user 2026-09-26) | roadside genus | 30,016 `Trees next to Roads` patches are candidates | newly possible |
| ALA / GBIF occurrences | sparse genus points | ~17 in pilot boxes | negligible, deprioritised |

**Why the ACT sources were missed overnight**: the two pilot boxes were chosen in NSW, so the ACT
datasets were ruled out as "out of scope". The *deployment region* contains Canberra, so they were
always in scope. This was my error and it cost the run its best label source.

## Class scheme
`pine` / `eucalypt` / `other-exotic` / `acacia-or-mixed` (trained only if enough labels materialise;
otherwise emitted as `broadleaf-unresolved`) / `other-unknown` (conformal abstention).
The ACT crowns supply real **other-exotic** negatives (Quercus, Fraxinus, Ulmus, Populus, Platanus,
Casuarina), which the overnight model never saw — a direct cause of its failure below.

## Known defect to fix (do not ship the current layer)
The first deployed layer called **106,834 of 199,039 patches (54 %) pine**, including 90 % of
`Patch Core` and 59 % of `Trees in Gullies`. Cause: trained class-balanced on an 11 %-pine pool whose
negatives were *only* SVTM-mapped eucalypt woodland, then thresholded at 0.5 over a region where true
pine is a few per cent and most patches are paddock trees unlike anything in training. Fix = this plan:
region-native labels, real other-exotic negatives, natural prevalence, threshold/calibration set on a
held-out gold set.

## Plan
1. **Label engine**: merge ABARES + SVTM(region) + ACT crowns + ACT register into one provenance-coded
   table with per-source confidence; measure each source against gold.
2. **Grow the gold set**: prevalence-aware targeted chip campaign (over-sample likely-pine and narrow
   patches) + Mapillary roadside chips, to reach ≥ 60 gold patches and ≥ 15 pine per width bin —
   the target the random draw missed. Selection frame recorded; gold never used for training.
3. **Train**: multi-class, natural prevalence, spatially blocked 5 km CV, provenance-weighted.
4. **Evaluate**: held-out gold; confusion matrices with n and n_pine in every cell; per width bin,
   per category, per provenance.
5. **Deploy**: every patch in the region (then all 148 national tiles if it holds up), with confidence
   band and conformal abstention; GeoPackage + GeoTIFF + PNG + failure gallery.

## Success condition
A trained model whose accuracy is credible on an independent gold set, and a species layer for every
patch that a reviewer — and the user — would believe.
