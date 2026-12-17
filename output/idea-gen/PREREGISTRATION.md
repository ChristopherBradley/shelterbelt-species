# PREREGISTRATION — shelterbelt-species pilot (written BEFORE any model was fitted)

**Timestamp**: 2026-09-26 00:08 AEST (T+0.45 h relative to the devil's-advocate review at 23:41).
**Source of criteria**: `output/idea-gen/DEVILS_ADVOCATE_REVIEW.md` §A(iii), §D, §E — adopted verbatim below.
**Rule**: thresholds that turn out unreachable are reported as FAIL, never lowered. Every departure goes in a
DEVIATIONS section of `output/IDEA_REPORT.md` / `output/experiment/EXPERIMENT_RESULT.md`.
No classifier had been trained on any labelled patch when this file was written (verifiable: no files under
`output/idea-gen/pilots/results/` at the timestamp above).

## Population and naming
- Target population: **woody patches in agricultural land** from `barra_trees_s4_ag_noxy_df_4326_2025` (not
  "shelterbelts"; `Linear Patches` are 4.2 %). `category_name` is a stratifier, never the population name.
- Pilot boxes (EPSG:3577): A = 1470060–1490070 / −3938620–−3918610 (Wee Jasper–Tumut; 7,697 patches, pine present);
  B = 1536280–1567810 / −3940870–−3911430 (Murrumbateman–Gundaroo; 14,306 patches, pine ≈ 0).

## Classes
- **Trained scheme: 2 classes — `pine` / `broadleaf`.** Primary metric = binary pine-vs-broadleaf F1 (pine = positive)
  plus balanced accuracy; never a 3-class macro-F1 over a class with n < 30.
- **Emitted scheme: 4 values** — `pine`, `broadleaf` (singleton conformal sets), `broadleaf-unresolved` (broadleaf
  where the acacia question is explicitly unanswered), `other-unknown` (conformal set size ≠ 1 = abstention).
- **Mixed eucalypt–acacia decision rule (reduced Idea 8)**: compute AUC and Jeffries–Matusita between acacia-associated
  patches (ALA *Acacia* ≥ 1 within 30 m, or VLM "acacia present") and pure-eucalypt patches over 12 months × 7 indices
  (NDYI, PSRI-proxy, CIre, NDRE1, NDVI, EVI2, NBR). If max AUC < 0.65 with bootstrap CI excluding 0.75, OR fewer than 30
  confidently-mixed patches exist → mixed class is NOT trained; it survives as `broadleaf-unresolved`; the AUC + CI is
  published in Results as the evidence. Otherwise a 3-class run is added.

## Width bins (fixed at measured quantiles; `skeleton_width` in 10 m px)
- **B1 ≤ 3.0 px, B2 3.0–5.4 px, B3 > 5.4 px.** x-axis validation: `skeleton_width` vs LiDAR-derived crown width
  scatter on LiDAR-covered patches, reported alongside.

## Labels and provenance
- Training pool = weak labels: `ABARES_soft_interior` (pine, conf 0.95), `ABARES_soft_edge` (pine, 0.75),
  `SVTM_eucalypt_PCT` (broadleaf, 0.6), `SVTM_other_PCT` (excluded from binary training), ALA-derived (≤ 0.5).
- **Evaluation set = VLM-gold only** (provenance `gold`): the orchestrating agent interprets Esri Wayback chips
  (release 26334, zoom 19/18/17, 160 m × 160 m). Draw: **stratified random on width bin within box, adjacency to
  ABARES recorded as a covariate and NOT used for selection.** Budget: **200 gold chips (A: 45 per bin = 135;
  B: ≈22 per bin = 65)** + **40 blind calibration chips** (20 `ABARES_soft_interior`, 20 `SVTM_eucalypt_PCT` wide,
  labelled without seeing provenance). Hard cap 240 chips. Weak-labelled patches are barred from the test fold in code.
- Gold entry rule: only chips with interpreter confidence 3 (of 3) enter the gold set; confidence-3 precision against
  the 40 blind calibration chips must be ≥ 0.90, else the gold set is downgraded to "validation-grade only" and all
  gold-based metrics are reported with that caveat.
- Verbatim VLM prompt, chip size, zoom, release and capture source are logged in `output/experiment/EXPERIMENT_LOG.md`.

## Splits
- **Primary: box-A-internal 5 km × 5 km EPSG:3577 GroupKFold** (16 blocks). Precondition: pine-adjacent patches occupy
  ≥ 4 distinct blocks; if < 4, the pine claim is reported as single-site.
- Secondary: pooled A+B 5 km GroupKFold. A→B reported only as a one-way generalisation test for `broadleaf`.
- Bootstrap: 1,000 resamples at block level for headline numbers (300 for exploratory tables).

## Claim 1 (S1 + S4 — one width × feature-block matrix)
- Feature blocks: GEOM (patch metrics), S2-phenology (2024 monthly medians of 10 NBART bands + indices + seasonal
  aggregates), TESSERA-128 (2024, mean / median / centreline-pixel / core-erosion aggregation), GEOM+f (percent-cover
  feature, Idea 1 reduced), combinations. Heads: logistic, 1-hidden-layer MLP (≤ 32 units, α ≥ 1e-2), XGBoost.
- Registration gate: all blocks on the EPSG:3577 10 m grid; **±1 px shift sensitivity**: any bin whose F1 moves > 0.05
  under a 1 px shift is reported as an envelope, not a point estimate.
- Gate g1: Tessera on disk for both boxes by T+2.0 (01:41) else PCA-32 surrogate of the S2 stack, reported as a
  compression ablation, not a GeoFM result.
- **S1 PASS** = (a) ≥ 60 gold patches in every bin with ≥ 15 of the minority class, (b) block-bootstrap 95 % CI
  half-width ≤ 0.08 in every bin, (c) F1(B3) − F1(B1) ≥ 0.10 with non-overlapping CIs. **Publishable null** = (a),(b)
  hold, (c) fails. **FAIL** = any bin < 60 gold or CI half-width > 0.08.
- **S4**: "embeddings survive" = |ΔF1(Tessera − S2-phenology)| ≤ 0.03 in B1 with overlapping CIs; "degrade faster" =
  S2-phenology beats Tessera by ≥ 0.10 in B1 AND Tessera ≥ S2-phenology in B3 (non-overlapping CIs); else inconclusive.
  Aggregation arm PASS = best − worst ≥ 0.03 with non-overlapping CIs. Mandatory caveat: Tessera is a (largely)
  pixel-wise temporal encoder over S1+S2; the claim is restricted to temporal-encoder compression under sub-pixel
  mixing; S1-vs-S2-only input confound stated.

## Claim 2 (S2 — gated)
- **Gate (T+4.5 = 04:11)**: ≥ 80 VLM-verified pine belts AND ≥ 80 verified broadleaf belts, drawn independently of
  ABARES adjacency. If the gate fails, Δ is reported as an explicitly preliminary, single-box, uncorrected bound and
  the paper ships on Claim 1 alone.
- Δ = F1(plantation-interior test) − F1(belt test) from the same interiors-only model; identification control
  F1(interior) − F1(edge rind) within the same estate must be ≥ 0.3 × Δ, else the claim is restated as
  "transfer tax across plantation→farm context". Correction PASS = best of {edge-only, width-matched weights, CORAL}
  recovers ≥ 0.5 × Δ with non-overlapping CIs.

## Supporting analyses (not claims)
- **S6 conformal**: 2 classes, nominal 0.90 only; calibrate on the weak-label pool, test coverage on gold; report
  coverage w.r.t. weak and w.r.t. gold; PASS = gold coverage within ±0.05 of 0.90 AND abstention curve reaches ≥ 0.90
  accuracy retaining ≥ 50 % of patches; headline = coverage drop A→B.
- **S3 reduced**: LiDAR coverage % of the 162,793 Canberra-region patches by category and width bin; descriptive
  structure distributions captioned "single-block, no cross-validation, not an accuracy estimate". No F1 claim unless
  ≥ 150 gold patches with LiDAR in ≥ 4 blocks (expected to fail).
- **Idea 12 reduced**: KartaView-only coverage curve at 25/50/100/200 m by `category_name` for both boxes, labelled a
  lower bound (Mapillary token unavailable). SVI route "viable" iff ≥ 5 % of all patches or ≥ 25 % of
  `Trees next to Roads` within 50 m.
- **S5 dissolved**: all metrics reported stratified by provenance; VLM confidence-calibration table vs the blind set.

## Fixed deliverables regardless of outcome
Per-patch class + confidence for every patch in the pilot boxes (GeoPackage + GeoTIFF, EPSG:3577), confusion matrices
(counts + row-normalised) for every reported model, precision/recall/F1/OA, QGIS-openable PNG/GeoTIFF examples, a
failure gallery of ≥ 12 misclassified chips, SU ledger, DEVIATIONS section.
