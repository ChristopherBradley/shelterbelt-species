# Research Proposal: How narrow can 10 m genus attribution go? A pre-registered, width-resolved evaluation of phenological, structural and foundation-model features for woody patches in agricultural land — and why label prevalence, not object width, is the binding constraint

**Sources used (Step 0.1)**: `output/IDEA_REPORT.md` (incl. Phase-4 update), `output/LIT_REVIEW_REPORT.md`, `output/NOVELTY_REPORT.md`,
`output/IDEA_REVIEW_REPORT.md`, `output/idea-gen/PREREGISTRATION.md`, pilot JSONs under `output/idea-gen/pilots/results/`.
Steps 1.1 and 1.2 skipped (gap and grounding already captured). Written 2026-09-26 01:20 AEST.

## Problem Anchor
- **Bottom-line problem**: assign a species-group label — *pine* (Pinus radiata) vs *broadleaf* (eucalypt, with the
  eucalypt–acacia mixture explicitly unresolved) vs *other/unknown* — to **every** woody patch in the national shelterbelt
  product (`/g/data/xe2/cb8590/shelterbelt_outputs`, 10 m, per-patch objects; Canberra-region deployment tonight), using
  **self-sourced open labels only**, and report precision / recall / F1 / accuracy with confusion matrices plus QGIS-openable
  PNG/GeoTIFF examples.
- **Must-solve bottleneck**: no genus labels exist for farm woody patches, and every Sentinel-2 species workflow in the
  literature assumes closed-canopy stands with abundant inventory labels; the narrow, fragmented objects in this product
  have never been evaluated, and the only free label sources (plantation polygons, vegetation maps) reach the wide,
  contiguous objects, not the narrow tail.
- **Non-goals**: field campaigns; commercial imagery (Planet etc.); > 2 KSU; individual-species taxonomy; deconvolution
  "corrections"; multi-year ensembling (single year 2024 only tonight); training a mixed eucalypt–acacia class without evidence.
- **Constraints**: overnight autonomous run (≈ 7 h remaining); CPU/PBS on NCI Gadi (`LOCAL_GPU=none`); no new human labels;
  pre-registered thresholds in `output/idea-gen/PREREGISTRATION.md` are fixed (S1 FAIL, S4 INCONCLUSIVE, S2 gate FAIL stand);
  region deployment (S2+LiDAR+GEOM XGBoost + Mondrian conformal) already queued on PBS; target venue ISPRS JPRS.
- **Success condition**: (i) a per-patch label + confidence for all 162,793 Canberra-region patches with honestly reported
  accuracy on two never-merged tracks (weak out-of-fold; gold conf-3 with n and n_pine in every cell); (ii) a defensible,
  pre-registered finding about whether object width or label prevalence limits 10 m genus attribution; (iii) the 19-item
  DEVIATIONS list carried verbatim.

## Technical Gap
Sentinel-2 time-series species mapping (Grabska 2019; Hemmerling 2021; Blickensdörfer 2024) is calibrated on closed stands
many pixels across with inventory labels; Radoux et al. 2016 established an empirical minimum object size for *detection*
at S2 resolution but attribution of genus to narrow, mixed-pixel objects has never been measured per object. Naive fixes
(more data, deeper models, spectral unmixing) do not address the two real constraints: (a) the object is 2–10 pixels wide and
edge-dominated, so the observation is a pasture–tree mixture; (b) labels for narrow objects do not exist in any inventory and
must be photo-interpreted, at a regional conifer prevalence of ~5 %. The missing mechanism is not a model — it is a
**pre-registered, width-resolved evaluation design** that separates what the sensor can resolve from what the label frame can
power, and a delivery mechanism (conformal abstention) that ships the map honestly where validation is under-powered.

## Method Thesis
- **One-sentence thesis**: Per-patch gradient boosting on 2024 Sentinel-2 monthly-median phenology (+ 1 m LiDAR structure and
  patch geometry), trained on weak genus labels harvested from the national plantation inventory and the state vegetation map
  and delivered through Mondrian split-conformal abstention, attributes pine vs broadleaf to every woody agricultural patch;
  the pre-registered width-resolved evaluation shows that at 10 m over 2–10 px object narrowness does not degrade agreement,
  while label prevalence in the narrow tail — not sensor resolution — bounds what can be validated.
- **Why this is the smallest adequate intervention**: no new trainable components; one tabular learner on object-level
  zonal statistics; weak labels from two authoritative open polygon sources; conformal calibration is post-hoc numpy.
- **Why this route is timely**: geospatial foundation-model embeddings (Tessera/AlphaEarth) are the field's current answer to
  label scarcity (Ball 2026; Ryan 2026) but are untested on linear objects and their advantage shrinks under buffered spatial
  validation (Ratsakatika 2026); a pre-registered comparison against hand-crafted phenology on narrow objects is exactly
  what the field needs now, and VLM photo-interpretation of sub-metre archives is newly viable as a label QA instrument.

## Contribution Focus
- **Dominant contribution**: the pre-registered, width-resolved evaluation (weak-label track with block-bootstrap CIs across
  2–10 px; gold track with a failed power gate) that converts "how narrow can 10 m genus attribution go?" into a measured
  answer and a sampling-frame arithmetic result (Claim 2).
- **Optional supporting contribution**: an operational per-patch genus product with conformal `other/unknown` delivery and a
  provenance-stratified reliability table for the two weak sources.
- **Explicit non-contributions**: no width threshold w*; no Tessera-vs-phenology claim from weak labels; no transfer-tax Δ;
  no LiDAR accuracy claim; `other` is not a botanical class; the VLM protocol is Methods + QA, not a contribution.

## Proposed Method
### Complexity Budget
- **Frozen / reused**: shelterbelt patch objects (2025 product), DEA S2 ARD, `lidar_merged` CHM, ABARES plantations 2020-21,
  NSW SVTM, Esri Wayback chips, XGBoost, split conformal.
- **New**: object-level feature extraction on one CRS (EPSG:3577, nearest-neighbour rasterisation, ±1 px sensitivity test);
  weak-label rules with provenance codes and confidence weights; the pre-registered evaluation protocol; the VLM chip
  protocol with blind calibration.
- **Intentionally excluded**: pasture deconvolution (division by a misregistered fraction — documented failure mode);
  multi-year voting; CNN/1-D temporal DL (weak labels would be memorised; no GPU); Tessera in deployment (~0.8 TB for the
  region); 3-class training (n_other < 30 gold, 0 acacia).

### System Overview
```
patch objects (centreline + width → footprint, EPSG:3577)
   ├─ S2 2024 monthly medians (10 bands + clear-obs) ──► zonal mean/median/std + 7 indices + seasonal aggregates ─┐
   ├─ 1 m CHM ──► height stats, crown maxima density, NN-distance CV, centreline periodicity ──────────────────────┤
   ├─ geometry columns (patch_metrics.csv) ────────────────────────────────────────────────────────────────────────┼─► XGBoost (binary)
   └─ [comparison arm only] Tessera 128-d: mean / median / core-erosion / stats pooling ───────────────────────────┘        │
labels: ABARES softwood interior (0.95) / edge (0.75) → pine; SVTM eucalypt PCT (0.6) → broadleaf; VLM conf-3 gold (eval only) │
5 km-block GroupKFold → OOF scores → Mondrian conformal quantiles (nominal 0.90) ◄──────────────────────────────────────────┘
deploy: p_pine → conformal set → {pine | broadleaf-unresolved | other-unknown} + confidence band → GPKG / 10 m GeoTIFF / PNG
```

### Core Mechanism
- **Input / output**: per-patch feature vector (≈ 500 S2 + 18 LiDAR + 7 geometry) → P(pine) → conformal prediction set.
- **Architecture or policy**: XGBoost (400–500 trees, depth 5, lr 0.05, class-balanced sample weights × label confidence);
  Mondrian split conformal on out-of-fold nonconformity 1 − p̂(y).
- **Why this is the main novelty**: the mechanism is deliberately ordinary; the novelty is the evaluation design (object width
  as the swept axis, pre-registered gates, two never-merged label tracks) and the honest delivery.

### Optional Supporting Component
- Provenance-stratified reporting: every metric by label source; the weak-source-vs-gold reliability table (SVTM eucalypt
  63/64 broadleaf; ABARES 8/8 pine on gold chips).

### Modern Primitive Usage
- **VLM (Claude reading Wayback chips)** — role: *annotator/teacher for the evaluation set only*, blind-calibrated
  (conf-3 precision 1.00, 18/18; conf ≥ 2 0.865). It never enters training of the evaluated models (only the final deployment
  model, post-evaluation, declared).
- **Geospatial foundation-model embeddings (Tessera 2024)** — role: *comparison arm* against phenology on the corrected gold
  set; not central, not deployed. Necessity check = S4 (pre-registered; expected INCONCLUSIVE).
- **Why more natural than an old-school alternative**: no field access, no street-level coverage (2.0 % of patches within
  50 m), sub-metre archive is keyless; the alternative (analyst photo-interpretation) is the same act without a logged prompt.

### Integration into Downstream Pipeline
Attaches after the existing tree-detection + shelter-category product; consumes its patches; emits a species layer joined
on `(tile, label)`; everything frozen except the XGBoost model.

### Training Plan
Weak pool (pilot boxes A+B: 1,590 ABARES pine, 12,863 SVTM broadleaf) → 5 km GroupKFold OOF (metrics + conformal) → final
model on weak + gold conf-3 + region ABARES pine interiors (declared) → region inference. No stages, no losses beyond XGBoost
logloss with sample weights.

### Failure Modes and Diagnostics
- **Spatial confounding (pine only in box A)** — detect: box-A-internal blocked CV; gold-pine leave-one-block-out; mitigate:
  deployment-domain check (pilot model recall on the region's own ABARES pine) before adding them to the pool.
- **Registration error on 2–3 px objects** — detect: ±1 px footprint-shift envelope; report envelope where > 0.05.
- **Weak-label noise (a pine belt inside an SVTM eucalypt polygon)** — detect: provenance reliability table; failure gallery.
- **Under-powered gold** — detect: pre-registered gates; mitigate: report FAIL, Clopper–Pearson intervals, never merge tracks.
- **Missing LiDAR (13 % of region patches)** — mitigate: `other-unknown` on missing features, counted separately.

### Novelty and Elegance Argument
Closest work: Radoux 2016 (minimum object size for detection), Alonso 2023 *ISPRS JPRS* (eucalypt species in fragmented
stands at fixed object size), Orlowski 2026 (TESSERA/AEF under landscape fragmentation, cocoa presence), Corley 2026
(pooling operators), Ball 2026 (GeoFM species on parcels). Exact difference: per-object width as the swept covariate for
*genus attribution*, pre-registered gates, and a label-prevalence power result. The method is one tabular learner — the
paper is focused because the contribution is the measurement design, not a module.

## Claim-Driven Validation Sketch

### Claim 1 (ANCHOR): 10 m S2 phenology (+ LiDAR) reproduces inventory/vegetation-map genus labels at pine F1 ≥ 0.90 under 5 km-blocked CV and does not degrade across 2–10 px
- Anti-claim to rule out: the agreement is spatial autocorrelation / plantation-block memorisation, or the flat curve is a
  label-frame artefact (weak labels only reach wide objects).
- Dataset / split / task: pilot boxes A+B weak pool on a common row set with finite S2 (n ≈ 5.8–15k); 5 km GroupKFold;
  binary pine vs broadleaf; bins B1 ≤ 3.0 / B2 3.0–5.4 / B3 > 5.4 px (+ 5-bin exploratory).
- Baseline family + isolating ablation: geometry-only XGBoost (trivial baseline) and LiDAR-only; ablation S2 vs S2+LiDAR vs ALL.
- Decisive metric: pine F1 with 1,000-resample 5 km block-bootstrap CI, per bin, with n and n_pine.
- Success criterion: overall pine F1 ≥ 0.90; per-bin CIs overlap (no bin lower by ≥ 0.10 with non-overlapping CIs).
- Failure interpretation: a bin below by ≥ 0.10 → width *does* limit attribution at 10 m (also publishable; changes title).
- Seeds / variance: block bootstrap 1,000; XGBoost seed fixed; a 3-seed check on the headline.
- Compute envelope: 0 GPU-h; ≈ 5 SU CPU.

### Claim 2: Object-stratified random gold sampling cannot power a width-resolved genus evaluation at regional conifer prevalence
- Anti-claim to rule out: the VLM under-calls pine at confidence 3 (conservatism, not prevalence).
- Dataset / split / task: the 201-chip pre-registered draw + 40 blind calibration chips; counts per bin × class × confidence.
- Baseline family + isolating ablation: conf ≥ 2 sensitivity (27 pines) vs conf-3 (11); calibration recall of pine at conf 3
  (10/10) and conf ≥ 2 (17/20); binomial arithmetic for the chip count needed to reach 15 minority per bin.
- Decisive metric: conf-3 pines per bin vs the pre-registered 15; required chips at observed yield.
- Success criterion: the claim holds if even the conf ≥ 2 sensitivity fails the gate and the calibration shows pine recall
  ≥ 0.85 at conf ≥ 2 (i.e. the shortfall is prevalence, not conservatism).
- Failure interpretation: if conf ≥ 2 passes the gate, the finding becomes "confidence thresholding, not prevalence".
- Seeds / variance: exact binomial / Clopper–Pearson.
- Compute envelope: 0.

### Claim 3 (supporting): Mondrian conformal abstention delivers `other/unknown` with near-nominal coverage on weak labels and a measured gap on gold and under A→B spatial shift
- Anti-claim: coverage is only nominal w.r.t. noisy labels (Einbinder 2024) — this is reported, not hidden.
- Dataset / split / task: OOF weak scores (calibration) → coverage on weak OOF, on gold, and calibrate-in-A / test-in-B.
- Decisive metric: empirical coverage at nominal 0.90 (three numbers) + abstention fraction + accuracy on singletons.
- Success criterion (pre-registered S6): gold coverage within ± 0.05 and ≥ 0.90 accuracy retaining ≥ 50 %; report PASS/FAIL.
- Compute envelope: 0.

### Simplicity / Deletion Check
- Overbuilt variant being ruled out: ALL (S2+Tessera+LiDAR+GEOM) and S2+LiDAR vs S2 alone.
- Comparison setup: same rows, same folds, same head; block-bootstrap CIs.
- Decisive metric and success criterion: ΔF1 ≤ 0.03 with overlapping CIs → deploy the simpler block (S2+LiDAR is kept only
  because LiDAR is free where it exists and is reported as "no accuracy claim").

### Frontier Necessity Check
- Simpler alternative being compared: hand-crafted S2 phenology vs Tessera 128-d (4 aggregation operators + stats pooling).
- Comparison setup: corrected gold set (GOLD split, n = 94), box A primary and pooled; ±1 px envelope; pre-registered S4 rules.
- Decisive metric and success criterion: |ΔF1(TES − S2)| in B1 ≤ 0.03 = survive; ≥ 0.10 crossover = degrade; else
  INCONCLUSIVE (expected, gate g2 fails) — reported as such.

## Experiment Design Handoff
- **Anchor claim ID**: C1.
- **Must-prove claims (ordered)**: C1 (weak width curve with CIs), C2 (label-prevalence arithmetic), C3 (conformal delivery).
- **Must-run ablations**: GEOM-only; LiDAR-only; S2 vs S2+LiDAR vs ALL; ±1 px shift envelope; Tessera arms on corrected gold.
- **Critical datasets / splits / metrics**: pilot boxes A+B weak pool (common rows), 5 km GroupKFold, pine F1 + block-bootstrap
  CI; gold conf-3 GOLD split n = 94 with Clopper–Pearson; region deployment 162,793 patches (class counts by category/width).
- **Strongest baseline family per claim**: C1 geometry-only + LiDAR-only; C2 conf ≥ 2 sensitivity; C3 no-abstention argmax.
- **Central frontier primitive**: none central (VLM = annotator for evaluation; Tessera = comparison arm).
- **Highest-risk assumptions**: pine training source (box A) is outside the deployment region; weak labels are noisy near
  plantation edges; gold set under-powered for any per-bin claim.
- **Hard constraints**: ≈ 7 h wall clock; CPU/PBS; ≈ 150 SU used of 2,000; no new labels; pre-registered thresholds fixed.
- **Nice-to-have vs must-run boundary**: must-run = C1, C2, C3, deployment + deliverables + deviations; nice-to-have =
  3-seed headline repeat, 5-bin exploratory curve, category-wise abstention analysis, Tessera stats pooling.

## Compute & Timeline Estimate
- Estimated GPU-hours: 0. CPU: ≈ 40 SU remaining (supplementary + goldv2 + deployment chain).
- Data / annotation cost: none further (241 chips done).
- Timeline: analyses complete by ~03:00 AEST; review loop and report by ~08:00 AEST.
