# Research Idea Report (INTERIM — written 2026-09-25 23:50 AEST, before any pilot result)

**Direction**: Species-composition attribution of woody patches in agricultural land (pine / eucalypt / mixed
eucalypt–acacia) from multi-source open remote sensing over the ACT and surrounding NSW, with self-sourced labels,
applied to every patch in `/g/data/xe2/cb8590/shelterbelt_outputs` (brief: `BRIEF.md`).
**Generated**: 2026-09-25 (interim; pilot results and novelty verdicts to be appended)
**Ideas evaluated**: 12 generated → 6 survived first-pass filtering → 2 reinstated in reduced form → **3 piloted
(S1+S4 as one experiment, S6 add-on)** → 1 gated (S2) → 1 killed as a claim (S5) → 1 demoted (S3)
**Inputs**: `output/LIT_REVIEW_REPORT.md`; `output/idea-brainstorm-raw.md` (brainstorm subagent);
`output/idea-gen/DEVILS_ADVOCATE_REVIEW.md` (reviewer subagent); `output/idea-gen/PREREGISTRATION.md`
(sha256 `fe7b4656…`); feasibility probes in `memory/MEMORY.md`.

## Verified data facts (2026-09-25)
- Target population (Canberra region, tile `lat_34_lon_148`, 2025 product): 162,793 patches; category mix Non-linear
  44.8 %, Trees in Gullies 29.9 %, Trees next to Roads 18.4 %, Linear Patches 4.2 %, Patch Edge 1.4 %, Patch Core 1.4 %.
  `skeleton_width` (10 m px) quantiles p10 2.9 / p25 3.8 / p50 5.4 / p75 8.7 / p90 15.6 → **the "1–3 px" regime is the
  bottom ~12 %**; the population is *woody patches in agricultural land*, not shelterbelts per se.
- Pilot boxes: A (Wee Jasper–Tumut softwood belt, 400 km², 7,697 patches, 1,590 ABARES-pine-labelled, 270 pine-adjacent
  unlabelled) and B (Murrumbateman–Gundaroo farmland, 928 km², 14,306 patches, pine ≈ 0). Both NSW.
- Labels available without field work: ABARES plantations 2020-21 (softwood → pine; 1,068 interior + 522 edge patches in
  A), NSW SVTM PCT feature layer (eucalypt communities → broadleaf; 12,863 patches), SVTM other (696), ALA occurrences
  (sparse: 17 *Pinus* records in box A), VLM photo-interpretation of Esri Wayback chips (0.24–0.49 m, keyless).
  **Zero polygon-derived "mixed eucalypt–acacia" labels exist.** ACT crown/asset species datasets (3,960 *P. radiata*
  crowns) are out of the pilot boxes (ACT, urban).
- Features: Sentinel-2 2024 monthly cloud-masked medians (10 NBART bands + clear-obs, 10 m EPSG:3577) — box A done in
  11 min of PBS (≈3 SU), box B running; Tessera 2024 128-d embeddings (open download; AlphaEarth/GEE blocked by an
  expired token); 1 m LiDAR CHM (coverage sparse in the boxes); 10 m percent-cover; patch geometry.
- `LOCAL_GPU=none`; all pilots CPU (login node + `normal` queue). SU committed ≈ 45 of 2,000.

## Landscape summary
See `output/LIT_REVIEW_REPORT.md` §5. In one paragraph: Sentinel-2 time-series species mapping is mature for closed
stands (Grabska 2019; Hemmerling 2021; Blickensdörfer 2024) but has never been evaluated on narrow linear or fragmented
farm woody patches; genus-level pine/eucalypt/acacia separation has piecemeal precedent (Kattenborn 2019 — *P. radiata*
and *A. dealbata* from S1/S2 with UAV labels; Masemola 2020 — acacia phenology window; Alonso 2023 *ISPRS* — eucalypt
species from S2/WV-3/LiDAR); foundation-model embeddings reach near-asymptotic species accuracy with ~5 % of labels on
parcels (Ball 2026) and work in NSW (Ryan 2026) but are untested on narrow objects; street-view/citizen-photo labels are
proven only in cities; no satellite-scale shelterbelt species product exists anywhere, while Marais 2022 (*AEE*, Tasmania)
shows exactly our three compositions govern shelterbelt structure and services.

## Umbrella framing (adopted from the reviewer; retitled after novelty check 2026-09-26 00:45)
> **How narrow can 10 m species attribution go? A width-resolved comparison of phenological and foundation-model
> features for woody patches in agricultural land.**
(The earlier clause "not sensor resolution" was dropped: no arm varies resolution, and Orlowski et al. 2026
arXiv:2607.08945 runs that contrast with the opposite-leaning result.)
Primary Claim 1 = S1 + S4 (one width × feature-block matrix). Primary Claim 2 = S2 (gated; drops to a bounded
supporting estimate if the label gate fails). Supporting: S6, S3-reduced, Idea 8-reduced, Idea 12-reduced, Idea 1 as a
feature ablation, S5 dissolved into provenance-stratified reporting.

## Ranked ideas (reviewer weights 0.4 novelty / 0.35 feasibility-tonight / 0.25 impact)

### 🏆 Idea S4+S1: Do foundation-model embeddings survive narrow woody patches? — width-resolved feature-block comparison — RECOMMENDED (7.30 / 6.85)
- **Hypothesis**: there is a measurable width threshold below which 10 m species attribution collapses; annual Tessera
  embeddings do not extend the usable width range beyond hand-crafted seasonal phenology (or they do — the crossover is
  the result either way).
- **Minimum experiment**: XGBoost / logistic / small MLP on {GEOM, S2-phenology, TESSERA-128 (4 aggregation operators),
  +percent-cover, combinations}; binary pine vs broadleaf; box-A-internal 5 km GroupKFold; F1 per width bin
  B1 ≤ 3 px / B2 3–5.4 / B3 > 5.4 with block bootstrap; ±1 px registration gate. Evaluation on VLM-gold chips only.
- **Pre-registered pass/fail**: `PREREGISTRATION.md` § Claim 1 (S1 PASS / publishable null / FAIL; S4 survive /
  degrade-faster / inconclusive; aggregation PASS).
- **Novelty** (`output/NOVELTY_REPORT.md`, 48 OpenAlex + 24 web queries): **C1 width curve NOVEL 7/10** — closest: Radoux et al. 2016
  *RS* (10.3390/rs8060488, empirical minimum object size for *detection* at S2 resolution — must cite; we do *attribution*),
  Orlowski et al. 2026 arXiv:2607.08945 (TESSERA/AEF under a landscape fragmentation gradient, cocoa, area-level strata).
  **C2 GeoFM-in-narrow-features NOVEL 7/10** (aggregation arm INCREMENTAL vs Corley et al. 2026 arXiv:2603.02080 — 11 pooling
  methods; novelty retained only for centreline-pixel and core-erosion operators; add `stats` pooling as baseline); Ratsakatika
  et al. 2026 arXiv:2609.28194 (GeoFM advantage shrinks under buffered spatial validation) must be pre-empted.
  **C3 label-geometry transfer tax NOVEL 8/10.** C4 VLM protocol NOVEL 6/10 (demote to Methods/QA). C5 conformal INCREMENTAL 3/10;
  C6 SVI audit NOT NOVEL 2/10 (Hoffmann et al. 2025 *ISPRS JPRS* 10.1016/j.isprsjprs.2025.02.020 gives rural Mapillary coverage) —
  both reduced to supporting paragraphs. Overall: publishable at ISPRS JPRS, conditional (6.5 → 7.5/10 with the wording fixes).
- **Feasibility**: S2 block for A on disk; Tessera A nearly on disk; 0–10 SU. Risk: label starvation in B1 (gold chips
  are the serial bottleneck), registration artefacts, Tessera's pixel-wise architecture limiting the "spatial context"
  interpretation (caveat mandated).
- **Risk**: MEDIUM. **Contribution**: empirical + diagnostic.
- **Pilot result**: PENDING.
- **Reviewer's objection**: `skeleton_width` is a noisy self-produced x-axis (errors-in-variables); Tessera ingests S1+S2
  vs an S2-only comparison block. Mitigation: LiDAR crown-width validation scatter; explicit confound statement.

### Idea S2: Plantation→belt domain-shift tax — GATED (6.55)
- **Hypothesis**: labels borrowed across object geometry (plantation interiors → farm belts) carry a quantified
  accuracy tax Δ, ≥ 50 % of which is recovered by training on plantation edges.
- **Gate**: ≥ 80 VLM-verified pine belts and ≥ 80 verified broadleaf belts drawn independently of ABARES adjacency by
  04:11 AEST; identification control F1(interior) − F1(edge) ≥ 0.3 Δ within the same estate.
- **Risk**: MEDIUM–HIGH tonight (pine only in box A; label circularity if adjacency is used). **Pilot**: PENDING (gate).

### Idea S6: Conformal abstention → `other/unknown` + confidence band — SUPPORTING (6.50)
- 2 classes, nominal 0.90; calibrate on weak pool, coverage tested on gold; headline = coverage drop A→B. 0 SU.
  **Pilot**: PENDING (post-hoc on saved scores).

### Idea S3-reduced: LiDAR coverage + descriptive structure — SUPPORTING (5.30)
- Coverage audit of the 162,793-patch population (running); structural distributions by class captioned "single-block,
  no CV". No F1 claim unless ≥ 150 gold patches with LiDAR in ≥ 4 blocks (expected to fail).

### Idea 8-reduced: Acacia separability bound — DECISION EVIDENCE for the mixed class
- 12 months × 7 indices AUC / JM, acacia-associated vs pure-eucalypt patches; decision rule in PREREGISTRATION.md.

### Idea 12-reduced: Rural street-level imagery coverage audit — SUPPORTING (running)
- KartaView-only lower bound; viability threshold ≥ 5 % of patches or ≥ 25 % of roadside patches within 50 m.

## Eliminated / demoted ideas
| Idea | Decision | Reason |
|---|---|---|
| S5 provenance-weighted fusion + VLM calibration | killed as a claim; dissolved into reporting | VLM is both a label source and the gold standard (circular); source inventory collapses in the pilot geography (ACT crowns out of scope, ALA ≈ 17 records, KartaView absent from box A) |
| Idea 1 pasture deconvolution | demoted to a feature ablation (`f` as feature) | dividing by a misregistered fraction is the documented failure mode of the prior project |
| Idea 3 multi-year agreement | deferred to full-paper stage | only 2024 S2 computed tonight; +2 h wall clock per extra year |
| Idea 8 wattle window (full) | reduced to a separability bound | monthly composites resolve the Jul–Sep window; labels, not cadence, are the constraint |
| Idea 12 SVI audit (full) | reduced to KartaView lower bound | Mapillary needs a token |
| Ideas 2/7 as F1 claims | demoted (S3-reduced) | one LiDAR block per box → no valid spatial CV |

## Pilot experiment plan (pre-registered; results to be appended)
| Pilot | Device | Est. time | Key metric | Signal rule |
|---|---|---|---|---|
| P1 width × feature-block matrix (S1+S4) | CPU login node | 1–2 h after features | pine-vs-broadleaf F1 per width bin per block | PREREGISTRATION § Claim 1 |
| P2 conformal abstention (S6) | CPU | 0.5 h | gold coverage at nominal 0.90; abstention curve | ±0.05, ≥ 0.90 acc @ ≥ 50 % retained |
| P3 acacia separability (Idea 8-red.) | CPU | 0.5 h | max AUC (month × index) + CI | < 0.65 → mixed not trained |
| P4 S2 domain-shift tax | CPU | 1 h | Δ, control gap, recovery | gated on ≥ 80 + ≥ 80 verified belts |
| Audits (S3-red., Idea 12-red.) | CPU | running | coverage fractions | descriptive |

## Novelty-driven must-cite additions (from `output/NOVELTY_REPORT.md` §b)
Radoux 2016 (10.3390/rs8060488); Orlowski 2026 (arXiv:2607.08945); Corley 2026 (arXiv:2603.02080); Ratsakatika 2026
(arXiv:2609.28194); Hoeser 2026 *Sci. Remote Sens.* (arXiv:2604.27247, national linear-woody-feature product); Hoffmann 2025
*ISPRS JPRS*; Einbinder 2024 *JMLR* (label-noise robustness of conformal prediction); TESSERA v2 arXiv:2607.03949 (architecture).

## Next steps
- [ ] Render 240 chips; interpret under the fixed protocol (EXPERIMENT_LOG.md); score the 40 blind calibration chips
- [ ] Extract per-patch features (S2, Tessera, percent-cover; shifts 0 / +1 px x / +1 px y) for A, then B
- [ ] Run P1–P3; P4 only if the gate passes; append results, novelty verdicts (`/novelty-check`) and reviewer feedback
- [ ] `/experiment-design-pipeline` on the winning framing → `output/refine-logs/FINAL_PROPOSAL.md`, `output/EXPERIMENT_PLAN.md`

---
# Phase 4 update — pilot results and external critical review (2026-09-26 01:12 AEST)

Sources: `output/idea-gen/pilots/results/{vlm_calibration,acacia_separability}.json`, `svi_audit/svi_coverage.json`,
`lidar_coverage.json`, `weak_pipeline_check_boxA/pilot_results.json`, `gold_eval_boxA|AB/gold_eval.json` (PRELIMINARY —
calibration-chip contaminated; corrected `goldv2_*` runs in progress), `output/IDEA_REVIEW_REPORT.md` (reviewer subagent).

## Pre-registered verdicts, as written (reviewer-audited)
| Criterion | Verdict | Deciding number |
|---|---|---|
| VLM conf-3 precision ≥ 0.90 (blind, n=40) | **PASS** | 1.00 (18/18); conf≥2 0.865 |
| S1(a) ≥60 gold/bin, ≥15 minority | **FAIL** | B1 22/1, B2 34/3, B3 38/7 (gold conf-3 n=94, GOLD split) |
| S1(b) CI half-width ≤ 0.08 | **FAIL** | up to 0.50 (pooled B2); degenerate on 1–2 pines |
| S1(c) F1(B3) − F1(B1) ≥ 0.10 | **FAIL** | −0.04 (and unevaluable after (a)) |
| S1 overall | **FAIL → width-threshold claim dropped** | — |
| S4 survive / degrade | **INCONCLUSIVE** (gate g2 fails) | ΔF1(TES−S2) in B1 = 0.000 on 1 gold pine |
| S4 aggregation arm | **FAIL → "operator does not matter"** | spread 0.05–0.07, CIs overlap |
| Registration ±1 px | **PASS box A** / **FAIL pooled B1** | max bin move 0.037 / S2 1.00→0.80, TES 1.00→0.67 |
| S6 conformal @0.90 | **MIXED** | gold coverage 0.85–0.97; abstention leg passes; A→B drop pending (job 179887091) |
| S2 label gate (≥80 + ≥80) | **FAIL** | 11 verified pine belts; Δ not computed |
| Acacia rule | applied on count clause; **evidence insufficient** | 0 acacia patches; 0/241 chips `acacia_present=yes` |
| SVI viability | **FAIL (not viable)** | 2.0 % within 50 m; roads 6.3 %; box A 0 % |
| S3 LiDAR F1 gate | **FAIL** (94 < 150 gold with LiDAR) | descriptive only |

## Pipeline-level results (weak labels; agreement with ABARES/SVTM polygons, not ground truth)
5 km-blocked GroupKFold, box A, n = 5,832 with S2: S2 pine F1 0.941 (3-class macro-F1 0.806, OA 0.94); S2+LiDAR pine F1
0.959 (macro 0.819); LiDAR-only pine 0.798; geometry-only pine 0.307. Binary pine F1 by width (from the same run):
2–3 px 0.98 (n=378), 3–5 px 0.92 (n=1,982), 5–10 px 0.93 (n=2,178) — no degradation across 2–10 px. The 3-class
"≤2 px collapse" (0.63) was `other` F1 = 0 in an n=18 bin and is withdrawn. TES rows in that run were phantoms
(S2-only feature file) and are deleted. Corrected binary curve with 1,000-resample block CIs: job 179887091.

## Reviewer scores (`IDEA_REVIEW_REPORT.md` §C)
Novelty 7 · evidence tonight 3 · deliverability 7 · ISPRS-JPRS fit 6 → **overall 5/10**. Recommendation: do NOT spend the
remaining hours on targeted pine chips (S1(a) would need ~+86 chips at 5.5 % pine yield); do compute CIs, the A→B conformal
drop, the gold-pine leave-one-block-out check, the provenance reliability table, and state the deployment-domain mismatch.

## Adopted framing (reviewer §E, consistent with NOVELTY_REPORT §c)
**Title**: *How narrow can 10 m genus attribution go? A pre-registered, width-resolved evaluation of phenological, structural
and foundation-model features for woody patches in agricultural land — and why label prevalence, not object width, is the
binding constraint.*
**Primary claim 1** (replaces S1+S4): 10 m S2-2024 phenology reproduces plantation-inventory / vegetation-map genus labels at
pine F1 0.94 (0.96 with LiDAR structure, ΔF1 +0.02, CIs overlap) over 5,832 patches and does not degrade across 2–10 px; at
10 m, over that range, object narrowness is not the binding constraint — label availability in the narrow tail is. The
independent gold evaluation (94 patches, 11 pine) is reported as a failed power test, not a result.
**Primary claim 2** (replaces gated S2): a blind-calibrated overhead-chip protocol (conf-3 precision 1.00) over 201
stratified-random chips returned 11 conf-3 pines (1 below 3 px) vs a requirement of 60/15 per bin — object-stratified random
sampling cannot power a width-resolved genus evaluation at regional conifer prevalence; the product ships with conformal
abstention instead of a validated per-bin accuracy, and the sampling-frame arithmetic is the reusable result.
**Must not appear**: a width threshold w*; any Tessera-vs-phenology statement from the weak run; any Δ/"transfer tax"; any
LiDAR accuracy claim; `other` as a botanical class; zero-width CIs; "inconclusive" attached to S1.
**Deviations**: the 19-item list in `IDEA_REVIEW_REPORT.md` §E is adopted verbatim for `EXPERIMENT_RESULT.md` /
`NARRATIVE_REPORT.md`; item 15 (pine source box A lies outside the deployment region) is being addressed with a
deployment-domain check + region ABARES pine in the final pool (logged 01:08).

## 🏆 Final selection (AUTO_PROCEED)
Proceed with the adopted framing: deploy S2+LiDAR+GEOM XGBoost with Mondrian conformal abstention to all 162,793
Canberra-region patches (chain queued), report the two claims above with the full deviations list, and run
`/experiment-design-pipeline` to formalise the remaining analyses (binary width curve with CIs, A→B coverage drop,
gold-pine LOBO, reliability table, Tessera arms on corrected gold only).
