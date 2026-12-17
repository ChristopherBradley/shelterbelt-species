# IDEA REVIEW REPORT — shelterbelt-species umbrella paper

**Reviewer**: independent senior reviewer (Codex MCP unavailable; this agent is the sole external review).
**Standard applied**: ISPRS Journal of Photogrammetry and Remote Sensing.
**Date**: 2026-09-26, ~01:10 AEST. ~7 h remain before the user returns. Deployment to 162,793 patches is queued
(`deploy_reg`, held on `afterok`); `goldv2_A`, `goldv2_AB`, `supp` are queued behind `s2C00` / `reg_lidar`.
**Read in full**: `output/IDEA_REPORT.md`; `output/idea-gen/PREREGISTRATION.md`; `output/NOVELTY_REPORT.md`
§C1–C6, §(a), §(b), §(c); `output/idea-gen/DEVILS_ADVOCATE_REVIEW.md` §A, §D, §E; all five pilot JSON result
files; `output/PROJ_NOTES.md`; `output/experiment/EXPERIMENT_LOG.md`; and, to resolve ambiguities in the JSONs,
the four scripts that produced them (`pilot_eval.py`, `gold_eval.py`, `train_deploy.py`,
`supplementary_analyses.py`) and `output/experiment/data/vlm_labels_joined.csv`.
**Nothing was run and no file other than this report was modified.**

---

## 0. Bottom line

The pre-registration did its job: it caught the thing that actually happened. The gold set is pine-starved by a
factor of seven, so **Claim 1 (S1) is a pre-registered FAIL, not an "inconclusive"**, and **Claim 2 (S2) never
opened its gate**. What survives is real but smaller than the umbrella: a well-blocked, weak-label demonstration
that 10 m seasonal phenology separates softwood from eucalypt down to 2 px, plus an honest, deliverable,
abstention-gated product over 162,793 patches, plus four negative results (acacia, SVI, gold-set power, width) that
are individually publishable as method knowledge.

Three things in the current evidence would not survive review as they stand, and one of them is currently mislabelled
in the project's own notes:

1. **The weak-pipeline "Tessera" rows are phantom.** `TES` and `TESCORE` are absent from
   `weak_pipeline_check_boxA/pilot_results.json`; `TES+GEOM` has `n_features = 7` and a confusion matrix identical to
   `GEOM` to the last integer, and `S2+TES` has `n_features = 494` and is identical to `S2`. The Tessera columns were
   not in the feature table that run consumed. There is **no Tessera evidence at all in the weak-label CV**. Any
   sentence of the form "Tessera reaches parity with S2 on 5,832 patches" would be a fabrication.
2. **The "≤2 px degradation" is an artefact of the wrong metric.** The 0.63-vs-0.80–0.87 figure is a *3-class*
   macro-F1 in a bin with **n = 18**, and its collapse is entirely `other` F1 = **0.000**. In the pre-registered
   primary metric, binary pine F1 in that bin is **0.923** (S2+LiDAR) / 0.857 (S2), and at 2–3 px it is
   **0.973–0.991** — *higher* than at 3–5 px (0.950) and 5–10 px (0.955). There is no width degradation in the
   metric the pre-registration named.
3. **Box A is outside the deployment region.** `lidar_coverage.json` records `pilot_boxes.A.n = 0`: none of the
   162,793 target patches are in box A. Box A spans 148.224–148.414 °E; the deployment region is 148.6–149.8 °E.
   Every pine number in this project comes from a box that contains **zero** deployment patches. The in-region
   validation set is box B, which contains **2 gold pines**.

Overall: **5/10**. Ship it as a pre-registered pilot with a strong negative result and a product, not as the
two-claim ISPRS JPRS paper the umbrella describes.

---

## A. Verdict on every pre-registered outcome, as written

Verdicts are against `PREREGISTRATION.md` (sha256 `fe7b4656…`) with **no threshold relaxed**. Where a number is
affected by the calibration-chip contamination, the **corrected** count is used (gold conf-3 restricted to
`split == GOLD`: n = 94, 83 broadleaf / 11 pine), because that is what `--gold-split-csv` will produce in
`goldv2_*`; the preliminary n = 77 / 112 numbers are cited only where they are the only ones that exist.

| # | Pre-registered outcome | Verdict | Deciding number |
|---|---|---|---|
| 1 | VLM conf-3 precision ≥ 0.90 against the 40 blind calibration chips | **PASS** | 1.00, 18/18 (`conf3_precision`, `conf3_n`). Exact 95 % CP lower bound = 0.815, i.e. the estimate does not *resolve* the 0.90 threshold on n = 18. Zero pine→broadleaf confusions (17/18 pine correct at conf ≥ 2). |
| 2 | S1 (a): ≥ 60 gold patches in **every** bin with ≥ 15 minority | **FAIL** | B1 **22**/60 with **1** pine; B2 **34**/60 with **3**; B3 **38**/60 with **7**. Fails on both legs in all three bins. Even the conf ≥ 2 sensitivity set fails: B1 53, B2 58, B3 65 with 8/8/11 pine. |
| 3 | S1 (b): block-bootstrap 95 % CI half-width ≤ 0.08 in every bin | **FAIL** | Pooled A+B, S2/xgb B2 half-width **0.500**. Where it appears to pass it is degenerate: box-A B1/B2 half-width **0.000** on 2 and 5 pine, because `boot()` discards every resample lacking a positive. Exact Clopper–Pearson at the best case (11/11 pine) gives half-width **0.142**; ≤ 0.08 at p ≈ 0.95 needs **n_pine ≈ 40 per bin**. |
| 4 | S1 (c): F1(B3) − F1(B1) ≥ 0.10 with non-overlapping CIs | **FAIL** | Sign is negative: box A S2/xgb B1 = 1.00, B3 = 0.96 → **−0.04**. Not evaluable in any case, (a) having failed. |
| 5 | **S1 overall** (PASS / publishable null / FAIL) | **FAIL — "drop the claim"** | Pre-registration: "FAIL = any bin < 60 gold or CI half-width > 0.08." Both conditions hold. A "publishable null" requires (a) and (b) to *hold*; they do not. |
| 6 | S4: survive / degrade-faster / inconclusive | **INCONCLUSIVE** | Gate g2 (≥ 60 gold/bin, shared with S1) fails, so the comparison is unevaluable. Mechanically, box A ΔF1(TES − S2) in B1 = **0.000** (1.00 vs 1.00) — computed on **1** true gold pine (2 including a calibration chip). Pooled B1 also 1.00 vs 1.00, on 2 pine. |
| 7 | S4 aggregation arm PASS = best − worst ≥ 0.03 with non-overlapping CIs | **FAIL** → report "operator does not matter" | Box A xgb: TES 1.000 / TESMED 1.000 / TESCORE 0.950 → spread 0.050 but CIs [1.00,1.00] vs [0.839,1.000] overlap. Pooled: 0.927 / 0.927 / 0.857 → spread 0.070, CIs overlap. TESSTATS (the declared Corley arm) is only in the queued `goldv2_*`. |
| 8 | Registration gate: any bin moving > 0.05 F1 under ±1 px is an envelope, not a point estimate | **PASS in box A / FAIL in pooled B1** | Box A max bin move **0.037** (S2 B3 0.960 → 0.923); TES and S2+LiDAR unchanged. Pooled B1: S2 1.000 → **0.800** (shift_y, move 0.20); TES 1.000 → **0.667** (shift_x, move 0.33). Per the rule, **no pooled-B1 feature comparison may be reported**. |
| 9 | Gate g1: Tessera on disk for both boxes by T+2.0 | **PASS** | 16 tiles box A (27 GB) + 16 tiles box B downloaded 23:45, i.e. T+0.6. No PCA-32 surrogate needed. (But see §B round 3 — Tessera then failed to reach the weak-CV feature table.) |
| 10 | **Claim 2 / S2 gate**: ≥ 80 VLM-verified pine belts **and** ≥ 80 verified broadleaf belts, adjacency-independent | **FAIL** | **11** conf-3 gold pines (27 at conf ≥ 2) against a requirement of 80 — short by **7.3×**. Broadleaf leg passes (83). Pre-registered consequence: "Δ is reported as an explicitly preliminary, single-box, uncorrected bound and the paper ships on Claim 1 alone." |
| 11 | Claim 2 identification control: F1(interior) − F1(edge rind) ≥ 0.3 × Δ | **NOT COMPUTED → INCONCLUSIVE** | The only related number is `interior_to_edge.pine_recall_on_edge = 0.795` on n = 522 ABARES edge patches. That is a **recall on an all-positive set** (a model predicting pine everywhere scores 1.00), with **no negatives**, **no F1**, and **zero spatial separation** between the interiors trained on and the edges tested on. Δ itself was never computed. |
| 12 | S6 conformal PASS = gold coverage within ±0.05 of 0.90 **and** ≥ 0.90 accuracy retaining ≥ 50 % | **MIXED — fails as a single verdict** | Gold coverage spans **0.848–0.974** across the 39 block × head variants. Deployed family, box A, S2+LiDAR/xgb: **0.961** → |Δ| = 0.061 > 0.05 → **FAIL**. Pooled S2+LiDAR/xgb: **0.893** → PASS. Abstention leg passes throughout the S2 family: singleton fraction 0.90–0.97 (≥ 0.50) at singleton accuracy 0.96–1.00 (≥ 0.90). Direction of error is **over-coverage**, i.e. conservative, exactly as Einbinder 2024 predicts for noisy calibration labels. |
| 13 | S6 mandated headline: coverage drop calibrate-in-A → test-in-B | **NOT COMPUTED → INCONCLUSIVE** | Absent from both delivered `gold_eval.json` files. Queued as `supp` item (b). |
| 14 | Acacia / mixed-class decision rule | **RULE CORRECTLY APPLIED; EVIDENCE INSUFFICIENT** | Triggered by the *second* clause ("fewer than 30 confidently-mixed patches"): `n_acacia = 0`. The AUC + bootstrap CI the rule says to publish **does not exist** (`pairs: {}`). Supporting datum that should be reported instead: **0 of 241** chips returned `acacia_present = yes` (230 `no`, 11 `unsure`); ALA returned 0 records (HTTP 503). Mixed not trained; emitted as `broadleaf-unresolved`. |
| 15 | SVI viability: ≥ 5 % of patches or ≥ 25 % of `Trees next to Roads` within 50 m | **FAIL (not viable)** | **2.00 %** of 22,003 patches within 50 m; `Trees next to Roads` **6.28 %** vs 25 %; box A **0.00 %** at 25/50/100/200 m. `viable_preregistered: false`. |
| 16 | S3-reduced LiDAR **coverage** deliverable | **PASS (descriptive)** | 87.3 % of 162,793 patches have 1 m CHM; by category 78.6 % (Trees next to Roads) – 93.2 % (Linear Patches); by width bin B1 92.4 / B2 89.8 / B3 84.2 %. |
| 17 | S3-reduced LiDAR **F1 claim** gate: ≥ 150 gold patches with LiDAR in ≥ 4 blocks | **FAIL** | The entire corrected gold set is 94. No LiDAR accuracy claim is permitted — yet `LIDAR/xgb` gold F1 **0.889** is in the results and **S2+LiDAR+GEOM is the deployed block**. See drift D2. |
| 18 | Split precondition: pine patches occupy ≥ 4 distinct 5 km blocks, else "single-site" | **PASS (marginally)** | The 11 gold pines occupy **8** distinct 5 km blocks (6 in A, 2 in B), but at 1–3 pine per block. Weak pine (n = 1,590) is spread across box A only. |
| 19 | "Weak-labelled patches are barred from the test fold in code" | **NOT IMPLEMENTED — deviation** | **73 of 94** corrected gold patches carry a weak provenance (SVTM_eucalypt 64, ABARES interior 6, ABARES edge 2, SVTM_other 1); **8 of 11** gold pines are ABARES-provenance. `gold_eval.py` never excludes weak rows from `gold`. |
| 20 | Primary metric = binary pine-vs-broadleaf F1; never 3-class macro-F1 over a class with n < 30 | **VIOLATED in the weak pipeline** | `pilot_results.json` reports 3-class macro-F1 as its headline *and* as its width curve, in bins where `other` support is far below 30 (the ≤ 2 px bin has **n = 18 total**). |
| 21 | Width bins fixed at B1 ≤ 3.0 / B2 3.0–5.4 / B3 > 5.4 px | **VIOLATED in the weak pipeline** | Five unregistered bins used (≤ 2, 2–3, 3–5, 5–10, > 10 px). `gold_eval.py` uses the registered bins correctly. |
| 22 | Bootstrap 1,000 block resamples for headline numbers | **PARTIAL** | `gold_eval.py` uses 1,000 ✓. `pilot_eval.py` uses **300** for its headline macro-F1 CIs — the pre-registered *exploratory* level. |
| 23 | x-axis validation: `skeleton_width` vs LiDAR crown width scatter, "reported alongside" | **NOT PRODUCED** | Absent from every result file, although LiDAR structure features exist for **22,003/22,003** pilot patches. This is the answer to the first reviewer objection (errors-in-variables) and it is free. |

### Where the orchestrator's interpretation drifts from the pre-registration

**D1 — the important one.** `PROJ_NOTES.md` 00:58 records "S1 gate (a) FAILS (gold pine count) → **S1/S4 gold
verdicts INCONCLUSIVE**". The pre-registration defines **FAIL** for exactly this condition, and "inconclusive" is a
category that exists only for **S4**, never for S1. Reporting S1 as inconclusive instead of failed is precisely the
`tree-species-full-nora` CONTRACT_VIOLATION pattern the pre-registration was written to prevent. S1 must read
**FAIL → the gold-based width claim is dropped**.

**D2.** `PROJ_NOTES.md` 23:50: "S3 LiDAR block re-enters the matrix under the pre-registered rule; **not a
deviation**." It is a deviation twice over: LiDAR is **not** in the Claim-1 feature-block list
(GEOM, S2-phenology, TESSERA-128, GEOM+f, combinations), and S3's own rule licenses **only** descriptive use until
≥ 150 gold-with-LiDAR patches in ≥ 4 blocks exist. The correction that motivated it (87 % coverage) changes the
*coverage* fact, not the *evaluation* gate. That the deployed model is S2+LiDAR+GEOM makes this the single largest
drift in the run.

**D3.** `PROJ_NOTES.md` 00:58: "Registration gate: overall ΔF1 ≤ 0.025 (**PASS**); B1 envelope up to 0.2." The gate
is **per bin**, not overall. Pooled B1 moves 0.20 (S2) and 0.33 (TES) and therefore **fails**; the pre-registered
consequence is that no comparison may be reported for that bin. An "overall PASS" inverts the rule.

**D4.** `PROJ_NOTES.md` 00:58: "width effect only in ≤ 2 px bin (0.63 vs 0.80–0.87)". Wrong metric, wrong bins,
n = 18, and the effect is entirely the `other` class. See §0 item 2.

**D5.** Any statement that the weak-label CV tested Tessera. It did not. See §0 item 1.

**D6.** `PROJ_NOTES.md` 23:50 CORRECTION: "LiDAR covers … **100 % of both pilot boxes**". `lidar_coverage.json`
records box A `n = 0, frac = null`. The audit is over the 162,793-patch deployment population, which contains no box-A
patches at all; the claim is unsupported by the file cited and conceals the population mismatch (§0 item 3).

---

## B. Three rounds of critical dialogue

### Round 1 — "You did not measure a width curve; you measured one pine."

**Objection.** The paper's entire contribution is F1 as a function of object width, evaluated on an independent gold
set. The corrected gold set has **11 pines in 94 patches**, distributed B1 **1** / B2 **3** / B3 **7**. The narrow
bin — the bin the title is about — rests on a **single** patch (`…35_13-148_34:92`, 2.32 px, ABARES softwood
interior, box A). Every per-bin F1 in the narrow end is a one-observation statistic that can only take the values
0, 0.67 or 1.0. The pre-registered minimum was 60 patches and 15 minority per bin; the delivered set is 37 %, 57 %
and 63 % of the count requirement and 7 %, 20 % and 47 % of the minority requirement. Worse, the two delivered gold
evaluations are **contaminated**: they include the 18 conf-3 calibration chips, which were drawn **by provenance**
(20 `ABARES_soft_interior`, 20 wide `SVTM_eucalypt_PCT`) — the exact non-random, easiest-case, inventory-anchored
selection the pre-registration forbids for the evaluation set. All 10 contaminating pines land in box A, inflating
its pine count from 9 to 19 and roughly doubling the apparent support for every per-bin number in
`gold_eval_boxA/gold_eval.json`.

**Rebuttal, from the JSONs only.** The pre-registration anticipated this and the project honoured it: the gate is
reported as `prereg_gate_S1a_60_per_bin_15_minority_conf3: false` in `vlm_calibration.json`, the contamination was
self-detected within 8 minutes and corrected runs (`goldv2_A`, `goldv2_AB`) are queued with `--gold-split-csv`. The
interpreter that produced the labels is itself validated: conf-3 precision **1.00 (18/18)** with **zero**
pine→broadleaf confusions, and the gold pines occupy **8 distinct 5 km blocks**, satisfying the ≥ 4-block
precondition, so the pine signal is not a single plantation. And the gold set is not the only evidence: the
weak-label CV has **1,590** pine patches under 5 km-blocked GroupKFold.

**Residual — what stays unsupported.** The gate still fails, and no arithmetic available tonight closes it. To reach
S1(a) the project needs **+38 gold and +14 conf-3 pines in B1, +26/+12 in B2, +22/+8 in B3** — 86 more chips and 34
more conf-3 pines against an observed conf-3-pine yield of **11/201 = 5.5 %**. To reach S1(b) it needs ~**40 pines
per bin**, because 11/11 perfect pine recall still gives a Clopper–Pearson half-width of **0.142**, nearly double the
0.08 ceiling. The corrected set also **fails the gate at conf ≥ 2** (B1 53, B2 58, B3 65 with 8/8/11 pine), so there
is no permissible relaxation either. The width curve on gold labels is dead for tonight, and it must be written as
dead.

### Round 2 — "The numbers that look strong are the same number twice."

**Objection.** The headline agreement — weak-CV pine F1 **0.959** (S2+LiDAR, n = 5,832) against gold pine F1
**0.927–0.974** — is presented as independent corroboration. It is not. (i) `gold_eval.py` trains on
`weak_cls` derived from `provenance ∈ {ABARES_soft_interior, ABARES_soft_edge}` → pine, `SVTM_eucalypt_PCT` →
broadleaf, and then evaluates on gold rows **73 of which (78 %) are the very same weak-labelled patches**, with
**8 of 11 gold pines** carrying ABARES provenance. The "independent" gold label is, for most rows, the VLM
confirming the polygon that also supplied the training label. (ii) The weak-label task itself is circular by
construction: in `supplementary_analyses.py` the positive class is literally
`provenance.str.startswith('ABARES')`, so the weak-CV "pine F1" measures how well S2 phenology reproduces **ABARES
polygon membership**, with all of ABARES' own commission and omission error baked into both sides. (iii) Spatial
confounding: pine exists only in box A (Wee Jasper–Tumut softwood estate, `by_box.S2.A n = 5,832`, box B absent from
the S2 block entirely in that run), so "pine vs broadleaf" is partly "Wee Jasper vs Yass" — different slope, aspect,
elevation, soil and pasture background — exactly §E2 of the devil's-advocate review. A 5 km GroupKFold does not
break a 400 km²-scale site contrast.

**Rebuttal, from the JSONs only.** The circularity is not total. Of the 11 gold pines, **1 sits on an
`SVTM_eucalypt_PCT` polygon** and **2 carry no weak provenance at all** — i.e. the gold set contains genuine
disagreements with the weak sources, and the model still classified them correctly (`by_provenance` accuracy 1.00 for
ABARES interior and SVTM under S2/xgb box A; 0.917 for the no-provenance group, i.e. 1 error in 12). Only **1 of 11**
gold pines was `adjacent_pine = True`, so the adjacency-circularity route (§E3) was genuinely avoided in the draw.
The magnitude of the spectral separation is also too large to be pure site effect: on the **same** rows, GEOM-only
reaches pine F1 **0.307** and macro-F1 0.389 while S2 reaches **0.941**, and the geometric features are exactly the
ones that would encode "which estate is this". If the signal were site, geometry and location-correlated structure
would capture more of it than they do. LiDAR-only reaching **0.798** independently corroborates that the pine/eucalypt
contrast is a genuine physical one (dense uniform conifer canopy vs open irregular eucalypt), not a spectral
coincidence of one estate.

**Residual — what stays unsupported.** Everything quantitative about *ground* accuracy. The strongest defensible
statement is "agreement with ABARES/SVTM polygons", not "accuracy". There is no out-of-box test fold containing pine
(box B has 2 gold pines and ~0 weak pine), so the pine class has **no geographic generalisation test whatsoever**.
And the interior→edge number cannot stand in for one: `pine_recall_on_edge = 0.795` is computed on 522 patches that
are 100 % pine by construction, with no precision, no F1, no negative class, and with training interiors physically
abutting the test edges. Under the pre-registered definition of Δ, nothing has been measured. Claim 2 is not
"preliminary"; it is **absent**.

### Round 3 — "Three of the feature-block conclusions are software artefacts, not measurements."

**Objection.** (i) **Tessera parity is phantom.** In `pilot_results.json`, `TES` and `TESCORE` do not appear;
`TES+GEOM` has `n_features = 7` and confusion matrix `[[9102,742,3019],[482,55,159],[655,70,865]]` — **byte-identical
to `GEOM`** — and `S2+TES` has `n_features = 494` and is identical to `S2`. `pilot_eval.py` builds
`TES = [c for c in cols if c.startswith('tes_') …]`, drops empty blocks, then forms `TES+GEOM = [] + GEOM`. The weak
feature table had no `tes_` columns. There is no weak-label Tessera result. (ii) **The width degradation is an
`other`-class artefact**: the ≤ 2 px bin has n = 18, `other` F1 = 0.000, and binary pine F1 of 0.857–0.923 there
against 0.973–0.991 at 2–3 px — the curve is flat or rising in the registered metric. (iii) **The B1 confidence
intervals are degenerate**: `boot()` in both scripts skips any resample lacking both classes, so with 1–2 positives
almost every retained resample is the same one, producing `f1_ci = [1.000, 1.000]` on n_pine = 2 — a zero-width 95 %
interval. Publishing that would be an outright statistical error. (iv) **Blocks are not compared on a common
sample**: GEOM and LiDAR are evaluated on 15,149 rows spanning both boxes, S2 on 5,832 rows in box A only. The
advertised "S2 0.806 vs LiDAR 0.63 vs geometry 0.39" contrast is across three different populations; restricted to
box A it is 0.806 vs 0.644 vs 0.442. (v) **`other` is not a class.** It is the SVTM PCT residual: n = 696,
F1 = 0.519 at best, provenance accuracy **0.079** under GEOM and **0.435** under S2, and it is the sole driver of
every apparent width effect. It behaves like label noise with a name.

**Rebuttal, from the JSONs only.** The Tessera question is not lost, because the **gold** evaluation *did* load
Tessera: `TES`, `TESMED`, `TESCORE` all appear in both `gold_eval.json` files with distinct values (box A xgb
1.000 / 1.000 / 0.950; pooled 0.927 / 0.927 / 0.857), and they differ from `S2` (0.974 / 0.927). So the S4 comparison
exists, it is merely underpowered rather than unrun — and what it shows is the pre-registered *"survive"* pattern:
|ΔF1(TES − S2)| = **0.000** in B1 in both evaluations. On `other`, the pre-registration already ruled it out of the
**trained** scheme (2 classes only) and out of the **emitted** scheme (`other-unknown` is a conformal abstention, not
a botanical class), and `train_deploy.py` honours that exactly: `WEAK_PINE`/`WEAK_BROAD` only, `other` never enters
`y`. The registration gate also behaved: within box A the maximum ±1 px excursion is **0.037**, below the 0.05
threshold, so the box-A feature comparison is not a reprojection artefact — the failure mode that produced macro-F1
0.22 in `tree-species-full-nora` did **not** recur.

**Residual — what stays unsupported.** The S4 "survive" verdict is arithmetic on one pine in B1 and cannot be
claimed; the pre-registration's own g2 gate forbids it, and pooled B1 additionally fails the registration gate
(S2 1.00 → 0.80, TES 1.00 → 0.67 under a single-pixel shift), which means the only bin where the GeoFM question is
interesting is the one bin where no comparison may be reported. The aggregation arm fails its own PASS criterion
(spread 0.05–0.07 with overlapping CIs) and must be written as "operator does not matter" — which is fine, but it is
a null, and Corley 2026 has already published the positive version of that question with 11 operators. The mandated
Tessera caveats (pixel-wise temporal encoder, arXiv:2607.03949; S1+S2 inputs vs an S2-only comparison block) are in
the plan but in none of the results text. And the **deployment-domain mismatch** is unaddressed anywhere: 0 of
162,793 target patches lie in box A, so the pine class of the shipped product is calibrated, trained and validated
entirely outside the area it will be applied to, with 13 % of target patches additionally missing the LiDAR block
the deployed model uses.

---

## C. Scores

| Dimension | Score | Justification |
|---|---|---|
| **Novelty** (given `NOVELTY_REPORT.md`) | **7 / 10** | The *idea* scores as the novelty check found it: C1 7, C2 7 (aggregation arm incremental), C3 8, and the killer-paper check returned nothing containing all four elements. But the realisable novelty tonight is lower — **6/10** — because C3 (the most novel claim, 8/10) never opened its gate and C1 cannot be measured on gold. What remains novel and deliverable is the narrow-object GeoFM/phenology question and the width curve **on weak labels**, in a space that gained four relevant preprints in six months (one 48 h old). |
| **Evidence strength tonight** | **3 / 10** | 11 gold pines; 1 in the bin the title is about; per-bin CI half-widths either 0.000 (degenerate) or 0.500; 78 % of the gold set is weak-labelled and 8/11 gold pines are ABARES-provenance; no out-of-box pine test fold; Claim 2 gate short by 7.3×; Tessera absent from the only large-n run; the reported width effect is a 3-class artefact in an n = 18 bin. The points it does earn are real: 5 km-blocked CV on n = 5,832 with 1,590 pine, a clean registration gate in box A (max 0.037), a blind-calibrated interpreter at 1.00 precision, and four honest negatives. |
| **Deliverability of the brief's fixed outputs** | **7 / 10** | `train_deploy.py` + `make_outputs.py` cover per-patch class + confidence, GeoPackage, 10 m 3-band GeoTIFF, confusion matrices, PNG quick-looks and a failure gallery; the chain is queued with `afterok`. Two gaps: the failure gallery draws **only** from gold disagreements, which will yield ~3–5 chips against a required ≥ 12; and the `skeleton_width`-vs-LiDAR-crown-width scatter mandated by the pre-registration does not exist. Risks: 13 % of patches lack LiDAR and will fall to `other-unknown` for the wrong reason, and `s2C00`/`reg_lidar` must finish before `deploy_reg` releases. |
| **ISPRS JPRS fit** | **6 / 10** | The venue precedent is right (Alonso 2023 is in JPRS) and the framing is a methods/diagnostics paper of the shape JPRS takes. But a JPRS paper needs a measured result; what exists tonight is a pre-registered failure plus a weak-label demonstration in one 400 km² landscape with no independent ground data and no geographic pine test fold. As a short methods/negative-result contribution with a released 162,793-patch product it is a plausible JPRS submission **after** a labelling campaign; tonight it is a strong pilot. |
| **Overall** | **5 / 10** | Excellent process discipline (the pre-registration caught the failure and the contamination was self-detected in 8 minutes) attached to evidence that cannot carry the advertised claims. The honest paper is smaller and better than the umbrella. |

---

## D. Minimum viable improvements in the remaining ~7 h, ranked by value / cost

Four of these are **already queued** in the `supp` job (`supplementary_analyses.py`): weak-label binary width curve
with 1,000-resample block-bootstrap CIs, conformal calibrate-in-A → test-in-B, leave-one-block-out on the gold pines,
and the weak-source-vs-gold reliability crosstab. Good call; they are items 5–8 below and cost nothing further.

### DO — ranked by value / cost

1. **Delete the phantom Tessera rows from the weak-pipeline results and never quote them.** (5 min, text only.)
   `TES+GEOM` ≡ `GEOM` and `S2+TES` ≡ `S2` because the Tessera columns were absent. This is the only change tonight
   that prevents publishing a fabricated number. Replace with one sentence: "Tessera was evaluated on the gold set
   only; the weak-label run's feature table did not include the embedding columns."
2. **Retire the 3-class macro-F1 as the headline and the width narrative; restate both in binary pine F1.**
   (15 min once `supp` lands.) The ≤ 2 px "collapse" (0.63) must be withdrawn: binary pine F1 there is 0.923, and
   2–3 px is the *best* bin (0.973–0.991). Report 3-class only as an appendix table, captioned that `other` is an
   SVTM PCT residual with provenance accuracy 0.079–0.457, not a botanical class.
3. **State the deployment-domain mismatch and add a two-line domain table.** (10 min.) Box A = 148.224–148.414 °E,
   deployment region = 148.6–149.8 °E, `lidar_coverage.json pilot_boxes.A.n = 0`. Of 162,793 target patches, **0**
   are in the box that supplies every pine observation; the in-region validation is box B with **2** gold pines. A
   reviewer and a data user both ask this first, and it also bounds how the deployed pine count may be interpreted.
4. **Produce the `skeleton_width` vs LiDAR-crown-width scatter.** (20 min; LiDAR features exist for
   22,003/22,003 pilot patches.) Pre-registered and missing, and it is the direct answer to the devil's advocate's
   first objection (errors-in-variables on a self-produced x-axis). Report Spearman ρ, the residual SD in px, and
   the SD restricted to B1 — the last number is what licenses or kills any future width claim.
5. **Weak-label binary width curve with block-bootstrap CIs** — queued (`supp` a). Verify it lands; it is the only
   width figure that will have usable n (B1 ≈ 1,460, B2/B3 in the thousands).
6. **Conformal coverage drop A → B** — queued (`supp` b). This is S6's pre-registered headline and is currently
   missing; without it S6 has no reportable result at all.
7. **Leave-one-block-out on the 11 gold pines** — queued (`supp` c). Report recall with an **exact Clopper–Pearson**
   interval (11/11 → [0.715, 1.000]), not a block bootstrap, which is degenerate at this n.
8. **Per-provenance reliability table** — queued (`supp` d). Add the single most informative cell by hand: 1 of the
   11 gold pines sits on an `SVTM_eucalypt_PCT` polygon, i.e. a measured SVTM commission case.
9. **Fix the degenerate bootstrap before `goldv2_*` runs, or annotate around it.** (20 min edit, or 0 min +
   a caption.) `boot()` discards single-class resamples; report the discarded fraction and print **"CI not
   estimable"** instead of `[1.00, 1.00]` wherever n_pine < 5. If there is no time to edit and re-queue, the report
   must simply not print any zero-width interval.
10. **Common-sample feature ablation.** (15 min CPU.) Re-run the block comparison restricted to the 5,832 box-A rows
    that carry all blocks, so GEOM / LiDAR / S2 / S2+LiDAR are compared on identical rows. The current
    0.806 / 0.63 / 0.39 contrast spans three different populations; the honest box-A numbers are 0.806 / 0.644 /
    0.442.
11. **Fill the failure gallery from already-rendered chips.** (20 min, no new labels, no new rendering.) The gold set
    will yield only ~3–5 disagreements against a required ≥ 12. Draw the remainder from the **82 conf-2 gold chips**
    and the **17 `other` + 11 `unsure`** chips that are already on disk, plus the weak-OOF confusions
    (63 eucalypt→pine, 54 pine→eucalypt under S2+LiDAR). Label each panel with pid, width_px, provenance, p_pine and
    conformal set. Extend `make_outputs.py`'s gallery source beyond `j.pred2 != j.cls` on gold only.
12. **Split `other-unknown` into two reasons in the product.** (10 min.) `train_deploy.py` maps both "conformal set
    size ≠ 1" and "features missing" to `other-unknown`. With 13 % of target patches lacking LiDAR these are very
    different things for a user. Add a `reason` column (`abstain_conformal` / `no_features`) and report the two
    counts separately.
13. **Write the mandated Tessera caveat into the results text, not just the plan.** (5 min.) Pixel-wise temporal
    encoder (arXiv:2607.03949); Tessera ingests S1+S2 while the comparison block is S2-only; claim restricted to
    temporal-encoder compression under sub-pixel mixing. Also pre-empt Ratsakatika 2026 (arXiv:2609.28194): a 5 km
    GroupKFold is *weaker* separation than the 10 km buffer under which the GeoFM advantage became non-significant.
14. **Note that the emitted scheme collapses from 4 values to 3.** (2 min.) Because acacia is unanswered everywhere,
    `train_deploy.py` emits every non-pine singleton as `broadleaf-unresolved`; plain `broadleaf` is never emitted.
    Defensible, but it must be stated rather than discovered by a user.

### DON'T

- **Do not draw 40 more targeted pine chips.** This is the tempting one and it is arithmetically hopeless.
  S1(a) needs **+86 gold patches and +34 conf-3 pines** across the three bins; the observed conf-3-pine yield is
  **11/201 = 5.5 %**, so even at a 25 % targeted hit rate 40 chips return ≈ 10 conf-3 pines — a third of what **one**
  bin needs. S1(b) needs ~**40 pines per bin** (CP half-width at 11/11 is 0.142 against a 0.08 ceiling). And a
  prevalence-targeted draw breaks the pre-registered stratified-random frame and re-imports exactly the ABARES
  adjacency circularity §E3 warns about, converting a clean FAIL into a contaminated FAIL. Cost 1.5–2 h of 7.
  **No.**
- **Do not relax to conf ≥ 2 as a headline.** It fails S1(a) in all three bins anyway (53 / 58 / 65 with 8 / 8 / 11
  pine) and its precision is 0.865, below the 0.90 gate. Keep it exactly where it is: a labelled sensitivity
  analysis.
- **Do not re-queue the deployment on a different feature block.** S2+LiDAR beats S2 by +0.018 pine F1
  (0.941 → 0.959) with overlapping CIs; ~130 SU is already committed and the chain is dependency-held. Ship
  S2+LiDAR+GEOM, disclose the S3 gate failure (D2), and if it is free, write an `p_pine_s2only` column alongside so
  the LiDAR dependence can be audited post hoc.
- **Do not attempt to rescue Claim 2.** The gate is short by 7.3×, Δ was never computed, and the identification
  control does not exist. Any Δ produced in the next 7 h would be a post-hoc number against a failed gate.
- **Do not report `LIDAR/xgb` gold F1 0.889 as an accuracy result.** S3's gate forbids it.

---

## E. Recommended final claim wording and the exact DEVIATIONS list

### Title

> **How narrow can 10 m genus attribution go? A pre-registered, width-resolved evaluation of phenological,
> structural and foundation-model features for woody patches in agricultural land — and why label prevalence, not
> object width, is the binding constraint.**

Consistent with `NOVELTY_REPORT.md` §(c)(1): no resolution clause, width kept as the axis. The second clause is what
the evidence actually delivered and is itself the transferable finding.

### Primary claim 1 (replaces S1 + S4; this is what the numbers support)

> Over 5,832 woody agricultural patches in a 400 km² softwood–farmland landscape, 10 m Sentinel-2 2024 seasonal
> phenology reproduces national plantation-inventory and state vegetation-map genus labels at pine F1 **0.941**
> (5 km-blocked GroupKFold; **0.959** with 1 m LiDAR structure, ΔF1 = +0.018 with overlapping CIs), and this does
> **not** degrade across the width range the landscape provides: pine F1 **0.98** at 2–3 px (n = 378), **0.92** at
> 3–5 px (n = 1,982), **0.93** at 5–10 px (n = 2,178). Patch geometry alone reaches **0.31** and LiDAR structure
> alone **0.80** on the same landscape. At 10 m, over the 2–10 px range, object narrowness is **not** the binding
> constraint on genus attribution; label availability in the narrow tail is.

Supporting, explicitly under-powered: the independent gold evaluation (94 photo-interpreted patches, 11 pine)
returned pine F1 0.93–0.97 with |ΔF1(Tessera − S2-phenology)| = 0.000 in the ≤ 3 px bin, but **failed its
pre-registered power gate in every bin** and is reported as a failed test, not as a result.

### Primary claim 2 (replaces the gated S2 claim; converts the failure into the finding)

> A pre-registered, blind-calibrated overhead-chip interpretation protocol (confidence-3 precision **1.00**, 18/18,
> zero conifer→broadleaf confusions) applied to 201 stratified-random chips over 1,328 km² returned **11**
> confidence-3 pine patches — **1** of them below 3 px — against a pre-registered requirement of 60 patches and 15
> minority-class patches per width bin. Object-stratified random sampling cannot power a width-resolved genus
> evaluation at realistic regional conifer prevalence: reaching the pre-registered precision would require ~40
> minority patches per bin, i.e. an order of magnitude more interpretation, or a prevalence-targeted frame that
> reintroduces inventory circularity. We therefore ship the regional product with conformal abstention in place of a
> validated per-bin accuracy, and report the sampling-frame arithmetic as the reusable result.

This stays inside `NOVELTY_REPORT.md` §(c)(5)-(6) — it does not claim Δ, it does not claim "transfer tax across
object geometry", and it demotes the VLM protocol to Methods + a QA table exactly as §(c)(6) requires — while
retaining the part of C3 that is genuinely novel (label geometry and prevalence as the binding transfer axis).

### Supporting analyses (no claim language)

- Feature-block × width matrix on gold: reported with the ±1 px shift envelope and the failed power gate.
- Conformal `other/unknown` delivery: coverage w.r.t. weak and w.r.t. gold as **two** numbers, plus the A→B drop,
  introduced in the same sentence as Einbinder et al. 2024 (arXiv:2209.14295) and the RSE 2023 LULC-conformal paper
  so the gap reads as confirmation, not discovery.
- LiDAR coverage: 87.3 % of 162,793 patches (78.6–93.2 % by category; 92.4 / 89.8 / 84.2 % by width bin). Descriptive
  only; no accuracy claim (S3 gate not met).
- SVI: two sentences with Hoffmann et al. 2025 (10.1016/j.isprsjprs.2025.02.020) as the prior — 2.0 % of patches
  within 50 m, 6.3 % of `Trees next to Roads`, 0.0 % in box A; route not viable, overhead chips justified.
- Acacia: not trainable — 0 acacia-associated patches, **0/241** chips returned `acacia_present = yes` (230 no, 11
  unsure), ALA unavailable. Emitted as `broadleaf-unresolved`. Note honestly that no separability bound was measured.
- Provenance-stratified reliability table (S5 dissolved), including the 1 gold pine on an SVTM eucalypt polygon.

### Must **not** appear anywhere in the paper

A width threshold w\*; any Tessera-vs-phenology statement sourced from the weak-label run; any Δ or transfer tax;
any LiDAR accuracy claim; `other` as a botanical class; any zero-width confidence interval; the word "inconclusive"
attached to S1.

### DEVIATIONS section — the exact list the report must carry

1. Gold evaluations `gold_eval_boxA` / `gold_eval_AB` (00:48 / 00:56) mistakenly included the 18 confidence-3
   **calibration** chips (n = 77 / 112 instead of 67 / 94). Detected at 00:58; superseded by `goldv2_A` / `goldv2_AB`
   with `--gold-split-csv`. The preliminary numbers are cited only as superseded and are slightly optimistic: the 10
   contaminating pines were all provenance-selected `ABARES_soft_interior` chips in box A.
2. Pre-registered rule "weak-labelled patches are barred from the test fold in code" was **not implemented**: 73 of
   94 corrected gold patches carry a weak provenance (SVTM_eucalypt 64, ABARES interior 6, ABARES edge 2,
   SVTM_other 1); 8 of 11 gold pines are ABARES-provenance.
3. LiDAR entered the Claim-1 feature-block matrix and the deployment block, although it is not in the pre-registered
   Claim-1 block list and S3's gate (≥ 150 gold-with-LiDAR patches in ≥ 4 blocks) is not met. Logged at 23:50 as
   "not a deviation"; it is one.
4. The weak-label pipeline reported a **3-class macro-F1** (pine / eucalypt / other) as its headline and its width
   curve, against the pre-registered "binary pine-vs-broadleaf F1 … never a 3-class macro-F1 over a class with
   n < 30".
5. The weak-label pipeline used five unregistered width bins (≤ 2, 2–3, 3–5, 5–10, > 10 px) instead of the
   pre-registered B1 ≤ 3.0 / B2 3.0–5.4 / B3 > 5.4 px.
6. The weak-label pipeline's `TES` and `TESCORE` feature blocks were **empty** (0 columns); `TES+GEOM` and `S2+TES`
   are therefore duplicates of `GEOM` and `S2` and contain no Tessera information. No Tessera result exists on weak
   labels.
7. Block bootstrap for the weak-pipeline headline CIs used **300** resamples; the pre-registration specifies 1,000
   for headline numbers and 300 for exploratory tables.
8. The block bootstrap discards resamples that contain a single class, so per-bin CIs on bins with 1–2 gold pines are
   conditional and degenerate (e.g. `[1.000, 1.000]` on n_pine = 2). Affected cells are reported as not estimable.
9. Feature blocks were evaluated on **different row sets** (GEOM / LiDAR n = 15,149, boxes A+B; S2 and all S2
   combinations n = 5,832, box A only), so the headline block contrast is not a common-sample ablation.
10. The ±1 px registration gate is **per bin**: it passes in box A (max excursion 0.037) and **fails** in the pooled
    B1 bin (S2 1.000 → 0.800; Tessera 1.000 → 0.667). A single "overall PASS" was recorded at 00:58; the per-bin
    result governs and no pooled-B1 comparison is reported.
11. S6's pre-registered headline (conformal coverage drop, calibrate-in-A → test-in-B) was not computed in the
    delivered pilots; it is queued in `supplementary_analyses.py`.
12. The acacia decision was taken on the count clause (0 acacia-associated patches) **without** the pre-registered
    AUC + bootstrap CI, which does not exist (`acacia_separability.json: pairs {}`).
13. Claim 2 (S2) gate failed (11 verified pine vs ≥ 80). Δ, its identification control and the correction arm were
    not computed. The only related number — ABARES interior → edge pine recall 0.795 (n = 522) — is recall-only on an
    all-positive set with no spatial separation and is **not** Δ.
14. Declared post-hoc addition (logged 00:45, not a threshold change): Corley-style `stats` pooling (`TESSTATS`) as a
    supplementary Tessera aggregation operator.
15. **Deployment-population mismatch**: box A (148.224–148.414 °E), the only box containing pine and the source of
    every pine number in this study, lies **outside** the 162,793-patch deployment region (148.6–149.8 °E);
    `lidar_coverage.json` records 0 deployment patches in box A. The deployed pine class is extrapolated.
16. ALA contributed **0** labels (HTTP 503); the v2 label rebuild was discarded in favour of the frozen v1 set
    (12,863 vs 10,642 SVTM eucalypt patches).
17. Chip capture dates were not queried per chip; only the Wayback release (26334, 2026-08-05) is recorded.
18. The emitted scheme collapses from four values to three: because the acacia question is unanswered everywhere,
    every non-pine singleton is emitted as `broadleaf-unresolved` and plain `broadleaf` is never emitted.
19. Both "conformal set size ≠ 1" and "features missing" are emitted as `other-unknown`; ~13 % of target patches lack
    1 m LiDAR and will fall into the second category.

---

## F. Experiment-design feedback for the deployment and report stage

### Metrics to report

- **Primary, everywhere**: binary pine F1 with precision, recall, balanced accuracy and OA. **Never print a metric
  without its n and n_pine in the same cell.** Any cell with n_pine < 15 prints "not estimable", not a number.
- **Two evaluation tracks, never merged**: (i) weak out-of-fold, 5 km-blocked, n = 5,832 box A (1,590 pine),
  captioned "agreement with ABARES/SVTM polygons, not ground truth"; (ii) gold conf-3, n = 94 (11 pine), with
  **exact Clopper–Pearson** intervals alongside the block bootstrap, and the failed power gate stated in the caption.
- **Stratifications**: width bin (B1/B2/B3 as registered, plus the 5-bin version as a supplement), provenance,
  `category_name`, box, and `adjacent_pine` as a covariate (the pre-registration's own design).
- **Conformal**: coverage w.r.t. weak **and** w.r.t. gold as two separate numbers; mean set size; singleton fraction;
  accuracy on singletons; abstention rate; and the A → B drop. Report the direction — the pilots over-cover
  (0.848–0.974 against nominal 0.90), which is the conservative direction and consistent with Einbinder 2024.
- **Deployment summary**: class counts over 162,793 (`pine` / `broadleaf-unresolved` / `other-unknown`), split by the
  two abstention reasons; by `category_name` and width bin; and a plausibility check — the fraction of predicted pine
  within X km of any ABARES softwood polygon. If predicted pine is spatially diffuse across a region that has almost
  no mapped softwood, say so rather than shipping it silently.
- **SU ledger**: actual SUs per job (box A S2 = 2.9 SU recorded; ~130 SU committed for the region chain). Report
  against the 2 KSU ceiling.

### Figures

| # | Figure | Why it is mandatory |
|---|---|---|
| F1 | **Width curve** — binary pine F1 vs width, weak-OOF over 5 bins with 5 km block-bootstrap CIs (n and n_pine annotated per point), gold points overlaid with Clopper–Pearson bars and the B1 point drawn as a single-observation marker. Caption states the weak curve's positive class is ABARES polygon membership. | This is the paper's figure. It must show the flat/rising binary curve, not the 3-class artefact. |
| F2 | **Confusion matrices** — weak-OOF (counts **and** row-normalised) beside gold (counts only, n = 94), for the deployed block. | Pre-registered fixed deliverable. |
| F3 | **Feature-block comparison on a common sample** — GEOM / S2 / LiDAR / S2+GEOM / S2+LiDAR / TES / TESMED / TESCORE / TESSTATS, all on the identical 5,832-row box-A sample, pine F1 with CIs. Annotate the Tessera bars with the S1+S2-vs-S2-only confound. | Fixes the current three-population contrast and carries the S4 caveats visually. |
| F4 | **Registration sensitivity** — F1 at shifts (0,0), (+1,0), (0,+1) per bin per block. Show the pooled-B1 excursion (1.00 → 0.80 / 0.67) rather than hiding it behind an "overall PASS". | The failure mode that destroyed the prior project; showing the gate working is a credibility asset. |
| F5 | **x-axis validation** — `skeleton_width` vs LiDAR-derived crown width scatter with ρ and residual SD, overall and within B1. | Pre-registered, missing, free, and it is the first reviewer objection. |
| F6 | **Failure gallery, ≥ 12 panels** — gold errors (~3–5) plus conf-2 disagreements and weak-OOF confusions from the 241 already-rendered chips, each labelled pid / width_px / provenance / p_pine / conformal set. Include the `other` and `unsure` chips as a panel on what the 2-class scheme cannot represent. | Fixed deliverable that the current code will under-fill. |
| F7 | **Conformal coverage** — nominal vs empirical, weak vs gold, A-calibrated vs B-tested. | S6's only reportable result. |
| F8 | **Deployment map + abstention map**, with the box-A outline drawn **outside** the region boundary. | Makes the extrapolation visible instead of arguable. |

### Caveats that must appear in the abstract

1. Single landscape; **pine present in one 400 km² box only**, and that box contains **none** of the 162,793
   deployed patches.
2. The pre-registered gold-set power gate (60 patches and 15 minority per width bin) **failed in all three bins**
   (22/1, 34/3, 38/7); the width claim is reported as a **failed test**, not as a result.
3. Training labels are national plantation-inventory and state vegetation-map polygons; cross-validated accuracy is
   **agreement with those polygons**, not with ground observation. No field data were collected.
4. Evaluation labels are overhead photo-interpretation by an automated interpreter, blind-calibrated at
   confidence-3 precision 1.00 on 18 chips (exact 95 % lower bound 0.82).
5. The `other` class is a vegetation-map residual and is excluded from every headline metric and from the deployed
   scheme; the emitted scheme is pine / broadleaf-unresolved / other-unknown.
6. Tessera ingests Sentinel-1 **and** Sentinel-2 while the comparison block is Sentinel-2 only, and Tessera is a
   pixel-wise temporal encoder; no spatially contextual foundation model was tested (AlphaEarth access blocked).
   Spatial separation is a 5 km block, weaker than the 10 km buffer under which a published GeoFM advantage became
   non-significant.
7. 13 % of deployed patches lack the 1 m LiDAR block used by the model and are emitted as `other-unknown` for that
   reason rather than through conformal abstention.
