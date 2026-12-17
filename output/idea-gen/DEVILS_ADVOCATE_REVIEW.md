# Devil's Advocate Review — shelterbelt species ideas S1–S6

Reviewer role: demanding senior reviewer, *ISPRS Journal of Photogrammetry and Remote Sensing*.
Written 2026-09-25 23:41 AEST (= T+0 for every time estimate below). No code run, nothing
downloaded; conclusions are from `BRIEF.md`, `output/LIT_REVIEW_REPORT.md` §2.8/2.9/§3,
`output/idea-brainstorm-raw.md` (all 12 ideas), `memory/MEMORY.md`, and read-only inspection of
live job/disk state.

---

## 0. Live state at T+0 (this changes several of the orchestrator's assumptions)

| Fact | Observed | Consequence |
|---|---|---|
| `179882790` s2boxA24, `179882791` s2boxB24 | **state `Q` (queued), not running**, `normal` 8 cpu / 32 GB / walltime 2:30 | The shared S2 block is **not** 1–2 h away. Realistic landing: queue 0.3–1.0 h + run 1.0–2.5 h → **T+1.5 to T+3.5**, and partial (month-by-month COGs, restartable) before that. |
| S2 script reads the **NCI datacube** (`module load dea/20231204`, `gdata/ka08`) | verified in `pilots/s2_monthly_composites.py` | Good: the no-internet-on-compute-nodes trap is already avoided. Do not "fix" this. |
| `min_gooddata=0.2`, `group_by='solar_day'`, 2024 only | verified | Cloudy months may yield 0–2 scenes → a ragged 12-month feature block, and **one year only**. Kills any cross-year claim tonight. |
| Tessera | **foreground `geotessera download` on the login node**, PID 424982, 5 min elapsed, **8.4 GB already on disk for box A** (~28 MB/s) | Much better than assumed. Box A likely complete ≈T+0.3; box B (2.3× the area) ≈T+0.8. **Tessera will very probably beat S2 to disk.** Risk is login-node process death, not availability. |
| copyq `179880427 off_zaf` → `/scratch/xe2/cb8590/offset_analysis/` | running 45 min | **Unrelated project.** Not the Tessera job. Do not count it. |
| SU | ≤80 committed, both jobs still queued; ceiling 2,000 | **The 2 KSU ceiling is irrelevant tonight.** The binding budgets are (a) ~8 h wall clock and (b) ~200–300 *serial* VLM chip interpretations by the orchestrator itself. Any idea defended on "it only costs 4 SU" is answering the wrong question. |

**Box geometry (from the PBS extents, EPSG:3577):** box A = 20.01 × 20.01 km = **400 km²**,
7,685 patches (19.2 /km²), 1,746 pine-adjacent (22.7 %). Box B = 31.53 × 29.44 km = **928 km²**,
14,297 patches (15.4 /km²), pine-adjacent ≈ 0. Combined pilot population **21,982 patches over
1,328 km²**.

**Two arithmetic facts that the brainstorm got wrong and that reframe everything:**

1. **These are not 1–3-pixel objects.** Verified `skeleton_width` quantiles (10 m px): p10 2.9,
   p25 3.8, **p50 5.4**, p75 8.7, p90 15.6. The median mapped patch is **54 m wide**. The
   "1–3 pixel" regime the brainstorm builds its narrative on is the **bottom ~12 %** of the
   population (≈2,600 patches in boxes A+B). Every idea whose novelty rests on "shelterbelts are
   1–3 S2 pixels wide" must be restated as "the narrow tail is 1–3 px", or a reviewer who opens
   the product will say the paper mischaracterises its own target.
2. **These are mostly not shelterbelts.** Canberra-region category mix: Non-linear 72,908 (44.8 %),
   Gullies 48,639 (29.9 %), Roads 30,016 (18.4 %), **Linear 6,802 (4.2 %)**, Patch Edge 2,224,
   Core 2,204. A paper titled "shelterbelt species map" that is 4.2 % linear patches is a scope
   mislabel and an easy desk-reject. Call the population **woody patches in agricultural land**
   and use `category_name` as a stratifier, not as a name.

---

## A. Per-idea critique

Scores: novelty / feasibility-tonight / impact, weighted **0.4 / 0.35 / 0.25**.

---

### S1 — Width-degradation curve (Idea 5)

**(i) Strongest ISPRS objection.**
*Your independent variable is unvalidated and quantised at exactly the scale where you make your
claim.* `skeleton_width` is derived from a morphological skeleton of a 10 m **binary** tree mask
produced by the authors' own prior classifier. At 2–3 px it is quantised to ±1 px (±33–50 %
relative error) and inherits every omission/commission error of the upstream tree mask. You are
plotting F1 against a noisy, self-produced proxy for width and calling the knee a transferable
constant w\*. Errors-in-variables on the x-axis **flatten** regression slopes — so a shallow
curve is uninterpretable, and a steep one may be an artefact of width-correlated mask quality.
Secondary objection: this is a diagnostic, not a method. An ISPRS reviewer will grant that the
degradation curve is unpublished but will ask what is *new* beyond a well-executed minimum-mapping-
unit analysis, which the fragmented-stand literature (Alonso 2023) and the entire sub-pixel
unmixing literature already anticipate qualitatively.

**(ii) Most likely failure tonight.**
Label starvation in precisely the bins that carry the claim. Six bins × ≥100 labels = 600 labelled
patches; the only label source that reaches the narrow tail is the orchestrator's own chip
interpretation, at ~60–120 s per chip serially. 600 chips ≈ 10–20 h — **more than the entire
window**. ABARES and SVTM are both width-biased toward wide objects, so using them to populate
the wide bins and VLM chips to populate the narrow bins **confounds width with label provenance
perfectly** — the exact confound the brainstorm's own risk note flags and then does not resolve.
Compounding: the S2 block does not exist until T+1.5–3.5, so the curve cannot even be attempted
before ~T+4.

**(iii) Pre-registered criterion I would accept.**
- Primary metric: **binary pine-vs-broadleaf F1** (not 3-class macro-F1 — see §D).
- Bins fixed *now* at the measured quantiles: **B1 ≤ 3.0 px, B2 3.0–5.4 px, B3 > 5.4 px** (three
  bins, not six — six is not affordable).
- Evaluation set: **VLM-gold labels only**, provenance code `gold`, never ABARES adjacency.
- Split: `GroupKFold` on **5 km × 5 km EPSG:3577 blocks** (box A = 16 blocks, box B ≈ 42; 10 km
  blocks give only 4 in box A and are unusable). Bootstrap 1,000 resamples **at block level**.
- **PASS** = (a) ≥ 60 gold patches in every bin with ≥ 15 of the minority class, (b) block-bootstrap
  95 % CI half-width ≤ 0.08 in every bin, and (c) F1(B3) − F1(B1) ≥ 0.10 with non-overlapping CIs.
- **Publishable null** = (a) and (b) hold but (c) fails → report "width-insensitive above 1 px"
  with the CIs. **FAIL** (drop the claim) = any bin < 60 gold labels or CI half-width > 0.08.
- Mandatory companion: the same curve computed **separately per label provenance**, and a
  `skeleton_width`-vs-LiDAR-crown-width scatter on whatever patches have LiDAR, as the only
  available validation of the x-axis.

**(iv) Scores.** Novelty **6** · Feasibility-tonight **7** · Impact **8** → **6.85**

---

### S2 — Plantation→belt domain-shift tax (Idea 6)

**(i) Strongest ISPRS objection.**
*Δ confounds three things and you attribute it to one.* Training on plantation interiors and
testing on farm belts varies **object geometry**, **label quality** *and* **geographic location
/ site conditions** simultaneously. Wee Jasper–Tumut softwood estate sits on different slope,
aspect, soil, elevation and pasture background from the farm belts you test on. A reviewer will
not accept "Δ = the cost of transferring across object geometry" without the location-controlled
contrast (interiors vs edges **within the same estate**) carrying most of Δ. Right now that
control (T2) is offered as a *correction*, not as the identification strategy — it must be both.

**(ii) Most likely failure tonight.**
**Label circularity.** The only pine-belt candidates you have are the 1,746 "pine-adjacent"
patches in box A, and adjacency is defined *from the same ABARES polygons you train on*. Training
on ABARES interiors and testing on ABARES-adjacent patches measures nothing except spatial
autocorrelation in ABARES. Breaking the circle requires VLM-verified pine belts sampled
**independently of adjacency** (stratified random on `skeleton_width`), which is the serial
bottleneck: ≥ 80 verified pine + ≥ 80 verified broadleaf belts ≈ 160–250 chips ≈ 3–5 h, directly
competing with S1's gold set for the same chips and the same agent. Second failure: with pine
present in box A only, Δ has **no out-of-box test fold containing pine** (see §E2).

**(iii) Pre-registered criterion.**
- Δ = F1(plantation-interior test) − F1(belt test), both from the **same T1 model** (interiors only),
  test blocks ≥ 5 km from any training polygon, 5 km GroupKFold within box A.
- **Gate before any Δ is reported**: ≥ 80 VLM-verified pine belts and ≥ 80 verified broadleaf
  belts, drawn by stratified random sampling on `skeleton_width`, **with adjacency to ABARES
  recorded as a covariate and explicitly not used for selection**.
- **Identification control (mandatory, not optional)**: F1(interior) − F1(edge-rind) within the
  same estate. If that gap < 0.3 × Δ, Δ is predominantly location, not geometry, and the claim
  must be restated as "transfer tax across plantation→farm context", not "across object geometry".
- **PASS for the correction claim** = best of {edge-only, width-matched importance weights, CORAL}
  recovers ≥ 0.5 × Δ with non-overlapping block-bootstrap CIs.
- Δ itself is reportable at any value **provided the gate and the control pass**.

**(iv) Scores.** Novelty **7** · Feasibility-tonight **5** · Impact **8** → **6.55**

---

### S3 — LiDAR structure + row periodicity, coverage-weighted (Ideas 7 + 2)

**(i) Strongest ISPRS objection.**
*You have one spatial block of LiDAR per box, so there is no valid spatially blocked evaluation
and therefore no defensible F1.* "Only ONE 4 × 10 km LiDAR tile overlaps each box" means 40 km²
of 400 (box A) and 40 of 928 (box B). Everything inside a single 4 × 10 km tile is one
plantation/farm neighbourhood; the cross-validation the brainstorm's own cross-cutting
requirement #1 declares *mandatory* cannot be run. Any reported structure-only macro-F1 is an
in-block number and will be rejected. Separately: 1 m CHM against 3–4 m row spacing gives ~3–4
samples per period — at or below the practical limit for a Welch spectrum, so a null result is
uninterpretable (you cannot distinguish "no rows" from "cannot resolve rows").

**(ii) Most likely failure tonight.**
Arithmetic: expected patches with LiDAR ≈ 770 (box A) + 615 (box B) = **~1,385 of 21,982 (6.3 %)**.
A 240-chip gold set drawn at random over the pilot boxes yields **~15 LiDAR-covered gold patches**.
To reach even 150 you must spend > 60 % of the entire chip budget inside 80 km² and 2 spatial
blocks — **S3 and S1 are in direct zero-sum competition for the same serial VLM budget**, and
funding S3 destroys S1's width stratification. Add ALS capture dates 2015/2020/2025 against S2
2024 (a 1–9 year offset on a fast-growing pine), and the `uint8` CHM needing a decode step.

**(iii) Pre-registered criterion.**
- **No F1 claim is permitted** unless ≥ 150 gold-labelled patches with LiDAR fall in ≥ 4 distinct
  5 km blocks, evaluated leave-one-block-out. Given the coverage above this criterion is designed
  to fail honestly; expect it to fail.
- **Default deliverable (pre-register as the expected outcome)**: (a) the **coverage audit number**
  — % of the 162,793 Canberra-region patches with 1 m LiDAR, by `category_name` and width bin —
  which is a genuine, citable, zero-cost fact; (b) descriptive structure-by-class distributions
  (height CV, P95, crown density, spectral flatness) on whatever patches exist, **labelled in the
  caption "single-block, no cross-validation, not an accuracy estimate"**.
- **PASS for elevation to a claim** = spectral-flatness single-feature AUC ≥ 0.75 under
  leave-one-block-out on ≥ 150 gold patches across ≥ 4 blocks, *and* a resolution check showing
  the 3–6 m periodicity is recoverable from 1 m data on ≥ 20 known plantation rows.

**(iv) Scores.** Novelty **6** · Feasibility-tonight **4** · Impact **6** → **5.30**

---

### S4 — Do Tessera embeddings survive 1–3-px belts? (Idea 9)

**(i) Strongest ISPRS objection.**
*The mechanism you claim to test is probably not present in the model you test.* The brainstorm's
hypothesis is that "the contamination happens inside the frozen encoder where no unmixing
correction can reach" because the encoder aggregates **spatial context**. That argument is about
AlphaEarth (spatially contextual). TESSERA is, to the best of my knowledge, a **pixel-wise
temporal encoder** over S1+S2 time series with little or no spatial receptive field. If so, the
narrowness penalty for Tessera is just ordinary sub-pixel mixing — the same mixing the S2
comparison block suffers — and the headline "GeoFM spatial context is a contaminant for linear
features" **cannot be tested tonight at all**, because AlphaEarth/GEE is BLOCKED. A reviewer who
knows the architecture will say the paper tests a claim its data cannot support.
Second objection: Tessera ingests **S1 + S2**; your comparison block is **S2 only**. Any observed
difference confounds "foundation model vs hand-crafted" with "S1+S2 vs S2". Lechner 2022 vs
Blickensdörfer 2024 are already in contradiction about S1's value (§2.9) — so this is not a
nit-pick.

**(ii) Most likely failure tonight.**
Not availability — Tessera is arriving fast (8.4 GB of box A in 5 min; box B by ≈T+0.8) and beats
S2 to disk. The failure is **grid mismatch**. geotessera serves lat/lon tiles; S2 is being written
on the EPSG:3577 10 m grid; the patches are EPSG:3857. Comparing two feature blocks on 2–3-px
objects across **two independent reprojections** is exactly the configuration that produced
species macro-F1 0.22 in `tree-species-full-nora`, root-caused to 1–2 px misregistration. Whichever
block happens to be better aligned to the patch geometry will win, and you will publish a
registration artefact as a foundation-model finding. Secondary: `MLPClassifier` on 128-d embeddings
with ≤ 240 gold labels will overfit unless the head is tiny and regularised, and Ball 2026's
finding that a non-linear head is essential (MLP 0.55 vs logistic 0.38) was measured with 43,834
parcels, not 240.

**(iii) Pre-registered criterion.**
- Both blocks resampled to the **same EPSG:3577 10 m grid, nearest-neighbour, one reprojection
  each, snapped to the same origin**. **Gate**: a ±1 px shift sensitivity test on *both* blocks;
  if macro-F1 moves by > 0.05 under a 1 px shift in the ≤ 3 px bin, **no comparison may be
  reported** for that bin — report the shift envelope instead.
- Gate g1: Tessera on disk for **both** boxes by **T+2.0**; else fall back to the PCA-32 surrogate
  of the S2 stack and report it as a **compression ablation, not a GeoFM result**.
- Gate g2: ≥ 60 gold patches per width bin (shared with S1). Head: logistic **and** a 1-hidden-layer
  MLP (≤ 32 units, α ≥ 1e-2), both reported; XGBoost as third.
- **"Embeddings survive"** = |ΔmacroF1(Tessera − S2-phenology)| ≤ 0.03 in bin B1 (≤ 3 px), CIs
  overlapping. **"Embeddings degrade faster"** = S2-phenology beats Tessera by ≥ 0.10 in B1 **and**
  Tessera ≥ S2-phenology in B3, both with non-overlapping block-bootstrap CIs (a crossover).
  Anything else = **inconclusive**, reported as such.
- Aggregation arm: exactly 4 operators pre-registered (mean, median, centreline-pixel, core with
  1-ring erosion). **PASS** = best − worst ≥ 0.03 with non-overlapping CIs; otherwise report
  "aggregation operator does not matter", which is itself a useful, honest result.
- **Mandatory caveat in the text**: state Tessera's receptive field and input sensors explicitly,
  and restrict the claim to *temporal-encoder compression under sub-pixel mixing* unless a
  spatially contextual GeoFM is actually tested.

**(iv) Scores.** Novelty **8** · Feasibility-tonight **6** · Impact **8** → **7.30**

---

### S5 — Provenance-weighted fusion + VLM calibration (Ideas 11 + 10)

**(i) Strongest ISPRS objection.**
*Your gold standard and one of your label sources are the same instrument.* The VLM is source S4
**and** the producer of the gold set S5. Spatial disjointness of chips removes per-chip leakage but
does **not** remove systematic interpreter bias — if the orchestrator systematically reads
dark-crowned *E. sideroxylon* as pine, both the source and the gold agree, and the reliability
matrix reports the VLM as highly accurate. The "source-reliability matrix", which is the entire
claimed artefact, is therefore circular for the one source that matters most. Second objection:
"estimate each source's accuracy against gold and reweight" is textbook weak supervision
(Dawid–Skene, 1979); the brainstorm's own §9 concedes the novelty is the *artefact*, not the
method — and an ISPRS methods paper cannot rest on a 2-source × 2-class table.

**(ii) Most likely failure tonight.**
Source inventory collapses on contact with the pilot geography:
- **ACT crown dataset (3,960 *P. radiata* singles, ~60k eucalypt) is out of scope entirely** —
  both pilot boxes are NSW. It contributes **zero** rows.
- **KartaView**: Murrumbateman 2,339 / Yass 1,704 (box B); **Wee Jasper / Uriarra / Gundaroo = 0**
  → box A, the only box with pine, has **no street-level imagery at all**.
- **ALA**: NSW-wide counts (P. radiata 2,077; A. dealbata 3,649 since 2010) over ~800,000 km²;
  boxes A+B are 1,328 km² = **0.17 % of NSW**. Uniform-rate expectation ≈ **3–6 records each**,
  road-biased. Statistically useless as a source.
- Remaining real sources: **ABARES (box A only, pine only)**, **SVTM (both boxes, broadleaf)**,
  **VLM chips (both, circular with gold)**. That is a 3 × 2 table with one cell empty and one
  circular. A 5-source × 3-class matrix needs ≥ 30 per cell = **450+ gold labels** — 2× the
  affordable chip budget.

**(iii) Pre-registered criterion.**
- **PASS requires an interpreter-independent gold set**: ≥ 100 patches whose class is fixed by a
  non-VLM source held out entirely from training (ABARES softwood interiors for pine; SVTM
  eucalypt-dominated PCTs for broadleaf), against which the VLM source is scored. Without this,
  **no reliability number for the VLM may be published**.
- **PASS** = best fusion strategy beats naive pooling by ≥ 0.04 macro-F1, non-overlapping
  block-bootstrap CIs, **and** every published cell of the source × class table has n ≥ 30.
- Predicted outcome: ≤ 6 populated cells → **FAIL**. Therefore **pre-register S5 as a reporting
  requirement, not a claim**: every training/eval row carries a provenance code, and all metrics
  are reported stratified by provenance (already mandated by cross-cutting requirements #3 and #7).
- The one publishable fragment worth keeping tonight: **VLM confidence calibration** —
  per-confidence-level precision against the independent gold set, with the verbatim prompt
  logged. Require **confidence-3 precision ≥ 0.90** before any chip enters the gold set.

**(iv) Scores.** Novelty **5** · Feasibility-tonight **4** · Impact **7** → **5.15**

---

### S6 — Conformal abstention / confidence band / `other-unknown` (Idea 4)

**(i) Strongest ISPRS objection.**
*Split conformal guarantees coverage with respect to the distribution that produced your
calibration labels — and your calibration labels are weak proxies.* If calibration uses ABARES
adjacency and SVTM PCT keywords, the 90 % "guarantee" is a guarantee of agreeing with a noisy
automated proxy 90 % of the time, not of containing the true species. Shipping a national product
with a "statistically guaranteed" confidence band on that basis is worse than shipping no band,
because it launders label noise as rigour. Second objection: **novelty is thin** — conformal
prediction for remote-sensing classification is now well-covered (2023–2025), and "coverage drops
under spatial shift" is the expected result, not a discovery. This is a product feature and a
supporting analysis, not a primary claim for ISPRS JPRS.

**(ii) Most likely failure tonight.**
Sample size. Class-conditional (Mondrian) conformal at nominal 0.95 needs n_cal ≳ 200 per class
for the finite-sample correction to be meaningful; at n = 100 the coverage SE is
√(0.9 × 0.1 / 100) ≈ **0.03**, so the brainstorm's own ±0.03 criterion sits exactly at one
standard error and cannot discriminate anything. With a 3-class scheme whose third class has
n ≈ 20 (§D), class-conditional conformal on that class is undefined. Failure mode is therefore
"technically ran, statistically vacuous".

**(iii) Pre-registered criterion.**
- **2 classes only** (pine / broadleaf), **nominal 0.90 only** (drop 0.95).
- Calibrate on the **weak-label pool** (ABARES + SVTM, n in the thousands); **test empirical
  coverage on the independent gold set**. Report both "coverage w.r.t. weak labels" and "coverage
  w.r.t. gold" as two separate numbers — the gap between them *is* the honest result.
- **PASS** = empirical coverage on gold within **±0.05** of 0.90 (not ±0.03), **and** the
  abstention curve reaches ≥ 0.90 accuracy while retaining ≥ 50 % of patches.
- **Headline number, reported whatever it is**: coverage drop under the box A → box B shift
  (calibrate in A, test in B; ~60 km apart, softwood-belt vs farmland — a genuine shift).
- Deliverable: the national GeoTIFF ships with a `confidence` band and an explicit
  `other-unknown` value for abstained patches. This satisfies `prompt.md`'s "other/unknown" class
  **principledly** rather than as a dustbin.

**(iv) Scores.** Novelty **4** · Feasibility-tonight **9** · Impact **7** → **6.50**

---

## B. Deferred ideas: reinstate? Survivors: kill?

### Reinstate — YES (two, both in reduced form)

**Idea 8 (wattle window) → reinstate, reduced, as "bounding the mixed class".**
The stated reason for deferral (needs 10-daily composites) is **the wrong reason**. *Acacia
dealbata* / *baileyana* flowering runs 4–8 weeks in Jul–Sep; a **monthly** composite resolves that
window at month granularity, and the monthly composites are already being computed. The *right*
reason to worry is labels — and that is exactly why the analysis must be run: §D cannot be
answered without it. Reduced scope: not "find the optimal date", but a **pre-registered
separability bound** — compute AUC and Jeffries–Matusita between the best available
acacia-associated patch set and pure-eucalypt patches across 12 months × 7 indices (NDYI, PSRI,
CIre, NDRE, NDVI, EVI, NBR), and report the **maximum AUC with a bootstrap CI**. Cost ≈ 1 h once
S2 lands, 0 SU. **This is the evidence that licenses the class decision in §D**, and without it
collapsing the mixed class is a silent relaxation of the brief — precisely the behaviour
`CLAUDE.md` § Prohibited Behaviors forbids.

**Idea 12 (SVI coverage audit) → reinstate as a supporting analysis and dead-time filler.**
Three reasons. (1) It is the **only substantive analysis that needs neither S2 nor gold labels**,
so it fits the T+0 → T+2 hole where the orchestrator would otherwise idle. (2) The verified facts
already point at a clean negative — KartaView covers highway towns only; **Wee Jasper / Uriarra /
Gundaroo return 0 images**, i.e. the only box containing pine has zero street-level coverage. (3)
It **justifies the overhead-chip label strategy on evidence rather than convenience**, which is
otherwise an unargued methodological choice a reviewer will challenge ("why not street view, as
the whole SVI literature does?"). Cost 0 SU, ≈1.5–2 h, and the deliverable — a coverage curve at
25/50/100/200 m stratified by `category_name`, with the 30,016 `Trees next to Roads` patches as
the built-in natural experiment — is a citable first quantification. Label it a **lower bound**
(Mapillary unreachable, no token).

### Reinstate — NO

**Idea 1 (deconvolution).** Correctly demoted to an ablation. The percent-cover layer is already
EPSG:3577 10 m — same grid as the S2 composites — so `f` as a *feature* is nearly free and
well-registered; that one-line ablation is worth keeping. But the *division* form
(ρ_obs − (1−f)ρ_bg)/f amplifies noise wherever `f` is uncertain, and `f` is most uncertain in
narrow belts — the regime where the correction is supposed to help. Given the documented prior
failure from 1–2 px misregistration, running a correction that divides by a misregistered
quantity is the single most likely way to manufacture a spurious result tonight. Keep as
feature, not as correction.

**Idea 3 (multi-year agreement).** Only **2024** S2 is being computed. Reinstating requires ≥ 2
more PBS download jobs (~80 SU, fine) but ~2–3 h more wall clock (not fine) and would push every
downstream analysis past the deadline. Correctly deferred to the full-paper stage.

### Kill outright — YES (one, and one demotion)

**Kill S5 as a research claim.** It is (a) circular at its core (VLM = source = gold), (b) already
absorbed into the cross-cutting design requirements #3 and #7, so running it as a separate "idea"
duplicates mandatory bookkeeping, and (c) starved of sources in the actual pilot geography (ACT
crowns out of scope, ALA ≈ 3–6 in-box records, KartaView absent from box A). Keep exactly one
fragment: the **VLM confidence-calibration table against an independent non-VLM gold subset**.

**Demote S3 to a descriptive analysis with a hard prohibition on F1 claims.** Not killed — the
coverage audit number is free and belongs in the abstract — but with one LiDAR block per box it
cannot support cross-validated accuracy, and funding it with gold chips would cannibalise S1.

---

## C. Ranking and what to pilot tonight

| Rank | Idea | Novelty (0.4) | Feasibility tonight (0.35) | Impact (0.25) | **Weighted** |
|---|---|---|---|---|---|
| 1 | **S4** Tessera on narrow features | 8 | 6 | 8 | **7.30** |
| 2 | **S1** Width-degradation curve | 6 | 7 | 8 | **6.85** |
| 3 | **S2** Plantation→belt shift tax | 7 | 5 | 8 | **6.55** |
| 4 | **S6** Conformal abstention | 4 | 9 | 7 | **6.50** |
| 5 | **S3** LiDAR structure + periodicity | 6 | 4 | 6 | **5.30** |
| 6 | **S5** Provenance-weighted fusion | 5 | 4 | 7 | **5.15** |

### Pilot tonight: **S1 + S4 (run as one experiment) + S6 (free add-on)**

**S1 and S4 are not two experiments — they are one table.** Both need: the same gold set, the same
5 km GroupKFold, the same width bins, the same patch zonal-statistics machinery. The only
difference is which feature block goes into the classifier (S2-phenology / Tessera-128 /
geometry-only baseline / +percent-cover `f`). Building them as one width × feature-block matrix
costs barely more than building S1 alone and produces the paper's money figure: **macro-F1 as a
function of width, one line per feature family**. Run them together or not at all.

**S6 is the cheapest thing in the set** (0 SU, ~1 h, pure numpy, post-hoc on saved scores) and it
is the *only* idea that discharges a non-negotiable deliverable from `prompt.md` — the
`other/unknown` class and the confidence band. Take it.

**S2 is held behind a hard label gate**, not scheduled: if ≥ 80 verified pine belts + ≥ 80
verified broadleaf belts exist by **T+4.5**, run S2 (≈1 h of modelling once the features exist);
otherwise report Δ as an explicitly preliminary, single-box, uncorrected bound and move it to the
full-paper stage. Do **not** start S2's bespoke chip sampling before S1/S4's gold set is complete —
that is the mistake that leaves you with two half-powered evaluations instead of one adequate one.

**S3 and S5 are reduced to zero-cost artefacts**: the LiDAR coverage percentage + a descriptive
structure plot (S3), and the provenance-stratified metrics + VLM calibration table (S5) that the
design requirements mandate anyway.

### Schedule that respects the T+1.5–3.5 S2 gap

| Window | Work (nothing here waits on S2) |
|---|---|
| T+0 → T+0.5 | Write `PREREGISTRATION.md` (§E meta-risk) — criteria, bins, splits, gates — **before any model is fitted**. Verify Tessera box A/B completion. |
| T+0.5 → T+3.0 | **Start the VLM gold set immediately.** 240 chips, hard cap, 90 s each. Stratify **3 width bins × 2 boxes**, but **160 chips in box A / 80 in box B** (see §E2). In parallel (cheap, non-serial): geometry-only XGBoost baseline from `patch_metrics.csv`; label assembly from ABARES + SVTM; Idea-12 SVI coverage audit; LiDAR coverage audit. |
| T+2.0 | **Gate g1**: Tessera both boxes on disk? If no → PCA-32 surrogate, relabel as ablation. |
| T+3.0 → T+3.5 | ±1 px registration sensitivity on both feature blocks (gate). Code written and unit-tested against synthetic arrays **before** S2 lands. |
| T+3.5 → T+5.5 | The width × feature-block matrix (S1 + S4). Acacia separability bound (reduced Idea 8). |
| T+5.5 → T+6.5 | S6 conformal + abstention curve + confidence band; S2 only if its T+4.5 gate passed. |
| T+6.5 → T+8.0 | Figures, GeoTIFFs/PNGs for QGIS, **failure gallery**, report, deviations log. |

---

## D. Umbrella framing for ISPRS JPRS

> **"Object width, not sensor resolution, governs species attribution of farm woody vegetation:
> a width-resolved comparison of phenological and foundation-model features at 10 m."**

The unifying argument — and the thing that makes this an ISPRS JPRS methods paper rather than an
Australian applied map — is that the field's entire species-mapping apparatus was calibrated on
closed stands many pixels across, and **object geometry is the hidden controlling variable**. We
sweep it continuously, and we show what it costs to borrow labels across it.

### Primary claim 1 (from **S1 + S4**, merged into one figure)
There is a measurable width threshold below which 10 m species attribution of woody agricultural
patches collapses, and **the feature family is second-order to the width axis** — annual
foundation-model embeddings do not extend the usable width range beyond hand-crafted seasonal
phenology (or they do, and that is the result). Deliverable: macro-F1 vs `skeleton_width`, one
line per feature block, with block-bootstrap CIs, plus the aggregation-operator comparison.

### Primary claim 2 (from **S2**, gated)
Labels borrowed across object geometry — national plantation inventories → farm belts — carry a
quantified tax Δ, of which a stated fraction is recovered by the trivial correction of training on
plantation **edges**. This is the recipe every country with a plantation inventory and no farm-tree
inventory needs. **If the T+4.5 label gate fails, claim 2 drops to a supporting bounded estimate
and the paper ships on claim 1 alone** — a one-claim ISPRS paper with a clean width curve is far
stronger than a two-claim paper with an under-powered second.

### Supporting analyses (not claims)
- **S6** — conformal abstention as the *delivery mechanism*: it is what makes the `other/unknown`
  class principled and what lets 162,793 patches ship honestly. Headline sub-number: coverage drop
  A → B.
- **S3, reduced** — LiDAR coverage percentage (goes in the abstract) + descriptive structure
  distributions, explicitly "single-block, no CV".
- **Idea 8, reduced** — the acacia separability bound that licenses the class decision below.
- **Idea 12, reinstated** — the rural SVI coverage audit that justifies the overhead-chip label
  route (and reports the negative for the field).
- **Idea 1, reduced** — percent-cover `f` as a feature: a one-line ablation.
- **S5, dissolved** — provenance-stratified metrics and the VLM calibration table, as reporting
  requirements.

### Dropped
S5 as a claim (circular gold standard, source-starved). Idea 3 (only 2024 S2 exists). Idea 1 as a
correction (division by a misregistered `f` is the documented way this project fails).

### The "mixed eucalypt–acacia" class — explicit decision rule

**Do not collapse it silently, and do not train it.** Decide by pre-registered test, in this order:

1. Run the reduced Idea-8 separability bound. **If max AUC over all (month × index) pairs is
   < 0.65 with the bootstrap CI excluding 0.75, or fewer than 30 confidently-mixed patches exist**
   — both of which I expect — then:
2. The **trained** scheme becomes **two classes: `pine` / `broadleaf`**. Report every headline
   metric as binary pine-vs-broadleaf F1. Never report a "3-class macro-F1" computed over a class
   with n < 30; that metric changes meaning with every added label and is the classic vehicle for
   post-hoc drift.
3. The **emitted** scheme keeps four values, so the brief's three classes survive structurally and
   honestly:
   - `pine`, `broadleaf` — singleton conformal predictions;
   - `broadleaf-unresolved` — patches predicted broadleaf where the acacia question is
     *explicitly unanswered* (this is where "mixed eucalypt–acacia" goes: retained as a named,
     documented unknown, not merged into eucalypt);
   - `other-unknown` — conformal prediction set of size > 1 or empty (abstention).
4. Publish the acacia separability AUC with its CI **as the evidence for the decision**, in the
   Results, not buried in limitations. An evidence-backed class reduction is a contribution; an
   unexplained one is a reviewer's first question.

Also: rename the population throughout. Not "shelterbelts" — **woody patches in agricultural
land** (4.2 % are `Linear Patches`), with `category_name` as a stratifier.

---

## E. Top 5 ways the overnight run produces nothing publishable

**1. The gold evaluation set never reaches statistical minimum, because the VLM labeller and the
code-writer are the same serial agent.**
Every metric in every idea is evaluated against chips the orchestrator interprets one at a time at
60–120 s each, using the same context window that must also write the experiment code. 600 chips
(the six-bin design) is 10–20 h; even 240 is 4–8 h if unbounded.
*Mitigation:* hard-cap at **240 chips, 90 s each, started at T+0.5 before anything else**, three
width bins not six, 2 classes not 3; if the cap is hit, bins shrink — criteria do not.

**2. Pine exists in only one pilot box, so class is confounded with geography and the headline
spatial split is degenerate.**
Box A has 1,746 pine-adjacent of 7,685 patches (22.7 %); box B has ≈ 0. An A→B geographic
extrapolation split therefore has **no pine in the test fold**, and a pooled GroupKFold puts every
pine block in one corner of the study area — "pine vs broadleaf" becomes partially "Wee Jasper vs
Yass", i.e. site, soil and elevation.
*Mitigation:* make **box-A-internal 5 km GroupKFold the primary split** (16 blocks; first verify
pine-adjacent patches occupy ≥ 4 distinct blocks — if they occupy < 4, the pine claim has no valid
CV and must be reported as single-site). Allocate 160 of 240 chips to box A. Report A→B only as a
one-way generalisation test **for the broadleaf class**, explicitly labelled as such.

**3. Labels are circular: ABARES adjacency both defines the training set and selects the test set.**
"Pine-adjacent" patches were derived from the same polygons the model trains on. Any F1 computed
against them measures spatial autocorrelation in ABARES, and a reviewer will reject the paper
outright once the sampling frame is described.
*Mitigation:* the **evaluation set is VLM-gold only**, sampled by stratified random draw on
`skeleton_width` with adjacency recorded as a covariate and never used for selection; ABARES-derived
labels carry provenance code `weak` and are barred from the test fold by construction, enforced in
code not by convention.

**4. The shared S2 block lands late or ragged, and everything downstream compresses into the last
two hours.**
Both jobs are still queued at T+0 with 2:30 walltime; `min_gooddata=0.2` can drop cloudy months
entirely, giving 8–11 months instead of 12 and a different month set per box.
*Mitigation:* pre-register that the analysis runs on **whatever months exist at T+4**, with the
per-box month count reported as a result; write and unit-test all downstream zonal/CV code against
synthetic arrays during the wait; use the per-month COGs as they appear (the script is restartable
and writes incrementally) rather than waiting for `DONE`.

**5. Registration error corrupts the width axis — the exact failure that produced macro-F1 0.22 in
`tree-species-full-nora`.**
Patches are EPSG:3857, S2 is EPSG:3577, Tessera arrives in lat/lon, percent-cover is 3577. Three
grids, two reprojections, on objects 2–3 px wide. A half-pixel offset is a 17–25 % contamination
of a 3 px belt and will systematically favour whichever feature block happens to align better —
publishing a reprojection artefact as a foundation-model finding.
*Mitigation:* one analysis CRS (**EPSG:3577**, snapped origin, nearest-neighbour only); the
**±1 px shift sensitivity test is a pre-registered gate, not an appendix** — any bin whose macro-F1
moves > 0.05 under a 1 px shift is reported as an envelope, not a point estimate.

**Meta-risk (the one that sinks the paper after the science works): criterion drift.**
`tree-species-full-nora` was flagged with a CONTRACT_VIOLATION for re-interpreting pre-registered
pilot thresholds after seeing results. *Mitigation:* write
`output/idea-gen/PREREGISTRATION.md` **before T+1 and before any model is fitted**, containing the
numbers in §A(iii) verbatim, with a timestamp and a checksum; the final report quotes it verbatim
and puts every departure in a separate **DEVIATIONS** section. Thresholds that turn out to be
unreachable are reported as **FAIL**, not lowered.
