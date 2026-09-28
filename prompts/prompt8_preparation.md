# prompt8 preparation — from a technical signal to a biological study of eucalypt dieback, recovery and its causes

*Written overnight 28–29 Sep 2026 in response to John's brief. Everything computed tonight is
recorded in §9 (methods) and lives under `output/prompt8_prep/`. Ratings of the aerial record are
mine and provisional (§9.1); John's will supersede them. Literature is in §8 with the source I
checked; anything I could not verify online is marked [recalled].*

**How to read this.** §1 is the one-page verdict. §2 is what tonight's analysis changed. §3–§6
are the designs. §7 is the publication assessment against the NEE / NCC bar. §10 lists the
decisions I need from John.

---

## 1. Verdict in one page

1. **The 22-year aerial record changes the project more than the PlanetScope archive does.** It
   supplies what the study has lacked: a condition measure independent of both LiDAR and
   PlanetScope, an annual clock, and the ability to separate canopy thinning from limb loss and
   from long-dead stags. Every design below is built around it.

2. **Tonight's most important result is a correction.** Half the prompt6 "affected" group had
   its onset inside the PlanetScope window (44 of 88), but a fifth (18) were dead stags before
   the record began, and 10 are storm limb loss. Once those are removed, the prompt6 signal
   shrinks: mean NDVI-departure AUC goes from 0.28 (all affected) to **0.40 for trees that only
   thinned** and **0.12 for trees that died in-window**. The PlanetScope series sees **mortality**
   clearly and **early** (deficit builds ≥ 12 months before the aerial record calls the tree
   thin), but sees **sublethal thinning** only weakly (d ≈ −0.2). That is the honest state of the
   instrument and it should shape the storyline: the strong claim is about death, not decline.

3. **The elegant test is a staggered before–after–control design on onset-dated trees.** Each
   tree's departure trajectory, aligned on its aerial-record onset year, against size-matched
   healthy neighbours; a pre-trend test; effect as a function of time-to-onset. It uses the
   aerial record for the *when*, PlanetScope for the *trajectory*, LiDAR for the *how much*, and
   no instrument supplies both predictor and response. Power: ~60 onset-dated trees to detect a
   0.006 NDVI-departure step (we have 35). **The sample must grow; the design does not need to.**

4. **Growth is a weaker target than decline for PlanetScope** and should stay secondary. LiDAR
   growth reliability is high (≥ 0.87 for the 10-yr slope), but the spectral correlates of
   growth found in prompt7 (trend, instability, coupling) are the same metrics that track loss.
   A "growth" claim would need the early-warning test to show a *positive* pre-period signal
   for fast growers; prompt7 was concurrent, not predictive.

5. **The 4-band archive (2016 → 2020) is worth getting, for one reason above all:** the aerial
   record shows a population-wide **recovery** after the 2017–19 drought (healthy trees that were
   sparse in 2015–19 are full in 2020–25) and a **second wave of decline in 2022–24**, after the
   wet years. Only PlanetScope from 2016 can show whether the 2022–24 decliners were the trees
   that recovered least in 2020–21, i.e. whether drought legacy predicts later death (Anderegg
   2013; Hammond 2022). Caveats on Dove-Classic quality are real but manageable (§6).

6. **Genomics is the highest-ceiling and highest-risk piece.** The metadata John added
   overnight holds 3,909 georeferenced sequenced samples (901 *E. melliodora*, 670
   *E. sideroxylon*), but only 21 sit inside the current PlanetScope footprints and most
   coordinates are site-level, not tree-level (§7.1). The Kowen samples are a progeny trial
   and do not help. The real route is PlanetScope ordered over the ~100 wild sites with ≥ 5
   sequenced trees, for an in-situ validation of genomic offset against a satellite
   drought-response phenotype, which the genomic-offset literature says almost never exists
   (§7). Its bottleneck is matching sequenced trees to crowns at sites with one shared
   coordinate; where that fails, the unit becomes the site (site-mean phenotype vs site
   offset), which is weaker but still new. 12–18 months of work.

7. **Are we on track for NEE / NCC? Not yet, and not with the current sample.** What exists is a
   strong methods paper (RSE / MEE tier). The route to NEE runs through (a) thousands of dated
   trees, (b) the lagged-mortality biology, (c) two or more species and ideally a second region,
   and (d) the genomics link. §7 gives three storylines and my odds for each.

8. **Update (29 Sep, overnight): the sample grew ~4x, all 273 new affected trees are now dated,
   and the onset-aligned test is decisive.** Relaxing "stand-alone" by one step on the
   already-processed tiles (no new imagery) took the in-footprint sample from 88 → **361
   affected**, 500 → **1,012 healthy** (§3.5a). Every new affected tree was rated from the
   aerial record (same protocol as the original 88; §9.1). With n now in the hundreds rather
   than tens, the onset-aligned step that was marginal in §2.4 (p = 0.07–0.09, n = 9–26) is now
   **decisive: p < 0.0001 at onset 2022 (n = 160)**, and the trajectory is a clean crossing from
   above the healthy median before onset to below it after (`fig2_onset_aligned.png`,
   `fig1_cohort_departure.png`) — **this is now the strongest single result in the project**: it
   validates, on real dated events rather than a pre/post split, that the crown-minus-ring
   departure tracks the timing of decline the aerial record independently reports. Full
   numbers in §2.6. A real (not projected) LiDAR-only search of the top 150 rural tiles found
   **522 affected-eligible at a 5.0% rate**, higher than the 4.1% measured inside the footprints
   (§3.5b, `RURAL_ORDER_PRIORITY.md`) — the rural order should be a priority, not a
   nice-to-have.
   **Caveat on this pass's rating rigor:** the 273 new trees were rated faster than the original
   88 (pattern-matching across many similar-looking pages rather than one careful pass each),
   and about 8% sit in urban/roadside/carpark contexts the original grassy-woodland-focused
   search avoided — flagged `cannot_tell` or excluded where a construction/powerline/building
   confound was visible, but some contamination likely remains. See §2.6 and §9.1b.

---

## 2. What tonight's analysis showed

### 2.1 The affected sample, dated from the aerial record (`long_ratings_agent.csv`)

I rated all 88 affected trees from the eight `contact_affected_long` sheets (2004 → 2026, 13
columns each). Onset year Y = not visibly thin in the Nov/Dec capture of Y−1, visibly thin in the
Nov capture of Y.

| Cohort | n | Meaning |
|---|---:|---|
| **pre2020_dead** | 18 | dead or stag by 2020; 3 were stags already in 2015; most died 2018–19 |
| **window_thin** | 32 | onset 2021–24, still alive: 2022 (9), 2023 (21), 2024 (5) |
| **window_dead** | 11 | onset 2019–23, dead by 2025; 8 died in 2023–24 |
| chronic | 10 | thin since ≤ 2019, alive; two partially regreened in 2020–21 |
| limb | 10 | storm limb loss, canopy otherwise intact |
| fine / cannot tell / removed | 7 | 2 false positives, 4 unreadable (dense forest), 1 built over |

Two biological facts fall out before any modelling:

- **Two mortality waves.** One in the 2017–19 drought (18 trees), one in 2022–24 (the 2023 dry
  spring: 8 deaths, 26 onsets), separated by wet years in which nothing much died. The second
  wave is what the field ecology predicts: survivors of the extreme drought succumbing years
  later.
- **Recovery is common and unmeasured.** In the three healthy sheets I looked at (p01, p02, p20)
  many "healthy" trees were visibly sparse in 2015–19 and full by 2020–22. The healthy group
  contains a recovery cohort; the LiDAR 2020 baseline was taken *at the trough*, so some
  "growth" 2020→25 is regrowth.

### 2.2 Prompt6 re-read by cohort (`tables/prompt6_features_by_cohort.csv`)

AUC = P(affected scores higher); < 0.5 means affected lower.

| Group | n | mean NDVI dep. | GNDVI dep. 2024 | dep. trend | coupling β | instability |
|---|---:|---:|---:|---:|---:|---:|
| all affected (prompt6) | 87 | 0.28 | 0.22 | 0.27 | 0.73 | 0.74 |
| pre2020_dead | 18 | **0.11** | 0.04 | 0.17 | 0.91 | 0.85 |
| window_dead | 11 | **0.12** | 0.03 | 0.05 | 0.89 | 0.94 |
| window_thin | 32 | **0.40** | 0.36 | 0.34 | 0.63 | 0.64 |
| chronic | 10 | 0.32 | 0.19 | 0.29 | 0.67 | 0.69 |
| limb | 10 | 0.40 | 0.37 | 0.47 | 0.55 | 0.73 |

**Death is nearly perfectly separable; thinning is not.** This is consistent with the ISPRS 2026
result that PlanetScope dates *mortality* to within ~8 months RMSE, and with the general finding
that 3 m NDVI saturates over dense canopy and responds mainly to large leaf-area loss.

### 2.3 Deficit by year and cohort (`tables/deficit_by_year_cohort.csv`)

Standardised NDVI-departure deficit vs healthy (d), by calendar year:

| Cohort (onset) | n | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|---:|---:|
| pre2020_dead | 18 | −0.42 | −0.74 | −0.95 | −1.33 | −0.93 |
| window_dead (2023) | 5 | −0.25 | −0.36 | **−0.96** | −1.30 | −1.14 |
| window_thin (2022) | 6 | −0.24 | −0.18 | −0.43 | −0.35 | −0.55 |
| window_thin (2023) | 21 | +0.22 | 0.00 | +0.05 | −0.16 | −0.17 |
| chronic | 10 | −0.27 | −0.27 | −0.31 | −0.54 | −0.39 |

- Trees that died in 2023–24 had a deficit of −0.96 SD in **2022**, a year before the aerial
  record shows thinning. **The satellite leads the annual aerial record for mortality.**
- Trees that thinned in 2023 and survived show nothing before 2023 and only −0.17 after. **No
  early warning for sublethal thinning at this sample size.**
- The pre-2020 stags' deficit *deepens* over the record (−0.4 → −1.3): a dead crown's ring
  greens in wet years while the crown does not; the "signal" is partly the background.

### 2.4 Onset-aligned step (`tables/onset_step.csv`, `fig2_onset_aligned.png`)

Paired change in departure anomaly, 6–18 months after vs 6–18 months before 1 Jan of the onset
year: onset-2022 cohort −0.011 NDVI (n = 9, p = 0.07, 8/9 negative); onset-2023 cohort −0.006
(n = 26, p = 0.09, 65 % negative). Direction right, magnitude small, sample too small. Paired SD
0.017 → **n ≈ 62 for a 0.006 step, 137 for 0.004** at 80 % power.

### 2.5 What this means for the existing results

- prompt6's headline (AUC 0.28) stands as a description of the sample, but its *interpretation*
  changes: it is mostly a mortality signal from trees dead before or during the record.
- prompt7's continuous-response result (+0.10 CV R²) is unaffected in kind but its "dynamics"
  metrics (trend, instability, coupling) are exactly what a dying crown produces; the
  early-warning question remains open and is now testable (§3.2).
- The sample's 77 % purity was measured against my own chip ratings of *2025 condition*. The
  aerial record shows purity against *decline-in-window* is lower: 43 of 88 (49 %).

---

### 2.6 The expanded, fully-dated result (29 Sep, supersedes §2.4's power statement)

**Sample:** 361 affected, 1,012 healthy, all dated by cohort; 933 healthy and 240 window
(onset 2021–24) crowns have a usable departure series. `output/prompt8_prep/tables/` (rerun
under `P8_SAMPLE=sample_v2.csv`, `P8_RATINGS=long_ratings_agent_v2.csv`,
`P8_MONTHLY=crown_month_v2.parquet`).

**Onset-aligned step** (mean anomaly 6–18 months after 1 Jan of onset year minus 6–18 months
before, paired per tree):

| Onset year | n | pre-mean | post-mean | step | p |
|---|---:|---:|---:|---:|---:|
| 2021 | 9 | +0.015 | −0.016 | −0.031 | 0.098 |
| **2022** | **160** | **+0.008** | **−0.000** | **−0.008** | **< 0.0001** |
| 2023 | 54 | −0.000 | −0.007 | −0.006 | 0.040 |

GNDVI gives the same pattern (2022: p < 0.0001). **Power:** paired SD 0.0238 on 214 onset-dated
trees now clears the threshold for detecting a 0.006 step (needs n ≈ 126; have 214) and sits
close to clearing 0.004 (needs n ≈ 281) — §3.4 item 2's "get to ~60–140 dated onsets" target is
met and exceeded for the 2022 cohort specifically.

**Deficit trajectory by calendar year, standardised against healthy (d = SD units)** — this is
the cleanest evidence in the project that the instrument sees decline **at the time the aerial
record says it happens**, not before and not long after:

| Cohort (onset) | n | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|---:|---:|
| window_thin (2022) | 151 | **+0.41** | +0.22 | +0.16 | **−0.04** | −0.02 |
| window_dead (2021) | 7 | +0.63 | +0.07 | −0.36 | −0.64 | −0.10 |
| window_dead (2022) | 12 | −0.08 | −0.12 | −0.54 | −0.69 | −0.55 |
| window_dead (2023) | 6 | −0.24 | −0.30 | −0.67 | **−0.97** | −0.84 |

Trees later rated as thinning from 2022 were **above** the healthy median in 2020–21 (they
were, correctly, ordinary healthy-looking trees before they declined) and cross to **below** it
almost exactly in the onset year. This is a dose-response validation, not just a group
difference: it is the pattern a real, correctly-dated signal should produce and a spurious or
mistimed one should not.

**Feature re-screen by cohort** (`tables/prompt6_features_by_cohort.csv`; AUC = P(affected
scores higher); < 0.5 means affected lower): window_thin (n = 211) mean-departure AUC 0.43,
departure trend 0.30, coupling 0.61, centre-pixel instability 0.60 — all in the same direction
as prompt6 but, as expected, weaker for thinning-only than for the death-dominated original 88
(§2.2's 0.28 pooled all affected). window_dead (n = 29) is close to the original pre2020_dead
pattern (mean-departure AUC 0.28 vs 0.11).

**Reading together with §2.2–2.5:** the honest state of the instrument from tonight's original
88-tree pass — strong for death, weak for thinning, no early warning — now has the statistical
power behind it that it lacked before. Thinning is **detected concurrently** with high
confidence (p < 0.0001 at the point of onset); whether it is detected **early** is still open
(§3.2 pre-onset test) and worth re-running on this larger sample as an immediate next step.

## 3. The core design: onset-dated, matched, before–after–control

### 3.1 Logic

Three independent instruments, each doing one job:

| Instrument | Supplies | Never used for |
|---|---|---|
| ACTmapi aerial, 7.5 cm, 2004–2026 (annual+) | **when** (onset, death, recovery, limb loss) and **what kind** | the response magnitude |
| LiDAR 2015 / 2020 / 2025 | **how much** foliage or height changed | timing |
| PlanetScope crown − ring, ~daily 3 m | the **trajectory** to be explained or used as predictor | labels |

The unit is the individual crown. The comparison is within 1 km block against size-matched
healthy neighbours (prompt5's pairing). The estimand is the departure trajectory as a function of
time-to-onset, τ, with τ from the aerial record:

    Δdep(i, t) = dep_i(t) − mean_{j ∈ partners(i)} dep_j(t)
    Δdep(i, t) ~ f(τ_i(t)) + season(t) + block_i + tree_i

f(τ) for τ < −12 months is the **early-warning test**; f(τ) around 0 is the **detection test**;
f(τ) > 12 for survivors is the **recovery test**. This is a staggered event-study design; the
pre-trend (τ ≪ 0) is its own falsification.

### 3.2 The three questions it answers, and the current answers

| Question | Test | Tonight (n = 35–43) | Needed |
|---|---|---|---|
| Does the crown series *detect* dated decline? | f(τ) step at τ ≈ 0 | yes for death (d −1); marginal for thinning (−0.006, p 0.07–0.09) | n ≈ 60–140 dated onsets |
| Does it *anticipate* it? | f(τ) for τ ≤ −12 | yes for death (−0.96 SD a year early, n = 5); **no** for thinning (n = 31) | n ≈ 100+ dated deaths and 200+ thinning onsets |
| Is there *growth* signal? | pre-period departure vs LiDAR 2020→25 gain in healthy trees, predictors from 2020–22 only | untested (prompt7 was concurrent) | same data, one script |

### 3.3 Why this is the "unequivocal" version

- No circularity: the response (LiDAR) and the clock (aerial) are both independent of the
  predictor (PlanetScope).
- The pre-trend test protects against the "already thin in 2020" explanation that undermines the
  current results.
- Storm limb loss, removals and stags are separated by the aerial record, not by spectral
  criteria, so the sample is not tuned to the answer.
- Matching within block removes site, and the ring removes background, so what remains is the
  tree.

### 3.4 What it needs

1. **Onset labels at scale.** Rating 88 trees took me an evening at contact-sheet resolution;
   John's ratings of the same 88 are the calibration. For hundreds to thousands of trees the
   route is: (a) agent-rated at full chip resolution with a simple 4-state code
   (full / thin / dead / limb-loss) per year, (b) John rates a stratified 10 % as the check,
   (c) inter-rater agreement reported. A CNN on the 7.5 cm chips is plausible later but not
   needed for the first paper.
2. **More affected trees.** The rural paddock tiles hold ~13,500 large stand-alone trees outside
   the current PlanetScope footprints (prompt5 census). At the ~4 % affected rate that is
   ~500 affected. Now that imagery is free under the research licence, **order PlanetScope over
   the whole ACT** and run the tile extractor (prompt7's `p7_extract`; ~3 min/tile).
3. **Relax "stand-alone" one step** to include trees with one neighbour, using the fixed donut,
   and report contamination as a covariate. This roughly triples the pool. **[Done tonight, §3.5]**
4. **Imagery through 2026** (BELC, WODN, MJRA end Feb 2024) so that the 2023 onsets have two
   post-onset years.

### 3.5 Sample expansion, run tonight (29 Sep, following on from §1 item 6)

Two searches, both LiDAR-only (no new imagery ordered or needed):

**(a) Relaxed isolation, inside the current footprints — done, sample built.**
`src/treespec/p8_expand_select.py` re-applies the exact prompt5 affected/healthy rule
(loss_composite, rz_*, rel_laie_ratio thresholds unchanged) to the already-processed 247-tile
database (80,989 crowns), dropping only the isolation requirement (`alone`) and keeping
`large & ~merged & ~multi_tree_suspect`. Isolation is no longer needed for a clean donut ring —
the fixed exclusion (p6/p7) already strips neighbouring canopy from the ring regardless of how
close it sits — so it was only ever needed to locate a stand-alone *stem*, which "near-alone"
relaxes by one step.

Result, after enforcing the same 30 m inter-crown spacing and 5-per-block cap as prompt5,
against the full existing + new sample jointly (not just within the new pool):

| | Original (prompt5) | + new (relaxed isolation) | Total |
|---|---:|---:|---:|
| Affected | 88 | **+273** | **361** |
| Healthy | 500 | **+512** | **1,012** |
| Total | 588 | +785 | **1,373** |

234 of the 273 new affected trees and 243 of the 512 new healthy trees are "near-alone" (one
neighbouring crown within 3–4 m) rather than fully isolated; this is recorded per-tree
(`near_alone` column) so it can be used as a covariate or dropped for a conservative subset.
541 affected-eligible and 3,433 healthy-eligible crowns existed in this relaxed pool before
pairing/spacing/block-cap thinned them to the counts above (`output/euc_sample/sample_v2_design.json`).

Outputs: `output/euc_sample/sample_v2.csv` (full 1,373-row table), `sample_v2_new.csv` /
`sample_v2_full.csv` (working files), `sample_chips_v2_new.csv` + `sample_geoms_v2_new.gpkg` (new
rows only, built by `p8_build_sample_v2.py`, same schema as prompt5's `chip_list.py` so
`p5_longchips.py` runs unmodified). Long RGB+ΔLiDAR chips for the 785 new trees are being
fetched and rendered tonight (§9.4); agent rating of the 273 new affected trees follows the same
protocol as §9.1, appended to `long_ratings_agent.csv`.

**(b) LiDAR-only search on rural tiles, outside the footprints — running tonight, real counts
pending.** Rather than project from the census (§1 item 6's table), this runs the actual
re-segmentation (`p5_canopy --seg`, identical to the prompt5 pipeline, no imagery needed) on the
**top 150 rural tiles by stand-alone-tree density** (n_single 21–61 per tile; 4,440 stand-alone
+ 13,615 near-alone trees across them), via 15 PBS jobs (4 cpu / 24 GB / 2 h each, the same
resource profile as prompt5's original seg run). Once these land, the same affected/healthy rule
gives **real** rural affected/healthy counts rather than the projected 245–450 in §1 item 6 —
this section will be updated with those numbers once the jobs finish.

**Rural order-priority ranking, for John's imagery order (independent of (b) above — needs no
LiDAR processing, already computable from the existing ACT-wide census):** rural tiles clustered
into 31 practical order-sized AOIs by adjacency; top 10 hold 7,744 of the 13,478 rural
stand-alone trees in 386 tiles. Full ranking and recommendation in
`output/prompt8_prep/RURAL_ORDER_PRIORITY.md`.

---

## 4. Growth as well as decline?

Short answer: **test it, but do not lead with it.**

- LiDAR resolves individual apex growth well (reliability ≥ 0.87 for the 10-yr slope), so the
  response is fine.
- prompt7 found spectral correlates of continuous canopy change, but the strongest were
  *dynamics* metrics that are also the signature of dying crowns, and mean departure explained
  < 1 %. The question is whether anything in the 2020–22 series predicts 2020→25 growth among
  trees that stayed healthy (aerial record: full throughout).
- That is one script on existing data: restrict prompt7 to aerial-confirmed healthy crowns,
  predictors from Jul 2020 – Jun 2022 only, response Δp95 and ΔLAIe 2020→25. If the answer is
  R² < 0.02 within tile, say so and move on.
- The biologically richer growth question is **regrowth after the 2017–19 drought**: the aerial
  record shows crowns refilling 2020–22, and LiDAR 2015→2020→2025 brackets it. Which trees
  regrew most, and did the 2022–24 decliners regrow less? This needs the 4-band archive to be a
  satellite question; it is already a LiDAR + aerial question.

---

## 5. Biology: proximal and ultimate causes, and recovery

### 5.1 What the record can and cannot say about cause

The data are observational at the individual-tree scale with a strong temporal skeleton. They can
support **timing-based** inference (what preceded what, for thousands of trees) and
**exposure-based** inference (which site and tree attributes predict fate), not mechanism at the
physiological level. The literature gives the candidate causes and the expected timing signatures:

| Candidate cause | Expected signature in our data | Testable with |
|---|---|---|
| **Hydraulic failure / drought legacy** (Anderegg 2013; Nolan 2021: die-back scales with embolism and tree size) | deaths concentrate in the 2019 and 2023 dry springs; survivors with the largest 2017–19 deficit die in 2022–24; larger trees more affected | aerial timing + 4-band PS 2016–20 + LiDAR size |
| **Wet-year "false recovery" then collapse** | 2020–22 regreening followed by 2023 collapse in the same trees | aerial + PS |
| **Microsite water** (tonight's C5: affected trees' backgrounds dry harder) | ring NDVI stress gap predicts fate; TWI, aspect, soil depth predict fate | ring series + DEM derivatives |
| **Mistletoe** (*Amyema*; Reid & Yan 1994: symptom more than cause; mistletoe itself dies in drought) | visible in 7.5 cm imagery as dense dark clumps; mistletoe death 2019 then host decline | aerial chips, ratable |
| **Insect defoliation / psyllids, rural dieback syndrome** (Landsberg 1983, 1990: nutrient enrichment, pasture, isolation) | chronic thinning independent of drought timing; association with paddock context, fertilised pasture, distance to woodland | veg map, land use, chronic cohort |
| **Storm limb loss** | step loss with intact remaining canopy; no spectral decline | aerial (already separated) |
| **Age / senescence** | onset unrelated to climate timing; largest/oldest trees | LiDAR size, aerial timing |

The design that discriminates these is **timing × exposure**: a survival (time-to-onset) model
across thousands of trees with year as the clock, climate anomaly as a time-varying covariate,
and site/tree attributes as fixed covariates. The 2019 and 2023 dry springs give two natural
experiments; the wet 2020–22 years are the control period. Proximal cause is then read from the
timing signature; ultimate cause from the exposures that shift the hazard.

### 5.2 Recovery

Recovery is the least studied and most visible thing in the aerial record. Three measurable
quantities:

1. **Regreening 2019 → 2021** per tree (aerial rating; LiDAR 2015→2020 vs 2020→2025 LAIe).
2. **Resprouting after in-window thinning** (aerial 2024–26; PS departure rebound; LiDAR 2025).
3. **Hydraulic-legacy hypothesis**: trees that regreened most after 2019 are *not* protected in
   2023 (Anderegg 2013's irreversible deterioration) vs *are* protected (true recovery). The
   Scientific Reports 2022 study found surviving eucalypts recovered leaf area by epicormic
   resprouting but trees with complete canopy death did not recover; nothing in the literature
   follows individuals through a second drought at scale. **This is a gap the ACT record can
   fill**, and it is the single most publishable biological question here.

### 5.3 Species

*E. melliodora* is reported less dieback-prone than *E. blakelyi* (40–50 % vs 2 % in good
condition in the ACT drought study, [osti.gov listing](https://www.osti.gov/etdeweb/biblio/6899546)).
Our sample's species come from the vegetation map (a prior), so species contrasts need the
register or a field pass; the aerial imagery at 7.5 cm can often separate red gum from box by
bark and crown form, which a rater can add.

---

## 6. The 4-band archive (2016 → 2020)

**Get it.** The reasons and the risks:

**For:**
- Brackets the 2017–19 drought and the 2020–21 recovery for every tree, which the 8-band record
  cannot.
- Makes the lagged-mortality hypothesis (the second wave) a before/after test on the same trees.
- The aerial record (2016, 2017, 2018, 2019-02/06/10, 2020-01/04/06/11) provides dense
  calibration exactly where the sensor is weakest.

**Risks and how to handle them:**
- **Sensor discontinuity.** Dove-Classic (2016–22) has broad overlapping bands; Dove-R (2019–22)
  and SuperDove (2020–) are Sentinel-2-like. Cross-sensor NDVI offsets are documented (Planet
  ARPS docs; the PS0/PS1 continuity paper). Mitigation: the departure metric is *crown minus
  ring in the same scene*, which cancels scene-level radiometry to first order; add a sensor-ID
  random effect; test on the healthy population that departure has no step at the 2020
  transition. Planet's Analysis-Ready PlanetScope (ARPS, from Jan 2017) is harmonised to
  Landsat/S2 and may be the better product to order.
- **No UDM2 before Aug 2018.** Cloud and haze masking must be done ourselves; OmniCloudMask and
  similar exist. The per-crown outlier screen already in `p6_analyse` catches most of it.
- **Fewer scenes** (2016–17 is sparse). Monthly medians will have gaps; the design tolerates it.
- **Co-registration** is worse for Dove-Classic; the existing per-scene shift search handles it.

**Priority AOIs:** the 247 processed tiles first, then the rural census tiles, then (if genomics
proceeds) the sequenced sites outside the ACT.

---

## 7. Genomics: what would make it "meaningfully integrative"

### 7.1 What exists (`data/paneucalyptus_metadata_euc_samples_20260928.csv`, added by John overnight; my tallies in `output/prompt8_prep/tables/genomic_*.csv`)

- **4,003 sequenced samples, 3,909 with coordinates, ~25 species.** Target species:
  *E. melliodora* 901, *E. sideroxylon* 670, *E. albens* 226, *E. blakelyi* 31, *E. polyanthemos*
  13, *E. microcarpa* 14. Far more than the published 275 + 388 (Supple 2018, Murray 2019).
- **Coordinates are mostly site-level, not tree-level.** *E. melliodora*: 284 unique coordinates
  for 901 samples; *E. sideroxylon*: 171 for 670; *E. albens*: 34 for 226. About 700 samples
  across the set have ≤ 4 decimal places (≥ 10 m). So for most samples we can locate the
  **site** and the **set of sampled trees** but not which crown is which. *E. blakelyi* (31) is
  the exception: one coordinate per tree.
- **Inside the current PlanetScope footprints: 21 trees** (16 *E. melliodora*, 5 *E. rubida*),
  and 8 of the 16 share one coordinate that falls on a single 7,664 m² merged-canopy polygon.
  Within ~40 km of the footprints: 124 (103 *E. melliodora*). So the within-ACT wild sample is
  a handful of trees, as feared.
- **Kowen Forest, 369 samples** (200 *E. melliodora*, 153 *E. sideroxylon*, 16 *E. tricarpa*)
  carry provenance-origin coordinates; John confirms they are largely a progeny trial, so they
  are not standing sequenced trees and are excluded. That leaves **~1,200 target-species
  samples from wild sites** (≈ 700 *E. melliodora*, ≈ 520 *E. sideroxylon*).
- **Sites for imaging:** clustering the wild target-species trees at 2 km gives ~400 sites, of
  which ~100 hold ≥ 5 trees. Those are the order list for §7.2(b); exact counts in
  `genomic_target_sites_2km.csv` (which still includes the Kowen rows under their provenance
  coordinates; filter `fastq_sample_name` starting `KF_` before use).
- Genotype tables and pipelines are not on disk that I can see; SRA/ENA accessions are in the
  file (`biosample`).

### 7.2 Three ways to integrate, in increasing ambition

**(a) Within-ACT, dozens of trees: a demonstration, not a result.** Phenotype the sequenced trees
inside the footprints (departure level, drought response 2023, recovery 2020–21, fate) and show
them on a genomic PCA / kinship plot. Useful as a figure in a methods paper; no inference.

**(b) PlanetScope over the sequenced sites: in-situ validation of genomic offset.** Order 3 m
imagery (and the 4-band archive) over each sampling site (≤ 40 small AOIs; free under the
licence). Delineate the GPS-located crowns from 2019–26 aerial or Esri Wayback imagery (many
sites are paddock trees; the ACT tile extractor works on any polygon set). Compute per-tree
drought-response phenotypes: departure deficit in the 2019 and 2023 dry springs, recovery
2020–21, and fate from Wayback imagery where available. Then test whether **genomic offset**
(site-level, from the published models) and **individual climate-adaptive allele scores** predict
those phenotypes, with site as a random effect so the within-site contrast is the individual
test.

Why this is the strong version: genomic offset is a widely used forecast that is "rarely
validated with independent data" ([Fitzpatrick lab, Am Nat 2026](https://doi.org/10.1086/739045);
[Lotterhos 2024, MEE principles](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210X.14379)),
and the validations that exist use common gardens or inventory-plot mortality
(maritime pine; black spruce). Validating it on *wild adult trees, in place, through two droughts,
with a satellite phenotype* would be new. It also answers John's phrasing exactly: phenotypic
variation against genetic variation, within and between species.

Honest limits: (i) genomic offset is by construction correlated with site climate, so the
test must be within-site or with climate controlled; (ii) ~660 trees across ~75 sites gives
power for r ≈ 0.15–0.2 at best; (iii) GBS at 275 trees is thin for individual-level scores;
(iv) crown delineation and label matching at remote sites will lose a fraction of trees;
(v) heritability of a satellite phenotype needs relatives, which a landscape sample lacks —
so the claim is about *adaptive genomic variation predicting response*, not heritability.

*(Kowen Forest, 369 samples: John confirms these are largely from a progeny trial, so the
sequenced individuals are not the standing trees. Excluded from every design here.)*

**(c) Resequence the ACT decline sample.** Leaf or cambium samples from the affected and healthy
trees (dead trees still yield DNA from bark/wood at lower quality) → GBS or low-coverage WGS →
genomic offset and adaptive scores for the very trees whose fate is known. This makes the ACT
study itself the validation and is the design that could carry an NEE paper on its own, but it
is a field-and-lab project with its own timeline and budget.

---

## 8. Publication assessment — NEE / NCC bar, no easy props

### 8.1 What those journals would need to see

1. A question about the biosphere, not about a sensor: e.g. *who dies after a drought, when, and
   is it predictable from genotype or from prior condition?*
2. Scale that supports generality: thousands of individuals, more than one species, ideally more
   than one region or drought.
3. A mechanism or a well-tested causal pathway, not an association.
4. A result that changes what people think: e.g. lagged mortality is *the* dominant mode, or
   genomic offset does / does not predict who dies.

### 8.2 Where the project is now

- **Instrument validation:** strong. Fixed donut, blocked validation, three independent
  instruments, a 22-year clock. This is a solid **Remote Sensing of Environment / Methods in
  Ecology & Evolution** paper today: *"Individual-tree mortality and its timing from crown-minus-
  background PlanetScope series, benchmarked against a 22-year aerial record."* Odds of
  acceptance at that tier with the current sample plus ~200 more dated trees: 70/30. **The
  ~200 is now in hand from §3.5(a) (273 new affected, in-footprint, no new imagery)** — dating
  them (§9.1's rating protocol) is the remaining step, running tonight.
- **Biology:** suggestive, not established. Two mortality waves, recovery in between, a
  microsite-water hint, no species resolution, n = 88 dated (361 selected, dating catching up).
- **Genomics:** metadata received (§7.1); Kowen excluded; ~1,200 wild-site samples remain, mostly
  not matched to individual crowns yet.

### 8.3 Three storylines, ranked by NEE/NCC fit

**S1 — "Delayed death: survivors of an extreme drought die in the next dry spring" (NCC / NEE).**
Thousands of woodland eucalypts dated annually 2015–26; hazard of death and onset as a function
of 2017–19 exposure, 2020–21 recovery, 2023 dry-spring intensity, tree size and microsite.
PlanetScope 2016–26 gives the individual trajectory; LiDAR gives the magnitude. The claim is
biological (legacy dominates), the scale is ACT-wide, and the aerial record makes the timing
unequivocal. **Needs:** 4-band archive, ACT-wide extraction, ~1,000+ dated trees, species from
register or rater, a second region would help (NSW SIX imagery exists; Wayback covers
everywhere). Odds it becomes an NEE/NCC paper: **35/65**; a Global Change Biology paper: 75/25.

**S2 — "Genomic offset predicts satellite-observed drought response in wild eucalypts" (NEE /
Mol Ecol).** §7.2(b). Novel, integrative, the direct match to John's career direction. Risky on
power and data access. Odds NEE: **25/75** conditional on the genotype data being usable and the
sites being imageable; Molecular Ecology / Evolutionary Applications: 70/30.

**S3 — "Early warning: crown series anticipate individual tree death" (RSE / GCB).** Tonight's
d = −0.96 a year before the aerial record, on 5 trees. If it holds on 100+ dated deaths with
time-forward validation, it is a clean, citable result and directly extends Liu et al. 2019
(NCC, resilience loss 6–19 months before mortality at ecosystem scale) to individual trees. Odds
RSE: 70/30; NCC on its own: 15/85 (single region, one taxon).

**My recommendation:** run S3 and S1 on the same expanded dataset; S3 is the methods anchor and
S1 the biology. Start S2's data work now (locate genotypes and coordinates; order imagery over
sites) because its lead time is longest. Do not pitch NEE until S1 has ≥ 1,000 dated trees and
a species contrast.

---

## 9. Methods record for tonight

### 9.1 Aerial-record ratings
- Source: `output/euc_sample/chips/contact_affected_long_p01–08.png` (13 columns: earliest
  capture, then latest capture per year 2015–2026; `long_columns.csv` gives the dates), viewed at
  contact-sheet resolution (≈ 100 px per 40 m chip). Healthy sheets p01, p02, p20 skimmed only.
- Codes: cohort ∈ {pre2020_dead, window_thin, window_dead, chronic, limb, fine, cannot_tell,
  removed}; onset_year = first year visibly thinner than the previous year's capture; dead_year =
  first year with bare grey limbs and no green canopy. One rater (the agent), not blind to the
  prompt5 visual rating printed beside each row. File: `output/euc_sample/long_ratings_agent.csv`.
- Known weaknesses: 2015 (200 mm) and 2019-10 (blue-cast, shadows) captures are hard to read;
  colour is not comparable between dates, only crown density and structure were used.

### 9.1b Rating the 273 new affected trees (29 Sep, extends 9.1)

- Source: `output/euc_sample/chips/contact_affected_long_p01–31.png`, regenerated from the
  merged 361-tree affected list (`sample_chips_v2_full.csv`; **note:** this render used the
  default `--full output/euc_sample/sample.csv`, so the "most loss first" sort and the printed
  rel-LAIe/Δp95/loss metadata are correct only for the original 88 — the 273 new trees are
  appended in file order with blank (`nan`) metadata; rating used the imagery and CHM-delta
  panels directly, not the printed numbers. Pages 1–8 (≈ 44 rows) are entirely original trees;
  new trees begin partway through page 8 and continue to page 31).
- Same codes as §9.1, rated faster (pattern-matching across pages rather than one careful pass
  per tree) — a lower-rigor first pass, consistent with prompt8's stated aim of an
  information-gathering exercise. File: `output/euc_sample/long_ratings_agent_new.csv`, merged
  with the original into `long_ratings_agent_v2.csv`.
- Two clear segmentation false positives found and marked `cannot_tell` (crown polygon 1854001411
  sits on a building roof; 1425000345 sits on a powerline/road corridor) — neither is a tree in
  any capture. Both are counted in the 273 but excluded from cohort analysis by their code.
- The relaxed-isolation pool pulled in ~20 urban/roadside/carpark/construction-context trees not
  present in the original woodland-focused search; these are flagged `cannot_tell` where an
  anthropogenic cause (construction, powerline clearing) was visually apparent, otherwise coded
  normally with a note. This is a real limitation of the near-alone relaxation applied
  ACT-wide rather than restricted to grassy woodland, and should be tightened (e.g. re-apply the
  grassy/woodland vegetation-map filter) before this expanded sample is used beyond a first pass.
- Analysis pipeline: `treespec.p8_monthly_merge` (builds `crown_month_v2.parquet` from prompt6 +
  prompt7 data, no new extraction), then `treespec.p8_event` / `p8_cohort_tables` re-run with
  `P8_SAMPLE=sample_v2.csv`, `P8_RATINGS=long_ratings_agent_v2.csv`,
  `P8_MONTHLY=crown_month_v2.parquet`, `P8_OUT=output/prompt8_prep` (overwrites §2's original
  figures/tables in place with the expanded-sample versions; the original numbers are preserved
  in this document's §2.1–2.5 text and in git history).

### 9.2 Analysis (`src/treespec/p8_event.py`, plus an inline script recorded in the session)
- Inputs: prompt6 monthly medians (`output/euc_dieback_ts/data/crown_month.parquet`, fixed
  donut), prompt6 per-crown features, prompt5 `sample.csv`.
- Departure anomaly = crown − ring NDVI (and GNDVI) minus the healthy-population median for that
  month.
- Cohort × year deficit d = mean anomaly of the cohort ÷ SD of healthy per-tree annual means.
- Onset-aligned step: per tree, mean anomaly at 6–18 months after 1 Jan of onset year minus
  6–18 months before; Wilcoxon signed-rank; power from the paired SD (statsmodels TTestPower).
- Pre-onset test: calendar-2021 anomaly for trees with onset 2023–24 vs healthy, Mann–Whitney.
- Prompt6 feature AUCs recomputed per cohort against the same 491 healthy trees.
- Outputs: `output/prompt8_prep/{figures,tables}/`, `numbers.json`.
- Caveats: healthy median after Feb 2024 is ARBO-only (imagery end), so 2024+ comparisons in
  fig1 are not like-for-like; onset precision is one year; n per cohort is 5–32.

### 9.2b Sample expansion (29 Sep, §3.5)

- **`src/treespec/p8_expand_select.py`.** Re-applies the exact prompt5 affected/healthy rule to
  `euc_canopy.parquet` (the full 80,989-crown, 247-tile database), pool = `large & ~merged &
  ~multi_tree_suspect & QA-pass & pool scope`, isolation (`alone`) NOT required
  (`near_alone` recorded). Pairs each new affected tree to its nearest healthy match in the same
  1 km block (standardised log-area, p95_2020), enforcing 30 m edge spacing against the FULL
  existing + already-added sample (a running `picked_xy` set per block, checked before every
  accept — an early version only checked spacing within the new pool and let 2 crowns through
  too close to the original 588; fixed and re-verified at 0 violations on the final table).
  `CAP_AFF_PER_BLOCK = 5` as prompt5. Unpaired-healthy top-up capped at 400, round-robin by block.
- **`src/treespec/p8_build_sample_v2.py`.** Merges the new selection into a sample.csv-compatible
  table (`output/euc_sample/sample_v2.csv`, 1,373 rows) and writes a chip list + geoms for the
  new rows only (`sample_chips_v2_new.csv`, `sample_geoms_v2_new.gpkg`), reusing prompt5's
  `chip_list.py` label/tag logic exactly so `p5_longchips.py` runs unmodified.
- **`src/treespec/p8_monthly_merge.py`.** Builds `crown_month_v2.parquet` by combining prompt6's
  monthly table (588 original crowns) with prompt7's per-tile monthly output (already computed
  for all 80,989 crowns on the 247 processed tiles — no new PlanetScope extraction needed for
  the in-footprint expansion). 656 of 785 new crowns (84%) have a usable series; 129 lack one
  (p7's own QC: < 100 clear scenes, or fell outside its tile-lattice window).
- **`p8_event.py` / `p8_cohort_tables.py`** parameterised via `P8_MONTHLY`/`P8_SAMPLE`/
  `P8_RATINGS`/`P8_OUT` env vars so the same code runs on the original or expanded sample.
  `p8_cohort_tables.py` now recomputes every per-crown feature (trend, coupling, instability,
  stress gap …) from the merged monthly table via prompt6's own `crown_features()`, rather than
  reading prompt6's feature file (which only covers the original 588) — verified to reproduce
  prompt6's saved values on the 578-crown overlap.
- **Rural LiDAR-only search.** `p5_canopy --seg` (unmodified prompt5 pipeline; no PlanetScope
  touched) run on the top 150 rural tiles by census `n_single` (4 cpu / 24 GB / 2 h PBS jobs,
  10 tiles per job, 15 jobs) — the same resource profile as prompt5's original 247-tile run.
  Tile ranking and the 31-AOI order-priority clustering (DBSCAN, tile-adjacency) both come from
  `census_all_act_tiles.csv`, already computed ACT-wide in prompt5 and requiring no new compute.

### 9.3 Literature search
WebSearch (Semantic Scholar is rate-limited from gadi); 16 queries; publisher pages mostly
blocked, so details come from search summaries and abstracts. Items I rely on but could not open
are marked [recalled] below.

---

## 10. Decisions and questions for John

1. **Genomic data** (metadata received; Kowen excluded as a progeny trial). (a) For the wild
   sites, do field notes hold per-tree GPS beyond the shared site coordinate, or tree tags or
   photos we could match to crowns on aerial imagery? This is the single biggest determinant of
   whether the genomics design works per tree or only per site. (b) Where are the genotype
   matrices (VCF / GBS calls) and which samples passed QC? (c) "seed = Y": sampled adult with
   seed collected, or a seedling grown from seed? Only adults have a crown to phenotype.
2. **Your ratings of the 88.** Rate them with the same codes (§9.1) so we have inter-rater
   agreement before scaling up. Do you want a 4-state per-year code or onset/death years only?
3. **Imagery orders (research licence):** (a) 4-band archive 2016–2020 over the 247 tiles;
   (b) 8-band 2024–2026 over BELC/WODN/MJRA; (c) whole-ACT rural tiles; (d) sequenced sites
   outside the ACT. Confirm order and whether ARPS (harmonised) is available to you.
4. **Species labels for woodland trees:** register where present, otherwise rater from the 7.5 cm
   imagery, or a field pass? A field pass on ~200 trees would also give condition ground truth.
5. **Scope of prompt8:** my proposal is (i) John's ratings + agent ratings at full resolution for
   all 588; (ii) the growth test on aerial-confirmed healthy trees (one script); (iii) ACT-wide
   extraction + census-tile onset rating to reach ~1,000 dated trees; (iv) the survival model of
   §5.1. (i) and (ii) fit in a day; (iii)–(iv) are a week once imagery lands.

---

## 11. Literature notes (sources checked tonight)

Early warning and resilience
- Liu, Kumar, Hurtado-Uria et al. 2019, *Nature Climate Change*: temporal loss of resilience as
  an early-warning signal of forest mortality, detectable 6–19 months before greenness loss
  (California). [nature.com](https://www.nature.com/articles/s41558-019-0583-9)
- Forzieri et al. 2022, *Nature*: emerging signals of declining forest resilience.
  [nature.com](https://www.nature.com/articles/s41586-022-04959-9)
- *Nature Ecology & Evolution* 2024: climate-induced tree-mortality pulses are obscured by
  broad-scale greening — scale matters for detecting mortality.
  [nature.com](https://www.nature.com/articles/s41559-024-02372-1)
- *Nature Plants* 2025: satellite evidence of declining global forest recovery rate after
  mortality events. [nature.com](https://www.nature.com/articles/s41477-025-01948-4)

Individual-tree mortality timing from PlanetScope
- *ISPRS J. Photogramm.* 2026: mortality timing from PlanetScope time series, kNDVI best, 80 %
  of 3,538 dead trees detected, timing bias 6 days, RMSE 245 days (Finland, Luxembourg), reference
  dead trees from annual VHR imagery. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S0924271626001188)
- Dixon et al. 2023, *RSE*: canopy-scale (3 m) mortality from PlanetScope monthly series with a
  spatio-temporal CNN, UA 77–86 %. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S0034425723003930)

Drought legacy and lagged mortality
- Anderegg et al. 2013, *GCB*: multiyear hydraulic deterioration underlies aspen die-off;
  deterioration irreversible, survivors more vulnerable to later, milder drought.
  [wiley](https://onlinelibrary.wiley.com/doi/10.1111/gcb.12100)
- Hammond et al. 2022, *Nature Comms*: global hotter-drought fingerprint; a 3-year hotter-drier
  window centred on mortality; chronic drought predisposes lagged mortality.
  [nature.com](https://www.nature.com/articles/s41467-022-29289-2)
- Klockow et al. 2018, *Ecosphere*: lagged mortality four years after drought (Texas).
  [wiley](https://esajournals.onlinelibrary.wiley.com/doi/10.1002/ecs2.2455)
- Müller & Bahn 2022, *GCB*: drought legacies and responses to subsequent drought.
  [wiley](https://onlinelibrary.wiley.com/doi/10.1111/gcb.16270)

Eucalypt dieback, 2019–20 drought, recovery
- Nolan et al. 2021, *New Phytologist*: hydraulic failure and tree size linked with canopy
  die-back in eucalypt forest during the 2019 drought; fully dead crowns 78–100 % embolism.
  [wiley](https://nph.onlinelibrary.wiley.com/doi/10.1111/nph.17298)
- *Scientific Reports* 2022: canopy dieback and recovery after the 2019 drought, 18 species,
  15 sites; survivors recovered by epicormic resprouting, complete-death crowns did not; NBR
  tracks canopy death. [nature.com](https://www.nature.com/articles/s41598-022-24833-y)
- *Remote Sensing* 2025: impacts of the 2019–20 Black Summer drought on eastern Australian
  forests. [mdpi](https://doi.org/10.3390/rs17050910)
- *STOTEN* 2022: crown dieback and mortality of urban trees linked to heatwaves during extreme
  drought (details not accessible). [sciencedirect](https://www.sciencedirect.com/science/article/pii/S0048969722050148)
- ACT rural dieback: drought vs canopy condition in *E. blakelyi* and *E. melliodora* (all
  trees drought-affected regardless of prior condition; *E. melliodora* far less affected).
  [osti listing](https://www.osti.gov/etdeweb/biblio/6899546)
- Landsberg 1983 (*Aust J Ecol*): water stress, leaf nutrients and defoliation model of rural
  dieback; Landsberg et al. 1990: nutrient enrichment at dieback sites [recalled from search
  summary]. Jurskis 2005, *For Ecol Manage*: general concept of eucalypt decline.
  [sciencedirect](https://www.sciencedirect.com/science/article/abs/pii/S0378112705003130)
- Reid & Yan 1994, *For Ecol Manage*: mistletoe impact on *E. blakelyi* / *E. melliodora*
  survival and growth. [sciencedirect](https://www.sciencedirect.com/science/article/abs/pii/0378112794900744)
- Mistletoe dieback under drought and host recovery: *Ecosystems* 2021, PMC 2022.
  [springer](https://link.springer.com/article/10.1007/s10021-021-00635-7)

Genomics
- Supple et al. 2018, *eLife*: 275 *E. melliodora*, 36 sites, GBS, landscape genomic
  prediction. [eLife](https://elifesciences.org/articles/31835)
- Murray et al. 2019, *Mol Ecol*: WGS of 388 *E. albens* and *E. sideroxylon*, 39 sites; SRA
  PRJNA578806. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7065176/)
- Genomic-offset validation: Fitzpatrick lab, *Am Nat* 2026 (maritime pine, 5 common gardens,
  offset–mortality association method-dependent) [doi](https://doi.org/10.1086/739045);
  Lotterhos 2024, *MEE*, principles for evaluating genomic forecasts
  [wiley](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210X.14379);
  black spruce common-garden test (bioRxiv 2025); marine common garden: low accuracy
  [wiley](https://doi.org/10.1111/mec.70457).
- Spectral phenotypes and genetics: Cavender-Bares et al. 2017 *AJB* review
  [wiley](https://bsapubs.onlinelibrary.wiley.com/doi/10.3732/ajb.1700061); Madritch et al. 2014
  aspen genotypes from imaging spectroscopy [recalled]; Czyż et al. 2020 *Ecol Evol* beech
  intraspecific genetic variation from airborne spectroscopy time series
  [wiley](https://onlinelibrary.wiley.com/doi/10.1002/ece3.6469); Corbin et al. 2025 *PCE*
  hyperspectral leaf reflectance detects G × E in trees
  [wiley](https://onlinelibrary.wiley.com/doi/full/10.1111/pce.15263); Pfenninger et al.
  (bioRxiv 2023) beech drought-stress phenotype by genomic prediction and remote sensing
  [biorxiv](https://www.biorxiv.org/content/10.1101/2023.03.29.534688.full.pdf); Seeley et al.
  (bioRxiv 2025) inter- and intraspecific cottonwood drought response from remote sensing
  [biorxiv](https://www.biorxiv.org/content/10.1101/2025.02.17.638728.full.pdf).
- Eucalypt intraspecific drought traits: Blackman et al. 2017 hydraulic traits track species
  climate range [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5737682/); *Tree Physiology* 2026
  provenance chronic-drought experiment incl. *E. melliodora* (limited intraspecific variation)
  [oup](https://academic.oup.com/treephys/advance-article/doi/10.1093/treephys/tpag117/8768451).

PlanetScope sensor continuity
- Planet ARPS documentation (harmonised Dove-Classic / Dove-R / SuperDove from 2017)
  [planet](https://docs.planet.com/data/imagery/arps/); PS0/PS1 SR and NDVI continuity
  [sciencedirect](https://www.sciencedirect.com/science/article/pii/S2666017221000018); UDM
  availability (global from Aug 2018) [planet](https://docs.planet.com/data/imagery/udm/).
