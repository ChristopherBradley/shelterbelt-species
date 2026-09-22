# Stage 8 — Results, interpretation, and the publication go/no-go

**Project:** Leaf-on duration, canopy signal intensity, and growth in Canberra's oaks
**Runbook:** `prompts/prompt4_RUNBOOK.md` · **Proposal:** `prompts/prompt4_PROPOSAL.md`
**Pre-registration:** `prompts/PREREGISTRATION_LEAFON_GROWTH.md` (frozen + Amendments 1–3)
**Date:** 2026-09-22 · **Stage 7 run:** PBS 179599256, 144 models, exit 0
**Revision 2**, after external review (`EXTERNAL_REVIEW.md`) and the placebo test it prompted.

---

## 1. Verdict

```
UNDETERMINED — 55/45 toward continuing
```

Decomposed, because the single token hides a split that matters:

| Decision | Verdict |
|---|---|
| Buy the WODN backfill and run one more round | **GO — 85/15** |
| Publish the pre-registered study (duration → growth) | **NO-GO** — H1/H3 permanently underpowered, H2/H4 weakly bounded |
| Publish "duration null versus intensity mechanism" | **NO-GO** — the intensity half failed its placebo test (§5) |
| Reach a good journal in *some* form | **undetermined — 55/45** |

**Revision 2 retracts the headline of revision 1.** That draft called GO at 80/20 on the
strength of a peak-NDRE → growth effect. The external reviewer proposed a placebo test: NDRE
is measured 2021–2023, so it cannot cause growth that happened in 2015–2020. I ran it. **The
placebo effect is larger than the real one.** The finding does not survive, and the paper
built on it is off the table.

---

## 2. What the placebo test did to the headline

On 3,515 identical crowns across 13 species, with the 2015 leaf-state filter applied:

| Growth window | Relative to NDRE measurement | β (within-species SD) | p | partial R² |
|---|---|---|---|---|
| **2015 → 2020** | **before it — placebo** | **+0.254** | 0.000018 | **0.050** |
| 2020 → 2025 | after it — the real test | +0.204 | 0.000079 | 0.023 |

*Apex-height response gives the same pattern: placebo +0.233 (p = 0.000002) vs real +0.224
(p = 0.00077). Retention 42–82% by species; `sample_defensible = no` (§3).*

A season-specific physiological driver cannot predict growth that already happened, and
certainly cannot predict it *better*. Peak NDRE is indexing a **stable property of the tree or
its site** — vigour, leaf area, canopy density, soil, water access — that correlates with
growth in any window.

Conditioning the real window on pre-period growth leaves a residual NDRE effect (+0.185 SD,
p = 0.004), so a period-specific component may exist. But pre-period and post-period growth
correlate only r = +0.184, so that control removes just a fraction of the stable component,
and it cannot rescue a claim whose placebo outran it.

**What this is instead:** a cautionary methodological result. Seasonal canopy-index values are
routinely read as drivers of productivity. Here one predicts growth from a period that
preceded its own measurement. Any study inferring physiology from a seasonal index against a
concurrent growth increment should run this placebo, and most do not.

---

## 3. The sample — read this before any number below

Stage 6 set an 80% retention gate. **It was not met. Every pre-registered primary is flagged
`sample_defensible = no`**, and the run proceeded only under Amendment 3 (John's authorisation,
2026-09-21) on condition that the flag travels with every number.

| Panel | Eligible | In primary models | Retention | Verdict |
|---|---|---|---|---|
| core | 2,804 | 1,785 | **63.7%** | `no` |
| full | 11,078 | 5,991 | **54.1%** | `no` |

### 3.1 A flagging bug the reviewer caught, now fixed

The per-species rows computed retention against a denominator that had **already been filtered
to crowns carrying a phenology fit** — so the flag could only ever see survivors. It reported
*Q. cerris* at 99.6%. Corrected denominators:

| Species | Reported | **True** | Correct verdict |
|---|---|---|---|
| *Q. cerris* | 0.996 | **0.818** | qualified |
| *Q. palustris* | 0.990 | **0.424** | **no** — below the 50% floor |
| *Q. macrocarpa* | — | **0.248** | **no** |

All 32 rows previously marked `yes` were the NDRE rows, and all 32 were circular. Fixed in
`src/treespec/growth_tests.py:291`; *palustris*, the largest species at n = 1,693, moves to
`no`. **Every NDRE number in this report inherits that.**

### 3.2 Cause of the loss

`WODN_dbee3e21` ends 2021-03-15; `WODN_270b35fb` contributes one scene on 2022-07-03 then
resumes January 2023. Double-logistic fitting needs both limbs, so three seasons break for that
footprint and 5,156 oaks (46%) yield no fit. The loss is non-random and phylogenetically
aligned — *macrocarpa* 25%, *borealis* 35% against *cerris* 82%, *lobata* 95%. **This is a
purchasing artefact, not biology.**

**The LiDAR is unaffected.** The error budget passes all six pair-surface combinations,
including the ten-year 2015 arm (σ = 0.092 m against Geoscience Australia's 0.3 m spec),
independently verified by the reviewer.

---

## 4. H1–H4: the pre-registered tests

All eight primaries null; all eight flagged `no`.

| H | Panel | n | species | estimate | SE | p | Retention | Defensible |
|---|---|---|---|---|---|---|---|---|
| H1 | core | 1,785 | 15 | +0.064 | — *(singular)* | — | 63.7% | **no** |
| H2 | core | 1,785 | 15 | +0.453 | 64.7 | 0.994 | 63.7% | **no** |
| H3 | core | 1,606 | 12 | −0.498 | 1.07 | 0.642 | 57.3% | **no** |
| H4 | core | 1,628 | 14 | +0.255 | 0.186 | 0.171 | 58.1% | **no** |
| H1 | full | 5,991 | 17 | +2.233 | 5.4 × 10⁶ | 1.000 | 54.1% | **no** |
| H2 | full | 5,991 | 17 | +0.100 | 0.230 | 0.665 | 54.1% | **no** |
| H3 | full | 5,414 | 14 | −0.090 | 0.452 | 0.843 | 48.9% | **no** |
| H4 | full | 5,385 | 17 | −0.057 | 0.071 | 0.424 | 48.6% | **no** |

### 4.1 H1 is indeterminate, not a demonstrated null

Two H1 fits are numerically degenerate (core singular; full SE = 5.4 million). The Stage 7
fallback cluster-robust OLS looked significant (LOS p = 0.026, integral p = 0.0001), but with
15–17 species clusters the sandwich estimator is sharply downward-biased. A restricted wild
cluster bootstrap (Rademacher, null imposed, 9,999 reps) and the species-mean regression:

| Panel | Predictor | β | naive p | **p (wild bootstrap)** | species-mean p | R² |
|---|---|---|---|---|---|---|
| core | LOS | +0.193 | 0.225 | **0.421** | 0.768 | 0.007 |
| core | integral | +0.875 | 0.0012 | **0.057** | 0.765 | 0.007 |
| full | LOS | +0.198 | 0.016 | **0.155** | 0.338 | 0.061 |
| full | integral | +0.754 | <0.0001 | **0.0135** | 0.835 | 0.003 |

*All rows `sample_defensible = no`.*

The apparent significance was a small-cluster artefact. **Revision 1 overclaimed twice here and
both are corrected:** the sign flip between per-crown and species-mean estimates is *not*
evidence of Simpson's paradox — the species-mean CI is roughly (−3.0, +2.3) and contains the
per-crown +0.875, so the two are not distinguishable, and Stage 7's own cross-check gives
+0.264 where my recomputation gives −0.370 depending on how the species mean is formed. And
`p_wcb = 0.0135` for the full-panel integral is a *pre-registered H1 secondary* that revision 1
declared dead while showing its p-value.

The right conclusion is weaker and more honest: **at 15 species there is 80% power only for
r ≥ 0.66; post-backfill, with 9 usable species, only for r ≥ 0.85.** Observed species-mean R²
is 0.003–0.061. H1 and H3 are **indeterminate and permanently so** — the species count is a
ceiling, not a sample-size problem. They should be retired as claims, not reported as nulls.

### 4.2 H2 and H4: within species, duration

Six species on the full panel × four response definitions:

| Predictor | models | significant | of those positive | positive overall |
|---|---|---|---|---|
| Leaf-on duration | 24 | 2 | 0 | 12 / 24 |
| Greenness integral | 24 | 4 | 3 | 8 / 24 |
| Peak NDRE | 24 | 20 | 20 | 20 / 24 |

**Revision 1 claimed 20/20 gives p ≈ 2 × 10⁻⁶. That is wrong by about five orders of
magnitude.** With crown diameter fixed by the 2020 polygon, all four responses are functions of
(p95_2020, p95_2025, area) — `d_agb_J` ∝ area·Δ(H²), `growth_efficiency` ≈ Δ(H²),
`growth_residual` = `d_agb` minus an additive spline. They are not four independent tests.
Effective N is **6 species, 5 positive and 1 null** → sign test **p = 0.109** one-sided. Two of
the six are also mixtures (`Quercus_sp.` is a catch-all and gives the largest effect;
*lusitanica* is probably canariensis stock per the pre-registration).

Duration is a coin flip — 12 of 24 positive, two significant and both negative.

### 4.3 How strong is the duration null, really?

Revision 1 did not state this as a bound, which was the omission that mattered most. The
full-panel pooled slope is +0.0996 ± 0.2303 kg/day. The mean within-species SD of leaf-on
length is **37.8 days**, so:

> **+3.8 kg per SD of leaf-on length, 95% CI (−13.3, +20.8) kg.**

Against the NDRE effect of +22.8 kg/SD, **that interval does not exclude a duration effect
nearly as large.** The reviewer proposed this bound as the publishable core of the study using
SD_LOS ≈ 10 days, which would have made it crisp; at the true within-species SD of 37.8 days it
is not. The duration null is real but **loosely bounded**, and saying otherwise would be the
same error in the opposite direction. Tightening it is the main thing the backfill buys.

---

## 5. Effect sizes, corrected

Revision 1 reported the NDRE effect as "0.46 SD" by dividing by a *robust* SD while §7.3 of the
same document stated sd/robust-sd = 5.3 — an inflation of roughly 4×, in the self-serving
direction. Against the within-species SD of the response:

| Response | β | within-species SD | **standardised** | **partial R²** | r |
|---|---|---|---|---|---|
| `growth_residual` | +22.8 kg | 182.8 | **+0.124 SD** | **0.012** | 0.108 |
| `d_p95_2025` | +0.201 m | 1.07 | **+0.188 SD** | **0.032** | 0.178 |

So the effect explains **1–3% of within-species variance**, which reconciles exactly with the
near-zero blocked CV R² that revision 1 could not explain. The two numbers were never in
tension; one was computed against the wrong denominator.

### 5.1 The site-control ladder — still valid, but it tests the wrong thing

The effect is invariant to site fixed effects down to 250 m (+0.201 → +0.197 on apex height,
369 blocks), attenuating ~35% at 100 m. That rules out *zone-scale* siting and irrigation. It
does **not** rule out a stable per-tree trait, which is what the placebo test says this is.
Spatial invariance and the placebo failure are consistent: a tree's own vigour travels with the
tree, not with its block.

### 5.2 Spatial diagnostics, corrected

Revision 1 said residual Moran's I was significant in "about half" the models. It is **16 of
24**. `cv_r2_block1km` is **negative in 12 of 24, mean −0.025**. The largest Moran's I anywhere
is **0.814** (H1 full, `d_p95_2025`). Inference throughout is clustered on species, but for a
crown-level predictor the dominant dependence is spatial — that is the wrong clustering axis
and a block-clustered refit is outstanding.

### 5.3 Pre-registered diagnostics that never ran, and were not reported missing

- `cv_r2_lodo` — **empty in all 144 rows.**
- The §8 Moran remediation refits — **do not exist.**
- The McPherson allometry sensitivity arm — errored out ("coefficients not yet entered").

All three are exactly what would adjudicate the site confound. Their absence should have been
stated in revision 1 and was not.

---

## 6. Interpretation

The proposal framed H1–H4 as source limitation (longer season → more carbon → more growth)
versus sink limitation (growth set by cambial capacity, season length irrelevant).

**On duration, the result leans sink-limited but does not establish it.** Körner (2015) argued
tree growth is rarely carbon-limited and Dow et al. (2022, *Nature*) showed cambial activity
rather than photosynthate supply sets wood formation. Our duration null is consistent, but with
CI (−13, +21) kg/SD it is agreement by non-contradiction, not evidence. Note also that Dow is a
**within-tree, between-year, spring** result; ours is cross-sectional and, per Amendment 2, our
duration variation sits almost entirely in the **autumn** limb. The estimands differ.

**The claimed contrast with FLUXNET was overstated.** Revision 1 set the tree-level null against
Richardson et al. (2010). But Richardson found **spring** phenology drives annual GPP, with
autumn weak and sign-ambiguous. Since our variation is autumn, this is largely *agreement* with
that literature, not an informative contrast.

**Zohner et al. (2023) was omitted** though it is in the proposal's own bibliography. It
supplies both a mechanism for negative duration–growth slopes and a reverse-causation threat
(growth influencing subsequent phenology), and belongs in any write-up.

**On intensity, the physiological reading is withdrawn.** Calling peak NDRE "instantaneous
photosynthetic capacity" overreached: at crown scale it substantially indexes leaf area and
canopy density, and crown volume — which this study measures — never entered the models. The
placebo result settles it. What NDRE indexes is a persistent vigour/site trait.

---

## 7. What the next round must do

**Gates, to run before spending imagery quota — all cheap, all on data in hand:**

1. **Apply the placebo test to every predictor**, not just NDRE. Any predictor that explains
   2015–2020 growth is not a 2021–2023 response. This should be a standing gate.
2. **Re-cluster inference on space, not species**, and refit with order/tile fixed effects.
   PlanetScope order footprints and LiDAR per-cell bias (−0.104 to +0.080 m, i.e. 40–50% of the
   median increment) are two spatially coherent bias fields on the same geography; a
   species-clustered bootstrap cannot see them.
3. **Run the three diagnostics that silently did not run** (§5.3).
4. **Test NDRE against `growth_p95_slope`**, the response §7.3 of revision 1 recommended
   promoting and against which it has never been tested. Note the four omitted bootstrap rows
   for that response are all *negative*.

**Then the backfill.** Order: **WODN, 2021-03-16 → 2022-12-31, lon 149.0286–149.1571, lat
−35.4172 to −35.3024**, March–June 2021 first. Basic tier (3,000 km²/month) needs ~30 months;
an Education/Research allocation removes the constraint. It takes usable crowns 5,996 → 11,078,
species with n ≥ 300 from 6 → 9, crosses the 80% gate, restores the photoperiod arm, and adds
districts the current estimate has never seen. **It is justified independently of any finding
in this report** — that is why the next-round verdict is GO at 85/15 while the publication
verdict is not.

**Then reconsider framing.** If the duration bound tightens materially post-backfill, a null
paper is viable. If it does not, the contribution is the dataset and the method — 11,000
tracked crowns with a validated three-epoch error budget is a real asset — plus the placebo
result as a cautionary finding.

**Realistic venues.** Not submittable as it stands. After the gates: *Urban Forestry & Urban
Greening* or *Landscape and Urban Planning*, or a methods paper in *Remote Sensing of
Environment* / *ISPRS JPRS*. *New Phytologist* only if irrigation is genuinely separated from
physiology. **Nature-family is not realistic** — the null replicates Dow et al. (2022) with a
weaker design and the positive is confounded.

---

## 8. External review

`output/growth_phenology/EXTERNAL_REVIEW.md`. The reviewer scored revision 1 at **6.4**
(N 6.5, R 5.5, L 6.5, C 7.5, I 7.0), failing the project's Rigor floor of 7.0, while endorsing
the GO direction. Revision 2 accepts and acts on the substantive findings, above.

Three of the reviewer's own numbers do not hold, and are corrected here rather than adopted:

- The duration bound is **not** crisp. At the true within-species SD of leaf-on length
  (37.8 days, not ≈10), the CI is (−13.3, +20.8) kg/SD and does not exclude an NDRE-sized
  effect (§4.3).
- The corrected NDRE effect is **0.124–0.188 SD** (partial R² 0.012–0.032), not 0.086 SD —
  the right denominator is the within-species SD of the response.
- §5.4's "cerris β = +2.2, p = 0.91" is real but came from an NDRE-only model not present in
  `hypothesis_tests.csv`; revision 1 failed to state its provenance. It is now in
  `ndre_site_control_ladder.csv`.

The reviewer's central contribution — the placebo test — is correct, decisive, and was not
something this analysis would have reached on its own.

---

## 9. Artefacts

| File | Contents |
|---|---|
| `hypothesis_tests.csv` | 144 models with retention / defensibility / caveat columns |
| `ndre_placebo_preperiod.csv` | **The placebo test (§2)** |
| `ndre_wild_cluster_bootstrap.csv`, `ndre_site_control_ladder.csv` | §5 robustness, via `python -m treespec.ndre_robustness` |
| `h1_wild_cluster_bootstrap.csv` | Small-cluster correction for H1 (§4.1) |
| `error_budget_by_pair.csv`, `error_budget_verdicts.json` | Six pair-surface combinations, all pass |
| `output/figures/fig12_duration_vs_intensity.png` | The duration/intensity contrast — **caption must now carry the placebo failure** |
| `output/figures/fig10_*.png`, `fig11_oak_phylogeny_control.png` | Pre-registered figures; defensibility in subtitles |
| `oaks.gpkg`, `oak_lidar_features.csv`, `oak_phenology_features.csv`, `oak_timeseries.nc` | The four required analysable datasets |
| `FEATURE_ENGINEERING_LOG.md` | Every derived variable and why |

---

## 10. Summary

The pre-registered study returns a null on leaf-on duration that is real but loosely bounded —
the data cannot exclude a duration effect nearly as large as the strongest signal in the study.
The between-species hypotheses are permanently underpowered at ~9 usable species. The positive
finding that revision 1 built its recommendation on — peak NDRE predicting growth — **fails a
placebo test**: it predicts 2015–2020 growth better than 2020–2025 growth, so it indexes
persistent tree vigour rather than a seasonal response.

What is genuinely sound is the instrument: 11,096 crowns, three LiDAR epochs, an error budget
that passes on all six pair-surface combinations, and a pre-registration that made this
retraction possible rather than invisible.

One more round is clearly worth it — the backfill is cheap, already planned, and justified
regardless of any result here. Whether it yields a publication is genuinely uncertain.

**UNDETERMINED — 55/45 toward continuing.** Next round: **GO — 85/15.**
