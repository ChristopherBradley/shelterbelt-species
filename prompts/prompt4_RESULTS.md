# Stage 8 — Results, interpretation, and the publication go/no-go

**Project:** Leaf-on duration, canopy signal intensity, and growth in Canberra's oaks
**Runbook:** `prompts/prompt4_RUNBOOK.md` · **Proposal:** `prompts/prompt4_PROPOSAL.md`
**Pre-registration:** `prompts/PREREGISTRATION_LEAFON_GROWTH.md` (frozen + Amendments 1–3)
**Date:** 2026-09-22 · **Stage 7 run:** PBS 179599256, 144 models, exit 0

**Revision 3.** Revision 1 overclaimed a causal reading of the peak-NDRE result. Revision 2,
following external review, withdrew it on a failed placebo test. Revision 3 corrects
*revision 2*: the placebo test cannot discriminate here, because the predictor is a stable
trait. The finding is reinstated with a changed interpretation, and the verdict sits between
the two earlier drafts.

---

## 1. Verdict

```
GO — 70/30
```

| Decision | Verdict |
|---|---|
| Buy the WODN backfill and run one more round | **GO — 85/15** |
| Publish a between-species duration study (H1/H3) | **NO-GO** — permanently underpowered at ~9 usable species |
| Publish "a stable canopy trait predicts growth; season duration does not" | **GO — 70/30** |
| Claim the trait *causes* growth | **not yet** — needs the within-tree design in §7 |

---

## 2. Why revision 2 was wrong

Revision 2 withdrew the NDRE finding because it failed a pre-period placebo: NDRE measured
2021–23 predicts 2015–2020 growth (+0.254 SD) slightly *better* than 2020–2025 growth
(+0.204 SD) on 3,515 identical crowns.

**A placebo test discriminates only when the predictor varies over time.** If the predictor is
a stable property of the individual, then a genuinely causal stable driver *should* predict the
outcome in every window, including windows preceding its own measurement. Under that model the
placebo "failing" is the expected result, not evidence of confounding. And we hold **no
reflectance at all for 2015–2020**, so nothing is known directly about the predictor's value
then — the test substitutes the 2021–23 measurement for it and is only as good as that
substitution.

So the question is whether peak NDRE is a trait or a state. It is overwhelmingly a trait:

| Predictor | ICC (between-tree share) | r 21–22 | r 22–23 | r 21–23 | reliability of 3-season mean |
|---|---|---|---|---|---|
| `peak_value` | **0.934** | 0.909 | 0.937 | 0.888 | 0.977 |
| **`ndre_peak`** | **0.904** | **0.929** | **0.893** | **0.902** | **0.966** |
| `cire_peak` | 0.887 | 0.922 | 0.878 | 0.895 | 0.959 |
| `eos_thr` | 0.687 | 0.611 | 0.643 | 0.622 | 0.868 |
| `los_thr` | 0.621 | 0.527 | 0.579 | 0.587 | 0.831 |
| `greenness_integral_fit` | 0.376 | 0.425 | 0.787 | 0.452 | 0.644 |
| `amplitude` | 0.234 | 0.232 | 0.252 | 0.243 | 0.478 |

*Variance-components model, tree random intercept, season fixed effect so the between-season
shift does not inflate the between-tree term. `predictor_temporal_stability.csv`.*

**90% of the variance in peak NDRE is between trees**, and it correlates 0.89–0.93 across the
three years we can measure. A quantity that stable in 2021–2023 was almost certainly similar in
2015–2020. The placebo result is therefore exactly what a causal stable-trait model predicts,
and it cannot separate that from confounding. Revision 2's retraction does not follow from it.

**What the placebo does still establish**, and this is worth keeping: the association is **not
specific to the 2020–2025 window**, so it cannot be attributed to the 2023–24 drought or to any
particular season's conditions. The seasonal reading in the proposal — that a given season's
canopy behaviour drives that period's growth — remains unsupported. What is supported is a
persistent between-tree difference.

---

## 3. The result, stated correctly

**Peak NDRE is a highly repeatable canopy trait that predicts five-year structural growth;
leaf-on duration does not.**

| Response | Instrument | n | species | β per within-species SD | p (wild cluster bootstrap) |
|---|---|---|---|---|---|
| `growth_residual` | LiDAR ΔAGB, size-adjusted | 5,950 | 16 | +22.8 kg | **0.0027** |
| `d_p95_2025` | LiDAR apex height change | 5,950 | 16 | +0.201 m | **0.0039** |

*Predictor is PlanetScope, responses are LiDAR — independent instruments. Retention 54%;
per-species 25–82%; `sample_defensible = no` (§4).*

Standardised properly — against the within-species SD of the response, not the robust SD
revision 1 wrongly used — the effect is **+0.125 SD** (`growth_residual`, partial R² 0.012) and
**+0.188 SD** (`d_p95_2025`, partial R² 0.032). It explains **1–3% of within-species variance**.
Modest, and consistent with the near-zero blocked CV R².

### 3.1 The trait/state gradient is itself the finding

Line the predictors up by how trait-like they are against whether they predict growth:

| Predictor | ICC | Predicts growth? |
|---|---|---|
| `ndre_peak` | 0.904 | **yes — 20 of 24 models, all positive** |
| `los_thr` (duration) | 0.621 | no — 2 of 24, both negative |
| `greenness_integral_fit` | 0.376 | no — 4 of 24 |
| `amplitude` | 0.234 | no |

The predictors that behave like **traits** predict growth; the ones that behave like
**season-specific states** do not. That is coherent rather than convenient: growth integrated
over five LiDAR years is itself a trait-like quantity, so it should be predicted by persistent
properties and not by what any single season did. It also reframes the study's premise —
the proposal asked whether seasonal *behaviour* drives growth, and the answer appears to be
that persistent *capacity* does instead.

### 3.2 What survives from the earlier drafts

- **Site is not the explanation at zone scale.** Fixed effects to 250 m leave the coefficient
  flat (+0.201 → +0.197 on apex height, 369 blocks), attenuating ~35% at 100 m where ~5 crowns
  per block leaves little identifying variance. Consistent with a per-tree trait, which travels
  with the tree rather than the block.
- **Not crown size.** r = +0.24 with area and with 2020 height; `growth_residual` is already
  size-adjusted (splines in `p95_2020` and `log_area`) and the effect survives at p = 0.0027.
- **Not duration in disguise.** r(NDRE, LOS) = +0.078.

### 3.3 What does not survive

Revision 1's "20 of 24 significant, all positive, p ≈ 2 × 10⁻⁶" was wrong by ~5 orders of
magnitude. With crown diameter fixed by the 2020 polygon, the four responses are algebraically
related — all functions of (p95_2020, p95_2025, area) — so they are not four independent tests.
Effective N is **6 species, 5 positive and 1 null** → sign test **p = 0.109**. Two of the six
are also mixtures (`Quercus_sp.` is a catch-all and gives the largest effect; *lusitanica* is
probably canariensis stock). The evidence for the association rests on the within-species
p-values and the bootstrap, not on the sign count.

---

## 4. The sample — read this before any number above

Stage 6 set an 80% retention gate. **It was not met, and every pre-registered primary is
flagged `sample_defensible = no`**; the run proceeded under Amendment 3 on condition the flag
travels with every number.

| Panel | Eligible | In primary models | Retention | Verdict |
|---|---|---|---|---|
| core | 2,804 | 1,785 | 63.7% | `no` |
| full | 11,078 | 5,991 | 54.1% | `no` |

**A flagging bug, now fixed.** Per-species retention was computed against a denominator already
filtered to crowns with a phenology fit, so the flag could only see survivors:

| Species | Reported | **True** | Correct verdict |
|---|---|---|---|
| *Q. cerris* | 0.996 | 0.818 | qualified |
| *Q. palustris* | 0.990 | **0.424** | **no** — below the 50% floor |
| *Q. macrocarpa* | — | **0.248** | **no** |

All 32 rows previously marked `yes` were the NDRE rows and all were circular. Fixed at
`src/treespec/growth_tests.py:291`. *Palustris*, the largest species at n = 1,693, moves to
`no`, and **every NDRE number above inherits that.**

**Cause of the loss.** `WODN_dbee3e21` ends 2021-03-15; `WODN_270b35fb` has one scene on
2022-07-03 then resumes January 2023. Fitting needs both limbs, so three seasons break and
5,156 oaks (46%) yield no fit. The loss is non-random and phylogenetically aligned —
*macrocarpa* 25%, *borealis* 35% against *cerris* 82%, *lobata* 95%. A purchasing artefact, not
biology. **The LiDAR is unaffected**: the error budget passes all six pair-surface
combinations, including the ten-year 2015 arm (σ = 0.092 m against a 0.3 m spec), independently
verified by the external reviewer.

---

## 5. H1–H4: the pre-registered tests

All eight primaries null; all eight flagged `no`.

| H | Panel | n | species | estimate | SE | p |
|---|---|---|---|---|---|---|
| H1 | core | 1,785 | 15 | +0.064 | — *(singular)* | — |
| H2 | core | 1,785 | 15 | +0.453 | 64.7 | 0.994 |
| H3 | core | 1,606 | 12 | −0.498 | 1.07 | 0.642 |
| H4 | core | 1,628 | 14 | +0.255 | 0.186 | 0.171 |
| H1 | full | 5,991 | 17 | +2.233 | 5.4 × 10⁶ | 1.000 |
| H2 | full | 5,991 | 17 | +0.100 | 0.230 | 0.665 |
| H3 | full | 5,414 | 14 | −0.090 | 0.452 | 0.843 |
| H4 | full | 5,385 | 17 | −0.057 | 0.071 | 0.424 |

### 5.1 H1 is indeterminate, not a demonstrated null

Both H1 fits are degenerate (core singular; full SE = 5.4 million). The Stage 7 fallback
cluster-robust OLS looked significant (integral p = 0.0001) but with 15–17 clusters the
sandwich estimator is sharply downward-biased. Restricted wild cluster bootstrap (9,999 reps)
against the species-mean regression:

| Panel | Predictor | β | naive p | **p (bootstrap)** | species-mean p | R² |
|---|---|---|---|---|---|---|
| core | LOS | +0.193 | 0.225 | **0.421** | 0.768 | 0.007 |
| core | integral | +0.875 | 0.0012 | **0.057** | 0.765 | 0.007 |
| full | LOS | +0.198 | 0.016 | **0.155** | 0.338 | 0.061 |
| full | integral | +0.754 | <0.0001 | **0.0135** | 0.835 | 0.003 |

At 15 species there is 80% power only for r ≥ 0.66; post-backfill, with 9 usable species, only
for r ≥ 0.85. **H1 and H3 are indeterminate and permanently so** — a species-count ceiling, not
a sample-size problem. Revision 1's Simpson's-paradox claim is withdrawn: the species-mean CI
contains the per-crown estimate, so the two are not distinguishable.

### 5.2 The duration bound

The full-panel pooled slope is +0.0996 ± 0.2303 kg/day. Using the **true between-tree SD** of
leaf-on length (35.5 days) and the 3-season reliability (0.831):

> **Observed: +3.5 kg per SD, 95% CI (−12.5, +19.6).**
> **Disattenuated: +4.3 kg per SD, 95% CI (−15.0, +23.6).**

Against the disattenuated intensity effect of **+23.6 kg per SD**, the duration interval's
upper limit sits *exactly* at it. So the data bound a duration effect to **at most about the
size of the intensity effect, and most likely near zero** — but only just, and a referee will
press on that. Revision 2 reported reliability as 0.46–0.56; the correct figure is **0.831**,
so duration is measured considerably better than that draft claimed and the null is
correspondingly stronger.

### 5.3 Spatial diagnostics

Residual Moran's I is significant in **16 of 24** per-species models; `cv_r2_block1km` is
negative in **12 of 24**, mean −0.025; the largest Moran's I anywhere is **0.814**. Inference
is clustered on species, but for a crown-level predictor the dominant dependence is spatial —
that is the wrong axis, and a block-clustered refit is outstanding.

### 5.4 Pre-registered diagnostics that never ran, and were not reported missing

`cv_r2_lodo` (empty in all 144 rows), the §8 Moran remediation refits, and the McPherson
allometry arm ("coefficients not yet entered"). All three bear on the site confound.

---

## 6. Interpretation

The proposal framed H1–H4 as source limitation (longer season → more carbon → more growth)
versus sink limitation (growth set by cambial capacity; season length irrelevant).

**Duration: consistent with sink limitation, now reasonably well bounded.** Körner (2015)
argued growth is rarely carbon-limited and Dow et al. (2022, *Nature*) showed cambial activity
rather than photosynthate supply sets wood formation. Two caveats on the comparison: Dow is a
**within-tree, between-year, spring** result while ours is cross-sectional and — per
Amendment 2 — concentrated in the **autumn** limb, so the estimands differ. And revision 1's
claimed contrast with Richardson et al. (2010) was overstated: Richardson found **spring**
phenology drives annual GPP with autumn weak and sign-ambiguous, so on an autumn-limb result
this is largely *agreement* with FLUXNET, not an informative contrast.

**Intensity: a persistent capacity, not a seasonal response.** Peak NDRE indexes canopy
chlorophyll and nitrogen, and at crown scale also leaf area and canopy density — crown volume
is measured in this study and should enter the models before any physiological claim is made.
With ICC 0.90 it describes what a tree *is*, not what a season *did*. The defensible statement
is that **a persistent canopy trait predicts five-year structural growth**; whether that trait
is upstream of growth or a shared consequence of rooting depth, water access or genotype is not
resolved here.

**Zohner et al. (2023)** was omitted from earlier drafts though it is in the proposal's own
bibliography; it supplies both a mechanism for negative duration–growth slopes and a
reverse-causation threat (growth influencing subsequent phenology) and belongs in the write-up.

---

## 7. Next round

**The test that would establish causality, and the case for more imagery.** With ICC 0.90, the
cross-sectional association cannot separate a causal trait from a correlated one. What can is a
**within-tree design**: do year-to-year *deviations* in a tree's own NDRE track year-to-year
deviations in its growth? That needs (a) more NDRE seasons, and (b) growth resolved at finer
than five-year intervals. This is the strongest argument for extending the PlanetScope record
beyond the backfill — it converts a between-tree correlation into a within-tree test, which is
the design Dow et al. used. Only ~10% of NDRE variance is within-tree, so it will need several
seasons to have power, but that variance is exactly the part that carries causal information.

**Gates to run before spending quota — all cheap, all on data in hand:**

1. **Add crown volume and canopy density to the NDRE models.** If the effect is leaf area
   rather than leaf chemistry, this is where it shows. Currently untested and the most likely
   benign explanation.
2. **Re-cluster inference on space rather than species**, with PlanetScope order and LiDAR tile
   fixed effects. Order footprints and per-cell LiDAR bias (−0.104 to +0.080 m, 40–50% of the
   median increment) are two spatially coherent bias fields on the same geography that a
   species-clustered bootstrap cannot see.
3. **Run the three diagnostics that silently did not run** (§5.4).
4. **Test NDRE against `growth_p95_slope`**, the three-epoch response with the best-behaved
   noise (sd/robust-sd 1.68 against 5.3 for `growth_residual`), against which it has never been
   tested.
5. **Apply the stability check to every predictor before interpreting it** — ICC first, then
   decide whether a pre-period test is even meaningful for it.

**Then the backfill.** WODN, 2021-03-16 → 2022-12-31, lon 149.0286–149.1571, lat −35.4172 to
−35.3024; March–June 2021 first. Basic tier (3,000 km²/month) needs ~30 months, so stage it; an
Education/Research allocation removes the constraint. It takes usable crowns 5,996 → 11,078,
species with n ≥ 300 from 6 → 9, crosses the 80% gate, restores the photoperiod arm, and adds
districts the current estimate has never seen. **Justified independently of any finding here.**

**Venues.** *Remote Sensing of Environment* or *ISPRS JPRS* for the trait-predicts-growth result
with its error budget; *Urban Forestry & Urban Greening* or *Landscape and Urban Planning* for
the applied reading. *New Phytologist* only with the within-tree design and crown volume
controlled. Nature-family is not realistic.

---

## 8. External review

`EXTERNAL_REVIEW.md`. The reviewer scored revision 1 at **6.4** (N 6.5, R 5.5, L 6.5, C 7.5,
I 7.0), failing the project's Rigor floor of 7.0, while endorsing the GO direction. Its
substantive findings — the inflated effect size, the non-independence of the four responses,
the Simpson's-paradox error, the defensibility denominator bug, the three unrun diagnostics,
and the Richardson misreading — are accepted and acted on above.

Its central proposal, the placebo test, was worth running but **does not carry the inference it
was given** (§2), and revision 2 adopted that framing without auditing it. Three of the
reviewer's own numbers are corrected here: the duration bound is not crisp (the within-species
SD is 35.5 days, not ≈10); the corrected NDRE effect is 0.124–0.188 SD, not 0.086; and the
"cerris β = +2.2" figure it could not locate is real but came from an NDRE-only model, now in
`ndre_site_control_ladder.csv`.

---

## 9. Artefacts

| File | Contents |
|---|---|
| `predictor_temporal_stability.csv` | **ICC and cross-year correlations — decides how the placebo reads (§2)** |
| `stage8_derived_quantities.csv` | The standardised effect sizes, partial R² and the duration bound, so no reported number is computed inline |
| `ndre_placebo_preperiod.csv` | The placebo test |
| `ndre_wild_cluster_bootstrap.csv`, `ndre_site_control_ladder.csv` | §3 robustness |
| `h1_wild_cluster_bootstrap.csv` | Small-cluster correction for H1 (§5.1) |
| `hypothesis_tests.csv` | 144 models with retention / defensibility / caveat columns |
| `error_budget_by_pair.csv`, `error_budget_verdicts.json` | Six pair-surface combinations, all pass |
| `output/figures/fig12_duration_vs_intensity.png` | The duration/intensity contrast |
| `output/figures/fig10_*.png`, `fig11_oak_phylogeny_control.png` | Pre-registered figures, flags in subtitles |
| `oaks.gpkg`, `oak_lidar_features.csv`, `oak_phenology_features.csv`, `oak_timeseries.nc` | The four required datasets |

All Stage 8 analyses reproduce via `python -m treespec.ndre_robustness` (six analyses, six
CSVs). The full pipeline — raw data to every figure — is documented command by command in
**`prompts/prompt4_METHODS.md`**, whose §11 indexes each reported number to the command that
produces it and whose §12 lists the three places the chain is still incomplete.

---

## 10. Summary

Leaf-on duration does not predict oak growth, and that null is now reasonably well bounded: at
most about +24 kg per SD and most likely near zero, with the predictor measured at reliability
0.83. The between-species hypotheses are permanently underpowered at ~9 usable species and
should be retired.

Peak NDRE does predict growth — modestly (1–3% of within-species variance) but robustly, across
six species, on two independent instruments, surviving site controls to 250 m. It is a highly
repeatable canopy **trait** (ICC 0.90), not a seasonal state, so the pre-period placebo cannot
be read as refuting it; what the placebo does show is that the association is not specific to
any one growth window. Whether that trait is causally upstream of growth needs a within-tree
design and more seasons of imagery.

The instrument is sound: 11,096 crowns, three LiDAR epochs, an error budget passing all six
pair-surface combinations, and a pre-registration that made two successive corrections visible
rather than invisible.

**GO — 70/30.** Next round: **GO — 85/15.**
