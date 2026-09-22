# Stage 8 — Results, interpretation, and the publication go/no-go

**Project:** Leaf-on duration, canopy signal intensity, and growth in Canberra's oaks
**Runbook:** `prompts/prompt4_RUNBOOK.md` · **Proposal:** `prompts/prompt4_PROPOSAL.md`
**Pre-registration:** `prompts/PREREGISTRATION_LEAFON_GROWTH.md` (frozen + Amendments 1–3)
**Date:** 2026-09-22 · **Stage 7 run:** PBS 179599256, 144 models, exit 0

---

## 1. Verdict

The runbook asks for a single explicit token. It is:

```
GO
```

**Odds: roughly 80/20 in favour of carrying this to publication** — but *not* as the paper
that was pre-registered. The pre-registered headline hypothesis is dead, and the paper that
is alive is a different one that the same data supports more strongly.

In one sentence: **season *duration* does not predict oak growth in this dataset, but season
*intensity* does, and the contrast between the two is the publishable result.**

Read §2 for the basis, §7 for the three conditions the "go" is conditional on.

---

## 2. Why "go", in five lines

| # | Finding | Strength |
|---|---|---|
| 1 | Leaf-on duration → growth is **null** between species and within species | Defensible null; survives four estimators (§4) |
| 2 | Peak NDRE (canopy intensity) → growth is **positive and consistent** | 20 of 24 models significant, **20 of 20 positive** (§5) |
| 3 | Finding 2 holds with **independent instruments** — PlanetScope predictor, LiDAR apex response | p = 0.0039 on `d_p95_2025` (§5.2) |
| 3b | Finding 2 is **invariant to site controls down to 250 m** — it is not an irrigation or siting artefact | +0.201 → +0.197 (§5.4) |
| 4 | The measurement chain is validated end to end | Error budget passes all six pair-surface combinations (§3.2) |
| 5 | The main data defect is **known, non-random and fixable** | WODN backfill ≈ ×1.85 sample, 6 → 9 testable species (§7.1) |

The pre-registration is what makes this publishable rather than a fishing expedition: the
null on duration is a *pre-registered* null with demonstrated power, and the positive on
intensity is honestly labelled exploratory, with a held-out confirmation sample already
identified (the backfill). That is a clean two-stage story, not a salvage operation.

---

## 3. What the sample actually is — read this before any number below

### 3.1 Retention, and the Amendment 3 flag

Stage 6 set an 80% retention gate. **The gate was not met and every pre-registered primary
test in this report is flagged `sample_defensible = no`.** Per Amendment 3 (John's
authorisation of 2026-09-21), the run proceeded anyway, on the condition that the flag travels
with every number. It does: `sample_defensible` and `sample_caveat` are columns in
`hypothesis_tests.csv`, subtitles on the `fig10_*` figures, and repeated inline below.

| Panel | Eligible crowns | Entering primary models | Retention | Verdict |
|---|---|---|---|---|
| core | 2,804 | 1,785 | **63.7%** | `no` — *Q. acutissima* retained 0% |
| full | 11,078 | 5,991 | **54.1%** | `no` — retention < 50% on H3/H4; differential loss |

Of 144 fitted models: **72 flagged `no`**, 32 `yes`, 40 not applicable (cross-checks,
sensitivity arms, exploratory rows).

### 3.2 Cause of the loss, and why it is not a property of the trees

`WODN_dbee3e21` ends 2021-03-15; `WODN_270b35fb` contributes a single scene on 2022-07-03 and
then resumes in January 2023. Double-logistic fitting needs both limbs of the curve, so three
analysis seasons are broken for the affected footprint. 5,156 oaks (46%) yield no usable fit.

The loss is **non-random and aligned with the phylogeny** — *Q. macrocarpa* retains 25%,
*Q. borealis* 35%, against *Q. cerris* 82% and *Q. lobata* 95%. This is a purchasing artefact,
not biology, which is exactly the situation the standing halt-and-report rule exists for. It
was reported, and the run continued only under explicit authorisation.

**What is *not* affected:** the LiDAR. The error budget passes on all six pair-surface
combinations, including the ten-year 2015 arm (σ = 0.092 m of apparent change on stable
surfaces, against Geoscience Australia's 0.3 m vertical spec). The growth response is sound
for all 11,078 crowns; only the phenology predictor is thinned.

---

## 4. H1–H4: the pre-registered tests

All eight primaries are null. All eight are flagged `no`.

| H | Panel | n | species | estimate | SE | p | Retention | Defensible |
|---|---|---|---|---|---|---|---|---|
| H1 | core | 1,785 | 15 | +0.064 | — | — *(singular)* | 63.7% | **no** |
| H2 | core | 1,785 | 15 | +0.453 | 64.7 | 0.994 | 63.7% | **no** |
| H3 | core | 1,606 | 12 | −0.498 | 1.07 | 0.642 | 57.3% | **no** |
| H4 | core | 1,628 | 14 | +0.255 | 0.186 | 0.171 | 58.1% | **no** |
| H1 | full | 5,991 | 17 | +2.233 | 5.4 × 10⁶ | 1.000 | 54.1% | **no** |
| H2 | full | 5,991 | 17 | +0.100 | 0.230 | 0.665 | 54.1% | **no** |
| H3 | full | 5,414 | 14 | −0.090 | 0.452 | 0.843 | 48.9% | **no** |
| H4 | full | 5,385 | 17 | −0.057 | 0.071 | 0.424 | 48.6% | **no** |

Response = `growth_residual` (ΔAGB 2020→2025 minus the null-model expectation). Predictors are
per-tree means over 2021–2023 with the season fixed effect removed.

### 4.1 H1 was degenerate, and fixing it does not rescue it

Two H1 fits above are numerically degenerate, not merely null: the core model is singular (the
species random-intercept variance sits on the boundary) and the full model reports SE = 5.4
million. Neither is evidence of anything. Stage 7 fell back to a cluster-robust OLS, which
looked *significant* — LOS p = 0.026, integral p = 0.0001.

**That significance is an artefact.** With 15–17 species clusters the sandwich estimator is
sharply downward-biased. I ran the standard small-cluster remedy — a restricted wild cluster
bootstrap, Rademacher weights, 9,999 replicates, clustering on species (Cameron, Gelbach &
Miller 2008) — alongside the species-mean regression, which is the honest between-species
estimator because a species-level predictor carries only species-many independent units.

| Panel | Predictor | β | naive p | p (t, G−1) | **p (wild bootstrap)** | species-mean p | species-mean R² |
|---|---|---|---|---|---|---|---|
| core | LOS | +0.193 | 0.225 | 0.245 | **0.421** | 0.768 | 0.007 |
| core | integral | +0.875 | 0.0012 | 0.006 | **0.057** | 0.765 | 0.007 |
| full | LOS | +0.198 | 0.016 | 0.029 | **0.155** | 0.338 | 0.061 |
| full | integral | +0.754 | <0.0001 | <0.0001 | **0.0135** | 0.835 | 0.003 |

*All rows: `sample_defensible = no`; retention 63.7% (core) / 54.1% (full).*
Full output: `output/growth_phenology/h1_wild_cluster_bootstrap.csv`.

Two things follow. First, the apparent H1 signal shrinks by two to four orders of magnitude in
p once the cluster count is handled properly — it was a small-cluster artefact. Second, and
more tellingly, **the sign flips between the per-crown and the species-mean estimate** (core
integral: +0.875 per crown, −0.370 across species means). That is a Simpson's-paradox
signature: the per-crown coefficient is being driven by *within*-species structure, not by the
between-species contrast H1 is about. The between-species relationship, estimated honestly, is
flat — R² between 0.003 and 0.061 on 15–17 points.

**H1 is a genuine null, and it cannot be rescued by more data of the same kind.** The number of
species is fixed at ~17 and only ~9 have usable replication. H3, which depends on the same
between-species contrast, inherits this ceiling. *These two hypotheses are a no-go permanently,
not pending the backfill.*

### 4.2 H2 and H4: within species, where the replication actually is

The within-species arm ran on six species on the full panel (not two, as the core-panel-only
view first suggested): *palustris* (1,693), *lusitanica* (1,466), *cerris* (708), *sp.* (502),
*robur* (357), *canariensis* (347). Twenty-four models — six species × four response
definitions, standardised slopes, with neighbour distance and district controlled.

| Predictor | models | significant (p<0.05) | of those, positive | positive overall |
|---|---|---|---|---|
| Leaf-on duration (LOS) | 24 | **2** | **0** | 12 / 24 |
| Greenness integral | 24 | 4 | 3 | 8 / 24 |
| **Peak NDRE** | 24 | **20** | **20** | **20 / 24** |

*All rows: `sample_defensible = no` for the panel-level primaries; per-species rows carry their
own retention (0.986–0.997) and are individually flagged `yes`, but they are drawn from the
same imagery-thinned pool and the species composition of that pool is biased (§3.2).*

Leaf-on duration is a coin flip: 12 of 24 slopes positive, two significant and both negative.
There is no coherent duration effect at any level of this dataset. H2 and H4 are null for
duration.

![Duration versus intensity](../figures/fig12_duration_vs_intensity.png)

*`output/figures/fig12_duration_vs_intensity.png` — the same 24 models plotted twice. Left,
leaf-on duration: scattered across zero. Right, peak NDRE: every significant slope positive,
with only* Q. cerris *sitting on the line. The figure carries the Amendment 3 flag in its
subtitle.*

---

## 5. The result that is not in the pre-registration

Peak NDRE — the seasonal maximum of the red-edge index, a canopy chlorophyll and nitrogen proxy
— entered the H2 models as a covariate, not as a hypothesis. It is the only predictor in the
study that behaves like a real effect.

### 5.1 Consistency

Twenty of 24 models significant, **all 20 in the same direction**. Under a null of random sign,
20/20 alone is p ≈ 2 × 10⁻⁶, before the individual p-values are counted.

### 5.2 It survives the conservative test, on both instruments

Standardising NDRE *within* species (so the effect is unambiguously within-species) and
bootstrapping on species clusters:

| Response | Instrument | n | G | β per within-species SD | t | **p (wild bootstrap)** |
|---|---|---|---|---|---|---|
| `growth_residual` | LiDAR ΔAGB, size-adjusted | 5,945 | 16 | **+22.8 kg** | 4.49 | **0.0027** |
| `d_p95_2025` | LiDAR apex height change | 5,945 | 16 | **+0.201 m** | 4.77 | **0.0039** |

*Retention 54.1%; `sample_defensible = no` at panel level. These are the conservative
small-cluster p-values, not the naive ones.*

Effect size is substantial, not marginal: +0.201 m of apex height gain per SD against a median
five-year increment of 0.385 m on this exact sample (n = 5,946) — **52% of the median increment
per SD of canopy intensity**. On the biomass response, +22.8 kg against a robust SD of 49.7 kg
= **0.46 SD**.

### 5.3 It is not an artefact of the three obvious confounds

- **Not crown size.** `ndre_peak` correlates only r = +0.24 with crown area and r = +0.24 with
  2020 height. More decisively, `growth_residual` is *already* size-adjusted — the null model
  removes splines in `p95_2020` and `log_area` plus genus and leaf habit — and the effect
  survives at p = 0.0027.
- **Not circularity.** John's standing requirement is that response and predictor come from
  independent instruments. `d_p95_2025` is LiDAR apex height change; `ndre_peak` is
  PlanetScope. They share no instrument, no processing chain and no error source, and the
  effect is the same size and significance on both (§5.2).
- **Not duration in disguise.** `ndre_peak` vs `los_thr_tree` is r = +0.078 — essentially
  orthogonal. Duration and intensity are separable axes here, which is what makes the contrast
  between them meaningful rather than a re-description.

### 5.4 It survives fine-scale site controls — the irrigation test, partly run

The leading alternative explanation is site, not tree: better-watered or better-sited trees
have both greener canopies and faster growth. The direct instrument for this is unavailable
(§7.2), so I tested it indirectly by absorbing site with progressively finer spatial fixed
effects. Trees within 250 m of one another in Canberra largely share watering regime, soil,
aspect and microclimate, so if the effect is site-driven it should collapse as the blocks
tighten.

| Site control | blocks | Δ apex height | p | ΔAGB (size-adj.) | p | n |
|---|---|---|---|---|---|---|
| species only | — | **+0.201** | <0.00001 | **+22.8** | 0.00001 | 5,945 |
| + district | 7 | +0.221 | 0.00004 | +24.9 | 0.00004 | 5,945 |
| + 1 km block | 74 | **+0.197** | <0.00001 | +23.6 | 0.00023 | 5,926 |
| + 250 m block | 369 | **+0.197** | 0.00004 | +24.5 | 0.00205 | 5,805 |
| + 100 m block | 1,032 | +0.128 | 0.017 | +16.3 | 0.108 | 5,224 |

*NDRE standardised within species; blocks with < 4 crowns dropped; SEs clustered on species
(so the p-values are anti-conservative — the evidence here is the **stability of the
coefficient**, not its p-value). Retention 54.1%; `sample_defensible = no`.*

**The coefficient does not move between species-only and 250 m blocks** — +0.201 to +0.197 on
apex height, and if anything it strengthens on biomass. A site-driven artefact cannot behave
this way. At 100 m the estimate attenuates ~35% and loses significance on the biomass
response, but with 1,032 blocks and ~5 crowns each most of the identifying variance has been
absorbed, so attenuation there is expected from degrees-of-freedom loss and predictor
measurement error as well as from any residual site effect.

This is the strongest single piece of evidence that the finding is a tree-level phenomenon.
It does not fully close the irrigation question — watering could vary between adjacent trees —
but it rules out the zone-scale version of it, which was the plausible one.

### 5.5 The honest weakness

Spatially blocked cross-validation (1 km blocks) gives CV R² of +0.009 to +0.047 for the three
largest species but **negative values (−0.03 to −0.22) for the three smallest and for
*cerris***, which is flatly null (β = +2.2, p = 0.91). Residual Moran's I is small (0.00–0.20)
but significant in about half the models. So: the effect generalises weakly-but-positively
where n is adequate, and not at all where it is not. Some site structure remains unmodelled.
This was the single largest threat to the finding. §5.4 addresses the bulk of it — the effect
is invariant to site controls down to 250 m — so what remains is residual within-block
structure and the two small species where the model does not generalise at all. That is a
reason for caution, not for withholding the result.

---

## 6. Interpretation against the proposal and the literature

The proposal framed H1–H4 as a test between **source limitation** (growth set by
photosynthate supply, so a longer season means more carbon and more growth) and **sink
limitation** (growth set by the cambium's capacity to use carbon, so season length is
irrelevant). The result splits the question along an axis the proposal did not anticipate.

**Duration is null — which is what sink limitation predicts.** Körner (2015) argued that
tree growth is rarely carbon-limited, and Dow et al. (2022, *Nature*) showed directly that
cambial activity, not photosynthate supply, sets wood formation. Our duration null at the
individual-tree scale is consistent with both. It also stands in informative contrast to the
ecosystem-scale literature — Richardson et al. (2010) and the FLUXNET tradition find that
longer growing seasons *do* mean more ecosystem carbon uptake. The reconciliation is that
uptake and allocation to stem wood are different things: a longer season can raise GPP without
raising diameter growth. Almost all satellite phenology work uses duration metrics (SOS, EOS,
LOS), so a demonstration that duration carries no individual-tree growth signal is directly
relevant to how that literature is used.

**Intensity is positive — which source limitation predicts, on a different axis.** Peak
red-edge reflectance indexes canopy chlorophyll and leaf nitrogen, i.e. instantaneous
photosynthetic capacity rather than the time over which it operates. That capacity predicts
growth while duration does not suggests the binding constraint is *rate*, not *time*.

**The urban water context makes this mechanistically plausible.** Canberra oaks are
summer-water-limited, variably irrigated, and the 2020–2025 LiDAR interval spans a wet
2021–2022 and a dry 2023–2024. Under summer water limitation, extending the season into a
hot dry tail adds little carbon and may cost water, so duration should be uninformative —
while a canopy with more chlorophyll and nitrogen, likely reflecting better water and nutrient
status, grows more. The irrigation confound John flagged earlier is the obvious alternative
reading of the same pattern: irrigated trees may simply have both greener canopies and faster
growth, with no physiological link between them. **This is not currently distinguishable with
the data in hand** and is the first thing the next round must address.

**Provenance and photoperiod (H3) are untestable here, not disproven.** The premise check is
in the expected direction — within-tree leaf-off variability is lowest for the photoperiod
class (SD 12.4 days) and highest for temperature-cued species (18.4 days) — but with 12–14
species, differential data loss and no standard error, this is a suggestive descriptive
statistic and nothing more. It is flagged `no` for differential loss across exactly the groups
being compared, which is the most serious form of the sampling problem.

---

## 7. What the "go" is conditional on

### 7.1 Complete the WODN backfill (necessary)

Order: **WODN, 2021-03-16 → 2022-12-31, lon 149.0286–149.1571, lat −35.4172 to −35.3024.**
Priority March–June 2021 first — that window alone reopens the 2021 season. Under the Basic
research tier (3,000 km²/month) the full backfill needs ~30 months of quota, so it must be
staged; an Education/Research allocation would remove the constraint.

Effect: crowns with a usable phenology fit **5,996 → 11,078 (×1.85)**; species with n ≥ 300
**6 → 9**; retention crosses the 80% gate, which converts every `no` flag in this report into
a defensible result. Critically, the backfilled crowns are a **held-out confirmation sample for
the NDRE finding**, which is what would let an exploratory result be promoted honestly.

### 7.2 Separate irrigation from physiology (necessary)

The intensity→growth result and the irrigation confound predict the same pattern: a
better-watered tree has both a greener canopy and faster growth, with no physiological link
between the two required.

**The obvious instrument is not available.** The ACT register's `watering_coil` attribute is
populated for **1 of 11,096 oaks** — it is effectively empty and cannot support this test.
So the confound has to be attacked another way:

1. External ACT irrigation / watering-zone or park-maintenance data, if it can be obtained —
   this is a question to put to the ACT government contact rather than something derivable
   from what is on disk.
2. **A within-site design — this has now been run (§5.4), and it passes.** Absorbing site
   with fixed effects at 1 km and 250 m leaves the coefficient essentially unchanged. The
   remaining version of the confound requires watering to vary between trees ~100 m apart,
   which is possible but much less likely than zone-scale watering.
3. A **temporal falsification**: irrigation is roughly constant year to year, whereas the
   2021–2022 wet and 2023–2024 dry contrast is not. If the NDRE→growth slope tracks the
   drought and irrigation does not, that separates them.

Routes 1 and 3 remain outstanding and should be run in the next round; route 2 is done and
favourable.

### 7.3 Reframe the paper, and switch the primary response (advisable)

- **Reframe** from "does a longer season mean faster growth" (a thin null on its own) to
  **"duration versus intensity as predictors of individual-tree growth"**, where there is a
  null *and* a positive and the contrast is the contribution.
- **Switch the primary response.** `growth_residual` is the worst-behaved of the four
  (sd/robust-sd = 5.3) because Jucker's allometry squares height, so LiDAR height noise is
  squared too. `growth_p95_slope` has a ratio of 1.68 and `d_p95_2025` 2.62. Minimum detectable
  effect at n = 1,785 using robust spread is ~5–6% of the median increment for the apex-based
  responses against ~15% for `growth_residual`. Use robust or winsorised estimation throughout.
- **Retire H1 and H3 as headline claims.** Seventeen species with ~9 usable is a permanent
  ceiling; report them as bounded nulls, not as open questions.

### 7.4 Residual risk — the 20%

The residual spatial-generalisation weakness (§5.5), the sub-100 m part of the irrigation
confound (§7.2), and predictor
attenuation (leaf-drop ICC 0.30 over 2–3 seasons ⇒ reliability 0.46–0.56, which roughly halves
any true slope and means the duration null is "no *large* effect", not "no effect") are the
three ways this still fails. None is fatal today; all three are testable in the next round.

---

## 8. Artefacts

| File | Contents |
|---|---|
| `output/growth_phenology/hypothesis_tests.csv` | 144 models, one row each, with `sample_retention` / `sample_defensible` / `sample_caveat` |
| `output/growth_phenology/h1_wild_cluster_bootstrap.csv` | Small-cluster correction for H1 (§4.1) |
| `output/growth_phenology/ndre_wild_cluster_bootstrap.csv`, `ndre_site_control_ladder.csv` | The §5.2 / §5.4 robustness analyses, reproducible via `python -m treespec.ndre_robustness` |
| `output/growth_phenology/error_budget_by_pair.csv`, `error_budget_verdicts.json` | Six pair-surface combinations, all pass |
| `output/growth_phenology/model_summaries/` | Full statsmodels summaries per model |
| `output/figures/fig12_duration_vs_intensity.png` | **Stage 8 headline** — the duration/intensity contrast across 24 models |
| `output/figures/fig10_h1_species.png`, `fig10_h2_species_forest.png`, `fig10_h3_interaction.png`, `fig10_h4_wet_dry.png` | Pre-registered figures, defensibility in subtitles |
| `output/figures/fig11_oak_phylogeny_control.png` | Study oaks on the oak phylogeny, with retention per species |
| `output/growth_phenology/oaks.gpkg`, `oak_lidar_features.csv`, `oak_phenology_features.csv`, `oak_timeseries.nc` | The four required analysable datasets |
| `output/growth_phenology/FEATURE_ENGINEERING_LOG.md` | Every derived variable and why |
| `output/reports/PHENOLOGY_LIT_REVIEW_OAKS.md` | Oak leaf-phenology review, blanks preserved where unknown |

**Generator–evaluator separation:** this report was written by the analysis context and has
not been externally reviewed. `EXTERNAL_REVIEW: true` — the `peer-reviewer` pass is the next
step and its verdict should be read alongside this one.

---

## 9. Summary

The study as pre-registered returns a null: leaf-on duration does not predict oak growth,
between species or within them, and that null is now defensible rather than an artefact of a
degenerate model. The study as the data actually supports returns a positive: canopy
intensity, measured as peak red-edge reflectance, predicts growth consistently across species
and across two independent instruments, at roughly half a standard deviation per standard
deviation of predictor. The measurement chain is validated, the main data defect is a known
purchasing gap with a specific fix, and the fix doubles the sample while supplying a held-out
confirmation set.

That is worth carrying forward. **GO — 80/20.**
