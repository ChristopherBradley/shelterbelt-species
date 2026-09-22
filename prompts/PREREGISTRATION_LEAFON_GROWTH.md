# Pre-registration — leaf-on season and structural growth in Canberra oaks (Prompt 4)

**Frozen 2026-09-22 before any growth increment, allometric value or phenology parameter was
computed for this study.** Written under `prompts/prompt4_RUNBOOK.md` §2. Nothing above the
appendix is edited after this commit; amendments go in the dated appendix with their reason.

Facts already known when this was written, and therefore *not* outcomes of this study:
the Stage A 2020→2025 error budget (σ 0.089 m), the 2020→2025 apex-growth distribution and its
flatness across starting height and crown area, the per-species leaf-drop dates, and the
per-tile 2015 leaf-state classification. No 2015 height, no three-epoch slope, no allometric
biomass, no double-logistic parameter and no test statistic existed at the time of freezing.

---

## 1. Unit of analysis

The individual crown, using the fixed ACTGOV 2020 single-species polygon in all three LiDAR
epochs (2015, 2020, 2025). Crowns are never re-segmented.

## 2. Population and panels

**Full panel:** all 11,096 *Quercus* crowns in the ACTGOV 2020 singles layer.

**Core panel:** crowns with `agree == True`, `n_stem == 1`, `area_m2 ≥ 150`, `knn_d_med ≥ 36 m`,
≥ 500 canopy returns (≥ 2 m) in **each** of the three epochs after density matching, ≥ 10 m
from any tile edge in every epoch, and no overlap with another crown polygon.
`tier`, `watering_coil`, `district` are covariates, never filters.

Results are always reported for both panels side by side.

## 3. Responses — LiDAR only

No response derives from any PlanetScope quantity.

| Symbol | Definition |
|---|---|
| Δp95 | change in 95th-percentile normalised height inside the polygon, density-matched clouds |
| Δvol | change in crown volume from the 0.5 m CHM inside the polygon |
| ΔAGB_J | change in above-ground biomass from the Jucker et al. 2017 remote-sensing allometry, AGB = a·(H·CD)^b with the published pan-tropical/temperate angiosperm coefficients, H = p95, CD = 2·√(area/π) |
| ΔAGB_M | change in AGB from the McPherson et al. 2016 urban *Quercus* group equation (DBH from height and crown diameter, then biomass) |
| slope_X | least-squares slope of X through the three epochs (t = 2015.7, 2020.3, 2025.1), with SE and R² |
| **growth_residual** | **PRIMARY.** ΔAGB_J over 2020→2025 minus the null-model expectation (§4) |
| growth_efficiency | ΔAGB_J (2020→2025) / area_m2 |

The 2020→2025 interval is primary because both seasons are known. The 2015 interval is used
only where the tile's leaf state permits (§6).

## 4. Expected-growth null model

Fitted once, on **stable** crowns (Stage A class) of **all genera** on oak-bearing tiles:

`ΔAGB_J ~ s(p95_2020) + s(log area_m2) + genus + leaf_habit` (thin-plate splines, k = 5)

Expected growth is the prediction for each oak; `growth_residual = observed − expected`. The
null model absorbs size and taxon; phenology predictors are then tested against what a crown of
that size and kind would be expected to add.

## 5. Error-budget gates

Measured on ground/pavement returns (class 2; buildings are unclassified in 2015) after
identical processing and pulse-thinning of every epoch to the 2015 realised density.
`bias` = median apparent Δ, `σ` = 1.4826 × MAD.

| Pair | Pass | Qualified | Fail (stop) |
|---|---|---|---|
| 2020↔2025 | \|bias\| < 0.15, σ < 0.25 m | < 0.40, < 0.50 | σ ≥ 0.50 |
| 2015↔2020 | same rule, **derived here** — GA's 0.3 m vertical spec for 2015 means Qualified is expected | | |
| 2015↔2025 | same | | |

A Fail on 2020↔2025 stops the study. A Fail on a 2015 pair removes that pair from delivery but
does not stop the 2020→2025 arm.

## 6. 2015 leaf state (already inferred; rule restated so it cannot drift)

Per-tile class from `act2015_leafstate_by_tile.csv`: *r* = deciduous/evergreen canopy cover
ratio. *r* < 0.80 → leaf-off; *r* ≥ 1.00 → leaf-on; else autumn if early droppers sit ≥ 0.08
below late droppers, else unresolved. Deciduous-oak increments involving 2015 are **delivered
with the class attached** and are **excluded from every validation statistic and every Stage 7
model unless the tile is leaf-on or autumn-dated**. Canopy-density metrics from 2015 are never
compared across leaf habits.

## 7. Phenology and physiology predictors — PlanetScope only

Fitted per crown per season on **crown-minus-ring** series; season year 1 Jul → 30 Jun, labelled
by the January; day-of-season from 1 Jul.

- Model: double logistic (Beck et al. 2006 form), fitted by bounded least squares; ≥ 25 clear
  observations per season with both limbs sampled; bootstrap (200) for SEs.
- Primary index NDVI_cmr; sensitivity index kNDVI_cmr.
- Transitions: 50%-amplitude threshold (**primary**) and curvature-change-rate (secondary).
- `los = eos − sos`. `greenness_integral_fit` = ∫(fitted − baseline) over the season;
  `greenness_integral_raw` = trapezoid over observations. `gpp_proxy_lue` = Σ ε·fAPAR(NDVI)·PAR
  with ε fixed and PAR from a daily climatology.
- Per-tree predictors for Stage 7 = means over seasons **2021, 2022, 2023** after removing a
  season fixed effect (the between-season shift is ≈ 16 days and is not between-tree variation).
- Stability: `los_sd`, `sos_sd`, `eos_sd` across those three seasons.

## 8. Stage 7 — pre-registered tests

α = 0.05 for the **one primary test per hypothesis**; everything else is reported as effect
sizes with 95% CIs and is not a significance claim. Individual crowns are the rows in every
model. Core panel primary; Full panel alongside.

| | Primary model | Primary term | Pre-listed secondaries |
|---|---|---|---|
| **H1** | `growth_residual ~ los_species_mean + (1 \| species)` | slope on species-mean LOS; **df = n species** | replace LOS by `greenness_integral_fit`; species-means OLS as cross-check only |
| **H2** | pooled `growth_residual ~ los + watering + knn_d_med + district + (los \| species)` | fixed slope on LOS | per-species models (n ≥ 300): `growth_residual ~ los + greenness_integral_fit + ndre_peak + watering + knn_d_med + district`; block-1 km CV R²; leave-district-out R² |
| **H3** | `growth_residual ~ los × phenology_control + (1 \| species)` | LOS × control interaction | premise check `los_sd ~ phenology_control + (1 \| species)`; interaction with `los_sd` in place of `phenology_control` |
| **H4** | within species: `growth_residual ~ Δlos + Δintegral + watering + knn_d_med + district`, Δ = season 2023 − mean(2021, 2022) | slope on Δlos | interval contrast `d_agb_1520` vs `d_agb_2025` by species with `leafstate_2015` covariate, leaf-on/autumn tiles only |

**Sensitivity arms (pre-listed, all reported):** *lusitanica* merged into *canariensis*; kNDVI for
NDVI; curvature for threshold transitions; raw for fitted integral; McPherson for Jucker
allometry; Full for Core. **Spatial diagnostic:** Moran's I on every model's residuals; if
p < 0.05, refit with a district random intercept and report both.

**Not permitted:** any predictor, filter, response transform or model not listed here as a
primary or secondary claim. Exploratory analyses may be run but are labelled exploratory in
every table and figure and never promoted.

## 9. Predictions written down

| Outcome | Reading |
|---|---|
| H2 slope > 0 in both control groups (H3 interaction ≈ 0) | source limitation at the individual scale |
| H2 slope > 0 only in temperature-controlled species | growth tracks microsite, not season length |
| H2 slope > 0 only in photoperiod-controlled species | season length per se drives growth |
| H2 slope ≈ 0 everywhere with passed gates | sink limitation; lengthening is carbon-neutral for wood |
| slope on integral but not on LOS | intensity matters, duration does not |
| H4 Δlos slope > 0 | drought-season loss translates to growth loss |

## 10. What stops the study

2020↔2025 error-budget Fail; phenology convergence < 80% on the core panel in 2021–2023; any
dataset short of its acceptance count; projected spend > 1 KSU; any result that would require a
filter chosen after seeing an outcome.

---

## Appendix — amendments

### Amendment 1 — 2026-09-22, at pre-flight, before any Stage 1–8 value was computed

Approved by John ("P3 a, yes on p4/5 amendment"). All three are coverage- or variance-driven;
no growth, allometric, phenology or test value existed when they were made.

**A1.1 — PlanetScope coverage rule (P3).** The frozen rule required ≥ 25 clear scenes in *each*
of seasons 2021, 2022, 2023; 57.1% of oaks met it, because no imagery order covered Woden
Valley, Weston Creek or Tuggeranong (and 36% of Canberra Central) between July 2021 and June
2022. Amended to **≥ 25 clear scenes in any two of the three seasons** (98.3% of oaks pass).
Consequences, stated now: per-tree phenology predictors are means over the seasons a tree has
(two for 41% of oaks); `los_sd`/`sos_sd`/`eos_sd` are computed from two seasons for those trees
and carry `n_seasons`; the H4 wet→dry contrast uses Δ = 2023 − mean(available wet seasons),
i.e. 2023 − 2021 where 2022 is absent, with `n_seasons` as a covariate. Season 2022 is still
used wherever present. The season fixed effect in §7 is unchanged.

**A1.2 — 2015 leaf state (P4).** 7 of 62 oak-bearing 2 km cells (59 oaks, 0.53%) hold too few
deciduous or evergreen crowns for the inference. They are assigned the conservative class
**unresolved** with confidence *low (uninferred)*, which under §6 flags their 2015 increments
out of every validation statistic and Stage 7 model. No rule threshold changes.

**A1.3 — watering coil (P5).** The join succeeded for every oak crown, but 1 crown in 11,096
has a coil: coils are installed to establish young street trees, and every crown here is
mature. The covariate has no variance and is **removed from all §8 models**. `tree_grate` and
`maintained_by` are carried in `oaks.gpkg` as descriptive fields only; neither enters a model
unless a later dated amendment says so.

### Amendment 2 — 2026-09-22, before any Stage 7 model was fitted

Raised by John: "Each day that a tree has photosynthetic leaves is not necessarily equal in terms
of conversion of CO2 to carbon. Longer days versus shorter days... It could potentially wash out
the signal because the early/late days will be less important to total growth." No hypothesis test
had been run when this was made; Stage 4 was still computing and `hypothesis_tests.csv` did not
exist.

**What is added.** One new **secondary** predictor, `los_par_weighted` — season length in
*equivalent peak days*, the sum of daily photosynthetically active radiation while the crown is in
leaf, divided by peak daily PAR. It is a deterministic function of the already-fitted transition
dates (no refit), on the same PAR climatology already used by `gpp_proxy_lue`. Also
`par_per_leafon_day` (its ratio to raw LOS) and `los_par_weighted_sd`.

**`los_thr` remains the PRIMARY predictor for H1–H4.** Nothing about the primary tests changes.

**Why it is justified on mechanism, before any outcome.** At 35.3 S daily PAR spans **2.89×**
between solstices (daylength 9.6–14.4 h), and the two shoulders of the oak season are **not
symmetric**: at the median green-up (DOS 98, 7 Oct) a marginal day is worth **77%** of a solstice
day, but at the median leaf-off (DOS 319, 16 May) only **42%**. Ten extra days at leaf-off buy 4.0
equivalent peak days; ten at green-up buy 7.4. Because this project's between-species phenological
variation sits overwhelmingly in the **autumn** limb (leaf-drop dates spread DOY 114–163),
unweighted leaf-on length systematically over-credits the cheapest days of the year.

**On John's concern that this washes out the signal.** Simulated at realistic transition-date
spreads, radiation weighting compresses relative between-tree variation by about a quarter
(CV 0.064 → 0.048 at SOS/EOS sd = 10 d) and the two measures correlate at r = 0.96. So the effect
is a mild rescaling, not a destroyed signal — but the concern is directionally right and is the
reason this enters as a secondary rather than replacing the primary. More importantly, the
comparison is **itself diagnostic**: if growth tracks radiation-weighted season better than raw
days, that is evidence the relationship runs through carbon supply; if raw days predict better,
the season-length effect is not operating through assimilate. Both are reportable.

**Declared limitation, recorded now rather than discovered later.** This weights by light alone.
Canberra's highest-PAR days are also its driest and highest-VPD, and this project has already
measured a summer NDVI depression in eucalypts, so a purely radiative weighting will *over*-credit
mid-summer wherever trees are stomatally limited. A water-limitation weighting would need VPD or
soil-moisture data that is not on disk, and is not invented here. The per-tree `summer_dip_depth`
feature measures the phenomenon empirically and is available as a covariate. `gpp_proxy_lue`
partially addresses it through fAPAR but holds light-use efficiency constant, which assumes no
stomatal downregulation.

**Where it appears.** A pre-listed secondary in H1 (species-mean radiation-weighted season
alongside raw LOS and the greenness integral) and as a named sensitivity arm for H2. Together the
three form a ladder of increasing mechanistic weighting: raw days → radiation-weighted days →
fAPAR × radiation.

### Amendment 3 — 2026-09-22, before any Stage 7 model was fitted

**Decision by John**, after being shown that the WODN imagery gap leaves 54.5% of oaks and
63.7% of the core panel with a usable phenology fit, against the §10 stop condition of 80%
convergence on the core panel:

> "I agree going with 4 [run now as provisional, re-run when the backfill lands], but make sure
> to flag the tests that can't be defended with the sample every time they are shown in outputs.
> We should be able to supplement the planetscope data next week. I think we'll get enough from
> this analysis to test whether this project is worth carrying through to publication."

**What changes.**

1. **The §10 stop condition is suspended for this pass only.** Stage 7 proceeds on the available
   sample. The convergence figure is not waved away: it is reported as the headline constraint of
   the run and reproduced in every results artefact.
2. **The purpose of this pass is re-scoped.** It is a **feasibility assessment** — does the signal
   exist, is the design sound, is the study worth carrying to publication — **not** the analysis
   the paper would report. No result from this pass may be published without a re-run on the
   backfilled imagery.
3. **Mandatory per-row defensibility labelling.** Every row of `hypothesis_tests.csv` carries
   `n_eligible`, `sample_retention`, `sample_defensible` ∈ {yes, qualified, no} and
   `sample_caveat` giving the reason. Every figure repeats it in its subtitle. Every line of the
   Stage 8 report that quotes an estimate repeats it. The rule is mechanical, not editorial:

   - **no** — retention < 0.50, **or** any group being compared has retention < 0.40, **or** the
     loss is differential across the groups the model contrasts;
   - **qualified** — retention < 0.80;
   - **yes** — otherwise.

4. **H3 is declared undefensible in advance on this sample.** The loss is not random: it removes
   75% of *Q. macrocarpa* and 65% of *Q. borealis* — the photoperiod and photoperiod-leaning arms —
   while leaving *Q. cerris* at 83% and *Q. lobata* at 95%. The surviving contrast is ~371 crowns
   across 4 photoperiod species against ~2,937 across 4 temperature species. The interaction is
   still fitted and reported, marked `no`, because withholding it is its own distortion.

**Nothing else moves.** No threshold, panel definition, response, predictor or model form is
altered, and the primary predictor remains `los_thr`. When the WODN imagery arrives the whole
pipeline re-runs unchanged and the flags recompute from the new retention.
