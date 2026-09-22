# Does a longer canopy season buy growth? Testing source- versus sink-limitation in a common garden of 11,000 oaks

*Scientific proposal — draft for John Burley's review, 2026-09-22. Companion runbook:
`prompts/prompt4_RUNBOOK.md`.*

---

## Summary

Vegetation and carbon-cycle models assume that a longer growing season means more carbon
assimilated and therefore more growth. The best individual-tree evidence disagrees: warmer
springs advance leaf-out without adding wood, which implies that tree growth is limited by
the capacity to build tissue — sink limitation — rather than by the supply of assimilate.
The disagreement matters because it decides whether the phenological lengthening now
observed worldwide is a carbon gain or a carbon-neutral shift in timing.

We propose to test this at a scale and in a setting that has not been available before.
Canberra holds more than 11,000 mapped, species-labelled oak crowns of fourteen species from
four continents, growing under one climate — an inadvertent provenance trial of the genus.
Every crown has a ~daily PlanetScope reflectance series from 2020 to 2024 and three airborne
LiDAR surveys (2015, 2020, 2025) from which structural growth can be measured directly. We
will ask whether individuals and species with a longer leaf-on season, or stronger in-season
signals of canopy activity, grow faster; whether that relationship differs between species
whose senescence is fixed by photoperiod and those in which it is plastic to temperature;
and whether trees that held their season through the 2023–24 drought grew more than those
that did not. Growth is measured by LiDAR only and phenology by PlanetScope only, so the
test is not circular.

## 1. Background and rationale

### 1.1 The source–sink question

Warming has lengthened the temperate growing season by one to two weeks over recent decades
(Richardson et al. 2013), and ecosystem-scale flux studies report that spring advance has
increased net carbon uptake (Keenan et al. 2014). Dynamic vegetation models encode this
directly: a longer canopy season means more gross primary production means more biomass.
This is the source-limitation view — growth is set by how much carbon the canopy captures.

The tree-level evidence points the other way. Körner (2015) argued that in most
circumstances growth is limited not by assimilate supply but by the sink — by meristem
activity, cell division and wall-building, which respond to temperature, water and
nutrients on their own schedule and are largely indifferent to how much sugar is available.
Dow et al. (2022) then showed, from dendrometer records across temperate deciduous forests,
that warmer springs advanced leaf-out but did not increase annual wood increment: the
season started earlier and the trees grew the same. If that generalises, the phenological
lengthening that models count as a carbon gain is not one, at least in wood.

The two views make opposite predictions about a simple quantity: the relationship between
an individual tree's leaf-on duration and its structural growth. Under source limitation it
is positive. Under sink limitation it is flat, or the season length tracks something else
entirely.

### 1.2 Why individuals, and why a common garden

Existing tests rest on tree cores or dendrometer bands at a handful of sites with a few
dozen trees each, in natural forests where phenology, growth and site quality covary. A
tree on a good site is greener for longer *and* grows faster; the correlation is real and
says nothing about whether the season length is doing the work.

Two features of the Canberra system cut that knot. First, **scale**: thousands of
individually mapped crowns within single species, so the within-species relationship —
where individual replication actually buys statistical power — can be estimated rather
than assumed. Second, **the common garden**: species from continental North America,
oceanic Europe, the Mediterranean and East Asia are growing side by side under one
climate, on comparable urban substrates. Between-species differences in phenology and
growth here are provenance and genotype, not climate. Natural forests cannot offer that
separation, and deliberate provenance trials rarely reach this scale or age.

### 1.3 Photoperiod versus temperature — a mechanism, not a correlation

Autumn senescence in temperate trees is controlled jointly by photoperiod and by
temperature, and the balance is a property of provenance (Way & Montgomery 2015).
Species from continental, short-season climates senesce on a near-fixed photoperiod cue —
the aspen work of Fracheboud et al. (2009) is the clean demonstration — because a tree
that waits for cold in a climate where cold arrives suddenly is killed by the first frost.
Species from mild oceanic or Mediterranean climates can afford to track temperature and
senesce late and plastically.

This project has already measured the signature in Canberra. Per-crown leaf-drop dates
for the oaks order by provenance climate, not by latitude and not cleanly by taxonomic
section: the continental North American white oaks *Q. macrocarpa* and *Q. bicolor* drop
first (year-adjusted DOY 118 and 126), the North American red oaks next (139–149), and
the Mediterranean and Atlantic white oaks *Q. robur*, *Q. lusitanica* and *Q. canariensis*
last (155–163). Within-tree repeatability of leaf-drop date across years is modest (ICC
0.30), but between-tree differences within a species are real (SD ≈ 9 days).

That gives the study a mechanism to test. In photoperiod-controlled species, among-
individual variation in leaf-on duration is largely heritable — set by provenance genotype
— so any growth relationship is a genotype effect. In temperature-controlled species the
variation is plastic and tracks microsite. If a longer season buys growth only in the
plastic group, growth is tracking site quality. If it buys growth in the photoperiod
group, the season itself is doing the work.

### 1.4 Structural growth from repeat LiDAR

Radial increment measures one stem cross-section. Height and crown-volume increment from
repeat LiDAR integrate the whole tree's allocation above ground, and allometric conversion
(Jucker et al. 2017; McPherson et al. 2016) puts them in carbon units. The project has
established that this works here: between the 2020 and 2025 surveys the stable-surface
noise floor is 0.089 m, the median oak gained 0.46 m of apex height, and absolute apex
increment is flat across starting height from 8 to 25 m (so mature trees are not simply
"growing slowly"). A third survey, 2015, gives a ten-year baseline and a per-tree slope
with an error estimate.

## 2. Hypotheses and predictions

**H1 — between species.** Oak species with a longer leaf-on season in Canberra have a
higher structural growth rate.
*Source-limited prediction:* positive slope of species growth on species leaf-on duration.
*Sink-limited prediction:* no slope; species growth ordered by provenance growth strategy
(fast *Casuarina*-like colonists vs slow *Cedrus*-like conservatives) irrespective of season.
*Degrees of freedom:* about ten species. Tested as a mixed model on individual crowns with
species as a random intercept; the aggregated species-means version is reported only as a
cross-check.

**H2 — within species.** Among individuals of one species, those with a longer leaf-on
season, a larger seasonal greenness integral, or a higher in-season chlorophyll signal grow
faster.
*Source-limited prediction:* positive within-species slopes, largest for the greenness
integral (the closest proxy for seasonal assimilate).
*Sink-limited prediction:* slopes indistinguishable from zero once site covariates
(irrigation, isolation, district) are controlled.
Eight species have 330–4,000 crowns; this is where the power is.

**H3 — mechanism.** The H2 slope differs between photoperiod-controlled species
(*macrocarpa*, *bicolor*; red oaks intermediate) and temperature-controlled species
(*canariensis*, *lusitanica*, *robur*, *cerris*).
*Prediction if season length causes growth:* positive slope in the photoperiod group, where
variation is genetic.
*Prediction if growth tracks site:* slope only in the temperature group, where variation is
plastic. Within-tree year-to-year variability of leaf-on duration is the empirical check
that the groups really differ in plasticity.

**H4 — between years.** Seasons 2021 and 2022 were La Niña wet; 2023 and 2024 El Niño dry.
Trees whose leaf-on season and greenness integral held up through the dry seasons grew more
over 2020–2025 than trees whose season contracted.
*Source-limited prediction:* drought-induced season loss translates into growth loss.
*Sink-limited prediction:* drought reduces growth through direct effects on the sink
(turgor, meristem activity) independently of how much the canopy season shortened.
The 2015→2020 interval (spanning the 2017–19 drought and the 2019–20 Black Summer) and the
2020→2025 interval (wet then dry) are compared as two climate periods.

## 3. Study system and data

**Trees.** 11,096 *Quercus* crowns from the ACT Government's 2020 mature-tree layer, each a
single-species polygon with a register label; 2,774 in a pre-registered high-quality panel
(single-stem, isolated, register-agreeing, ≥ 150 m²). Fourteen species; eight with ≥ 330
crowns. Section, provenance and phenology-control class are assigned from the literature and
carried as priors, flagged as such.

**Structure.** Three airborne LiDAR surveys covering every crown: 2015 (14 pts/m² measured,
flown 21 May 2015 – 5 April 2016), 2020 (19 pts/m², 13 April – 6 May), 2025 (42 pts/m²,
17–21 February). All processed identically inside fixed 2020 polygons and pulse-thinned to
the 2015 density.

**Canopy.** PlanetScope 8-band surface reflectance, one value per crown per clear scene,
2020–2025, with a 2-pixel background ring. Three seasons (2021, 2022, 2023) have full autumn
coverage; 2020 and 2024 are partial and are carried with a flag.

**Context.** ACT tree-asset records including the presence of a watering coil; district;
label-provenance tier.

## 4. Approach

**Growth (response, LiDAR only).** Apex increment, crown-volume increment, and allometric
above-ground-biomass increment (Jucker et al. 2017 height × crown diameter, and McPherson et
al. 2016 urban equations, reported with their spread), each as a three-epoch least-squares
slope with a standard error. An expected-growth null model — increment as a smooth function
of starting height, crown area, species and interval, fitted across all crowns — yields a
growth residual that is the primary response, and growth efficiency (biomass increment per
unit crown area; Waring 1983) is the vigour metric. Crown area is a size term on the response
side; it is never a predictor.

**Phenology and physiology (predictors, PlanetScope only).** Double-logistic fits per crown
per season (Beck et al. 2006; Zhang et al. 2003) to **crown-minus-ring** NDVI — the ring
subtraction removes the ground the tree was planted in, which this project has shown
otherwise dominates crown reflectance — with transitions by 50%-amplitude threshold (White
et al. 1997, 2009) and curvature change, and kNDVI as a saturation-robust check. Features:
start, end and length of season, peak date, amplitude, greenness integral (fitted and raw),
a light-use-efficiency GPP proxy, red-edge chlorophyll indices, a senescence index, and
within-tree year-to-year variability. Season year runs 1 July to 30 June so the Southern
Hemisphere growing season is contiguous.

**Design.** Individual crowns are the unit of replication throughout. Species-level
predictors are tested in mixed models with species random intercepts and reported with
species-many degrees of freedom. Spatial blocking (1 km) and leave-district-out folds guard
against the planting-scheme shortcut that this project has shown can outperform imagery
within *Eucalyptus*. Irrigation, isolation, district and label tier are covariates.
Sensitivity arms: *Q. lusitanica* merged with *Q. canariensis* (the label is probably nursery
misnaming); core panel versus full; NDVI versus kNDVI; threshold versus curvature transitions.

## 5. Significance

For **carbon-cycle science**, the study asks the source–sink question with a design that
removes site climate and multiplies the sample by two orders of magnitude over anything
core-based. A null result in a common garden of this size would be strong evidence that
phenological lengthening is not a carbon gain in mature trees; a positive result confined to
the photoperiod-controlled species would be the first individual-scale demonstration that
season length per se, rather than the site quality that co-varies with it, drives increment.

For **allocation**, measuring height, crown volume and biomass separately asks not only
whether extra assimilate arrives but where it goes. Mid-canopy densification already rises
with crown size in these data while apex increment does not; the season-length test can be
run on each component.

For **modelling**, growth models parameterise phenology at the species or functional-type
level and treat individual variation as noise. This project has documented that the
variation is large. Either it predicts growth — and models are discarding signal — or it
does not, and treating it as noise is correct. Both outcomes change how phenology should
enter models.

For **urban forestry and provenance choice**, the same analysis identifies which provenances
hold their canopy through drought and which convert season to growth, in a city that is
actively choosing what to plant for a warmer climate.

## 6. Anticipated results and their interpretation

| Outcome | Reading |
|---|---|
| Positive slope within species, in both control groups | Season length drives growth; source limitation at the individual scale; models are right in direction. |
| Positive slope only in temperature-controlled species | Growth tracks microsite quality that also lengthens the season; no causal role for season length. |
| Positive slope only in photoperiod-controlled species | Season length itself drives growth, since variation there is genetic; the strongest possible support for source limitation. |
| No slope anywhere, with well-measured growth and phenology | Sink limitation; phenological lengthening is carbon-neutral for wood in mature oaks. |
| Slope on the greenness integral but not on season length | Intensity of canopy activity matters, duration does not — a nuance neither camp emphasises. |
| Drought-season loss predicts growth loss (H4) | Source pathway operates under stress even if not under normal conditions. |

## 7. Discussion: limitations, alternative explanations, what would falsify

**The 2015 survey has no single season — and we have now mapped which season each tile
got.** Flown over eleven months from 21 May 2015, it caught different tiles in different
leaf states, and the files do not record which. We inferred each tile's state from the point
cloud itself — deciduous canopy return fraction relative to evergreens in the same tile —
calibrated on the 2020 (autumn, 1.03) and 2025 (leaf-on, 1.09) surveys whose seasons are
known. Across the 76 oak-bearing tiles the ratio spreads three times as widely as a
single-season survey does, is spatially coherent (the northern block, flown later, is in
full winter leaf-off), and a eucalypt-only control sits at 0.995, so the signal is leaf
state and not an instrument artefact. Where a tile holds enough of both early-dropping (*Q.
macrocarpa*, *Q. bicolor*) and late-dropping (*Q. canariensis*, *Q. robur*) crowns to
compare — eleven tiles — the early droppers are 20 points more transparent than the late
ones in 82% of them, the signature of late autumn and consistent with a survey that began on
21 May. Across all 76 tiles the classification is: 8 leaf-off (winter, the northern block),
10 leaf-on, 9 dated to autumn by the species contrast, and **49 unresolved** — tiles in the
0.80–1.00 band that lack enough of both dropper groups to be dated by species. Those 49 are
carried as *partial leaf-off, season unresolved*, which is the honest label: their ratio sits
below the autumn-2020 reference, so they are probably late autumn too, but the data cannot
say so tile by tile. Each 2015 increment carries its
tile's leaf-state class; deciduous increments on leaf-off or unresolved tiles are flagged
and excluded from validation, and the 2020→2025 interval, whose seasons are known, stands
on its own.

**Growth is noisy per crown.** The instrument floor is 0.089 m but the per-crown residual is
1.47 m; a single crown's increment is not its growth. Population statistics are robust;
individual inference is not, and the mixed-model design is built for that.

**The flight-season artefact is real.** Deciduous crowns partly bare in April 2020 appear to
grow more by February 2025; this project measured the effect (+0.0103 m per day of leaf-drop
lead, p = 0.0018 on the amended test, null on the narrower pre-registered one). It is carried
as a covariate; canopy-density metrics are not compared across leaf habits.

**Age is unknown.** Planting dates are not in the register; starting height and crown area are
the only size proxies. The finding that absolute increment is flat across 8–25 m limits, but
does not remove, this concern.

**Labels are imperfect.** Register species are not all botanist-verified; *Q. lusitanica* is
probably *Q. canariensis*-type stock. Label-provenance tier is a covariate and a merged-taxon
sensitivity arm is run.

**Coordinates predict identity.** Within *Eucalyptus*, planting location predicts species
better than imagery does; within-oak species structure will be similar. All within-species
tests use spatial blocking and district transfer, or they are measuring the planting plan.

**Alternative explanations for a positive slope** — irrigation, soil, and street-versus-park
context lengthen the season and raise growth together. The watering-coil record, isolation
metric and district covariate address the measurable parts; the photoperiod/temperature
contrast (H3) is the design feature that separates genetic season length from site.

**What would falsify the exercise.** An error budget on the 2015 pairs that swallows
ten-year growth; phenology fits that fail to converge for the core panel; or a greenness
integral that is degenerate with season length, leaving nothing to separate intensity from
duration.

**Future directions.** Field validation of predicted species and condition on unlabelled
crowns, already planned; extension of the drought-response analysis to the ~65,000 eucalypt
crowns, where the largest within-genus contrast lies; and the 75 mm 2025 orthoimagery as a
third modality for crown condition.

## References

Beck, P.S.A., Atzberger, C., Høgda, K.A., Johansen, B. & Skidmore, A.K. (2006) Improved
monitoring of vegetation dynamics at very high latitudes: a new method using MODIS NDVI.
*Remote Sensing of Environment*.

Bolton, D.K., Gray, J.M., Melaas, E.K., Moon, M., Eklundh, L. & Friedl, M.A. (2020)
Continental-scale land surface phenology from harmonized Landsat 8 and Sentinel-2 imagery.
*Remote Sensing of Environment*.

Dow, C., Kim, A.Y., D'Orangeville, L., Gonzalez-Akre, E.B., Helcoski, R., Herrmann, V.,
Harley, G.L., Maxwell, J.T., McGregor, I.R., McShea, W.J., McMahon, S.M., Pederson, N.,
Tepley, A.J. & Anderson-Teixeira, K.J. (2022) Warm springs alter timing but not total growth
of temperate deciduous trees. *Nature*.

Elmore, A.J., Guinn, S.M., Minsley, B.J. & Richardson, A.D. (2012) Landscape controls on the
timing of spring, autumn, and growing season length in mid-Atlantic forests. *Global Change
Biology*.

Fracheboud, Y., Luquez, V., Björkén, L., Sjödin, A., Tuominen, H. & Jansson, S. (2009) The
control of autumn senescence in European aspen. *Plant Physiology*.

Jucker, T., Caspersen, J., Chave, J., Antin, C., Barbier, N., Bongers, F., et al. (2017)
Allometric equations for integrating remote sensing imagery into forest monitoring
programmes. *Global Change Biology*.

Keenan, T.F., Gray, J., Friedl, M.A., Toomey, M., Bohrer, G., Hollinger, D.Y., Munger, J.W.,
O'Keefe, J., Schmid, H.P., Wing, I.S., Yang, B. & Richardson, A.D. (2014) Net carbon uptake
has increased through warming-induced changes in temperate forest phenology. *Nature Climate
Change*.

Körner, C. (2015) Paradigm shift in plant growth control. *Current Opinion in Plant Biology*.

McPherson, E.G., van Doorn, N.S. & Peper, P.J. (2016) *Urban Tree Database and Allometric
Equations*. USDA Forest Service General Technical Report PSW-GTR-253.

Richardson, A.D., Keenan, T.F., Migliavacca, M., Ryu, Y., Sonnentag, O. & Toomey, M. (2013)
Climate change, phenology, and phenological control of vegetation feedbacks to the climate
system. *Agricultural and Forest Meteorology*.

Stephenson, N.L., Das, A.J., Condit, R., Russo, S.E., Baker, P.J., Beckman, N.G., et al.
(2014) Rate of tree carbon accumulation increases continuously with tree size. *Nature*.

Waring, R.H. (1983) Estimating forest growth and efficiency in relation to canopy leaf area.
*Advances in Ecological Research*.

Way, D.A. & Montgomery, R.A. (2015) Photoperiod constraints on tree phenology, performance
and migration in a warming world. *Plant, Cell & Environment*.

White, M.A., Thornton, P.E. & Running, S.W. (1997) A continental phenology model for
monitoring vegetation responses to interannual climatic variability. *Global Biogeochemical
Cycles*.

White, M.A., de Beurs, K.M., Didan, K., Inouye, D.W., Richardson, A.D., Jensen, O.P., et al.
(2009) Intercomparison, interpretation, and assessment of spring phenology in North America
estimated from remote sensing for 1982–2006. *Global Change Biology*.

Zhang, X., Friedl, M.A., Schaaf, C.B., Strahler, A.H., Hodges, J.C.F., Gao, F., Reed, B.C. &
Huete, A. (2003) Monitoring vegetation phenology using MODIS. *Remote Sensing of Environment*.

Zohner, C.M., Mirzagholi, L., Renner, S.S., Mo, L., Rebindaine, D., Bucher, R., Palouš, D.,
Vitasse, Y., Fu, Y.H., Stocker, B.D. & Crowther, T.W. (2023) Effect of climate warming on the
timing of autumn leaf senescence reverses after the summer solstice. *Science*.

*Citations are given from the author's knowledge without DOIs; verify each against the
source before submission.*
