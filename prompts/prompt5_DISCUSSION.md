# prompt5 — Discussion

*Results: `RESULTS.md` (cited as R§). References are those verified in `LITERATURE_BRIEF.md`;
nothing is cited from memory.*

**Limits of this document:**
- The ratings come from a **single rater**.
- **Pool P genus is unverified.**
- **Species names are priors.**
- **No PlanetScope data** were used, so nothing here says whether spectra differ.

---

## 1. What the sample is for, and why it is defined by LiDAR alone

prompt6 will ask whether PlanetScope crown time series differ between eucalypts that lost
foliage and eucalypts that did not. That test is only meaningful if group membership comes
from an instrument independent of the spectra. Here membership is set by repeat airborne LiDAR
alone.

**The LiDAR measures have strong precedents:**
- **Gap fraction and LAIₑ = −ln(gap)** compared between repeat flights. Solberg et al. (2006)
  showed that this change tracks defoliation; Solberg (2010) showed that several ALS
  penetration variables agree on it.
- **Per-crown ALS metrics** track field-scored eucalypt dieback (Shendryk et al., 2016).
- **Repeat ALS** has followed individual eucalypt crowns in open woodland through death and
  severe dieback (Battison et al., 2024).
- **LiDAR outperformed imaging spectroscopy** for crown-scale defoliation in the one study
  that compared them (Meng et al., 2018).

**The optical record stays out of the treatment definition.**
- The chips are used only for quality control.
- The blind visual review removed only segmentation errors, which are unit errors.
- Limb losses and visually fine crowns are kept, flagged. Removing them because of how they
  look would pre-select the affected group for being visibly grey. Grey in 0.15 m RGB and
  reduced greenness in 3 m PlanetScope pixels are not independent, so a later spectral
  difference would then be partly built in.

This is the same reason the project does not let one measurement supply both the response and
the predictor.

## 2. What "affected" and "healthy" mean here

**Affected trees mostly kept their height and lost relative LAIₑ.**
- Median Δp95 is −0.6 m, against about +0.4 m in healthy trees, so height change does differ
  by about 1 m.
- The median relative LAIₑ ratio is 0.50 (R4).
- That is the dieback signature this protocol set out to find, not crown collapse.
- **The ratio is not scan-corrected,** and it picks up lateral crown shrinkage as well as
  thinning.
- The measure is relative. LAIₑ includes wood, so a fully leafless crown keeps a non-zero
  LAIₑ, and the ratio understates foliage loss in the worst trees (Solberg, 2010).
- The labels are therefore best read as a **ranking of foliage change against tile peers**,
  not as an absolute percentage of leaf lost.

**Healthy means stable, not necessarily vigorous.**
- Three healthy-rule crowns looked sparse on the chips while showing no LiDAR loss (R3). They
  were probably thin already in 2020.
- No LiDAR state variable separated them. The 2020 LAIₑ of these crowns matched the fine ones.
- The 97 "excellent" trees (top 20% of the gain composite) are the nearest thing to a vigorous
  group.

**The 2020 baseline follows an extreme drought.** The first flight (April–May 2020) came just
after the 2019 drought, which caused widespread eucalypt canopy dieback followed by partial
recovery in the wet 2020 (Losso et al., 2022). So:
- some "healthy" trees may be recovering crowns;
- some "affected" trees may be late failures from 2019;
- the change should not be put down to the 2023–24 dry spell alone.

**The cause of decline is not identified.**
- In ACT box-gum woodland, drought stress did not separate dieback trees from healthy ones.
  Dieback trees instead carried heavier insect grazing on more nutritious foliage (Landsberg,
  1985, 1990).
- White (1986) ties dieback to wet-then-dry sequences.
- Insects are the most often reported cause in the remote-sensing literature (Charerntantanakul
  et al., 2026).

prompt6 should therefore look for episodic defoliation and refoliation, not only for drought
sensitivity.

## 3. How pure the treatments are, and what that costs prompt6

**Affected purity is 77% out of sample** (95% CI 66–85%), and 80% excluding "cannot tell"
(R3). The protocol target was 80%.
- **The main contaminant is mechanical limb loss (14%).** A limb broken off a green crown
  lowers every loss metric exactly as thinning does.
- **The loss geometry did not separate them.** Even concentration of loss in one sector
  failed, because dieback in these trees is often sectoral too.
- **So the shortfall is recorded, not engineered away** (`output/CONTRACT_VIOLATION.md`).

**Contamination biases prompt6 towards a null.** If a fraction 1 − π of affected trees are
really undamaged and look spectrally like healthy trees, the observed group difference is π
times the true one.

**Rough planning figures** (two-sample, α = 0.05, power 0.8):

| Comparison | Minimum detectable standardised difference |
|---|---:|
| 86 affected vs 241 paired healthy | ≈ 0.35 SD observed, **≈ 0.45 SD true** at π = 0.77 |
| 86 affected vs all 500 healthy | ≈ 0.33 SD observed |
| 70 visually confirmed vs 241 paired healthy | ≈ 0.38 SD; sensitivity analysis only, because optically informed |

Clustering in 57 blocks will enlarge these through the design effect.

**What this sample can decide:**
- **It can detect a moderate spectral difference.**
- **It cannot rule out a small one.** A "definitive rejection" of any spectral signal is out of
  reach at n = 86. A null result would bound the effect below roughly half a standard
  deviation. It would not show that none exists.

**What the literature suggests the effect will be:**
- **Isolated crowns are the hardest case for 3 m pixels.** Isolated dead trees were rarely
  detected in PlanetScope series (19%; Nowak et al., 2026).
- **Detection improves with crown height** (Dixon et al., 2023). These crowns are all ≥ 12 m,
  with footprints of about 165 m² (≈ 18 PlanetScope pixels).
- **PlanetScope has tracked five-year eucalypt decline**, at population scale (Fitzgerald et
  al., 2023).
- **Individual isolated crowns give usable series** once the background is handled (Fitts et
  al., 2025).

The affected group is 28% dead or stag by visual rating. A dead-versus-healthy contrast inside
it is a strong positive control for prompt6.

## 4. Why there are about 90 affected trees, not 500

**The first cap is the pool.**
- **Big, stand-alone trees are what makes a crown spectrally resolvable**, and they are
  uncommon inside the PlanetScope footprints (R1).
- **The ACT has 18,520 large stand-alone trees on tiles with both LiDAR epochs; 73% lie
  outside the footprints.** The footprints cover urban districts and their fringes; paddock
  trees mostly lie beyond them.

**The second cap is how rare decline is.**
- About 4.1% of eligible trees meet the affected rule over five years (about 0.8% a year).
- That is of the same order as the severe-decline rate Battison et al. (2024) found for large
  eucalypts (7–9% per decade). Their criterion (≥ 30% loss of height or crown area) differs.
- Ours is a prevalence relative to tile peers, set partly by the thresholds and blind to
  decline across a whole tile. The comparison is one of scale, not a validation.
- Relaxing thresholds reaches 500 only if both agreement requirements are dropped at the
  loosest threshold (412; R6). That purity would fall is a prediction, not a measurement.

**The rule, not the thresholds, is the lever.** At a 4% base rate, 500 affected trees need
about 12,000 eligible stand-alone eucalypts inside imagery.

**Three routes, each with a cost:**

| Route | Gain | Cost |
|---|---|---|
| **1. Extend PlanetScope over the rural tiles** (169 hold ≥ 20 stand-alone trees) | ≈ 250 more affected from the 543 outside tiles holding ≥ 10 stand-alone trees (≈ 340 in all); ≈ 330 more if every outside tile is imaged (≈ 420 in all). Scaled from the census on the processed tiles; untested. | A new order. Rural paddocks differ in background (pasture, stock) from the urban fringe. |
| **2. Relax "stand-alone"** (3 m clear) to admit woodland-edge trees | more trees | A neighbour's canopy mixes into the crown's pixels, so the contrast sought would be diluted by the neighbours' condition. |
| **3. Accept n ≈ 86** and design prompt6 around the paired within-block contrast | none | Powered for moderate effects only. |

**Neither of the preferred species is available.**
- **A *mannifera*-only sample is not possible.** Register *E. mannifera* are urban trees, and
  nearly all are removed by the stand-alone and building-distance rules.
- **The woodland trees are in *blakelyi–melliodora* communities.** Spectral signs of crown
  condition vary strongly between eucalypt species (Coops et al., 2004), and dieback in the
  neighbouring Monaro was species-specific (Ross & Brack, 2015). Species therefore belongs in
  prompt6's model. The only species information is community priors, until the species model
  is run (it is weak: BA 0.33).

## 5. Threats to validity that remain

1. **View geometry.** Scan-angle change correlates strongly with ΔLAIₑ (ρ −0.49) and voxel loss
   (+0.41) for isolated crowns (R2), as Liu et al. (2018) warn for discontinuous canopies.
   Within-tile residualisation removes the linear part. prompt6 should also carry
   Δ|scan angle| as a covariate.
2. **Season.** The flights differ in season: autumn 2020 against late summer 2025. For
   evergreen eucalypts the foliage effect should be small.
   - **A deciduous exotic in pool P would look like it gained foliage** (bare in autumn, full in
     summer). It would enter "healthy", not "affected".
   - **Amendment 8 removed pool P crowns in mapped pine, she-oak, willow and poplar stands.**
     The 184 healthy and 23 affected P trees outside mapped communities still need a genus
     check by eye.
3. **Single rater.** All purity figures depend on one rater, the pipeline agent. A human
   re-rating of the contact sheets, or a second rater on a subsample, would give an
   agreement estimate.
4. **Relative units.** Peer-relative z is computed within 1 km tiles. A tile where most large
   trees declined would under-call its affected trees. Tile-level decline is itself worth
   mapping.

5. **Imagery ends before the LiDAR does.**
   - **Three of the four PlanetScope regions** (BELC, WODN, MJRA) end in February 2024, 7–12
     months before the February 2025 flight. **83 of the 86 affected trees are in those
     regions.**
   - **prompt6 can compare spectral trajectories over 2020–24**, which covers most of the
     LiDAR interval.
   - **It cannot line up the final year** of LiDAR change with imagery until the orders are
     extended. That extension is what makes a before/after spectral contrast possible for
     these trees.
6. **No 2020 aerial imagery.** No public 2020 aerial imagery was found (ACTmapi's services
   start at 2023-11). So:
   - the chips show 2023 and 2025 only, and the visual rater could not see the 2020 crown;
   - a loss that happened and was completed by late 2023 looks the same in both images.
7. **Thinning to a common density** makes the two epochs comparable pulse for pulse. It
   discards returns in the denser epoch, so small gaps in dense crowns are measured at the
   lower density in both years (28–37 pulses/m² on the tier-1 tiles).
8. **Urban and woodland pools differ, and the urban pool is gone.**
   - **Register eucalypts (pool U)** are the only species-identified trees, but they are urban
     parkland trees. Nearly all fail "stand-alone" or "≥ 50 m from buildings", and none is
     affected.
   - **The sample is therefore a woodland and paddock sample.**
   - **Findings in prompt6 may not transfer** to street and park eucalypts, which live with
     different water, soil and management.

**What would strengthen the sample:**
- **2020 aerial imagery**, for a before/after visual check;
- **a field condition survey** of a stratified subsample: crown dieback and transparency
  (Horton et al., 2011), and genus for pool P;
- **extended PlanetScope orders**, both in time (past February 2025) and in space (the rural
  tiles).

## 6. Recommendations for prompt6 (not executed here)

1. **Unit:** the individual crown.
2. **Primary contrast:** affected against paired healthy within block. Fit a mixed model with
   block and species-prior random effects, and crown pixel count, background-ring greenness,
   aspect and solar radiation, and Δ|scan angle| as covariates (Fitzgerald et al., 2023; Fitts
   et al., 2025).
3. **Positive control:** dead or stag against healthy.
4. **Sensitivity analyses:**
   - excluding `visual_structural` (flagged as optically informed);
   - excluding pool P;
   - excluding `visual_disagrees`;
   - with all 500 healthy.
5. **First job:** species prediction with the best model (METHODS §10), and the PlanetScope
   extraction with the ring exclusion fixed (v3), which prompt6 needs anyway.

## References

- Battison, R., Prober, S. M., Zdunic, K., Jackson, T. D., Fischer, F. J., & Jucker, T. (2024). Tracking tree demography and forest dynamics at scale using remote sensing. *New Phytologist*, 244(6), 2251–2266. https://doi.org/10.1111/nph.20199
- Charerntantanakul, W., Burley, J. T., Yebra, M., Nicotra, A. B., Cunningham, S. A., & Brookhouse, M. T. (2026). Remote-sensing methods for mapping eucalypt dieback: A systematic review. *Remote Sensing Applications: Society and Environment*, 41, 101908. https://doi.org/10.1016/j.rsase.2026.101908
- Coops, N. C., Stone, C., Culvenor, D. S., & Chisholm, L. (2004). Assessment of crown condition in eucalypt vegetation by remotely sensed optical indices. *Journal of Environmental Quality*, 33(3), 956–964. https://doi.org/10.2134/jeq2004.0956
- Dixon, D. J., Zhu, Y., Brown, C. F., & Jin, Y. (2023). Satellite detection of canopy-scale tree mortality and survival from California wildfires with spatio-temporal deep learning. *Remote Sensing of Environment*, 298, 113842. https://doi.org/10.1016/j.rse.2023.113842
- Fitts, Y., Tucker, C., Hiernaux, P., Auda, Y., & Kergoat, L. (2025). Using PlanetScope NDVI time series to detect the phenology of individual trees in the Sahel. *Remote Sensing of Environment*, 321, 114650. https://doi.org/10.1016/j.rse.2025.114650
- Fitzgerald, D. L., Peters, S., Guerin, G. R., McGrath, A., & Keppel, G. (2023). Quantifying dieback in a vulnerable population of *Eucalyptus macrorhyncha* using remote sensing. *Land*, 12(7), 1271. https://doi.org/10.3390/land12071271
- Horton, B. M., Close, D. C., Wardlaw, T. J., & Davidson, N. J. (2011). Crown condition assessment: An accurate, precise and efficient method with broad applicability to *Eucalyptus*. *Austral Ecology*, 36(6), 709–721. https://doi.org/10.1111/j.1442-9993.2010.02206.x
- Landsberg, J. (1985). Drought and dieback of rural eucalypts. *Australian Journal of Ecology*, 10(2), 87–90. https://doi.org/10.1111/j.1442-9993.1985.tb00868.x
- Landsberg, J. (1990). Dieback of rural eucalypts: Does insect herbivory relate to dietary quality of tree foliage? *Australian Journal of Ecology*, 15(1), 73–87. https://doi.org/10.1111/j.1442-9993.1990.tb01022.x
- Liu, J., Skidmore, A. K., Jones, S., Wang, T., Heurich, M., Zhu, X., & Shi, Y. (2018). Large off-nadir scan angle of airborne LiDAR can severely affect the estimates of forest structure metrics. *ISPRS Journal of Photogrammetry and Remote Sensing*, 136, 13–25. https://doi.org/10.1016/j.isprsjprs.2017.12.004
- Losso, A., Challis, A., Gauthey, A., Nolan, R. H., Hislop, S., Roff, A., Boer, M. M., Jiang, M., Medlyn, B. E., & Choat, B. (2022). Canopy dieback and recovery in Australian native forests following extreme drought. *Scientific Reports*, 12, 21608. https://doi.org/10.1038/s41598-022-24833-y
- Meng, R., Dennison, P. E., Zhao, F., Shendryk, I., Rickert, A., Hanavan, R. P., Cook, B. D., & Serbin, S. P. (2018). Mapping canopy defoliation by herbivorous insects at the individual tree level using bi-temporal airborne imaging spectroscopy and LiDAR measurements. *Remote Sensing of Environment*, 215, 170–183. https://doi.org/10.1016/j.rse.2018.06.008
- Nowak, J., Holopainen, M., Kattenborn, T., & Junttila, S. (2026). Estimating tree mortality timing using PlanetScope satellite image time series. *ISPRS Journal of Photogrammetry and Remote Sensing*, 235, 261–278. https://doi.org/10.1016/j.isprsjprs.2026.03.007
- Ross, C., & Brack, C. (2015). *Eucalyptus viminalis* dieback in the Monaro region, NSW. *Australian Forestry*, 78(4), 243–253. https://doi.org/10.1080/00049158.2015.1076754
- Shendryk, I., Broich, M., Tulbure, M. G., McGrath, A., Keith, D., & Alexandrov, S. V. (2016). Mapping individual tree health using full-waveform airborne laser scans and imaging spectroscopy: A case study for a floodplain eucalypt forest. *Remote Sensing of Environment*, 187, 202–217. https://doi.org/10.1016/j.rse.2016.10.014
- Solberg, S. (2010). Mapping gap fraction, LAI and defoliation using various ALS penetration variables. *International Journal of Remote Sensing*, 31(5), 1227–1244. https://doi.org/10.1080/01431160903380672
- Solberg, S., Næsset, E., Hanssen, K. H., & Christiansen, E. (2006). Mapping defoliation during a severe insect attack on Scots pine using airborne laser scanning. *Remote Sensing of Environment*, 102(3–4), 364–376. https://doi.org/10.1016/j.rse.2006.03.001
- White, T. C. R. (1986). Weather, *Eucalyptus* dieback in New England, and a general hypothesis of the cause of dieback. *Pacific Science*, 40(1–4), 58–78. http://hdl.handle.net/10125/1005
