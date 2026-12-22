# Tree species from Sentinel-2, PlanetScope, aerial and sub-metre satellite images of the same street trees in Canberra

Draft of 23 December 2026. Authors, affiliations and acknowledgements to be added.

## Abstract

@@ABSTRACT@@

## 1. Introduction

City governments manage street and park trees by species, because species differ in size, water use, hazards and response to heat. Many cities keep a register of the trees they plant, but registers age and stop at the property boundary. Maps of tree species from imagery could fill these gaps, and several sources of imagery are now available for the same tree. These sources range from free 10 m satellite series to aerial surveys with pixels smaller than a leaf cluster.

Each source records something different about a tree. Sentinel-2 records ten bands from the visible to the shortwave infrared every few days, but a 10 m pixel is as wide as most street tree crowns. PlanetScope records eight visible and near infrared bands almost daily at 3 m. Aerial surveys and sub-metre satellites record crown shape, branching and texture, usually in three colours and on a few dates each year. The best source for species is therefore a trade between pixel size, spectral bands and the number of dates (Key et al. 2001, Fassnacht et al. 2016).

Published comparisons agree less than might be expected. In two Austrian forests, multi-temporal Sentinel-2 classified nine and twelve species with overall accuracies of 78.3% and 83.3%, compared with 74.4% and 77.7% for PlanetScope (Daryaei et al. 2025). In Strasbourg, Sentinel-2 and PlanetScope series gave overall accuracies of about 63% and 62% for 20 street tree species (Latil et al. 2025). In Brussels, PlanetScope series and an aerial orthophoto each predicted common species well, and their fusion reached 88% for five species and 84% for thirteen (Neyns et al. 2024). Images from two seasons improved urban species maps from sub-metre WorldView satellites (Li et al. 2015), as did a deep network that combined WorldView with lidar (Hartling et al. 2019).

These studies are hard to combine for two reasons. First, each study uses its own trees, classes and classifier, so a difference between sources can come from any of them. Second, many studies test on trees drawn at random from the same streets as the training trees. Streets are often planted with one species, so a model can score well by recognising the place. Random validation overstated the performance of a tree species network by up to 28% in drone images (Kattenborn et al. 2022) and hid the low predictive power of a forest biomass model in central Africa (Ploton et al. 2020). A benchmark of more than 2.5 million trees in 23 cities was built to test how well models move between places (Beery et al. 2022).

We compared four image sources on the same 20,135 tree crowns in Canberra, using the same 24 classes and the same spatially separate test areas. The sources were Sentinel-2, PlanetScope, seven aerial surveys by the ACT Government and eight dates of sub-metre satellite imagery from Esri. We asked three questions. First, which source predicts native or exotic origin, genus and species best in areas without training trees? Second, how much of the difference is due to pixel size, spectral bands and the number of dates? Third, do the aerial and satellite high-resolution series lead to the same conclusions?

## 2. Data

### 2.1 Tree crowns and species names

The species names come from the ACT Government register of urban trees, downloaded in May 2024. The crown outlines come from the ACT Government map of mature tree crowns, which was drawn from 2020 airborne lidar. The crown map includes crowns taller than 8 m and larger than about 100 m². We used the 118,375 crowns that contain register trees of a single species.

The sample was drawn in four steps. First, we kept the 115,360 crowns inside the PlanetScope scenes, and the 103,022 of these with a name at species level. Second, we kept the 97,612 crowns where lidar showed at least 60% canopy and a height of at least 5 m in both 2020 and 2025, which removes trees that were cut down before the images were taken. Third, we kept classes with at least 600 crowns in at least twenty 2 km blocks and four districts, which left 24 classes and 82,662 crowns. Finally, we sampled up to 900 crowns per class, spread as evenly as possible over the 2 km blocks.

The final sample contains 20,135 crowns in 15 genera (Figure 1). Nine classes are native (eight eucalypts and *Casuarina cunninghamiana*) and 15 are exotic. *Platanus* and *Cupressus* were kept at genus level because the register splits them inconsistently. The median crown area is 164 m², which is equivalent to a circle 14.5 m wide.

![Figure 1](figures/fig1_study_area.png)

**Figure 1.** The 20,135 sampled tree crowns in Canberra, coloured by (a) native or exotic origin and (b) the fold in which each 2 km block was held out. Grey lines are ACT district boundaries.

### 2.2 Four image sources

Table 1 lists the four sources, and Figure 2 shows one crown in each of them. Sentinel-2, PlanetScope and the aerial surveys all cover 2024 and 2025. The Esri images are from 2018 to 2025, because the Esri archive contains few dates per year.

**Table 1.** Image sources used in the comparison.

| Source | Pixel size | Bands | Dates used per crown |
|---|---|---|---|
| Sentinel-2 | 10 m | 10, visible to shortwave infrared | 24 monthly medians, 2024-2025 |
| PlanetScope | 3 m | 8, visible to near infrared | 24 monthly medians, 2024-2025 |
| ACT aerial | 0.075 m | 3, visible | 7 surveys, 2024-2025 |
| Esri satellite | 0.31 - 0.5 m | 3, visible | 8 releases, 2018-2025 |

**Sentinel-2.** We used surface reflectance (NBART) from the Digital Earth Australia Collection 3 archive, with clouds and shadows removed using the Fmask layer (Qiu et al. 2019). The ten bands at 10 m and 20 m were sampled on a 10 m grid from 136 scenes. In each scene, the crown layer was moved in 3 m steps to the position with the highest correlation between vegetation index and canopy share.

**PlanetScope.** We used eight-band surface reflectance from the SuperDove satellites, with clouds removed using the Planet usable data mask. Up to eight of the clearest scenes per month were used at each of four sites, which gave 768 scenes. Each scene was shifted by up to two whole pixels to the position with the largest contrast in vegetation index between crowns and their surroundings.

**ACT aerial.** The ACT Government publishes urban aerial surveys with 7.5 cm pixels through its ACTmapi service. We used the seven surveys from February, September and November 2024, and March, May, August and December 2025. The images are colour-balanced photographs, so brightness is not comparable between surveys.

**Esri satellite.** We used eight releases of the Esri World Imagery Wayback archive between 2018 and 2026. These releases contain images from the WorldView-2, WorldView-3, GeoEye-1 and Legion satellites, taken between January 2018 and September 2025 for all but one crown. The newest release, from December 2026, contains aerial photographs over Canberra and was left out so that this series only contains satellite images.

![Figure 2](figures/fig2_example_crown.png)

**Figure 2.** One *Quercus palustris* crown (yellow outline) on five dates in each image source. Sentinel-2 and PlanetScope are shown in natural colour. Images: Copernicus Sentinel data processed by Geoscience Australia, Planet Labs PBC, Esri, Vantor, Earthstar Geographics and the GIS User Community, and ACT Government.

## 3. Methods

### 3.1 Matching crowns to pixels

Each crown was represented by the same outline in all four sources. For Sentinel-2 and PlanetScope, the crown value in each band was the mean of the pixels touching the crown, weighted by the area of overlap. Each month was then summarised by the median of its clear scenes. For the aerial and Esri images, the crown value was the mean of all pixels inside the outline.

The Esri images are not aligned to the lidar crowns, and the offset changes between capture dates. We measured the offset of each date by matching its edges to those in the November 2024 aerial survey. The matching was averaged over the 40 nearest crowns with the same capture date. The median length of the offset was between 0.9 m and 3.1 m for the eight releases, and the crown outlines were shifted accordingly.

### 3.2 Classifiers

Two classifiers were used for each source. The first is a common classifier, which is identical for all sources and uses only the crown means of each date. It is a gradient boosted tree model (LightGBM, Ke et al. 2017) with 200 rounds, 31 leaves and class weights that give each class the same total weight. The inputs are the bands of every date, along with normalised differences between bands such as the normalised difference vegetation index (NDVI).

The second is the best sensible model for each source, chosen before any results were seen. For Sentinel-2 and PlanetScope, we used a temporal convolutional network on the 24 monthly values (Pelletier et al. 2019), averaged over three training runs. For the aerial and Esri images, we used a ConvNeXt-Tiny image network (Liu et al. 2022) pretrained on ImageNet. The network was fine-tuned on 24 m windows centred on each crown, with the crown outline as a fourth input channel. The features of all dates were combined with learned weights to give one prediction per crown.

We also trained a linear classifier on features from a frozen DINOv2 vision transformer (Oquab et al. 2023) for the aerial and Esri images. These features were averaged separately over the crown and over its surroundings. The surroundings model shows how much can be predicted from the street, verge and neighbouring trees without the crown itself.

### 3.3 Separating pixel size, bands and dates

The sources differ in several properties at once, so we changed one property at a time using the common classifier. For pixel size, the aerial images were averaged to 3 m and 10 m cells, and the PlanetScope scenes were averaged to the 10 m Sentinel-2 grid. For bands, Sentinel-2 and PlanetScope were reduced to red, green and blue. For dates, Sentinel-2 and PlanetScope were reduced to the seven months of the aerial surveys. We then repeated the comparison with one, two, four or more dates per source.

For each crown we also calculated what its Sentinel-2 pixels contain. This includes the share of the pixels covered by the crown itself, and the share covered by neighbouring crowns of the same class. Accuracy was then compared between five equal groups of crowns for each measure, with every class divided equally between the groups.

### 3.4 Spatially separate testing

The main test divides the city into 2 km blocks, assigned to five folds with similar class shares, and holds out one fold at a time. The second test holds out one of six districts at a time. This test is harder because the planting history differs between districts, and some species are almost absent from some districts.

Scores were calculated from the pooled predictions of all held-out crowns. The main score is macro F1, which is the mean of the F1 scores of the classes. Predictions for genus and origin were made by summing the predicted probabilities of the species in each group. The 95% intervals were calculated by resampling whole 2 km blocks 1,000 times. The same resampled blocks were used for all sources, so differences between sources have their own intervals.

Two controls were included to show what can be predicted without imagery. The first control uses only the crown coordinates and the second always predicts the most common class in the training data. Coordinates were never used in any other model.

### 3.5 Checking the species names

A crown can carry the name of a neighbouring tree, or of a tree that has since been replaced. We therefore checked the register names against image sheets from the aerial surveys of November 2024 and August 2025. The species names were hidden during the checks. The calls were made by a vision language model (Claude, Anthropic) and have not yet been repeated by a person.

Three sets of crowns were checked. The first set was 240 crowns drawn from the full sample, and the second was 240 crowns with a single register tree near the crown centre. Each of these crowns was called evergreen, deciduous or unclear. The third set was drawn after the screening described below, with 48 crowns named *Pinus radiata* and 48 crowns named as eucalypts. Each of these crowns was called pine, eucalypt or unclear.

The seasonal change of each crown was used to screen all names. We calculated the difference between summer and winter NDVI from the PlanetScope series, and set one threshold using the first set of crowns. The second set was used to test the rule. A crown was kept when the rule agreed with the leaf habit of its register name. All models were trained on the kept crowns, and the main scores are for the kept crowns.

This screening could favour PlanetScope, because it uses PlanetScope images. We therefore calculated the scores again for four other sets of test crowns. Two sets were screened with Sentinel-2 NDVI and with the change in greenness between the two aerial surveys. One set only included the areas where at least 90% of the 30 nearest named crowns also passed the screening. The last set was all 20,135 crowns without screening.

## 4. Results

@@RESULTS@@

## 5. Discussion

@@DISCUSSION@@

## 6. Conclusion

@@CONCLUSION@@

## Data and code availability

@@DATA@@

## References

@@REFS@@
