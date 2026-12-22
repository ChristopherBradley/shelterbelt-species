# Tree species from Sentinel-2, PlanetScope, aerial and sub-metre satellite images of the same street trees in Canberra

Draft of 23 December 2026. Authors, affiliations and acknowledgements to be added.

## Abstract

Tree species maps can keep city tree registers up to date, but it is unclear which images are best for making them. We compared Sentinel-2 (10 m), PlanetScope (3 m), aerial surveys (7.5 cm) and sub-metre Esri satellite images on the same tree crowns in Canberra, Australia. The [[V facts.csv value item=sample ,d]] crowns had names from the ACT Government tree register, in 24 classes and 15 genera. All models were tested in 2 km blocks and in districts without training trees.

The images contradicted the leaf habit of [[V names_summary.csv share item=both %0]] of the [[V names_summary.csv n item=both ,d]] names that were checked, so we used the seasonal change in greenness to screen all names. On the crowns that passed, the best aerial model had a macro F1 score of [[S act_ft block species]] for species. The scores were [[S ps_tcnn block species]] for PlanetScope, [[S esri_ft block species]] for Esri and [[S s2_tcnn block species]] for Sentinel-2. Averaging the predictions of all four sources raised the score to [[S fuse_s2+ps+act+esri block species]]. Crown coordinates alone scored [[S ctl_xy block species]]. All sources separated native from exotic trees with a score of at least [[S esri_ft block origin]], although this was harder within the evergreen trees.

Spectral bands and the number of dates mattered more than pixel size when only the mean colour of a crown was used. The aerial images were best because an image network could use the pattern of the crown. One autumn survey was as good as 24 months of Sentinel-2 with a simple classifier. Crown size had little effect for these mature trees, but neighbours of the same species raised the accuracy of Sentinel-2. We recommend checking register names against seasonal greenness before they are used to train or test species maps.

## 1. Introduction

City governments manage street and park trees by species, because species differ in size, water use, hazards and response to heat. Many cities keep a register of the trees they plant, but registers age and stop at the property boundary. Maps of tree species from imagery could fill these gaps, and several sources of imagery are now available for the same tree. These sources range from free 10 m satellite series to aerial surveys with pixels smaller than a leaf cluster.

Each source records something different about a tree. Sentinel-2 records ten bands from the visible to the shortwave infrared every few days, but a 10 m pixel is as wide as most street tree crowns. PlanetScope records eight visible and near infrared bands almost daily at 3 m. Aerial surveys and sub-metre satellites record crown shape, branching and texture, usually in three colours and on a few dates each year. The best source for species is therefore a trade between pixel size, spectral bands and the number of dates (Key et al. 2001, Fassnacht et al. 2016).

Published comparisons agree less than might be expected. In two Austrian forests, multi-temporal Sentinel-2 classified nine and twelve species with overall accuracies of 78.3% and 83.3%, compared with 74.4% and 77.7% for PlanetScope (Daryaei et al. 2025). In Strasbourg, Sentinel-2 and PlanetScope series gave overall accuracies of about 63% and 62% for 20 street tree species (Latil et al. 2025). In Brussels, PlanetScope series and an aerial orthophoto each predicted common species well, and their fusion reached 88% for five species and 84% for thirteen (Neyns et al. 2024). Images from two seasons improved urban species maps from sub-metre WorldView satellites (Li et al. 2015), as did a deep network that combined WorldView with lidar (Hartling et al. 2019).

These studies are hard to combine for two reasons. First, each study uses its own trees, classes and classifier, so a difference between sources can come from any of them. Second, many studies test on trees drawn at random from the same streets as the training trees. Streets are often planted with one species, so a model can score well by recognising the place. Random validation overstated the performance of a tree species network by up to 28% in drone images (Kattenborn et al. 2022). It also hid the low predictive power of a forest biomass model in central Africa (Ploton et al. 2020). A benchmark of more than 2.5 million trees in 23 cities was built to test how well models move between places (Beery et al. 2022).

We compared four image sources on the same [[V facts.csv value item=sample ,d]] tree crowns in Canberra, using the same 24 classes and the same spatially separate test areas. The sources were Sentinel-2, PlanetScope, seven aerial surveys by the ACT Government and eight dates of sub-metre satellite imagery from Esri. We asked three questions. First, which source predicts native or exotic origin, genus and species best in areas without training trees? Second, how much of the difference is due to pixel size, spectral bands and the number of dates? Third, do the aerial and satellite high-resolution series lead to the same conclusions?

## 2. Data

### 2.1 Tree crowns and species names

The species names come from the ACT Government register of urban trees, downloaded in May 2024. The crown outlines come from the ACT Government map of mature tree crowns, which was drawn from 2020 airborne lidar. The crown map includes crowns taller than 8 m and larger than about 100 m². We used the [[V facts.csv value item=crowns_single_species ,d]] crowns that contain register trees of a single species.

The sample was drawn in four steps. First, we kept the [[V facts.csv value item=in_planet_boxes ,d]] crowns inside the PlanetScope scenes, and the [[V facts.csv value item=named_to_species ,d]] of these with a name at species level. Second, we kept the [[V facts.csv value item=canopy_in_2020_and_2025 ,d]] crowns where lidar showed at least 60% canopy and a height of at least 5 m in both 2020 and 2025. This removes trees that were cut down before the images were taken. Third, we kept classes with at least 600 crowns in at least twenty 2 km blocks and four districts, which left 24 classes and [[V facts.csv value item=in_kept_classes ,d]] crowns. Finally, we sampled up to 900 crowns per class, spread as evenly as possible over the 2 km blocks.

The final sample contains [[V facts.csv value item=sample ,d]] crowns in 15 genera (Figure 1). Nine classes are native (eight eucalypts and *Casuarina cunninghamiana*) and 15 are exotic. *Platanus* and *Cupressus* were kept at genus level because the register splits them inconsistently. The median crown area is [[V facts.csv value item=median_area_m2 .0f]] m², which is equivalent to a circle [[V facts.csv value item=median_diameter_m .1f]] m wide.

![Figure 1](figures/fig1_study_area.png)

**Figure 1.** The [[V facts.csv value item=sample ,d]] sampled tree crowns in Canberra, coloured by (a) native or exotic origin and (b) the fold in which each 2 km block was held out. Grey lines are ACT district boundaries.

### 2.2 Four image sources

Table 1 lists the four sources, and Figure 2 shows one crown in each of them. Sentinel-2, PlanetScope and the aerial surveys all cover 2024 and 2025. The Esri images are from 2018 to 2025, because the Esri archive contains few dates per year.

**Table 1.** Image sources used in the comparison.

| Source | Pixel size | Bands | Dates used per crown |
|---|---|---|---|
| Sentinel-2 | 10 m | 10, visible to shortwave infrared | 24 monthly medians, 2024-2025 |
| PlanetScope | 3 m | 8, visible to near infrared | 24 monthly medians, 2024-2025 |
| ACT aerial | 0.075 m | 3, visible | 7 surveys, 2024-2025 |
| Esri satellite | 0.31 - 0.5 m | 3, visible | 8 releases, 2018-2025 |

**Sentinel-2.** We used surface reflectance (NBART) from the Digital Earth Australia Collection 3 archive, with clouds and shadows removed using the Fmask layer (Qiu et al. 2019). The ten bands at 10 m and 20 m were sampled on a 10 m grid from [[V facts.csv value item=s2_scenes ,d]] scenes. In each scene, the crown layer was moved in 3 m steps to the position with the highest correlation between vegetation index and canopy share.

**PlanetScope.** We used eight-band surface reflectance from the SuperDove satellites, with clouds removed using the Planet usable data mask. Up to eight of the clearest scenes per month were used at each of four sites, which gave [[V facts.csv value item=ps_scenes ,d]] scenes. Each scene was shifted by up to two whole pixels to the position with the largest contrast in vegetation index between crowns and their surroundings.

**ACT aerial.** The ACT Government publishes urban aerial surveys with 7.5 cm pixels through its ACTmapi service. We used the seven surveys from February, September and November 2024, and March, May, August and December 2025. The images are colour-balanced photographs, so brightness is not comparable between surveys.

**Esri satellite.** We used eight releases of the Esri World Imagery Wayback archive between 2018 and 2026. These releases contain images from the WorldView-2, WorldView-3, GeoEye-1 and Legion satellites, taken between January 2018 and September 2025 for all but one crown. The newest release, from December 2026, contains aerial photographs over Canberra and was left out so that this series only contains satellite images.

![Figure 2](figures/fig2_example_crown.png)

**Figure 2.** One *Quercus palustris* crown (yellow outline) on five dates in each image source. Sentinel-2 and PlanetScope are shown in natural colour. Images: Copernicus Sentinel data processed by Geoscience Australia, Planet Labs PBC, Esri, Vantor, Earthstar Geographics and the GIS User Community, and ACT Government.

## 3. Methods

### 3.1 Matching crowns to pixels

Each crown was represented by the same outline in all four sources. For Sentinel-2 and PlanetScope, the crown value in each band was the mean of the pixels touching the crown, weighted by the area of overlap. Each month was then summarised by the median of its clear scenes. For the aerial and Esri images, the crown value was the mean of all pixels inside the outline.

The Esri images are not aligned to the lidar crowns, and the offset changes between capture dates. We measured the offset of each date by matching its edges to those in the November 2024 aerial survey. The matching was averaged over the 40 nearest crowns with the same capture date. The median length of the offset was between [[V facts.csv value item=esri_offset_min_m .1f]] m and [[V facts.csv value item=esri_offset_max_m .1f]] m for the eight releases, and the crown outlines were shifted accordingly.

### 3.2 Classifiers

Two classifiers were used for each source. The first is a common classifier, which is identical for all sources and uses only the crown means of each date. It is a gradient boosted tree model (LightGBM, Ke et al. 2017) with 200 rounds, 31 leaves and class weights that give each class the same total weight. The inputs are the bands of every date, along with normalised differences between bands such as the normalised difference vegetation index (NDVI).

The second is a stronger model suited to each source, which we call the best model. These models were chosen before the image networks were evaluated. For Sentinel-2 and PlanetScope, we used a temporal convolutional network on the 24 monthly values (Pelletier et al. 2019), averaged over three training runs. For the aerial and Esri images, we used a ConvNeXt-Tiny image network (Liu et al. 2022) pretrained on ImageNet-22k. The network was fine-tuned on 24 m windows centred on each crown, with the crown outline as a fourth input channel. The features of all dates were combined with learned weights to give one prediction per crown. To combine sources, we averaged the class probabilities of their best models with equal weights.

We also trained a linear classifier on features from a frozen DINOv2 vision transformer (Oquab et al. 2023, Darcet et al. 2023) for the aerial and Esri images. These features were averaged separately over the crown and over its surroundings. The surroundings model shows how much can be predicted from the street, verge and neighbouring trees without the crown itself. Another test added statistics of crown texture and shade to the inputs of the common classifier.

The image networks could also use the area around the crown, while the satellite networks only used the crown values. We therefore trained the satellite networks again with the mean of the pixels in the rest of the same 24 m window as extra inputs.

### 3.3 Separating pixel size, bands and dates

The sources differ in several properties at once, so we changed one property at a time using the common classifier. For pixel size, the aerial images were averaged to 3 m and 10 m cells, and the PlanetScope scenes were averaged to the 10 m Sentinel-2 grid. For bands, Sentinel-2 and PlanetScope were reduced to red, green and blue. For dates, Sentinel-2 and PlanetScope were reduced to the seven months of the aerial surveys. We then repeated the comparison with one, two, four or more dates per source. Dates were added in a fixed order that spread them over the seasons.

For each crown we also calculated what its Sentinel-2 pixels contain. This includes the share of the pixels covered by the crown itself, and the share covered by neighbouring crowns of the same class. Accuracy was then compared between five equal groups of crowns for each measure, with every class divided equally between the groups.

### 3.4 Spatially separate testing

The main test divides the city into 2 km blocks, assigned to five folds with similar class shares, and holds out one fold at a time. The second test holds out one of six districts at a time. This test is harder because the planting history differs between districts, and some species are almost absent from some districts.

Scores were calculated from the pooled predictions of all held-out crowns. The main score is macro F1, which is the mean of the F1 scores of the classes. Predictions for genus and origin were made by summing the predicted probabilities of the species in each group. The 95% intervals were calculated by resampling whole 2 km blocks 1,000 times. The same resampled blocks were used for all sources, so differences between sources have their own intervals.

Two controls were included to show what can be predicted without imagery. The first control uses only the crown coordinates and the second always predicts the most common class in the training data. Coordinates were never used in any other model.

### 3.5 Checking the species names

A crown can carry the name of a neighbouring tree, or of a tree that has since been replaced. We therefore checked the register names against image sheets from the aerial surveys of November 2024 and August 2025. The species names were hidden during the checks. The calls were made by a vision language model (Claude, Anthropic) and have not yet been repeated by a person.

Three sets of crowns were checked. The first set was 240 crowns drawn from the full sample, and the second was 240 crowns with a single register tree near the crown centre. Each of these crowns was called evergreen, deciduous or unclear. The third set was drawn after the screening described below, with 48 crowns named *Pinus radiata* and 48 crowns named as eucalypts. Each of these crowns was called pine, eucalypt or unclear.

The seasonal change of each crown was used to screen all names. We calculated the difference between summer and winter NDVI from the PlanetScope series, and set one threshold using the first set of crowns. The second set was used to test the rule. A crown was kept when the rule agreed with the leaf habit of its register name. All models were trained on the kept crowns, and the main scores are for the kept crowns. We also trained both satellite models on all crowns to test the effect of the screening on training.

This screening could favour PlanetScope, because it uses PlanetScope images. We therefore calculated the scores again for four other sets of test crowns. Two sets were screened with Sentinel-2 NDVI and with the change in greenness between the two aerial surveys. One set only included the areas where at least 90% of the 30 nearest named crowns also passed the screening. The last set was all [[V facts.csv value item=sample ,d]] crowns without screening.

## 4. Results

### 4.1 A quarter of the register names are contradicted by the images

The leaf habit in the images contradicted the register name for [[V names_summary.csv share item=first %0]] of the [[V names_summary.csv n item=first ,d]] clear crowns in the first set (Figure 3). The share was [[V names_summary.csv share item=second %0]] for the [[V names_summary.csv n item=second ,d]] clear crowns with a single register tree near the crown centre. More careful matching would therefore only remove a small part of the wrong names. The difference between summer and winter NDVI separated evergreen and deciduous crowns almost completely (Figures 3 and A1). The screening rule agreed with [[V name_check_rule.csv agrees_with_call rule=amp round=2 %0]] of the calls in the second set.

The screening kept [[V names_summary.csv n item=kept ,d]] of the [[V facts.csv value item=sample ,d]] crowns. In the second set, [[V names_summary.csv right item=second_kept %0]] of the kept crowns had a register name with the correct leaf habit. Wrong names were concentrated in some parts of the city. The screening was passed by [[V names_summary.csv right item=screened_near_90 %0]] of names where at least 90% of the neighbouring names passed. This share was [[V names_summary.csv right item=screened_near_below_50 %0]] where fewer than half of them passed.

![Figure 3](figures/fig3_name_check.png)

**Figure 3.** Register names compared with the images. (a) Four crowns in spring and winter, with the register name above each crown. (b) Seasonal change in NDVI of the 465 clear crowns in the first two sets, coloured by the visual call. (c) The same crowns coloured by the leaf habit of the register name. The dotted line is the threshold used for screening.

Some wrong names remained after the screening, because it only tests leaf habit. In the third set, [[V names_summary.csv wrong item=pine_names ,d]] of the [[V names_summary.csv n item=pine_names ,d]] clear crowns named *Pinus radiata* were called eucalypts. Only [[V names_summary.csv wrong item=eucalypt_names ,d]] of the [[V names_summary.csv n item=eucalypt_names ,d]] clear crowns named as eucalypts were called pines. However, the models agreed with the images more often than the names they were trained on. The common classifier of each source agreed with [[V leaf_habit_check.csv agree model=s2_all split=block test=all %0]] of the evergreen and deciduous calls for held-out crowns, compared with [[V leaf_habit_check.csv agree model=register test=all %0]] for the register. The scores below are measured against the register names, so they are likely to be lower than the true accuracy.

### 4.2 Aerial images gave the best species scores

All four sources separated native from exotic trees in areas without training trees (Figure 4). The best models scored [[S s2_tcnn block origin]] for Sentinel-2, [[S ps_tcnn block origin]] for PlanetScope, [[S act_ft block origin]] for the aerial images and [[S esri_ft block origin]] for Esri. However, origin is closely linked to leaf habit, which was used to screen the names. For the evergreen crowns alone, the score for origin was [[V origin_evergreen.csv macro_f1 model=s2_tcnn]] - [[V origin_evergreen.csv macro_f1 model=act_ft]] across the four sources, because pines and cypresses were often predicted as native trees. Some of these crowns are likely to be native trees with a wrong name.

Genus and species were harder to separate. The best models scored [[S act_ft block genus]] for genus with the aerial images, [[S ps_tcnn block genus]] with PlanetScope, [[S esri_ft block genus]] with Esri and [[S s2_tcnn block genus]] with Sentinel-2. For species, the common classifier scored [[S ps_all block species]] with PlanetScope, [[S s2_all block species]] with Sentinel-2 and [[S act_mean block species]] with both high-resolution sources. The best models raised these scores to [[S act_ft block species]] for the aerial images, [[S ps_tcnn block species]] for PlanetScope, [[S esri_ft block species]] for Esri and [[S s2_tcnn block species]] for Sentinel-2. The aerial images were [[D act_ft ps_tcnn block species +]] higher than PlanetScope (95% interval [[DL act_ft ps_tcnn block species]] to [[DH act_ft ps_tcnn block species]]) and [[D act_ft esri_ft block species +]] higher than Esri ([[DL act_ft esri_ft block species]] to [[DH act_ft esri_ft block species]]). PlanetScope was [[D ps_tcnn s2_tcnn block species +]] higher than Sentinel-2 ([[DL ps_tcnn s2_tcnn block species]] to [[DH ps_tcnn s2_tcnn block species]]).

![Figure 4](figures/fig4_main_scores.png)

**Figure 4.** Macro F1 of each image source at the level of origin, genus and species, for (a) held-out 2 km blocks and (b) held-out districts. Lines are 95% intervals from resampled blocks. The controls use the crown coordinates or the most common training class.

All scores were lower when whole districts were held out. The species score of the aerial images was then [[S act_ft lodo species]], compared with [[S esri_ft lodo species]] for Esri, [[S ps_tcnn lodo species]] for PlanetScope and [[S s2_tcnn lodo species]] for Sentinel-2. The aerial images had a larger advantage over PlanetScope in this test, at [[D act_ft ps_tcnn lodo species +]] (95% interval [[DL act_ft ps_tcnn lodo species]] to [[DH act_ft ps_tcnn lodo species]]). The coordinates alone scored [[S ctl_xy block species]] in held-out blocks. However, some streets cross the edge of a block. The [[V distance_to_training.csv n band=200-9999 model=ps_tcnn ,d]] test crowns that were at least 200 m from any training crown had species scores of [[V distance_to_training.csv macro_f1 band=200-9999 model=act_ft]] for the aerial images, [[V distance_to_training.csv macro_f1 band=200-9999 model=esri_ft]] for Esri, [[V distance_to_training.csv macro_f1 band=200-9999 model=ps_tcnn]] for PlanetScope and [[V distance_to_training.csv macro_f1 band=200-9999 model=s2_tcnn]] for Sentinel-2. A random split of crowns would have raised the species score of the common Sentinel-2 classifier from [[S s2_all block species]] to [[S s2_all random species]], and the score of the coordinates to [[S ctl_xy random species]].

The aerial images were first and Sentinel-2 was last among the best models with all four alternative sets of test crowns (Figure A2). The species score of the aerial network was [[S act_ft block species checked_area]] in the areas where at least 90% of the neighbouring names passed the screening, and [[S act_ft block species all]] on all crowns without screening. Training on all crowns in place of the screened crowns reduced the species score of the common classifier from [[S ps_all block species]] to [[S ps_all_trall block species]] for PlanetScope and from [[S s2_all block species]] to [[S s2_all_trall block species]] for Sentinel-2.

### 4.3 Dates and bands matter more than pixel size

When the sources were limited to the same seven months and to red, green and blue, the aerial images had the highest species score at [[S act_mean block species]] (Figure 5). PlanetScope scored [[S ps_rgb_actdates block species]] and Sentinel-2 [[S s2_rgb_actdates block species]]. Pixel size alone had little effect. Averaging PlanetScope from 3 m to 10 m changed the species score from [[S ps_all block species .3f]] to [[S ps10_all block species .3f]]. Averaging the aerial images to 3 m made no difference, and averaging them to 10 m reduced the score from [[S act_mean block species]] to [[S act_mean_10m block species]]. PlanetScope was still [[D ps10_all s2_all block species +]] higher than Sentinel-2 when both had 10 m pixels (95% interval [[DL ps10_all s2_all block species]] - [[DH ps10_all s2_all block species]]).

Bands and dates had larger effects. Using all bands in place of red, green and blue raised the species score by [[D ps_ms_actdates ps_rgb_actdates block species +]] for PlanetScope and [[D s2_ms_actdates s2_rgb_actdates block species +]] for Sentinel-2, on the seven months of the aerial surveys. Using all 24 months in place of these seven raised it by a further [[D ps_all ps_ms_actdates block species +]] for both satellites. Sentinel-2 scored [[S s2_vnir_all block species]] with five visible, red edge and near infrared bands and [[S s2_all block species]] with all ten bands, so the shortwave infrared bands added little.

![Figure 5](figures/fig5_ablation.png)

**Figure 5.** Macro F1 of the common classifier in held-out 2 km blocks, with one property of the images changed at a time. Lines are 95% intervals from resampled blocks.

Every source improved quickly with the first few dates (Figure 6). The species score with a single date was [[S dates_esri_1 block species]] - [[S dates_p3_1 block species]] across the four sources. With four dates spread over the seasons it was [[S dates_act_4 block species]] - [[S dates_p3_4 block species]]. The scores of PlanetScope and Sentinel-2 were still increasing at twelve dates. The aerial images needed fewer dates when crown patterns were used. The frozen image network scored [[S act_dino_crown_1 block species]] with the May 2025 survey alone and [[S act_dino_crown block species]] with all seven surveys.

![Figure 6](figures/fig6_number_of_dates.png)

**Figure 6.** Macro F1 against the number of dates, for held-out 2 km blocks. Solid lines are the common classifier with all bands of each source, and shaded bands are 95% intervals from resampled blocks. Dashed lines are the linear classifier on features of the frozen image network inside the crown.

### 4.4 Neighbours of the same species matter more than crown size

Accuracy was similar for small and large crowns within our sample (Figure 7). Species accuracy with Sentinel-2 was [[V purity_change.csv change variable=area_m2 model=s2_all minus= %0]] higher for the largest fifth of crowns than for the smallest fifth (95% interval [[V purity_change.csv lo variable=area_m2 model=s2_all minus= %0]] to [[V purity_change.csv hi variable=area_m2 model=s2_all minus= %0]]). The share of the 10 m pixels covered by the crown itself also had little effect. This share was only [[V mixed_summary.csv mean item=own10 %0]] on average, so almost every Sentinel-2 crown value included other surfaces.

The species of the neighbouring trees mattered more. Sentinel-2 accuracy was [[V purity_change.csv change variable=neighbour_same model=s2_all minus= %0]] higher for the fifth of crowns with the most neighbours of the same class than for the fifth with the fewest. The same comparison gave [[V purity_change.csv change variable=neighbour_same model=ps_all minus= %0]] for PlanetScope and [[V purity_change.csv change variable=neighbour_same model=act_mean minus= %0]] for the aerial images. The aerial crown values contain no neighbouring crowns, so their increase probably has another cause, such as more reliable names in single-species plantings. The extra [[V purity_change.csv change variable=neighbour_same model=s2_all minus=act_mean %0]] for Sentinel-2 (95% interval [[V purity_change.csv lo variable=neighbour_same model=s2_all minus=act_mean %0]] to [[V purity_change.csv hi variable=neighbour_same model=s2_all minus=act_mean %0]]) is our estimate of the effect of mixed pixels.

![Figure 7](figures/fig7_crown_size_and_mixing.png)

**Figure 7.** Species accuracy of the common classifier in held-out 2 km blocks, averaged over classes, for five equal groups of crowns. The groups are based on crown area, on the share of the 10 m pixels covered by the crown and on the share covered by neighbouring crowns of the same class. Shaded bands are 95% intervals from resampled blocks.

### 4.5 High-resolution models rely on crown pattern and on the surroundings

The mean colour of a crown gave the same species score for the aerial and Esri images (Figure 8). Adding statistics of texture and shade raised the score to [[S act_tex block species]] for the aerial images and [[S esri_tex block species]] for Esri. Features from the frozen network inside the crown raised the aerial score further to [[S act_dino_crown block species]], but the Esri score stayed at [[S esri_dino_crown block species]]. The finer pixels of the aerial images therefore had a clear benefit only when the model could use small patterns such as branching. Fine-tuning closed part of this gap, because it raised the Esri score to [[S esri_ft block species]].

The surroundings were also informative. A model that used only the features outside the crown scored [[S act_dino_outside block species]] with the aerial images, which is [[D act_dino_crown act_dino_outside block species +]] lower than the model inside the crown. Its accuracy was [[V purity_change.csv change variable=neighbour_same model=act_dino_outside minus= %0]] higher for the fifth of crowns with the most neighbours of the same class than for the fifth with the fewest. Most of this information is therefore likely to come from neighbouring trees of the same species, along with the type of street or park. The two sets of features are not fully separate, because the network relates all parts of the window to each other.

The surroundings do not explain why the aerial images were better than the satellites. Adding the pixels around the crown only raised the species score from [[S s2_tcnn block species .3f]] to [[S s2_tcnn_ctx block species .3f]] for Sentinel-2 and from [[S ps_tcnn block species .3f]] to [[S ps_tcnn_ctx block species .3f]] for PlanetScope. The aerial images were still [[D act_ft ps_tcnn_ctx block species +]] higher than PlanetScope (95% interval [[DL act_ft ps_tcnn_ctx block species]] to [[DH act_ft ps_tcnn_ctx block species]]).

![Figure 8](figures/fig8_high_resolution.png)

**Figure 8.** Species score of the high-resolution images with six types of input. The frozen network is DINOv2 and the fine-tuned network is ConvNeXt-Tiny. Lines are 95% intervals from resampled blocks.

### 4.6 Which species were predicted well

The exotic deciduous species were predicted best (Figure 9). The aerial network had F1 scores of [[V per_class.csv f1 label=Styphnolobium_japonicum source=act split=block level=species]] for *Styphnolobium japonicum*, [[V per_class.csv f1 label=Ulmus_parvifolia source=act split=block level=species]] for *Ulmus parvifolia* and [[V per_class.csv f1 label=Gleditsia_triacanthos source=act split=block level=species]] for *Gleditsia triacanthos*. The lowest scores were for *Zelkova serrata* and *Eucalyptus melliodora*, both at [[V per_class.csv f1 label=Zelkova_serrata source=act split=block level=species]]. *Zelkova serrata* also had the largest share of names removed by the screening. The aerial images had the highest score for [[V best_source_counts.csv classes source=act ,d]] of the 24 classes. PlanetScope was best for *Cupressus*, at [[V per_class.csv f1 label=Cupressus_spp source=ps split=block level=species]] compared with [[V per_class.csv f1 label=Cupressus_spp source=act split=block level=species]] for the aerial images.

![Figure 9](figures/fig9_per_species.png)

**Figure 9.** F1 score of each species with the best model of each source, for held-out 2 km blocks.

Eucalypts were easy to recognise as a genus but hard to separate from each other (Figure 10). The F1 score of the genus was [[V per_class.csv f1 label=Eucalyptus source=esri split=block level=genus]] - [[V per_class.csv f1 label=Eucalyptus source=act split=block level=genus]] for all four sources. When the species of a eucalypt was wrong, the aerial network predicted another eucalypt in [[V confusion_summary.csv share source=act item=wrong_eucalypts_named_other_eucalypt %0]] of cases. The most common confusion was between *Eucalyptus blakelyi* and *Eucalyptus melliodora*. Pines were also confused with other evergreen trees, which is consistent with the wrong pine names found in the third set of checks.

The sources agreed with each other more often than with the register. At the level of genus, two sources predicted the same class for [[V model_agreement.csv agree a=s2 b=esri split=block level=genus %0]] - [[V model_agreement.csv agree a=act b=esri split=block level=genus %0]] of the crowns. The agreement with the register name was [[V model_agreement.csv agree a=esri b=register split=block level=genus %0]] - [[V model_agreement.csv agree a=act b=register split=block level=genus %0]]. Wrong names in the register would cause this pattern, although the models may also share mistakes learned from the same names.

![Figure 10](figures/fig10_confusion.png)

**Figure 10.** Confusion between species for the aerial images and Sentinel-2 using the best model of each source, for held-out 2 km blocks. Rows add up to 100%. Grey lines separate native and exotic species.

### 4.7 Combining sources

Averaging the predictions of two sources gave a higher species score than either source alone, for all six pairs (Figure 11). The best pair was the aerial images with PlanetScope at [[S fuse_ps+act block species]], which is [[D fuse_ps+act act_ft block species +]] higher than the aerial images alone (95% interval [[DL fuse_ps+act act_ft block species]] to [[DH fuse_ps+act act_ft block species]]). All four sources together scored [[S fuse_s2+ps+act+esri block species]]. Sentinel-2 with the Esri images scored [[S fuse_s2+esri block species]], which was almost as good as the aerial images alone. Combining sources also helped in held-out districts, where all four sources together scored [[S fuse_s2+ps+act+esri lodo species]].

![Figure 11](figures/fig11_fusion.png)

**Figure 11.** Species score of each source and of the averaged predictions of two or more sources, for held-out 2 km blocks and held-out districts.

## 5. Discussion

### 5.1 Which images to use

The best source depends on the level of detail that is needed. For a map of native and exotic trees, the free Sentinel-2 series was about as good as any other source. For genus and species, the aerial images gave the best results. A single autumn survey with a frozen image network matched the common classifier on 24 months of Sentinel-2. PlanetScope was slightly better than Sentinel-2 for genus and species, which may not justify its cost where Sentinel-2 is already in use.

The four sources contain different information about species. The satellite series record the seasonal cycle in many bands, and both of these properties raised the scores. The high-resolution images contain few dates and three uncalibrated bands, so their crown colour alone gave the lowest scores. However, their pixels show the shape and texture of the crown, which made up for the missing bands and dates. This is consistent with the better results from averaging the predictions of different sources.

The two high-resolution series did not lead to the same conclusion. Their crown colours were equally useful, but the aerial images gave higher scores as soon as crown patterns were used. The Esri pixels are four to seven times wider than the aerial pixels, so most branches are not visible. The Esri images also cover a longer period and are less well aligned to the crowns. Where aerial surveys do not exist, the Esri archive with a fine-tuned network was about as good as PlanetScope. Sentinel-2 and the Esri archive together were almost as good as the aerial surveys, and neither needs an image purchase. The Esri terms of use would need to be checked before this archive is used for operational mapping.

### 5.2 Comparison with other cities and forests

Our small difference between PlanetScope and Sentinel-2 agrees with the results from Strasbourg, where the two satellites were within about 1% of each other (Latil et al. 2025). In Austrian forests, Sentinel-2 was better than PlanetScope (Daryaei et al. 2025). Forest trees often have neighbours of the same species, and we found that such neighbours help Sentinel-2 most. The 10 m pixels are therefore likely to be a smaller problem in forests than along streets. The benefit of combining PlanetScope with aerial images agrees with the results from Brussels (Neyns et al. 2024).

Our scores are lower than those in several of these studies. We tested in areas without training trees, gave every class the same weight and used names that are partly wrong. The random split shows the effect of the first choice, because it raised the Sentinel-2 score by [[@rand]]. Differences of this size are larger than any difference between our image sources, so published scores should only be compared when the test design is the same.

### 5.3 Tree registers as training data

Tree registers are a common source of names for urban species maps (Beery et al. 2022). In our sample, the images contradicted the leaf habit of about a quarter of the names. Some of these crowns belong to a neighbouring tree, and others may have been replanted since the register entry was made. Similar problems occur in other inventories. In a volunteer inventory at a university campus in Florida, only 57.8% of the trees had coordinates that were accurate enough to find the tree again (Hamilton et al. 2018).

The seasonal change in NDVI found most of the names with the wrong leaf habit at no extra cost. Sentinel-2 worked as well as PlanetScope for this purpose, so the same check can be applied to registers in other cities with deciduous and evergreen trees. Models trained on the remaining names agreed with the images for [[V leaf_habit_check.csv agree model=ps_all split=block test=all %0]] of the checked crowns, which is much higher than the register itself. Crowns where a model and the register disagree could therefore be used as a list for field checks.

### 5.4 Limitations

The remaining wrong names are the main limitation. The screening cannot find a wrong name within the evergreen or deciduous group, and many crowns named *Pinus radiata* were eucalypts. These errors reduce the scores of all sources, and they limit how well similar species can be compared. Our visual calls were made by a vision language model and should be repeated by a person with knowledge of the local trees.

The results are for one city and for mature crowns that are larger than about 100 m². Smaller crowns fill less of a 10 m pixel, so Sentinel-2 is likely to be less accurate for young trees. The sample also contains similar numbers of each class, while *Eucalyptus mannifera* alone makes up [[V class_counts.csv share species=Eucalyptus_mannifera %0]] of the crowns in these classes across the city. The scores therefore compare image sources, and the accuracy of a map of the whole city would be different.

## 6. Conclusion

We compared four image sources on the same [[V facts.csv value item=sample ,d]] tree crowns, classes and test areas in Canberra. All sources separated native from exotic trees well in areas without training trees. The 7.5 cm aerial images were the best source for species, followed by PlanetScope and the Esri satellite images at almost the same level, then Sentinel-2. Bands and dates mattered more than pixel size when only the mean colour of a crown was used. Pixel size mattered when an image network could use the pattern of the crown.

About a quarter of the names in the tree register were contradicted by the images. A simple check of the seasonal change in greenness removed most of these errors. For city governments, this means that existing aerial surveys and free satellite images can both help to extend a tree register and show which entries need a visit.

## Appendix A. Seasonal greenness and alternative test crowns

![Figure A1](figures/figA1_phenology.png)

**Figure A1.** Median NDVI in each month of 2024 and 2025 for the crowns of six genera that passed the screening, measured with Sentinel-2 and PlanetScope.

![Figure A2](figures/figA2_test_sets.png)

**Figure A2.** Species score in held-out 2 km blocks for five sets of test crowns, using the common classifier and the best model of each source. Lines are 95% intervals from resampled blocks.

## Data and code availability

The register of urban trees, the 2020 map of mature tree crowns and the aerial surveys are published by the ACT Government through ACTmapi (https://www.actmapi.act.gov.au). The aerial surveys have a CC BY 4.0 licence. Sentinel-2 surface reflectance is available from Digital Earth Australia (https://explorer.dea.ga.gov.au). Earlier releases of Esri World Imagery can be viewed in the Wayback archive (https://livingatlas.arcgis.com/wayback). PlanetScope images are commercial and cannot be redistributed.

The code for every step is in the folder `act_species_paper` of the project repository, which will be made public with the paper. The file `paper/numbers.csv` lists the numbers in the results with the result file that each one was read from.

## References

@@REFS@@
