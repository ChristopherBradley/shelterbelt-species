# Literature Review Report — Shelterbelt species-composition mapping

**Topic**: Distinguishing pine (*Pinus radiata*), eucalypt and mixed eucalypt–acacia shelterbelts from
multi-source remote sensing (Sentinel-2 time series, LiDAR structure, VHR aerial/satellite imagery)
over the ACT and surrounding NSW, with self-sourced / weak training labels.
**Brief**: `BRIEF.md`. **Target venue**: ISPRS JPRS.
**Run**: 2026-09-25 (NORA `lit-review`, sources: OpenAlex API [30 queries, 260 records cached in
`output/paper-cache/`], WebSearch [6 queries], Semantic Scholar API [8 DOI look-ups for missing
abstracts], prior-run cache `~/Projects/shelterbelts2/output/paper-cache/` [20 records]. Zotero /
Obsidian / local PDFs: not configured. `arxiv_fetch.py` absent → arXiv via OpenAlex + WebSearch.)

> Evidence quality note. Findings marked **[abs]** come from the paper's abstract; **[full]** from a
> fetched full text; **[snip]** from a search snippet only. Numbers are only quoted where the source
> stated them. Peer-reviewed vs preprint status is given in the table.

---

## 1. Findings

- **2026-09-25** — No published study maps shelterbelt/windbreak *species* from satellite data in
  Australia. The only shelterbelt species-classification papers (Jiang 2024 *Forests*; Liu 2024
  *Front. Plant Sci.*) use UAV RGB/hyperspectral/LiDAR over Chinese farmland belts — not scalable to
  150k+ patches per 2° tile.
- **2026-09-25** — Our three target classes (E. nitens / P. radiata / mixed native) are exactly the
  compositions Marais et al. 2022 (*AEE*, Tasmania) show to determine shelterbelt height, porosity,
  basal area and carbon — a species map is a prerequisite for scaling their ecosystem-service results.
- **2026-09-25** — Kattenborn et al. 2019 (*RSE*) already separated *P. radiata* and *A. dealbata*
  cover fractions from Sentinel-1/2 using UAV-derived (not field) labels in Chile — genus-level
  separability of two of our classes at 10 m is established; label-source innovation is the open part.
- **2026-09-25** — Geospatial foundation-model embeddings (AlphaEarth 64-d, Tessera 128-d, 10 m,
  annual) reach ~asymptotic tree-species F1 with ≤5 % of labels (Ball et al. 2026 *Sci. Remote Sens.*)
  and have an Australian (NSW wetland) precedent (Ryan et al. 2026 *RS*). Nobody has tested them on
  1–3-pixel-wide linear woody features.
- **2026-09-25** — Street-view + citizen-science photographs are a proven label/ID source for tree
  species in cities (Branson 2018; Wang 2025 — 8,681 SVI-derived "virtual plots"; Lake 2026 — 100
  genera, 23 cities from GSV + iNaturalist) and transfer to overhead imagery (Soltani 2022). Rural
  coverage of open street-level imagery (Mapillary/KartaView) in NSW is the untested constraint.
- **2026-09-25** — Sub-pixel species *fractions* from S2 time series with synthetically mixed training
  spectra (Klehr et al. 2025 *RSE*) is the natural formulation for a "mixed eucalypt–acacia" class.

---

## 2. Synthesis (2026-09-25)

### 2.1 Theme A — Sentinel-2 time-series tree-species mapping (temperate closed forest)

The mature core of the field. Grabska et al. 2019 (*RS*) mapped 9 species in the Polish
Carpathians from S2 time series with RF, showing that intra-annual phenology is the key
discriminant **[abs]**; Hemmerling et al. 2021 (*RSE*) built cloud-free 5-day S2 series with an
ensemble of RBF convolution filters and mapped main and minor species from single-species inventory
stands in Germany **[abs]**; Blickensdörfer et al. 2024 (*RSE*) produced a national German species
map from S1+S2 time series and NFI plots, explicitly addressing NFI plot-location and mixed-stand
label issues **[abs]**; Grabska-Szwagrzyk et al. 2024 (*ESSD*) released a 16-class Polish map from
seasonal spectral–temporal metrics in GEE **[abs]**. Xi et al. 2021 (*JSTARS*) and Liu et al. 2024
(*RS*) compared classifiers and time scales (monthly vs seasonal vs yearly composites); Mouret et al.
2025 (*RS*) show DL (1-D CNN / attention) beats RF under class imbalance — OA ≈95 %, macro-F1 ≈80 %
for 10 species in central France **[abs]**. Verhulst et al. 2024 (*RS*) quantify the *temporal
transferability* problem: models calibrated on one year lose accuracy on other years **[abs]**.
Lechner et al. 2022 (*RS*) find S1 adds little over S2 for 12 species in Austria but helps under
cloud **[abs]**. Kollert et al. 2020 (*JAG*) show one year of S2 land-surface-phenology metrics
suffices for 5 species groups (incl. Pinus, Larix, broadleaf) over 5,000 km² of Tyrol **[abs]**.
Klehr et al. 2025 (*RSE*) map sub-pixel species *fractions* by training an ANN on synthetically
mixed spectra from a small pure-sample library — a way to get mixed-class predictions from few
labels **[abs]**.

*Consensus*: multi-season S2 (esp. red-edge/SWIR, spring–autumn contrast) separates conifer vs
broadleaf almost trivially and separates species within a genus moderately; pure-stand reference
data are the bottleneck; RF/XGBoost are near-ceiling for balanced data, DL helps for rare classes.
*Gap for us*: every study works on closed-canopy stands ≥ several pixels wide. Shelterbelts are
1–3 S2 pixels wide, edge-dominated and mixed with pasture — an object-level (per-patch) aggregation
regime that the literature has not evaluated.

### 2.2 Theme B — Eucalyptus / Pinus / Acacia discrimination

Alonso et al. 2023 (*ISPRS JPRS*) compared S2, WorldView-3 and airborne LiDAR to separate *E.
nitens* from *E. globulus* in fragmented Galician plantations — the closest venue-match paper and
proof that ISPRS accepts intra-genus eucalypt discrimination **[abs]**. Forstmaier et al. 2020 (*RS*)
mapped eucalypt cover in Portugal with S2 + feed-forward NN trained on field + VHR labels **[abs]**;
Deng et al. 2020 (*RS*) identify short-rotation eucalypt plantations via rotation signatures in EVI
series + red-edge (Landsat/MODIS/S2, GEE) **[abs]**. Masemola et al. 2020a (*ISPRS JPRS*) and 2020b
(*JAG*) discriminate invasive Australian *Acacia mearnsii/dealbata* from native trees in KwaZulu-Natal
with S2 + PROSAIL-retrieved LAI/chlorophyll and identify the optimal S2 time window (acacia flowering
/ leaf-flush phenology) **[abs]**. Kattenborn et al. 2019 (*RSE*) is the key precedent: UAV imagery
used as the reference for *P. radiata*, *A. dealbata* and *Ulex* cover, upscaled to S1/S2 in Chile
**[abs]**. In Australia, Macintyre et al. 2019 (*JAG*) show multi-season S2 can map compositional
vegetation classes even in structurally homogeneous WA kwongan **[abs]**; Robinson et al. 2016
(*JAG*) tested WorldView-2 detection limits on an invasive plant target **[snip]**; Ye et al. 2021
(*JAG*) compare S2/PlanetScope/WV-2 for NZ indigenous forest classes **[abs]**; a 2025 *GIScience &
RS* paper maps Australian subalpine woodland cover/health from S2 geomedians (SVM OA 0.85) **[snip]**.

*Consensus*: Pinus vs Eucalyptus is spectrally/phenologically easy (evergreen conifer vs evergreen
broadleaf with different NIR/SWIR and seasonal amplitude); Eucalyptus vs Acacia is harder but
acacia's winter–spring flowering and paler canopy give a time-window signal. *No paper does the
three-way pine / eucalypt / mixed-acacia split, and none in Australian agricultural landscapes.*

### 2.3 Theme C — Shelterbelt / windbreak remote sensing

Shelterbelt RS is dominated by *extraction* (where belts are), *age* and *structure*, not species:
Deng et al. 2023 (*FFGC*) belt-oriented extraction from ZY-3 with RF + morphological thinning
**[abs]**; Deng et al. 2022 (*RS*) belt age from Landsat growth stages (n = 243 field ages) **[abs]**;
Burke et al. 2019 (*RS*) 54-year density change from historic aerial photos in North Dakota
**[abs]**; Liu et al. 2022 (*ERL*) shelterbelt structure → corn yield (+2.4 % within 1.2–15 H) from
Google Earth + S2 for 302 belts **[abs]**; Kučera et al. 2025 (preprint) optical porosity metrics
**[abs]**; the prior NORA run cached a 2026 *Forests* DL benchmark for linear shelterbelt mapping and
a 2026 NE-China 10 m shelterbelt extraction from S2 phenology **[snip]**. The two species papers
are UAV-scale: Jiang et al. 2024 (*Forests*) fuse UAV RGB + hyperspectral + LiDAR with a new ITC
delineation for dominant species in Chinese shelter forests **[abs]**; Liu et al. 2024 (*Front.
Plant Sci.*) adapt YOLOv7 for individual-tree species in belts **[abs]**. Marais et al. 2022 (*AEE*)
is the Australian motivator: in the Tasmanian Midlands, *E. nitens*, *P. radiata* and mixed-native
belts across three age classes differ systematically in height, porosity, basal area and carbon,
with species-specific trajectories **[snip]**.

*Gap*: no satellite-scale shelterbelt species product exists anywhere; the Australian
ecosystem-service literature needs one.

### 2.4 Theme D — Street-level and citizen-science imagery as species labels

Branson et al. 2018 (*ISPRS JPRS*) built a fully automated street-tree catalogue from Google aerial
+ street-view imagery with CNNs trained on municipal inventories **[abs]**; Choi et al. 2022 (*ISPRS
JPRS*) and Liu et al. 2023 (*CEUS*) extend to species detection and city-wide inventories
**[snip]**; Wang et al. 2025 (*Geo-spatial Inf. Sci.*) combine 866 inventory samples with 8,681
SVI-generated "virtual plots" to train a satellite (GF-5/6 + GEDI) species model — OA 77.9 %,
κ 0.75 **[abs]**; Lake et al. 2026 (*ISPRS Open J.*) train continental CV models on GSV +
iNaturalist for 100 genera in 23 cities, recovering 67 % of ground-truth street trees with strong
genus-dependent variance **[abs]**; Kim & Moghimi 2026 (arXiv) use satellite imagery to localise
candidates and then retrieve targeted street-level views, cutting annotation cost **[abs]**.
Soltani et al. 2022 (*ISPRS Open J.*) show CNNs trained on iNaturalist/Pl@ntNet photographs transfer
to species ID in UAV imagery — evidence that citizen-science photos are a usable label prior
**[abs]**. All are urban/GSV-based; none use open (Mapillary/KartaView) imagery in rural areas, and
none feed labels into a 10 m satellite classifier for agroforestry.

### 2.5 Theme E — Geospatial foundation-model embeddings

Ball et al. 2026 (*Sci. Remote Sens.*; bioRxiv v3 **[full]**): AlphaEarth (64-d) and Tessera
(128-d) annual 10 m embeddings vs S1+S2 seasonal composites for 18 species groups over 43,834
parcels in Trentino — weighted F1 0.83 vs 0.80, macro-F1 0.55 vs 0.50; **near-asymptotic accuracy
with ≤5 % of training parcels**; needs a non-linear downstream classifier (MLP macro-F1 0.55 vs
logistic 0.38); temporal transfer 2018→2019 costs −15 % weighted F1 for AlphaEarth (−9 % Tessera).
Ishikawa et al. 2025 (arXiv) compare Presto / AlphaEarth / TESSERA embeddings for Dutch NFI species
with few labels **[abs]**. Ryan et al. 2026 (*RS*) — Narran Lake, NSW — AlphaEarth + cluster-guided RF
matches a full S1/S2/topo workflow (OA 0.985–0.991) with cleaner maps and minimal preprocessing
**[abs]**. Ma et al. 2026 (*JAG*) benchmark AlphaEarth for agriculture: rivals local models but
"lacks transferability, interpretability and stability" **[abs]**. Ajewole & Bejide 2026 (preprint)
find AEF + multi-sensor fusion best for canopy height **[abs]**. The prior run cached GeoFM
ecological-mapping and PEFT papers (arXiv 2602.10720, 2504.17397) **[snip]**.

*Implication*: embeddings are the cheapest route to a label-efficient classifier on gadi (no DL
training, features precomputed globally 2017–2024/25). *Unknowns*: (i) whether a 10 m annual
embedding of a 1–2-pixel belt retains species signal or is dominated by pasture mixing; (ii) access —
AlphaEarth is served through Google Earth Engine (the user has a GEE account for the shelterbelts
app), Tessera via the Cambridge release; neither is on NCI.

### 2.6 Theme F — Weak / operational labels and label noise

Pires et al. 2025 (*JAG*) auto-annotate ALS trees with harvester production reports to train species
CNNs in Sweden — labels from operational data instead of field work **[abs]**; Burgert et al. 2022
(*TGRS*) characterise how thematic-product / crowdsourced label noise distorts multi-label RS
classifiers **[abs]**; Cheng et al. 2023 (*JAG*) map woody vegetation from image-level (weak) labels
**[abs]**. TreeSatAI (Ahlswede et al. 2023 *ESSD*), PureForest (Gaydon & Roche 2024 arXiv) and the
German S2 dataset (Freudenberg et al. 2025 *ESSD*, 387,775 NFI trees) all derive labels from
administrative inventories rather than new field work **[abs]**. Nobody combines *multiple*
heterogeneous open label sources (plantation polygons, occurrence records, street-level photos,
photo-interpretation) with source-aware weighting for species mapping.

### 2.7 Theme G — LiDAR structure for species

Lv et al. 2021 (*GRSL*) convex-hull descriptors for ALS species classification **[abs]**;
Mielczarek et al. 2022 (*RS*) dual-wavelength ALS for invasive *Acer negundo* **[abs]**; Hartling
et al. 2019 (*Sensors*) WV-2/3 + LiDAR DenseNet for urban species **[abs]**; Wan et al. 2021 (*RS*)
curve-matching fusion of VHR, time series and LiDAR **[abs]**; Schumacher et al. 2019 (*Forests*)
note broadleaf/conifer proportion cannot come from photogrammetric point clouds alone and must come
from S2 time series **[abs]**; Beloiu et al. 2023 (*RS*) Faster R-CNN on open aerial RGB for 4 species
**[abs]**. Our 1 m CHM/crown rasters (not point clouds) can supply crown size, height uniformity and
row regularity — plausible priors for pine plantations/windbreaks (uniform, conical, planted rows)
vs remnant eucalypt (irregular, multi-height).

### 2.8 Synthesis matrix

| Paper | Method | Data | Key metric | Finding | Limitation for us |
|---|---|---|---|---|---|
| Grabska 2019 *RS* | RF on S2 TS | Carpathians, 9 spp, inventory | high OA (multi-date ≫ single) | phenology drives separability | closed forest stands |
| Hemmerling 2021 *RSE* | RBF-filtered 5-day S2 TS, RF | Germany, pure stands | main spp mapped well, minor weaker | dense TS > composites | pure-stand labels |
| Blickensdörfer 2024 *RSE* | S1+S2 TS + NFI | Germany national | national map | NFI location noise handled | forest only |
| Mouret 2025 *RS* | 1-D CNN/attention vs RF | France, 10 spp | OA≈95 %, mF1≈80 % | DL wins under imbalance | needs many labels |
| Verhulst 2024 *RS* | RF/SVM/MLP cross-year | Flanders, 5 spp | accuracy drop across years | temporal transfer is a real risk | — |
| Klehr 2025 *RSE* | ANN on synthetic mixtures | Germany mixed forest | sub-pixel fractions | few pure samples suffice | fractions, not classes |
| Alonso 2023 *ISPRS* | S2 vs WV3 vs LiDAR | Galicia, 2 eucalypt spp | intra-genus separation | venue precedent | plantations, not belts |
| Masemola 2020 *ISPRS*/*JAG* | S2 + PROSAIL; TS window | KZN, Acacia vs native | optimal time window | acacia phenology signal | S. Africa |
| Kattenborn 2019 *RSE* | UAV labels → S1/S2 | Chile: P. radiata, A. dealbata, Ulex | species cover upscaled | non-field labels work | needs UAV |
| Marais 2022 *AEE* | field structure | Tasmania belts: E. nitens / P. radiata / mixed | structure differs by spp × age | motivates species map | no RS |
| Jiang 2024 *Forests* | UAV RGB+HSI+LiDAR, ITC | Chinese shelterbelts | dominant-spp classes | direct competitor (UAV) | not scalable |
| Liu 2024 *FPS* | YOLOv7 | Chinese shelterbelts | per-tree spp detection | UAV only | not scalable |
| Ball 2026 *SRS* | AEF/Tessera + MLP | Trentino, 18 spp, 43,834 parcels | wF1 0.83 vs 0.80; 5 % labels saturate | GeoFM label-efficient | stands; −15 % cross-year |
| Ryan 2026 *RS* | AEF + cluster-RF | Narran Lake NSW | OA 0.985 | AEF works in NSW | wetland veg |
| Ma 2026 *JAG* | AEF benchmark | US agriculture | rivals local models | unstable/opaque | — |
| Wang 2025 *GSIS* | RF on GF-5/6+GEDI, SVI virtual plots | Chinese city | OA 77.9 % | SVI → satellite labels | urban GSV |
| Lake 2026 *ISPRS Open* | CV on GSV+iNaturalist | 23 N-Am cities, 100 genera | 67 % recall | citizen photos train genus ID | urban |
| Soltani 2022 *ISPRS Open* | CNN transfer from iNat/Pl@ntNet | UAV | species ID from photos | photo prior transfers | UAV scale |
| Pires 2025 *JAG* | ALS + harvester labels, CNN | Sweden | species CNN | operational labels | point clouds |
| Freudenberg 2025 *ESSD* | NFI-labelled S2 TS | Germany 387,775 trees | dataset | inventory labels at scale | Europe |
| TreeSatAI 2023 *ESSD* / PureForest 2024 | multi-sensor benchmarks | Germany / France | datasets | admin labels | Europe |

### 2.9 Consensus, contradictions, geographic bias

- **Consensus**: S2 multi-season features separate genera reliably; label quantity/purity is the
  binding constraint; RF/XGBoost suffice unless classes are rare; GeoFM embeddings are the current
  label-efficiency frontier; street-level/citizen imagery is a legitimate species label source.
- **Contradictions**: S1's value (Lechner 2022: marginal; Blickensdörfer 2024: useful nationally);
  GeoFM stability (Ball 2026: strong but −15 % cross-year; Ma 2026: "lacks stability"); DL vs RF
  (Mouret 2025 favours DL under imbalance; most others find RF adequate).
- **Geographic bias**: Europe (Germany, Poland, Austria, France, Belgium, Spain) and China dominate;
  Australian species work is sparse (WA kwongan, NSW wetlands, subalpine) and the *Acacia* work is
  South African. Agricultural-landscape linear features are almost absent.

---

## 3. Gap Analysis (Novelty × 0.4 + Feasibility × 0.35 + Impact × 0.25; 1–10)

| Rank | Dimension | Gap | N | F | I | Score |
|---|---|---|---|---|---|---|
| 1 | Methodological | **GeoFM embeddings (AlphaEarth/Tessera) for 1–3-pixel-wide linear woody features** — tested only on stands, wetlands, crops; unknown whether annual 10 m embeddings retain species signal under pasture mixing; object-level aggregation per belt untested | 8 | 9 | 7 | **8.10** |
| 2 | Methodological | **Object-level species attribution of narrow, mixed-age shelterbelts** from S2 phenology + LiDAR crown structure (row regularity, height uniformity) — all S2 species work assumes closed stands | 8 | 8 | 8 | **8.00** |
| 3 | Geographic | **First Australian shelterbelt species map**; genus-level Pinus / Eucalyptus / Acacia separation in agricultural NSW/ACT untested (closest: Chile, S. Africa, Tasmania field study) | 7 | 9 | 8 | **7.95** |
| 4 | Data | **Zero-field-campaign label synthesis** from heterogeneous open sources (ABARES NPI plantation polygons 2020-21 for softwood/hardwood; NSW SVTM PCTs; FCNSW estate; ALA/iNaturalist occurrences; Mapillary/KartaView + vision-model ID; VHR photo-interpretation) with source-aware weighting and label-noise handling | 8 | 7 | 8 | **7.65** |
| 5 | Temporal | **Multi-year embedding/phenology agreement (2017–2025) as a free consistency filter** — species is time-invariant, so cross-year disagreement flags label noise or belt change; addresses the Verhulst/Ball temporal-transfer weakness | 7 | 9 | 6 | **7.45** |
| 6 | Validation | Spatially blocked CV with accuracy stratified by label source and belt width; confusion matrices per class as required by the brief | 6 | 9 | 6 | 6.95 |
| — | Equity | Not applicable beyond open-data/no-commercial-imagery constraint (all sources here are open) | — | — | — | — |

**Top-5 gaps carried into idea generation: 1, 2, 3, 4, 5.** Gap 6 is a design requirement rather
than a research contribution and must be built into every idea.

---

## 4. Literature table (abridged; full metadata in `output/paper-cache/openalex_*.json`)

| Paper | Venue / status | Method | Key result | Relevance to us | Source |
|---|---|---|---|---|---|
| Grabska et al. 2019 | *Remote Sensing* (PR) | S2 TS + RF, 9 spp | phenology-driven separability | baseline feature design | OpenAlex |
| Hemmerling et al. 2021 | *RSE* (PR) | dense 5-day S2 TS | main spp well mapped | dense-TS features | OpenAlex/S2 |
| Blickensdörfer et al. 2024 | *RSE* (PR) | S1+S2 TS + NFI | national species map | inventory-label handling | OpenAlex |
| Grabska-Szwagrzyk et al. 2024 | *ESSD* (PR) | seasonal STMs in GEE | 16-class Poland map | STM feature recipe | OpenAlex |
| Mouret et al. 2025 | *Remote Sensing* (PR) | DL vs RF, imbalanced | OA≈95 %, mF1≈80 % | rare-class handling | OpenAlex/Web |
| Verhulst et al. 2024 | *Remote Sensing* (PR) | cross-year transfer | accuracy drops across years | multi-year design | OpenAlex |
| Klehr et al. 2025 | *RSE* (PR) | synthetic mixtures → fractions | few pure samples suffice | "mixed" class formulation | OpenAlex |
| Kollert et al. 2020 | *JAG* (PR) | LSP metrics, 1 yr S2 | 5 groups incl. Pinus | single-year sufficiency | OpenAlex |
| Lechner et al. 2022 | *Remote Sensing* (PR) | S1 vs S2, RF | S1 marginal | skip S1 unless cloud | OpenAlex |
| Alonso et al. 2023 | *ISPRS JPRS* (PR) | S2 / WV3 / LiDAR | E. nitens vs E. globulus | venue precedent, eucalypt | OpenAlex |
| Forstmaier et al. 2020 | *Remote Sensing* (PR) | S2 + FFNN | eucalypt cover, Portugal | eucalypt spectral prior | OpenAlex |
| Deng et al. 2020 | *Remote Sensing* (PR) | EVI rotation + red-edge | eucalypt plantations | plantation signal | OpenAlex |
| Masemola et al. 2020a/b | *ISPRS JPRS* / *JAG* (PR) | S2 + PROSAIL; TS window | Acacia vs native | acacia phenology window | OpenAlex/S2 |
| Kattenborn et al. 2019 | *RSE* (PR) | UAV labels → S1/S2 | P. radiata, A. dealbata cover | non-field labels precedent | OpenAlex/S2 |
| Macintyre et al. 2019 | *JAG* (PR) | multi-season S2 | WA compositional classes | Australian S2 precedent | OpenAlex |
| Ye et al. 2021 | *JAG* (PR) | S2/Planet/WV2 | NZ forest classes | sensor comparison | OpenAlex |
| Marais et al. 2022 | *AEE* (PR) | field structure | spp × age → structure | motivation, same 3 classes | OpenAlex/Web |
| Jiang et al. 2024 | *Forests* (PR) | UAV RGB+HSI+LiDAR | shelterbelt dominant spp | direct (UAV) competitor | OpenAlex |
| Liu et al. 2024 | *Front. Plant Sci.* (PR) | YOLOv7 | shelterbelt tree spp | UAV competitor | OpenAlex |
| Deng et al. 2023 / 2022 | *FFGC* / *RS* (PR) | belt extraction; age | belt objects; age | belt-object handling | OpenAlex |
| Liu et al. 2022 | *ERL* (PR) | GE + S2 structure→yield | +2.4 % yield | downstream use case | OpenAlex |
| Ball et al. 2026 | *Sci. Remote Sens.* (PR; bioRxiv) | AEF/Tessera + MLP | wF1 0.83; 5 % labels | label-efficient features | OpenAlex/Web[full] |
| Ishikawa et al. 2025 | arXiv (preprint) | Presto/AEF/TESSERA | few-label NFI species | embedding comparison | OpenAlex/Web |
| Ryan et al. 2026 | *Remote Sensing* (PR) | AEF + cluster-RF, NSW | OA 0.985 | AEF in NSW | OpenAlex |
| Ma et al. 2026 | *JAG* (PR) | AEF ag benchmark | rivals local; unstable | caveats | OpenAlex |
| Wang et al. 2025 | *Geo-spatial Inf. Sci.* (PR) | SVI virtual plots → RF | OA 77.9 % | SVI→satellite labels | OpenAlex |
| Lake et al. 2026 | *ISPRS Open J.* (PR) | GSV + iNaturalist CV | 100 genera, 67 % recall | citizen-photo genus ID | OpenAlex |
| Kim & Moghimi 2026 | arXiv (preprint) | satellite→targeted SVI | annotation-efficient | SVI retrieval strategy | OpenAlex/Web |
| Branson et al. 2018 | *ISPRS JPRS* (PR) | aerial + GSV CNN | street-tree catalogue | multi-view species ID | OpenAlex/S2 |
| Soltani et al. 2022 | *ISPRS Open J.* (PR) | iNat photo transfer | UAV species ID | photo prior transfers | OpenAlex |
| Pires et al. 2025 | *JAG* (PR) | harvester-labelled ALS | species CNN | operational weak labels | OpenAlex |
| Burgert et al. 2022 | *TGRS* (PR) | label-noise analysis | noise types matter | label-noise design | OpenAlex |
| Ahlswede et al. 2023 | *ESSD* (PR) | TreeSatAI benchmark | 20 spp, multi-sensor | benchmark recipe | OpenAlex |
| Gaydon & Roche 2024 | arXiv (preprint) | PureForest ALS+VHR | 18 spp, 339 km² | LiDAR+VHR benchmark | OpenAlex |
| Freudenberg et al. 2025 | *ESSD* (PR) | NFI-labelled S2 TS | 387k trees | inventory labels at scale | OpenAlex/Web |
| Lv 2021; Mielczarek 2022; Hartling 2019; Wan 2021; Schumacher 2019; Beloiu 2023 | PR | LiDAR / fusion species | structure ≠ genus alone | LiDAR as prior, not sole cue | OpenAlex |

---

## 5. Narrative summary

Tree-species mapping from Sentinel-2 time series is a mature, Europe-centric literature: with
pure-stand inventory labels, seasonal spectral–temporal metrics and a tree ensemble, genus-level
separation is routine and species-level separation reaches OA in the high 80s–90s. Its recurring
weaknesses are exactly the ones our setting amplifies — dependence on abundant, clean, pure-stand
labels; poor temporal transferability; and an implicit assumption that the target object is a
closed-canopy stand several pixels wide. None of it has been applied to agricultural shelterbelts,
which are 10–30 m wide linear features whose 10 m pixels are mixed with pasture.

Genus-level discrimination of our three groups has piecemeal precedent: *P. radiata* and
*A. dealbata* cover from S1/S2 with UAV-derived labels in Chile (Kattenborn 2019), *Acacia* vs
native trees in South Africa via phenological time windows (Masemola 2020), eucalypt plantations
and even intra-genus eucalypt species from S2/WV-3/LiDAR in Iberia (Forstmaier 2020; Alonso 2023).
The Tasmanian field study of Marais et al. (2022) shows that precisely these compositions
(*E. nitens* / *P. radiata* / mixed native) drive shelterbelt structure and ecosystem services —
so a species layer is what converts the existing national shelterbelt product into an
ecosystem-service product.

Two 2025–26 developments change the cost structure. First, geospatial foundation-model embeddings
(AlphaEarth, Tessera) deliver near-asymptotic species accuracy with ~5 % of the labels a
conventional S2 workflow needs, work in NSW, and require no GPU training — but have never been
evaluated on narrow linear features, and carry temporal-stability caveats. Second, street-level and
citizen-science imagery has matured into a legitimate species-label source (virtual inventory plots,
continental genus classifiers, photo-to-overhead transfer), though only in cities with Google Street
View. Operational/administrative data (plantation inventories, harvester records, NFI) are the
other proven zero-field label route.

The unoccupied space is therefore: an object-level (per-belt) species classifier for Australian
shelterbelts that fuses phenological S2 metrics and/or foundation-model embeddings with LiDAR crown
structure, trained on a synthesised label set drawn from open sources (ABARES plantation polygons,
NSW/ACT vegetation and asset data, ALA/iNaturalist occurrences, open street-level imagery with
vision-model identification, VHR photo-interpretation) with explicit label-provenance weighting and
spatially blocked, source-stratified validation. Multi-year (2017–2025) agreement offers a free
consistency check because species composition is stable over the period.

## 6. Label-source landscape (for idea feasibility; verify in `/data-download`)

| Source | What it gives | Access | Expected value |
|---|---|---|---|
| ABARES *Australia's plantations 2020-21* (NPI) | commercial plantation polygons, softwood (≈ *P. radiata* in NSW/ACT) vs hardwood | ZIP download, agriculture.gov.au | high-confidence **pine** labels; plantation *edges* resemble belts |
| Forestry Corporation NSW open data | state-forest plantation estate (178k ha radiata) | ArcGIS open-data portal | pine labels |
| NSW SVTM (C2.0.M2.2, Dec 2025) | 5 m PCT raster of *native* vegetation | SEED / ArcGIS REST | eucalypt / acacia-dominated PCTs → **eucalypt** and **mixed** priors |
| ACT vegetation / ACTmapi layers | ACT native vegetation, tree assets | ArcGIS FeatureServer | ACT-side priors |
| ALA / iNaturalist / GBIF occurrences | geolocated species records (*Pinus radiata*, *Eucalyptus* spp., *Acacia* spp.) | API, CC-BY | sparse point labels; roadside bias helps for belts |
| Mapillary / KartaView | open street-level imagery | API (Mapillary requires free token) | rural NSW coverage unknown — key risk for the VLM route |
| ACTmapi aerial (0.05–0.24 m), Esri Wayback (0.24–0.49 m) | VHR chips | documented in repo | photo-interpretation gold set; crown texture features |
| LiDAR CHM/crowns (`lidar_merged`, ACT 2015/20/25) | 1 m structure | on disk | structural priors, validation of belt geometry |
| AlphaEarth (GEE) / Tessera | 64-/128-d annual 10 m embeddings 2017–2024 | GEE export (user has GEE account) / Cambridge release | label-efficient features; access from gadi to be engineered |
