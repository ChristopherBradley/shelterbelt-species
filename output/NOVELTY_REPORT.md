# NOVELTY REPORT — shelterbelt-species umbrella paper

**Date**: 2026-09-25 (AEST)
**Reviewer**: independent novelty-check agent (Codex MCP unavailable; this agent is the sole external reviewer).
**Claims audited**: C1–C6, taken verbatim from `output/idea-gen/PREREGISTRATION.md` §Claim 1 / §Claim 2 /
§Supporting analyses and `output/idea-gen/DEVILS_ADVOCATE_REVIEW.md` §A, §D.
**Inputs read before searching**: `output/IDEA_REPORT.md`; `DEVILS_ADVOCATE_REVIEW.md` §A (S1–S6) and §D;
`LIT_REVIEW_REPORT.md` §2.8, §2.9, §4; `PREREGISTRATION.md` (sha256 `fe7b4656…`). Prior work already recorded in
§2.8/§4 is **not re-discovered** below; it is cited only where a delta statement needs it.

## Method and search budget

| Source | Calls | Notes |
|---|---|---|
| OpenAlex CLI (`tools/openalex_fetch.py`) | **48** search/get calls | 21 `--tight` (title+abstract only), 4 `--sort date` sweeps for 2025–2026, 23 relevance/`get` lookups. Hit a 429 on the final call; all substantive queries completed. |
| WebSearch (arXiv / preprints / grey lit) | **24** queries | ≥ 3 distinct formulations per claim, all with 2024–2026 year terms. |
| WebFetch (abstract verification) | **14** attempts, **11** successful | 3 publisher 403s (ScienceDirect, MDPI, Semantic Scholar UI) worked around via arXiv mirrors / OpenAlex. |
| Local abstract cache (`output/paper-cache/*.json`, 293 files) | 4 keyword greps | `hedgerow\|windbreak\|shelterbelt` (20 hits), `conformal` (2), `mapillary\|street view` (10), `alphaearth\|tessera` (15). |

Concurrent-work window checked for every claim: **2026-03-25 → 2026-09-25** (last 6 months). Two genuinely
concurrent preprints were found and are flagged below (one dated **2026-09-23**, two days before this report).

---

## C1. Width-resolved genus attribution of woody agricultural patches at 10 m (F1 as a continuous function of object width in Sentinel-2 pixels)

**Queries run (12).** OpenAlex: "tree species classification accuracy as a function of object width linear woody
features"; "minimum mapping unit Sentinel-2 small woody features hedgerow width"; "hedgerow tree species mapping
Sentinel-2 10 m linear features"; "effect of patch size on classification accuracy mixed pixel narrow vegetation";
`--tight` "width-dependent classification accuracy linear woody vegetation" (**0 hits**); `--tight` "small woody
features tree species Sentinel-2" (**2 hits total**); `--tight` "object size dependence accuracy land cover
classification spatial resolution" (**1 hit**); "shelterbelt windbreak species composition satellite mapping";
`--tight` "trees outside forests species classification agricultural landscape" (**4 hits, none relevant**);
`--tight` "fragmented stands small patches Sentinel-2 species classification accuracy decline" (**0 hits**);
`--tight` "influence of stand size on tree species classification accuracy satellite" (**0 relevant**); "polygon size
minimum stand area tree species map accuracy assessment stratified by size". WebSearch: "tree species classification
accuracy versus hedgerow width Sentinel-2 minimum object width 2025"; "'width' degradation curve species
classification linear woody features remote sensing 2025 2026"; "'minimum object width' OR 'minimum mapping width'
species classification Sentinel-2 pixels linear vegetation threshold study"; "'as a function of' object width OR
patch size species classification F1 stratified accuracy narrow trees satellite 2026".

**Closest prior work**

| Title (exact) | Venue, year | DOI / id | Delta (one line) |
|---|---|---|---|
| "Sentinel-2's Potential for Sub-Pixel Landscape Feature Detection" (Radoux, Chomé, Jacques, Waldner, Bellemans, Matton, Lamarche, d'Andrimont, Defourny) | *Remote Sensing* 8(6):488, 2016 | 10.3390/rs8060488 | **The conceptual ancestor.** Derives a *minimum object size for accurate detection* from spectral separability + an empirical PSF (roads 3 m, small water bodies 11 m diameter) — but it is a simulation framework for binary foreground/background **detection**, not measured multi-class genus attribution F1 on real annotated objects. |
| "Is sub-metre resolution necessary for cocoa mapping? A landscape-stratified evaluation of very high resolution imagery, decametric Earth Observation inputs, and operational products in Cote d'Ivoire" (Orlowski, Sabo, Meroni, Verhegghen, Belgiu, Rembold) | arXiv, 2026-07-09 | arXiv:2607.08945 | **Closest concurrent framing.** Stratifies accuracy across *tree cover density and landscape fragmentation* gradients (2,821 reference points) and finds the VHR-vs-decametric gap **grows with fragmentation**; uses TESSERA (F1 = 0.86) and AlphaEarth. Strata are area-level landscape covariates, **not per-object width in pixels**, and the task is cocoa presence, not genus. |
| "Detection of Invasive Black Locust (*Robinia pseudoacacia*) in Small Woody Features Using Spatiotemporal Compositing of Sentinel-2 Data" (Rusňák, Halabuk, Halada, Hilbert, Gerhátová) | *Remote Sensing* 14(4):971, 2022 | 10.3390/rs14040971 | One invasive species in SWF, OA 89.10–91.47 %; compares compositing schemes, **no width axis and no width-binned accuracy**. |
| "Automatic differentiation of Eucalyptus species through Sentinel-2 images, Worldview-3 images and LiDAR data" (Alonso, Rodríguez-Dorna, Picos, Armesto) | *ISPRS JPRS*, 2023 | 10.1016/j.isprsjprs.2023.12.010 | Intra-genus *E. nitens* vs *E. globulus* in "highly fragmented" Galician plantations; fragmentation is stated as motivation but accuracy is **never stratified by stand size or object width**. |
| "Mapping and Classification of Trees Outside Forests using Deep Learning" | arXiv, 2025-10 | arXiv:2510.25239 | 0.2 m aerial, four **geometry** classes (Forest / Patch / Linear / Tree); reports Linear F1 dropping 0.15–0.17 across regions. Geometry is a 4-level categorical *target*, not a continuous accuracy covariate, and the task is geometry, not species. |
| "Towards Generalizable Mapping of Hedges and Linear Woody Features from Earth Observation Data: a national Product for Germany" (Hoeser, Huber-Garcia, Asam, Gessner, Kuenzer) | *Science of Remote Sensing*, 2026 (arXiv 2026-04-29) | arXiv:2604.27247 · PII S2666017226001276 | National linear-woody-feature product at 0.73/1/3 m — **detection only, no species/genus**, no width-resolved accuracy. |
| "Hedgementation = Hedgerow Segmentation: A Remote Sensing Benchmark" | arXiv, 2026-06-22 | arXiv:2606.23615 | Country-scale French hedgerow benchmark at 10 m with spatial/climatic generalisation splits — **segmentation only**. |
| "Hedgerows Monitoring in Remote Sensing: A Comprehensive Review" (Alizadeh Pirbasti, McArdle, Akbari) | *IEEE Access*, 2024 | 10.1109/access.2024.3485512 | Review of the whole hedgerow-RS field; confirms species/genus attribution of hedgerows is an unaddressed task. |

**Concurrent work (last 6 months).** Orlowski et al. (2026-07-09) and Hedgementation (2026-06-22) are both inside the
window. Neither produces an F1-vs-object-width curve for species. A `--sort date` sweep of "small woody features
linear woody features mapping agricultural landscape" from 2025 returned **zero** width-stratified species papers in
the top 15 by date.

**Verdict: NOVEL — 7/10.**
*What makes it different*: nobody has measured genus-attribution F1 as a **continuous function of the object's own
width in sensor pixels** on real, individually delineated woody objects — the existing literature either simulates a
detection limit (Radoux 2016), stratifies by an area-level fragmentation index (Orlowski 2026), or treats geometry as
a class to be predicted (arXiv:2510.25239).
*Novelty caveat that must be conceded in the paper*: the **idea** that object geometry controls attributability is
not new — it is explicit in Radoux 2016 and, three months ago, in Orlowski 2026. The contribution is the measurement,
not the insight.

---

## C2. Do annual 10 m GeoFM embeddings (Tessera / AlphaEarth) retain genus-discriminative information inside narrow linear woody features, vs hand-crafted seasonal S2 phenology — including object-level aggregation operators?

**Queries run (11).** OpenAlex `--tight`: "AlphaEarth embeddings" (172 hits, top-20 scanned); "TESSERA embeddings
Earth representation" (5 hits); "foundation model embeddings object-based aggregation parcel polygon classification"
(`--sort date`, 2026); "agroforestry hedgerow species composition classification embeddings Sentinel" (`--sort date`,
9 hits, **none relevant**); "geospatial foundation model embeddings tree species mapping" (`--sort date`). WebSearch:
"AlphaEarth Tessera embeddings linear features hedgerows narrow objects species classification 2026"; "arXiv 2026
AlphaEarth embeddings mixed pixels sub-pixel narrow objects limitations agroforestry"; "'AlphaEarth' OR 'TESSERA'
embeddings agroforestry hedgerow windbreak narrow linear woody 2026 evaluation"; "arxiv 2026 shelterbelt OR windbreak
OR hedgerow species classification foundation model embeddings Sentinel-2 farm".

**Closest prior work**

| Title (exact) | Venue, year | DOI / id | Delta |
|---|---|---|---|
| "From Pixels to Patches: Pooling Strategies for Earth Embeddings" (Corley, Robinson, Becker-Reshef, Lavista Ferres) | arXiv, 2026-03-02 (rev. 03-26) | arXiv:2603.02080 | **Directly pre-empts the aggregation-operator arm.** Benchmarks **11 training-free pooling methods + 2 fitted baselines** across AlphaEarth, OlmoEarth and Tessera on 81,000 embedding GeoTIFFs; finds richer pooling (stats min/max/mean/std; covariance) **reduces the geographic generalisation gap by > 50 % vs mean pooling** and adds up to 6 % accuracy on spatial splits. The preregistered operator set (mean / median / centreline-pixel / core-erosion) **excludes both winners**. |
| "Geospatial embeddings detect old-growth forests but buffered spatial validation narrows their advantage over Sentinel features" (Ratsakatika, Zotta, Keshav, Lines) | arXiv, **2026-09-23** | arXiv:2609.28194 | **Two days old.** AlphaEarth + TESSERA v2 vs hand-crafted S1/2 over 211,893 ha; TESSERA's advantage collapses from **+0.08 to +0.04 PR-AUC (non-significant)** under 10 km buffered train–test separation. Pre-empts a large part of "the feature family is second-order to the width axis" — but on old-growth *stands*, with no narrow-object or width analysis. |
| "Is sub-metre resolution necessary for cocoa mapping? …" | arXiv, 2026-07-09 | arXiv:2607.08945 | TESSERA/AEF evaluated under a **fragmentation gradient** — the nearest existing test of GeoFM behaviour as objects get harder. Not width, not species. |
| "Assessing the Effectiveness of Deep Embeddings for Tree Species Classification in the Dutch Forest Inventory" (Ishikawa, Bonannella, Lerink, Rußwurm) | arXiv, 2025-08-26 (v3 2026-08-13) | arXiv:2508.18829 | Presto / AlphaEarth / TESSERA vs hand-crafted on Dutch NFI: embeddings **+7–9 pp OA, up to +17 pp macro-F1**. Plot/stand scale only — this is the effect size C2 predicts will *not* survive at ≤ 3 px. |
| "Evaluating the Efficacy of AlphaEarth Embeddings for Tree Species Mapping in Complex Terrain" | *IEEE JSTARS*, 2026 | 10.1109/jstars.2026.3699640 | AEF alone OA 79 % vs 73 % for multi-source hand-crafted; combining the two adds **nothing** (also 79 %). Stands in Sichuan; no object geometry. |
| "Evaluating AlphaEarth Foundation Embeddings for Pixel- and Object-Based Land Cover Classification in Google Earth Engine" | Preprints.org, 2025 | 10.20944/preprints202511.2172.v1 | Pixel- vs object-based AEF (+≈5 pp OA over spectral indices); object-based helps boundaries. Land cover, 1,930 ha, no width axis. |
| "Harvesting AlphaEarth: Benchmarking the geospatial foundation model for agricultural downstream tasks" (Ma et al.) | *JAG*, 2026 | 10.1016/j.jag.2026.105258 | Already in §4. AEF "rivals local models but lacks transferability, interpretability, and stability". |
| "Earth Embeddings" (Stewart, Fang, Corley, Zhu) | arXiv, 2026-08-04 | arXiv:2608.03410 | Book-chapter review of embedding products; notes "pooling, fusion, or spatial transfer limit performance" — the framing this claim should attach to. |
| "TESSERA v2: Scaling Pixel-wise Earth Foundation Models" (Feng et al.) | arXiv, 2026-07-04 | arXiv:2607.03949 | Confirms the architecture is advertised as **pixel-wise**, i.e. the devil's-advocate caveat in §A(S4)(iii) is correct and must be stated. |

**Concurrent work (last 6 months).** Three items: arXiv:2609.28194 (2 days), arXiv:2607.08945 (2.5 months),
arXiv:2608.03410 (1.7 months). Plus arXiv:2603.02080 at the 6-month boundary. This claim is in the most crowded
space of the six and is getting more crowded monthly.

**Verdict: NOVEL — 7/10** (narrow-object arm), **INCREMENTAL** (aggregation-operator arm considered alone).
*What makes it different*: every published GeoFM-vs-phenology species comparison is on stands, parcels, plots or
wetlands several pixels across; none asks whether the embedding survives an object 1–3 pixels wide, where the
embedding vector is itself a mixture of tree and pasture.
*Required change*: the aggregation arm can no longer be claimed as new. Cite Corley 2026 and restrict the claim to
the two operators Corley does **not** test because they are only defined for elongated objects — **centreline-pixel**
and **core (1-ring erosion)** — and add `stats` (min/max/mean/std) as the strong baseline, which is free post-hoc on
already-saved per-pixel embeddings. Reporting "mean vs median" alone in 2026 will read as unaware of the literature.

---

## C3. Accuracy "tax" of borrowing labels across object geometry (ABARES plantation interiors → farm belts) and cheap corrections (edge-only training, width-matched weights, CORAL)

**Queries run (9).** OpenAlex: "domain adaptation forest inventory labels transfer plantation to agricultural trees
species classification"; `--tight` "training on plantation labels transfer accuracy loss scattered trees" (**0 hits**);
"CORAL correlation alignment domain adaptation tree species classification Sentinel"; `--tight` "geometry mismatch
weak labels object shape transfer remote sensing classification" (**0 hits**); `--tight` "stand edge pixels training
samples mixed edge effect species classification accuracy" (**0 hits**); "national plantation inventory polygons weak
supervision label noise species mapping"; `--tight` "transferability species classification model plantation to
non-plantation trees accuracy" (**0 hits**); `--tight` "label geometry bias training polygons accuracy remote sensing
weak supervision" (**0 hits**); "harvester data forest inventory weak labels species deep learning Sweden".
WebSearch: "domain shift training forest stand labels testing linear features trees outside forest accuracy penalty
2025"; "'trees outside forests' species classification transfer from forest training data accuracy drop 2026 remote
sensing"; "quantifying accuracy loss transferring model trained on large homogeneous polygons to small fragmented
objects remote sensing 2025 2026"; "'edge pixels' training samples improve transfer to narrow features domain
adaptation CORAL importance weighting land cover 2025".

**Five of nine `--tight` queries returned literally zero hits.** This is the emptiest region searched.

**Closest prior work**

| Title (exact / abbreviated) | Venue, year | DOI / id | Delta |
|---|---|---|---|
| Pires et al., harvester-report-labelled ALS species CNN | *JAG*, 2025 | (in §4) | Operational weak labels, but the label and the target share geometry (both are stands); no transfer tax is measured. |
| Blickensdörfer et al., national S1+S2 species map with NFI | *RSE*, 2024 | (in §4) | Handles NFI **plot-location** noise (positional), not **object-geometry** mismatch. |
| Burgert et al., label-noise typology | *TGRS*, 2022 | (in §4) | Taxonomy of noise types; geometry-induced covariate shift is not one of them. |
| "Tree Species Mapping on Sentinel-2 Satellite Imagery with Weakly Supervised Classification and Object-Wise Sampling" | *Forests* 12(10):1413, 2021 | 10.3390/f12101413 | Object-wise sampling under weak supervision — the nearest methodological neighbour; same-geometry source and target. |
| "Mapping and Classification of Trees Outside Forests using Deep Learning" | arXiv:2510.25239, 2025 | — | Reports a **geographic** transfer drop for the Linear class (F1 −0.15, −0.17). Geographic, not geometric, and no correction is attempted. |
| "How reliable are remote sensing maps calibrated over large areas? A matter of scale?" (Ramirez Luigui, Renaud, Vega) | arXiv:2408.03953, 2024 | — | "Scale" here is **calibration extent**, not object size; forest basal area, not species. Checked and ruled out as a competitor. |

**Concurrent work (last 6 months).** None found. No paper in the window quantifies a geometry-domain transfer tax
with an identification control, and none proposes edge-rind training as the correction.

**Verdict: NOVEL — 8/10.** *The most novel of the six claims.*
*What makes it different*: the literature quantifies label noise (positional, thematic) and geographic transfer, but
no one has isolated **object geometry** as the transfer axis, run the within-estate interior-vs-edge control that
identifies it, or tested edge-rind training as a near-zero-cost correction. Every country with a plantation inventory
and no farm-tree inventory faces exactly this.
*Risk note (not a novelty issue)*: this is the claim gated at T+4.5 on ≥ 80 + ≥ 80 VLM-verified belts. Novelty is
high; delivery probability is the binding constraint, and the devil's advocate scored feasibility 5/10.

---

## C4. Pre-registered, blind-calibrated VLM photo-interpretation of sub-metre Wayback chips → genus labels, with a measured confidence-precision table against independent inventory labels

**Queries run (10).** OpenAlex `--tight`: "vision language model annotation remote sensing labels" (42 hits, 15
scanned); `--tight` "multimodal large language model land cover annotation reference data" (**0 hits**); "large
language model photo interpretation very high resolution satellite image labelling training data". WebSearch:
"vision language model GPT-4o annotator remote sensing reference labels replace human photo interpretation 2026";
"'tree species' identification GPT-4 vision aerial imagery chips VLM labels conifer broadleaf 2025 2026"; "LLM
annotator confidence calibration precision remote sensing training labels reliability 2026 study"; "'Collect Earth'
OR 'Geo-Wiki' visual interpretation replaced by GPT vision model reference sample accuracy assessment 2025 2026";
"multimodal LLM visual interpretation generate reference samples land cover validation agreement with human
interpreters 2025 2026 remote sensing"; "vision language model interprets satellite image chips to create training
labels tree genus conifer broadleaf pre-registered protocol 2026".

**Closest prior work**

| Title (exact) | Venue, year | DOI / id | Delta |
|---|---|---|---|
| "GlobalGeoTree: A Multi-Granular Vision-Language Dataset for Global Tree Species Classification" (Mu et al.) | *ESSD* 18:1379, 2026 (arXiv 2025-05-18, v3 2026-01-26) | arXiv:2505.12513 | VLM (GeoTreeCLIP) for tree species over **275 families / 2,734 genera / 21,001 species** from S2 time series + 27 env. variables, 6.3 M occurrences. But the VLM **consumes** labels (GBIF-style occurrences), it does not **produce** them; **no confidence-precision calibration table**. |
| "Pushing the Limits of Vision-Language Models in Remote Sensing without Human Annotations" | *ISPRS Archives* XLVIII-G-2025:249 / arXiv:2409.07048 | 10.5194/isprs-archives-xlviii-g-2025-249-2025 | Closest "VLM replaces the annotator" paper; scene-level RS classes, no genus, no calibrated confidence tiers. |
| "SatCLA: A Collaborative LLM-Driven Framework for Annotation of LEO Satellite Imagery" | 2026 | (ResearchGate record) | LLM-driven annotation for novel land-cover classes; no species, no blind calibration set. |
| "StreetTree: A Large-Scale Global Benchmark for Fine-Grained Tree Species Classification" | arXiv:2602.19123, 2026 | — | Street-level fine-grained species benchmark; ground-view, not overhead chips. |
| Lake et al. 2026 *ISPRS Open J.* (GSV + iNaturalist, 100 genera, 67 % recall); Soltani et al. 2022 *ISPRS Open J.*; Branson et al. 2018 *ISPRS JPRS* | — | (in §4) | Photo-derived genus labels, but **urban ground-level**, CNN-based, no VLM, no confidence-conditioned precision. |
| LLM-as-annotator calibration literature (ECIR 2026 stratified-sampling result: **up to 85 % fewer human validations** for 95 %-confidence κ) | 2026 | — | The generic methodology exists outside EO; nobody has instantiated it for overhead genus interpretation. |

**Concurrent work (last 6 months).** The VLM-for-RS space published heavily in the window (OmniEarth arXiv:2603.09471;
WeaveEarth arXiv:2607.10120; GeoEyes arXiv:2602.14201; "Seeing Clearly without Training" arXiv:2603.02754; RSHallu
arXiv:2602.10799), but all are **benchmark/hallucination-mitigation** papers, not label-production protocols with a
measured precision table against an independent inventory.

**Verdict: NOVEL — 6/10.**
*What makes it different*: the artefact is a **calibrated label-production protocol** — verbatim prompt, fixed chip
size/zoom/imagery release, blind calibration subset, confidence-3 precision gate at ≥ 0.90 against non-VLM inventory
labels — rather than a benchmark score. No prior EO paper reports confidence-conditioned precision for a VLM
interpreter of overhead chips.
*Novelty ceiling*: this is a protocol/engineering contribution, not a scientific finding, and the field is moving
fast enough that it will be routine within ~12 months. It cannot carry an ISPRS JPRS paper alone, and the devil's
advocate's circularity objection (§A(S5)(i)) stands: the VLM is both a label source and the gold standard, so the
calibration table is only honest against the **non-VLM** independent set, exactly as preregistered.

---

## C5. Mondrian split-conformal abstention as the delivery mechanism for `other/unknown`, with coverage measured w.r.t. weak labels vs gold and under spatial shift

**Queries run (8).** OpenAlex `--tight`: "conformal prediction remote sensing land cover classification uncertainty"
(1 hit); "conformal prediction spatial distribution shift coverage geospatial machine learning"; `--tight` "Mondrian
conformal prediction class-conditional coverage" (34 hits, 12 scanned); "conformal prediction tree species
classification abstention forest mapping" (**3 hits, none relevant**); `--tight` "spatial-aware conformal prediction
hyperspectral image classification" (2 hits); "reject option unknown class land cover product uncertainty abstention
operational map"; `--tight` "Quantifying uncertainty in land-use land-cover classification using conformal
statistics". WebSearch: "conformal prediction label noise coverage guarantee noisy calibration labels theory
Einbinder robust"; "conformal prediction operational land cover product unknown class abstention vegetation map 2026
weak labels coverage gap".

**Closest prior work**

| Title (exact) | Venue, year | DOI / id | Delta |
|---|---|---|---|
| "Quantifying uncertainty in land-use land-cover classification using conformal statistics" | *RSE*, 2023 (46 cites) | 10.1016/j.rse.2023.113682 | **Conformal prediction sets for operational LULC already published in the flagship RS journal.** The "deliver uncertainty as prediction sets" idea is taken. |
| "Spatial-Aware Conformal Prediction for Trustworthy Hyperspectral Image Classification" | *IEEE TCSVT*, 2025 (arXiv 2024) | 10.1109/tcsvt.2025.3558753 · arXiv:2409.01236 | Already known to the project; conformal with explicit spatial structure. |
| "Label Noise Robustness of Conformal Prediction" (Einbinder, Feldman, Bates, Angelopoulos, Gendler, Romano) | *JMLR* 25, 2024 | jmlr.org/papers/v25/23-1549 · arXiv:2209.14295 | **Theory already answers the headline.** Conformal calibrated on noisy labels attains *conservative* risk w.r.t. clean labels when the noise is dispersive. "Coverage w.r.t. weak ≠ coverage w.r.t. gold" is a predicted consequence, not a discovery. |
| "Adaptive conformal classification with noisy labels" (Sesia et al.) | *JRSS-B* 87(3):796, 2025 | academic.oup.com/jrsssb/article/87/3/796 | Provides the *correction* for noisy calibration labels that this project does not apply. |
| "Uncertainty quantification for probabilistic machine learning in earth observation using conformal prediction" (Valle et al.) | *Sci. Rep.* 14, 2024 (56 cites) | 10.1038/s41598-024-65954-w | Conformal in EO, broadly. |
| "Self-Organized Conformal Prediction: Reducing Regional Coverage Gaps with Unsupervised Group Discovery" | arXiv:2606.29403, 2026 | — | **Regional coverage gaps under spatial heterogeneity already have a dedicated 2026 method.** The "coverage drops A→B" headline is both expected and addressed. |

**Concurrent work (last 6 months).** arXiv:2606.29403 (2026-06) plus a cluster of 2026 class-conditional-coverage
papers (10.3390/make8070190; SSRN 7305336; Zenodo 22927638 "The 90% Guarantee Is Not Evenly Shared"). The space is
saturated.

**Verdict: INCREMENTAL — 3/10.**
*What makes it different*: only the **application packaging** — shipping an `other/unknown` value derived from
conformal set size in a woody-vegetation genus product, with weak-vs-gold coverage reported as two separate numbers.
Every methodological ingredient is published, and the weak-label coverage gap is a corollary of Einbinder 2024.
*Required change*: keep S6 as a **supporting delivery mechanism and reporting device** exactly as the devil's
advocate ruled (§A(S6)(i): "a product feature … not a primary claim"). Cite Einbinder 2024 and the RSE 2023 paper in
the same sentence that introduces the coverage gap, so it reads as a confirmation rather than a claim.

---

## C6. Rural open street-level imagery coverage (KartaView / Mapillary) of woody patches as a viability test for the SVI-label paradigm outside cities

**Queries run (6).** OpenAlex `--tight`: "Mapillary KartaView crowdsourced street-level imagery coverage rural"
(**0 hits**); "street-level imagery coverage completeness bias Google Street View Mapillary spatial availability"
(94 hits, 15 scanned); `--tight` "street view imagery agricultural landscape vegetation survey crowdsourced"
(**0 hits**); `--tight` "Crowdsourced Street-Level Imagery as a Potential Source of In-Situ Data for Crop
Monitoring"; "crowdsourced street level photographs crop type identification in situ data". WebSearch: "Mapillary
KartaView rural coverage assessment completeness 2025 2026 street-level imagery availability outside cities".

**Closest prior work**

| Title (exact) | Venue, year | DOI | Delta |
|---|---|---|---|
| "Paved or unpaved? A deep learning derived road surface global dataset from mapillary street-view imagery" (Hoffmann et al.) | *ISPRS JPRS*, 2025 (20 cites) | 10.1016/j.isprsjprs.2025.02.020 | **The headline number is already published, globally.** 105 M Mapillary images; **urban coverage 8.88 % vs rural 2.65 %**; motorway/trunk ≈ 45 % vs residential/unclassified 2–5 %; Australia specifically noted as showing only marginal urban–rural difference. A rural-coverage audit in Australia will land inside this paper's error bars. |
| "Crowdsourced Street-Level Imagery as a Potential Source of In-Situ Data for Crop Monitoring" (d'Andrimont et al.) | *Land* 7(4):127, 2018 | 10.3390/land7040127 | Already known; establishes the rural-SVI-as-in-situ-data paradigm. |
| "A comprehensive framework for evaluating the quality of street view imagery" | *JAG*, 2022 (82 cites) | 10.1016/j.jag.2022.103094 | The standard SVI coverage/quality evaluation framework — this audit should use its vocabulary rather than invent one. |
| "Street view imagery in urban analytics and GIS: A review" (Biljecki & Ito) | *LUP*, 2021 (913 cites) | 10.1016/j.landurbplan.2021.104217 | Canonical statement that SVI research is urban-bound. |
| "Does Linus' Law Apply to Data Quality in Volunteered Street View Imagery (VSVI)?" | *Transactions in GIS*, 2024 | 10.1111/tgis.13286 | VSVI completeness mechanisms. |

**Concurrent work (last 6 months).** None specific to rural SVI coverage. The 2025 ISPRS JPRS paper is the state of
the art and predates the window.

**Verdict: NOT NOVEL — 2/10.**
*What makes it different*: only that coverage is measured **per woody object** (% of patches with imagery within
25/50/100/200 m, by `category_name`) rather than per road kilometre — an object-referenced denominator, which is a
genuine but very small twist.
*Required change*: do not present this as a finding. Report it in two sentences as a **feasibility justification for
choosing overhead chips over SVI**, citing Hoffmann 2025's 2.65 % rural figure as the prior expectation and the
project's per-patch number as a local confirmation. The project's own §0 facts (Wee Jasper / Uriarra / Gundaroo =
0 KartaView images) already make the point qualitatively.

---

## (a) Killer-paper check

**The killer paper would be**: *a study that measures species- or genus-attribution accuracy of individually
delineated woody objects in agricultural land as a continuous function of the object's width in sensor pixels, on
decametric imagery, comparing a hand-crafted phenological feature set against a geospatial foundation-model
embedding.* Any single paper containing all four elements — (i) genus/species target, (ii) per-object width as the
accuracy covariate, (iii) 10 m imagery, (iv) GeoFM vs phenology — would leave the umbrella with nothing.

**Result: no such paper exists.** Across 48 OpenAlex calls (21 `--tight`, 6 of which returned exactly 0 hits) and 24
web searches, the four elements never co-occur. The two nearest single papers are:

1. **Radoux et al. 2016** (10.3390/rs8060488) — has (ii)-in-spirit and (iii); lacks (i) and (iv). It owns the
   *concept* of an empirically derived minimum object size at Sentinel-2 resolution. **This is the paper that makes
   the umbrella's rhetoric, not its result, unoriginal.** It is not cited anywhere in `LIT_REVIEW_REPORT.md` and its
   absence is the single biggest citation risk in the current draft.
2. **Orlowski et al. 2026** (arXiv:2607.08945) — has (iii) and (iv), and a fragmentation gradient standing in for
   (ii); lacks (i) (cocoa presence, not genus) and uses area-level rather than object-level strata. **If a revision
   of this preprint adds per-object size stratification, or if the authors extend it to a species target, the
   umbrella framing is gone.** It is 2.5 months old; watch arXiv for v2 and for the journal version.

**Secondary risk**: the umbrella *title* — "Object width, **not sensor resolution**, governs species attribution" —
asserts a contrast the experiment never runs. Every feature block in `PREREGISTRATION.md` §Claim 1 is at 10 m; no
VHR-vs-decametric arm exists. Orlowski 2026 *does* run that contrast and reaches the opposite-leaning conclusion
(resolution matters **more** as fragmentation rises). A reviewer who knows that paper will reject the title's clause
as unsupported by the design. See §(c).

## (b) Must-cite additions absent from `output/LIT_REVIEW_REPORT.md`

Ranked by how badly the manuscript is damaged if omitted.

| # | Citation | DOI / arXiv | Why it is mandatory |
|---|---|---|---|
| 1 | Radoux, J., Chomé, G., Jacques, D., Waldner, F., Bellemans, N., Matton, N., Lamarche, C., d'Andrimont, R., Defourny, P. (2016). "Sentinel-2's Potential for Sub-Pixel Landscape Feature Detection". *Remote Sensing* 8(6):488. | **10.3390/rs8060488** | The direct ancestor of the umbrella framing (empirical minimum object size at S2 resolution). Omitting it reads as unfamiliarity with the foundational MMU literature. Position the contribution as *attribution* vs its *detection*. |
| 2 | Orlowski, K., Sabo, F., Meroni, M., Verhegghen, A., Belgiu, M., Rembold, F. (2026). "Is sub-metre resolution necessary for cocoa mapping? A landscape-stratified evaluation of very high resolution imagery, decametric Earth Observation inputs, and operational products in Cote d'Ivoire". arXiv. | **arXiv:2607.08945** | Closest concurrent framing; uses TESSERA + AEF under a fragmentation gradient. Must be cited *and* differentiated (area-level strata vs per-object width; cocoa vs genus). |
| 3 | Corley, I., Robinson, C., Becker-Reshef, I., Lavista Ferres, J. M. (2026). "From Pixels to Patches: Pooling Strategies for Earth Embeddings". arXiv. | **arXiv:2603.02080** | Pre-empts the aggregation-operator arm of C2 (11 pooling methods × AlphaEarth/OlmoEarth/Tessera; stats and covariance pooling beat mean). The operator set must be revised against it. |
| 4 | Ratsakatika, T., Zotta, M., Keshav, S., Lines, E. R. (2026). "Geospatial embeddings detect old-growth forests but buffered spatial validation narrows their advantage over Sentinel features". arXiv (2026-09-23). | **arXiv:2609.28194** | Establishes that a GeoFM advantage measured without buffered spatial validation is not credible (+0.08 → +0.04, n.s.). The S4 result's CI and split design must be defended against this. |
| 5 | Hoeser, T., Huber-Garcia, V., Asam, S., Gessner, U., Kuenzer, C. (2026). "Towards Generalizable Mapping of Hedges and Linear Woody Features from Earth Observation Data: a national Product for Germany". *Science of Remote Sensing*. | **arXiv:2604.27247** (PII S2666017226001276) | The current national state of the art for linear-woody-feature *detection*; the natural "our species layer sits on top of products like this" citation, and the proof that species attribution is the open half. |
| 6 | Hoffmann, J. et al. (2025). "Paved or unpaved? A deep learning derived road surface global dataset from mapillary street-view imagery". *ISPRS JPRS*. | **10.1016/j.isprsjprs.2025.02.020** | Publishes the rural-vs-urban Mapillary coverage figures (2.65 % vs 8.88 %). C6 cannot be stated without it. |
| 7 | Einbinder, B.-S., Feldman, S., Bates, S., Angelopoulos, A. N., Gendler, A., Romano, Y. (2024). "Label Noise Robustness of Conformal Prediction". *JMLR* 25. | **arXiv:2209.14295** (JMLR v25/23-1549) | Supplies the theory behind the weak-vs-gold coverage gap in C5; without it the gap is presented as a discovery. Pair with Sesia et al. (2025) *JRSS-B* 87(3):796 for the correction. |

Also worth adding but lower priority: Ishikawa et al. **arXiv:2508.18829** (already named in §4 as "Ishikawa 2025"
but with no id — pin the id and the v3 date); "Hedgementation" **arXiv:2606.23615**; "Mapping and Classification of
Trees Outside Forests using Deep Learning" **arXiv:2510.25239**; Alizadeh Pirbasti et al. (2024) *IEEE Access*
**10.1109/access.2024.3485512**; Stewart et al. (2026) "Earth Embeddings" **arXiv:2608.03410**; Rusňák et al. (2022)
**10.3390/rs14040971** (referenced in `IDEA_REPORT.md` but missing from the §4 table).

## (c) Overall verdict and recommended claim-wording changes

**Overall: PUBLISHABLE AT ISPRS JPRS, conditional — 6.5/10 novelty for the umbrella as currently worded, 7.5/10 with
the wording changes below.**

The paper is novel where it is empirical (C1, C3) and thin where it is methodological (C5, C6). The combination
C1 + C2 + C3 is a coherent, unoccupied contribution: *a measured degradation curve for genus attribution against
object width, with the feature family and the label geometry swept on the same axis.* That is an ISPRS JPRS-shaped
methods/diagnostics paper, and the venue has the right precedent (Alonso 2023 is in this journal).

Two structural risks: (1) the space around C2 is closing fast — four relevant preprints appeared in the last six
months, one of them 48 hours ago; (2) the title asserts a resolution contrast the design does not test.

**Recommended wording changes, in priority order.**

1. **Drop "not sensor resolution" from the umbrella title.** No arm of `PREREGISTRATION.md` varies spatial
   resolution; all blocks are 10 m. Orlowski 2026 *does* vary it and reaches a conclusion that cuts the other way.
   Suggested replacement:
   > *"How narrow can 10 m species attribution go? A width-resolved comparison of phenological and foundation-model
   > features for woody patches in agricultural land."*
   This keeps the width axis as the contribution and removes an unsupported contrast.

2. **C1 — claim the measurement, not the insight.** Replace "there is a measurable width threshold below which
   10 m species attribution collapses" framing in the Introduction with "the *cost* of narrowness has been asserted
   qualitatively (Radoux 2016; Alonso 2023) and stratified at landscape level (Orlowski 2026) but never measured per
   object; we measure it." Then state the errors-in-variables caveat on `skeleton_width` in the same paragraph rather
   than in Limitations, since the devil's advocate correctly identifies it as the first reviewer objection.

3. **C2 — revise the aggregation arm.** The preregistered operator set (mean / median / centreline / core-erosion)
   must (a) cite Corley 2026, (b) add `stats` pooling (min/max/mean/std) as the strong baseline — free post-hoc on
   saved per-pixel embeddings, no new compute — and (c) claim novelty only for **centreline-pixel** and **core
   erosion**, which are defined only for elongated objects and are absent from Corley's 11 methods. Keep the
   mandated TESSERA-is-pixel-wise caveat and add the S1+S2-vs-S2-only confound sentence; arXiv:2607.03949 is the
   citation for the architecture claim.

4. **C2 — pre-empt arXiv:2609.28194 explicitly.** Report the S4 comparison with the block-bootstrap CI *and* state
   that a 5 km GroupKFold is weaker separation than the 10 km buffer under which TESSERA's advantage became
   non-significant in that study. Framing the null ("embeddings do not extend the usable width range") as consistent
   with Ratsakatika 2026 converts the biggest external threat into corroboration.

5. **C3 — keep the wording exactly as preregistered.** "Transfer tax across object geometry" is defensible **only**
   if the within-estate interior-vs-edge control clears 0.3 × Δ; otherwise the preregistered fallback wording
   ("transfer tax across plantation→farm context") is the honest one and is still novel. Do not soften the gate.

6. **C4 — demote from claim to protocol.** Present the VLM interpreter in Methods with the confidence-precision table
   as a Results table, framed as *label-set quality assurance*, not as a contribution. Cite GlobalGeoTree
   (arXiv:2505.12513) and arXiv:2409.07048 so the reader sees the protocol is instantiated, not invented, and state
   the source/gold circularity in the same paragraph.

7. **C5 and C6 — move to two paragraphs each, no claim language.** C5: "we deliver `other/unknown` via Mondrian
   split conformal, and report coverage against weak and gold labels separately; the gap is the expected consequence
   of calibrating on noisy labels (Einbinder et al. 2024)." C6: two sentences with Hoffmann 2025 as the prior.
   Neither should appear in the abstract as a finding; C6's coverage number may appear as a one-clause justification
   for the chip-based label route.

8. **Population naming.** The devil's advocate's §D instruction ("woody patches in agricultural land", not
   "shelterbelts") also protects novelty: the hedgerow/shelterbelt-detection literature (arXiv:2604.27247,
   arXiv:2606.23615, RSE 2025 three-north shelterbelt extraction) is dense, and framing the paper as a shelterbelt
   paper invites comparison against products that solve a different problem.
