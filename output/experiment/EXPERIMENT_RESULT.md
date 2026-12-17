# Experiment Result — shelterbelt species attribution

**Direction**: `RESEARCH_PLAN.md` (user, 2026-09-26): build more good labels, then train a model, then ship the product.
**Region**: Canberra + surrounding NSW, EPSG:3577 1,491,712–1,624,975 E / −4,038,768–−3,874,624 N (127 × 158 km).
**Target population**: **199,039 woody patches** from `barra_trees_s4_ag_noxy_df_4326_2025` (a patch = one `(tile, label)` row).
**Status**: label engine complete and audited; model + product = `output/experiment/data/deploy_v4/` (see §4).

---

## 1. Label engine — what was built

No field data. Five open sources were joined to the patch objects, highest-confidence first:

| Source | Class(es) | Patches | Conf. | How |
|---|---|---|---|---|
| ACT LiDAR single-species crowns | pine / eucalypt / other_exotic / acacia | 4,282 | 0.90 | ≥2 crowns inside patch, ≥80 % one genus |
| ACT tree register (553k points in region) | same | 1,307 | 0.80 | ≥2 points, ≥80 % one genus |
| ABARES plantations 2020-21 (softwood) | pine | 1,823 | 0.95 / 0.75 | interior vs edge, after the winter-NDVI filter (§2) |
| NSW SVTM Extant PCT (region-wide) | eucalypt | 97,510 | 0.60 | patch centroid inside a eucalypt-community PCT |
| *(SVTM "other communities")* | *dropped* | — | — | native non-eucalypt, wrongly mapped to `other_exotic` in an earlier pass (0.31 accuracy) |

**Total: 104,922 of 199,039 patches labelled (53 %)** — eucalypt 100,870, pine 1,971, other_exotic 2,078, acacia 3.
Spatial spread: eucalypt 744 distinct 5 km blocks, pine 89, other_exotic 27.

The ACT datasets were the single biggest gain and had been wrongly excluded earlier in the project because the two
pilot boxes were in NSW; the deployment region contains Canberra, so they were always in scope.

## 2. Label quality — measured, not assumed

80 patches were photo-interpreted from dated Esri Wayback chips (release 26334, 0.24–0.49 m), drawn stratified by
label source and width, in an order uninformative of stratum. `output/experiment/data/label_source_audit.csv`:

| Source | Expected | n | Confirmed | Rate | 95 % CI |
|---|---|---|---|---|---|
| ACT crown — exotic | other_exotic | 11 | 11 | **1.00** | 0.72–1.00 |
| NSW SVTM | eucalypt | 9 | 9 | **1.00** | 0.66–1.00 |
| ACT crown — eucalypt | eucalypt | 7 | 6 | **0.86** | 0.42–1.00 |
| **ABARES softwood** | **pine** | **31** | **17** | **0.55** | **0.36–0.73** |

The ABARES result is the important one: **12 of 31 "pine" polygons are harvested coupes with no standing canopy**
in 2024–26 imagery (the inventory is 2020-21). Unlabelled farmland patches drawn at random were eucalypt in 20/22
cases, which is consistent with the SVTM prior.

**Fix applied.** Annual NDVI does not separate standing pine from harvested coupes (AUC 0.53–0.71 — coupes regrow
grass). **Winter NDVI does** (AUC 0.807): evergreen pine holds NDVI 0.51 through JJA while dry grass falls to 0.36.
Threshold `s2_ndvi_JJA ≥ 0.439` (best balanced accuracy 0.809 on 21 verified chips) removes 747 of 2,570 ABARES
pine patches. My first hypothesis — that NDVI *seasonal amplitude* would separate them — was tested and rejected
(AUC 0.534).

## 3. Features and model

- **Features (501)**: Sentinel-2 2024 monthly cloud-masked medians, 10 NBART bands (mean/median/std per month),
  7 indices per month (NDVI, NDRE1, NDYI, NBR, NDMI, CIre, EVI2), seasonal and annual aggregates, plus 7 patch
  geometry columns. Extracted per patch by rasterising footprints onto each COG's own grid (EPSG:3577, 10 m).
- **Model**: XGBoost, 3 classes (pine / eucalypt / other_exotic), **natural prevalence** — weighted only by label
  provenance confidence, no class balancing. `SVTM_eucalypt_PCT` capped at 20,000 rows spread across its 724 blocks
  so the weakest, most numerous source cannot swamp the rest.
- **Validation**: 5 km-blocked `GroupKFold`; plus an **independent test set** of photo-interpreted chips. The whole
  280-chip frame is excluded from training (not just the labelled ones), so later labelling cannot leak.
- **Delivery**: Mondrian split-conformal at nominal 0.90; a non-singleton prediction set, or missing features,
  emits `other-unknown`.

## 4. Results

Training pool after the cap and hold-outs: **26,477 patches** (eucalypt 22,528, other_exotic 2,012, pine 1,937)
across **765** 5 km blocks. Job `179911529`, 9 min 32 s, **2.54 SU**.

### 4.1 Spatially blocked cross-validation (weak labels, n = 26,477)
Overall accuracy **0.931**, macro-F1 **0.807** (block-bootstrap 95 % CI 0.770–0.837), balanced accuracy 0.755.

| Class | n | Precision | Recall | F1 |
|---|---|---|---|---|
| eucalypt | 22,528 | 0.941 | 0.982 | **0.961** |
| pine | 1,937 | 0.961 | 0.759 | **0.848** |
| other_exotic | 2,012 | 0.731 | 0.525 | **0.611** |

Confusion (rows true, cols predicted — eucalypt / other_exotic / pine):
`[[22113, 361, 54], [949, 1057, 6], [439, 28, 1470]]`.
By width bin, macro-F1 is flat: B1 ≤3 px **0.813**, B2 3–5.4 px **0.763**, B3 >5.4 px **0.816** — narrow patches
are not the limiting factor. By provenance: SVTM 0.997, ABARES interior 0.904, ACT crown 0.759, ACT register 0.664,
ABARES edge 0.696.

### 4.2 Independent test — photo-interpreted chips (n = 88 labelled, 71 in the three trained classes)
These patches were interpreted from sub-metre imagery and **never used in training** (the entire 280-chip frame was
held out, labelled or not, so later labelling cannot leak). The model abstained on 3, leaving 68 scored:
overall accuracy **0.824**, macro-F1 **0.793**, balanced accuracy 0.750.

| Class | n | Precision | Recall | F1 |
|---|---|---|---|---|
| **pine** | 17 | **1.000** | 0.706 | **0.828** |
| eucalypt | 37 | 0.766 | 0.973 | 0.857 |
| other_exotic | 14 | 0.889 | 0.571 | 0.696 |

Confusion (rows true, cols predicted — eucalypt / other_exotic / pine): `[[36,1,0],[6,8,0],[5,0,12]]`.
**Every patch the model called pine was pine** (12/12); it missed 5 of 17, calling them eucalypt. The chip set
deliberately over-samples pine and exotics, so per-class precision and recall are the meaningful numbers — the 0.824
overall is not a population estimate. Full per-chip labels with rationales: `data/region_chip_labels.csv`;
machine-readable summary: `deploy_v4/independent_test_final.json`.

### 4.3 Conformal delivery
Mondrian split-conformal at nominal 0.90 gives empirical out-of-fold coverage **0.900**, singleton rate 0.954,
accuracy on singletons **0.940**, abstention 4.6 %.

### 4.4 The delivered map (all 199,039 patches)
| Class | Patches | Share |
|---|---|---|
| eucalypt | 180,650 | 90.8 % |
| other-unknown (abstained or no features) | 11,812 | 5.9 % |
| other_exotic | 3,976 | 2.0 % |
| pine | 2,601 | 1.3 % |

Pine concentrates in discrete plantation blocks, `other_exotic` in suburban Canberra, and both are rare in farmland
— the expected geography (see `figures/quicklook_pine_dense.png`). Pine is 1,755 of 2,601 in the widest bin
(>10 px) and 889 of them are `Trees next to Roads`. An earlier model that trained class-balanced on a pool whose
only negatives were SVTM eucalypt woodland called **54 %** of all patches pine; that artefact is what the label
engine and natural-prevalence training fixed.

### 4.5 Operating point — pine precision vs recall
The delivered map uses the argmax class. Because `p_pine` is in the output, the pine/not-pine boundary can be moved
without retraining (`deploy_v4/pine_operating_points.csv`, `figures/pine_precision_recall.png`):

| p_pine threshold | precision | recall | F1 | region patches called pine |
|---|---|---|---|---|
| 0.2 | 0.916 | **0.813** | **0.862** | 3,404 |
| 0.5 | 0.961 | 0.758 | 0.847 | 2,668 |
| 0.8 | 0.983 | 0.680 | 0.804 | 2,332 |

F1 peaks at a threshold near 0.2. Two of the five pine patches missed in the independent test sit at p_pine 0.25–0.28,
so a lower threshold recovers them. The map as delivered is the conservative choice (precision 1.000 on the test set).

### 4.6 Failure analysis (`figures/failure_gallery/`)
13 of the 80 interpreted chips disagree with the delivered map:
- **5 pine called eucalypt** — four are narrow (2.7–5.1 px); one is a 17 px plantation edge. These are the recall loss.
- **6 other_exotic missed** (4 → eucalypt, 2 → abstain) — consistent with that class's 0.50 recall; it is defined
  entirely by ACT urban trees and has only 27 blocks of training data.
- **2 eucalypt** misplaced (1 → other_exotic, 1 → abstain).

Separately, of the 12 chips I interpreted as **cleared/harvested with no standing canopy**, the model called 6
eucalypt, 4 pine and abstained on 2. Those patches should arguably not be in the population at all — they come from
the upstream tree-detection product, and no species model can be right about them. That is an input-data limit, not
a classifier error.

## 5. Deliverables

| File | What |
|---|---|
| `deploy_v4/predictions.parquet` / `.csv` | species group + class probabilities + confidence for **every** patch |
| `deploy_v4/species_groups.gpkg` (+ `.qml`) | patch polygons styled by class, opens in QGIS |
| `deploy_v4/species_groups_10m.tif` | 10 m raster: band 1 class code, band 2 confidence×100, band 3 p_pine×100 |
| `deploy_v4/class_summary_by_{category,width}.csv` | class counts by shelter category and width bin |
| `figures/quicklook_*.png` | class maps over pine-dense, eucalypt-dense and Canberra windows |
| `figures/confusion_matrices.png` | blocked-CV and independent-chip confusion matrices |
| `figures/failure_gallery/` | misclassified chips with model probabilities |
| `data/label_source_audit.csv` | the §2 table |
| `deploy_v4/pine_operating_points.csv` | pine precision/recall vs threshold |
| `deploy_v4/metrics_table.csv` | both evaluations, per class |
| `figures/pine_precision_recall.png` | operating-point curve |
| `data/region_chip_labels.csv` (+ `_joined`) | the 80 photo-interpreted test labels with rationales |

## 6. Deviations and known limits

1. The winter-NDVI threshold (0.439) was fitted on 21 verified chips that are also in the test set. Eight further
   ABARES-pine chips were labelled afterwards and are unaffected by the fit.
2. `acacia` has 3 labelled patches region-wide and is **not trained**; the brief's "mixed eucalypt/acacia" class is
   not delivered as a separate class. 0 of 241 pilot chips and 0 of 80 region chips showed identifiable acacia.
3. `other_exotic` is defined by ACT urban/suburban trees and spans only 27 blocks, all near Canberra; it will not
   generalise to exotic plantings in farmland.
4. SVTM eucalypt labels mean "patch centroid lies in a mapped eucalypt community", not a verified eucalypt canopy.
5. LiDAR structural features were extracted for the pilot boxes but not region-wide (the 1 m CHM pass would have
   taken ~24 h). The deployed model is Sentinel-2 + geometry. On the pilot boxes adding LiDAR moved pine F1 by
   +0.018 with overlapping CIs.
6. Tessera foundation-model embeddings were downloaded and evaluated on the pilot boxes only (parity with S2, no
   advantage); they are not part of the deployed model (~0.8 TB for the region).
7. Street-level imagery is a weak source here: only 9 % of 400 rural roadside patches had a Mapillary image within
   60 m (KartaView: 2.0 % within 50 m), so it contributed 8 labels, not a training set.
8. One of 144 region Sentinel-2 month-tiles is missing (sub-box C22); those patches carry a NaN for that month,
   which XGBoost handles natively.

---

# Addendum, 2026-09-27: label provenance measured by photo-interpretation

This addendum covers the session of 2026-09-26/27 and supersedes the label-confidence numbers used
in the v4b run above. The narrative version with figures is `output/PROGRESS_REPORT.md`.

## A1. What was done

356 photo-interpretations across three imagery sources, against a target of 100 each:

| Source | Resolution / type | n | Method |
|---|---|---|---|
| Esri World Imagery Wayback | 0.49m nadir | 112 | chip + patch outline |
| Mapillary street-level | oblique, dashcam | 144 | blind coded contact sheets |
| ACTmapi ImageServer | 0.15m nadir | 100 | blind coded contact sheets |

The Mapillary and ACTmapi work was done blind. Contact sheets carry only a code, and the weak label
is joined afterwards from a key file, so the interpretation could not be anchored by the label under
audit. This keeps the generator-evaluator separation that `CLAUDE.md` requires.

## A2. Measured weak-label precision

`output/experiment/data/source_reliability.csv`, plotted as `figures/fig_source_reliability.png`.

| Label source | Judged on | n | Precision | 95% CI |
|---|---|---|---|---|
| ABARES softwood -> pine | ACTmapi 0.15m | 13 | 0.85 | 0.58 - 0.96 |
| SVTM eucalypt PCT | Wayback 0.49m | 6 | 1.00 | 0.61 - 1.00 |
| ACT crown/register eucalypt | Mapillary street | 8 | 0.75 | 0.41 - 0.93 |
| ACT crown/register pine | Mapillary street | 24 | 0.46 | 0.28 - 0.65 |
| ACT crown/register other_exotic | Mapillary street | 9 | 0.44 | 0.19 - 0.73 |
| ACT crown pine | ACTmapi 0.15m | 9 | 0.00 | 0.00 - 0.30 |

Strict precision counts a patch called "mixed" as a miss. 71% of ACT crown/register patches read as
visibly heterogeneous at 0.15m, so the low nadir rows mean "this patch is not one species", not
"the crown genus is wrong".

## A3. Two structural defects in the label engine

**A3.1 `ACT_crown` and `ACT_register` are one dataset.** Joining all 118,375 sppID crowns to the ACT
tree register by point-in-polygon returns precision 1.000 for every genus, on a sample equal to the
full crown count. `ACTGOV_Mature_Trees_2020_sppID_singles` was built by attaching register genus to
crown polygons. v4b carried them as separate provenances at 0.90 and 0.80.

**A3.2 Patch labels are supported by a small minority of patch canopy.** For the 3,805 patches
carrying an ACT crown label at `n_crowns>=2, purity>=0.8`, the labelling crowns cover a **median
14.7%** of the patch footprint, and 27.5% of patches are under 10%. Coverage is near identical
across genera (eucalypt 0.141, other_exotic 0.163, pine 0.173), so this is systematic rather than
pine-specific. Per-patch values in `data/labels/act_crown_coverage.csv`.

## A4. A retracted claim

I first reported that ten `crown_pine` chips showed no pine and that the source was broken. That was
overconfident and I retracted it. The error was judging the whole 160m scene rather than the 7 to 13
registered crowns inside it. Re-rendered at 30m on the crowns themselves, nadir RGB cannot separate
Pinus from dense broadleaf at these crown sizes. Those rows are marked `unresolved` in
`actmapi_chip_labels.csv`, and the street-level measurement in A2 is what settled the question.

## A5. New labels created

116 training labels from direct interpretation, the only labels in the pool where a human looked at
the vegetation: 75 eucalypt, 30 pine, 11 other_exotic, mean confidence 0.88.
**0 of 116 fall in the held-out Wayback chip frame**, so the independent test set stays clean.
4 `conifer` and 1 `other_native` (Casuarina) calls were excluded rather than forced into a class.

Caveat: single observer, no independent check. High confidence, not ground truth.

## A6. Known limitation of the independent test

`--exclude-pids` holds out the whole 280-chip frame, but does not impose a spatial buffer. Training
labels can therefore sit in the same 5km block as a test chip. This applies equally to v4b, v5 and
v6, so the comparison between them is fair, but the absolute independent-test numbers are likely
optimistic relative to a spatially buffered holdout.
