# Research Brief

> Written by `/launcher` on 2026-09-17 from `initial_prompt` plus the intake interview.
> Skills read this as the authoritative brief (precedence: `RESEARCH_PLAN.md` > `BRIEF.md` > skill arguments).

## 1. Topic
Design and benchmark a tree species classifier that predicts the species of individual mature trees from PlanetScope 8-band SuperDove imagery in the Australian Capital Territory. ACT Government mature-tree inventories supply species labels; airborne LiDAR and high-resolution aerial imagery of the same areas are available as auxiliary features or training signal. The deliverable is a working, PBS-deployed prototype whose predictions rely on PlanetScope inputs, together with a benchmark of feature sets and model families.

## 2. Domain Focus
- Remote Sensing
- GeoAI / Spatial Deep Learning

## 3. Reference Paper
None

## 4. Target Venue
Remote Sensing of Environment

## 5. Geographic Scope
Australian Capital Territory (Canberra and surrounds), Australia. Urban and peri-urban mature trees, including the Molonglo Valley subset.

## 6. Datasets
All source data is **read-only**. Intermediate and output data go to `/scratch/xe2/cb8590/tree-species-full-nora` (create on first use). Code stays in this repository.

**Species labels** — `/g/data/xe2/John/Data/ACTtrees` (downloaded ~May 2024 from ArcGIS Online via ANU login)
- `ACTGOV_Mature_Trees_2020_sppID.gpkg`, `..._sppID_singles.gpkg`, `..._sppID_MolongloValley.gpkg` — 2020 mature-tree points/polygons with species ID
- `ACT_Urban_Mature_Trees_2015_sppID.gpkg`, `ACTGOV_ACT_Urban_Mature_Trees_2015/` — 2015 urban mature trees with species ID
- `ACTGOV_Tree_Assets.gpkg` / `ACTGOV_Tree_Assets_0.csv` — tree asset register
- Canopy height model tiles: 2015 (4 ppm), 2020 (12 ppm), 2025 (16 ppm)
- `PS_8b_<order_id>.pkl` — pre-extracted PlanetScope 8-band stacks keyed by Planet order ID (inspect before reuse)
- `from_nick/` — permission denied; skip unless access is granted

**PlanetScope imagery** — `/g/data/xe2/datasets/Planet`
- `Trees/new1/<order_id>/PSScene/` — `3B_AnalyticMS_SR_8b` surface-reflectance clips and `3B_Visual` clips with per-scene metadata JSON; ~3,200 files; dates observed 2021–2023
- `downloads_metadata.tsv` — maps order IDs to product type (ARBO orders `47bcb1be…` and `7578f778…` are 8-band SR; `5e9dfe15…` and `74dbb359…` are Visual)
- `Farms/` — separate farm-site orders, not the primary target

**Airborne LiDAR (2025)** — `/scratch/xe2/cb8590/ACTGOV_LiDAR_2025`
- `LAZ/` point clouds, `DTM/` terrain models, `ecwimagery/` high-resolution orthoimagery

**High-resolution imagery / shelterbelt tiles** — `/scratch/xe2/cb8590/elvis-shelterbelts`
- `ACT2015/`, `ACT2020/`, `z54/` tile folders with matching `.gpkg` indexes

## 7. Compute Constraints
- Platform: NCI gadi, PBS scheduler. Use the `pbs-jobs` skill for sizing, submitting, monitoring and costing every job to minimise wasted compute.
- Concurrency: up to 20 jobs at a time.
- Budget: **1 KSU total** for prototyping. Track cumulative SU spend; stop and report before exceeding it.
- Primary environment: `/g/data/xe2/John/geospatenv` (Python venv; activate with `source /g/data/xe2/John/geospatenv/bin/activate`). Do not install into it.
- Fallback environment: `conda activate /g/data/xe2/cb8590/miniconda/envs/shelterbelts` — add any missing dependencies here.
- Do not execute Python directly outside a skill invocation; run heavy work through PBS.

## 8. Timeline
Exploratory prototype. No deadline.

## 9. Research Type
Method development + benchmark: design a PlanetScope species classifier, compare feature sets (spectral bands, indices, multi-date/phenology stacks, LiDAR-derived structure) and model families (classical ML vs. deep learning), and quantify what auxiliary LiDAR / high-res data contributes at training time.

## 10. Prior Work
Starting fresh. Two artefacts suggest earlier extraction work worth inspecting before duplicating: the `PS_8b_*.pkl` files in the ACTtrees folder, and the `shelterbelts` conda environment plus ELVIS shelterbelt tiles, which point to a related shelterbelt project.

## 11. Non-Goals

**Binding constraints (user, 2026-09-18, `prompts/prompt2`) — these override any skill argument or
downstream design decision:**

1. **No coordinate models.** Crown x/y coordinates must never enter the feature matrix, and must
   never be used to derive a training label. Species cluster in Canberra because they were planted
   in single-species streets, so a coordinate model scores well and predicts nothing about the
   canopy. Two earlier sessions drifted into exactly this. Coordinates may be used *only* to build
   spatial cross-validation groups (`block_1km`, `block_500m`, `street`) and as an explicitly
   labelled `xy_only` control arm whose purpose is to measure the shortcut, not to deliver a model.
   The delivered classifier predicts from PlanetScope 8-band time series.
2. **Clean the labels before believing them.** The ACT register appears to label whole streets with
   the species that was planted there rather than identifying each stem, and those labels may never
   have been ground-truthed. Label reliability must be assessed (`src/treespec/labelqa.py`) and the
   headline results reported against the credible subset.
3. **Genus level is an acceptable deliverable.** Eucalypt vs oak vs pine is useful; species level is
   not required. **Native vs exotic is the funders' priority** and is the primary target.
4. **Re-registration is required.** PlanetScope scenes are not aligned to the crown polygons; per-
   scene co-registration is part of the sampling method, not an optional refinement.

Inferred constraints from the original prompt:
- The classifier must produce predictions from PlanetScope data; LiDAR and high-res imagery are auxiliary (training-time features, labels, or ablations), not required inference inputs.
- Do not modify or move source datasets; do not write outputs anywhere other than the repository and `/scratch/xe2/cb8590/tree-species-full-nora`.

## 12. Seed Papers
None provided.

## 13. Prior In-House Evidence
- `prompts/Oak vs Eucalypt signature.png` — J. Burley (2024), crown-level PlanetScope NDVI series,
  2021-01 to 2024-07, for 3 *Quercus* spp. (n = 766–3,925) and 3 *Eucalyptus* spp. (n = 1,871–2,491)
  matched to ACT tree-crown polygons. Oaks drop to NDVI 0.45–0.55 in winter against a 0.72–0.75
  summer peak; eucalypts stay flat at 0.60–0.70 with a Dec–Jan dip. This is the proof of concept
  that motivated the project. Note it demonstrates separation of **class means for 3 species per
  genus**, which is a weaker claim than per-crown classification across 40+ species; the comparable
  quantity from our pilots is per-genus F1 (Eucalyptus 0.83, Quercus 0.62 under 1 km blocking).
- `/g/data/xe2/John/Data/ACTtrees/TreeTS_final_May2025/*_ps8b_treets.pkl` — the crown-level 8-band
  series behind that slide (11 orders plus a BNKS site, ~8.3 GB). Not used as input (our v2
  extraction adds per-scene co-registration and exterior-ring statistics), but available as an
  independent cross-check of the extraction.
- `/g/data/xe2/John/Data/ACTtrees/survey-cal_joined-lidar-height.gpkg` — field survey, but only 24
  trees at one private site; too small to serve as an independent label-validation set.
