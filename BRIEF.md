# Research Brief

Written by `/launcher` on 2026-09-25 from the intake interview plus `prompt.md`. Authoritative
brief until `RESEARCH_PLAN.md` exists (`RESEARCH_PLAN.md` > `BRIEF.md` > `$ARGUMENTS`).

## 1. Topic

Shelterbelt **species-composition mapping** from multi-source remote sensing across the ACT and
surrounding NSW. Build a predictor that assigns each mapped shelterbelt group (linear tree
patches already delineated in the national 10 m `shelterbelt_outputs` product) to a species group
— at minimum **pine (Pinus radiata) / eucalypt / mixed eucalypt–acacia plantings**, with an
*other/unknown* class allowed and finer classes welcome where the evidence supports them. The
training data must be self-sourced (public datasets first; street-level imagery + vision-model
species ID as fallback; LiDAR structure and manual photo-interpretation as label/validation aids).
The predictor is then applied to every group in `/g/data/xe2/cb8590/shelterbelt_outputs`, with
precision / recall / accuracy / F1 and confusion matrices reported, and example PNG + GeoTIFF
outputs for QGIS. The user's verbatim task is in `prompt.md`.

## 2. Domain Focus

- Remote Sensing (Sentinel-2 phenology, high-resolution aerial/satellite texture, LiDAR structure)
- GeoAI / Spatial Deep Learning (multi-modal classification, weak / self-derived labels)
- Geoscience / Earth Systems (agroforestry, woody vegetation structure and composition)
- GIScience / Spatial Statistics (spatially blocked validation, label-uncertainty propagation)

## 3. Reference Paper

None — discover from the literature (lit-review runs arXiv + OpenAlex + web by default).

## 4. Target Venue

ISPRS Journal of Photogrammetry and Remote Sensing (primary). Alternatives if the contribution
skews applied: Remote Sensing of Environment; Remote Sensing (MDPI) for a fast applied paper.

## 5. Geographic Scope

ACT + surrounding NSW (Southern Tablelands / South-West Slopes agricultural land). ACT has the
richest ancillary data (0.05–0.24 m aerial imagery back to 2004, 2015/2020/2025 LiDAR);
surrounding NSW tests generalisation with only Sentinel-2 + Esri Wayback (0.49 m) + partial LiDAR.
The national `shelterbelt_outputs` tiles covering this region are the primary target population;
extending inference to other tiles is a stretch goal only if the label sources support it.

## 6. Datasets

Open data only. Already on disk (see `CLAUDE.md` § Data): the national shelterbelt group product
(2017–2025, 10 m, tree rasters + shelter categories + centrelines + patch metrics), 1 m LiDAR
CHM/crown rasters and 10 m percent-cover (`lidar_merged`), ACT 2015/2020/2025 LiDAR products.
Reachable from the login node: DEA Sentinel-2 ARD (STAC, 10 NBART bands, 2017–present), ACTmapi
aerial imagery (2004–2026), NSW SIX imagery, Esri World Imagery Wayback (2014–2026).

Candidate label sources, in priority order (all four approved by the user):
1. **Public species / vegetation datasets** — NSW State Vegetation Type Map, ACT vegetation
   mapping, plantation inventories (e.g. Forestry Corporation NSW / ABARES National Plantation
   Inventory), Atlas of Living Australia occurrences, TERN / NVIS, Australia's Environment / GEEBAM,
   Local Land Services shelterbelt planting records, Greening Australia / Landcare planting records.
2. **Geolocated street-level imagery + vision-model species ID** — e.g. Mapillary / KartaView
   (open) near shelterbelts; species identified by an image model and snapped to the nearest group.
3. **LiDAR structural signatures** — crown shape, height uniformity, row regularity as weak labels
   (radiata pine windbreaks are typically single-species rows of uniform height and conical crowns).
4. **Manual photo-interpretation** on 0.05–0.24 m ACT aerial imagery for a gold-standard
   validation set (documented protocol, interpreter uncertainty recorded).

## 7. Compute Constraints

**Hard ceiling 2,000 SU (2 KSU)** on NCI Gadi project `xe2`. No local GPU; PBS `gpuvolta` is
available but heavily queued — prefer CPU methods on `normal` and login-node pilots; at most one
justified GPU run. Compute nodes have no internet: all downloads on login node / `copyq`.
`shelterbelts` conda env (no torch); new envs may be created, the shared one may not be modified.

## 8. Timeline

No deadline — exploratory. Overnight autonomous run authorised from 2026-09-25 ~23:30 AEST for
~10 h; the user expects to review results on the morning of 2026-09-26.

## 9. Research Type

New research direction from scratch: let the literature review and idea discovery find the
novel angle (e.g. label-scarce multi-modal species attribution, phenology-based genus separation,
structure-from-LiDAR priors), then execute it. The applied deliverables in § 1 are fixed
regardless of which idea is chosen.

## 10. Prior Work

- `~/Projects/shelterbelts` — pip package `shelterbelts`: Sentinel-2 pixel tree/no-tree NN
  (per-Köppen-zone models), shelter-category indices, LiDAR→CHM via PDAL, DEA/NCI Sentinel-2
  loaders, PBS scripts + cost notes. Produced the national `shelterbelt_outputs` product.
- `~/Projects/shelterbelts2` — previous NORA run (national yearly shelter product vs GCH v2).
  Reusable: `output/paper-cache/`, `WRITING_STYLE.md`, `memory/MEMORY.md` lessons (label
  provenance must be traced; raster reprojection artefacts can dominate small accuracy gaps).
- `~/Projects/shelterbelts3` — further work on the same product.
- `ACT_IMAGERY_ENDPOINTS.md`, `ESRI_WAYBACK_IMAGERY.md` in this repo — imagery access, live-probed
  2026-09-24.
- Nothing has been tried yet on species classification specifically.

## 11. Non-Goals

- No field campaigns or new ground-truth collection — existing/remote data only.
- No paid or commercial imagery — open data only (Sentinel-2, ACT/NSW government imagery, Esri
  Wayback, open LiDAR, open street-level imagery).
- Do not exceed 2 KSU; no large-scale deep-learning pretraining.
- Do not require individual-species taxonomy beyond what the label sources can support; the
  three core groups are the floor, not a cap.

## 12. Seed Papers

None supplied. The lit review should seed itself with searches on: tree species classification
Sentinel-2 time series; genus-level (Eucalyptus vs Pinus vs Acacia) discrimination Australia;
LiDAR + optical fusion for species; windbreak / shelterbelt characterisation; weak supervision
and pseudo-labels from street-level imagery for vegetation; species ID from VHR texture / crowns.
