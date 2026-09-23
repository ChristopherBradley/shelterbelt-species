# prompt5 — Methods: finding a LiDAR-defined sample of declining and healthy eucalypts

*Written as the run proceeds (runbook §0), so that a person can re-run every step from the raw
inputs. Runbook: `prompts/prompt5_RUNBOOK.md`. Protocol, frozen before any value was
inspected: `prompts/PROTOCOL_EUC_SAMPLE.md` (commit 575a985).*

**Protocol amendments and their commits:**

| Amendment | Commit | What it changed |
|---|---|---|
| 1 | b5c8c80 | multi-apex crowns are not a failure; genus from 2020 structure |
| 2 | a794de2 | re-segment from the dense CHMs; the LiDAR genus model is not used |
| 3 | 8d53aa2 | process the tiles holding ≥ 10 stand-alone trees |
| 4 | 769452e | scan-angle check on the loss metrics |
| 5 | 82254e0 | peer-relative robust z |
| 6 | 8680371 | QA rules from blind iteration 1 |
| 7 | 612c485 | purity plateau recorded; visual screen of every affected crown |
| 8 | 1a5138b | pool P crowns inside mapped non-eucalypt stands excluded |
| 9 | b5e562d | record of departures found by the external review: 300-return cut, W without grassy structure, peer denominator, tile edges, Amendment 4 step 3 counts, apex window. No selection changed |

**Status of this document: complete except §10** (species prediction, not run; see there).

---

## 1. Environment

| Item | Value |
|---|---|
| Machine | NCI Gadi; login node for light steps, PBS `normalbw` for point clouds and imagery |
| Python | `/g/data/xe2/John/geospatenv` (Python 3.11; pandas 2.2.2, geopandas, laspy with parallel LAZ, rasterio, scipy, scikit-learn, statsmodels for the Wilson intervals) |
| Extra libraries | `PYTHONPATH=src:/g/data/xe2/jb5097/pylibs` (xgboost 3.2.0 lives in `/scratch/xe2/cb8590/tree-species-full-nora/pylibs`, needed only for species prediction) |
| ECW decoding | `/g/data/xe2/cb8590/gdal-ecw/gdal-ecw` (GDAL build with the ECW driver) |
| Code | `src/treespec/p5_canopy.py`, `p5_db.py`, `p5_genus.py`, `p5_chips.py` (and those to follow); repo `tree-species-full-nora-opus`; each commit is named where it is used |
| Working dir (bulk) | `/scratch/xe2/jb5097/tree-species-full-nora/euc_sample/` (`$P5_WORK`): `tiles/`, `ortho/`, `chip_cache/`, `logs/`, `jobs/` |
| Deliverables | `output/euc_sample/`. Frozen inputs (tile lists, censuses, footprints, ECW extents, density table) are in `output/euc_sample/inputs/`, and the helper and PBS scripts in `output/euc_sample/scripts/`. Every number cited in RESULTS is in `results_numbers.json` (`scripts/p5_numbers.py`) |

All commands below are run from the repo root after

```bash
source /g/data/xe2/John/geospatenv/bin/activate
export PYTHONPATH=src:/g/data/xe2/jb5097/pylibs
export P5_WORK=/scratch/xe2/jb5097/tree-species-full-nora/euc_sample
```

## 2. Data sources

| Dataset | Path / URL | Version, date | Licence | CRS |
|---|---|---|---|---|
| Tree crown polygons, whole ACT | `/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID.gpkg`, layer `ACTGOV_Mature_Trees_2020_sppID` | 4,990,784 polygons, from ACT Government's 2020 LiDAR segmentation; `sp_list` filled for register-matched crowns | ACT Government | EPSG:7855 |
| Register details for labelled crowns | `/scratch/xe2/cb8590/tree-species-full-nora/crowns/singles_2020_attrs.csv` (crownID ↔ lab) and `singles_2020_register.csv` (lab → `sub_type`) | built by `prep_register` (2026-09-17) | — | — |
| LiDAR 2020 | `/scratch/xe2/cb8590/elvis-shelterbelts/ACT2020/ACT2020-12ppm-C3-AHD_<EEE><NNNN>_55_0001_0001.laz` | 1 km tiles, flown 13 Apr – 6 May 2020, point format 1 (no RGB) | ELVIS | EPSG:7855 |
| LiDAR 2025 | `/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/LAZ/**/ACT-16ppm_2025_SW_<E>_<N>_1k_class_AHD.laz` | 1 km tiles, flown 17–21 Feb 2025, point format 7 (RGB) | ACT Government | EPSG:7855 |
| LiDAR point density per tile | `output/reports/lidar_tile_density.csv` (copy in `inputs/`) | header counts for 7,575 tiles; `first_m2` = first returns per m² (≈ pulse density). Built inline by reading every LAZ header under `treespec.lidar_epochs.LAZ`, about 30 s with 16 threads; the builder was not saved, and its columns are documented in `src/treespec/plot_lidar_tile_density.py` | derived | — |
| Vegetation map | ACTGOV Vegetation Map 2023, FeatureServer `https://services1.arcgis.com/E5n4f1VY84i0xSjy/ArcGIS/rest/services/ACTGOV_Vegetation_Map_2023/FeatureServer/0`, queried in 11 pages of 2,000 (`where=1=1&outFields=*&outSR=7855&f=geojson&resultOffset=…`) → `data/external/act_vegmap_2023/page_*.geojson`, merged to `ACTGOV_Vegetation_Map_2023.gpkg` | **downloaded 2026-09-23 23:26–23:27 AEST**, 20,314 polygons | CC BY (ACT Government) | EPSG:7855 |
| 2025 orthophotos | `/scratch/xe2/cb8590/ACTGOV_LiDAR_2025/ecwimagery/ACT2025_{RGB,CIR}_75mm_Overall_ECW_GDA2020_MGA55/ACT2025_{RGB,CIR}_75mm_ortho_{1..4}.ecw` | 75 mm; four northing-band mosaics (extents in `$P5_WORK/ecw_mosaic_extents.csv`); CIR band order NIR/Red/Green, verified empirically in `lidar_chips.py` | ACT Government | EPSG:7855 |
| 2023-11 orthophoto | ACTmapi tile service `https://tiles.arcgis.com/tiles/E5n4f1VY84i0xSjy/arcgis/rest/services/2023_11_full_75mm/MapServer`, 512-px tiles, origin (657000, 6113000), used at level 12 (0.149 m) | fetched on demand, cached in `$P5_WORK/chip_cache/` | **CC BY Australian Capital Territory and Aerometrex** (service copyright text); "may be taken offline" | EPSG:7855 |
| PlanetScope order footprints | **bounding boxes** of the all-crown rasters `allcrowns_<SITE>_<order>.tif` in `/scratch/xe2/jb5097/tree-species-full-nora/crowns/` and `/scratch/xe2/cb8590/tree-species-full-nora/crowns/` (same grid as each order's clipped scenes), dissolved by site (ARBO, BELC, WODN, MJRA). **Frozen** as `inputs/ps_footprints.gpkg`, with the 23 rasters used listed in `inputs/ps_footprints_files.csv`. The prompt4 backfill writes to those directories, so a later re-run could otherwise change them. Runbook check P4 asked for scene footprints from the order metadata; the boxes are an approximation, and "inside a footprint" means inside these boxes | — | — | EPSG:32755 → 7855 |

**No 2020 aerial imagery** was available (runbook D4). ACTmapi's public imagery services start
at 2023-11. Older captures exist but are not currently served.

## 3. Tile selection (Stage 1, tier 1)

1. From `lidar_tile_density.csv`, take the maximum `first_m2` per 1 km tile and epoch for 2020
   and 2025, over the 3,376 tiles with both epochs.
2. Compute the p75 of each epoch: **26.7 first returns/m² (2020), 32.5 (2025)**. 223 tiles
   are ≥ p75 in both epochs.
3. Keep tiles whose square lies inside the PlanetScope footprint union (≥ 90% of the tile):
   48 tiles.
4. Intersect each with the vegetation-map polygons whose `grassyStructure` ∈ {Woodland,
   Grassland, Other derived}, and keep tiles with ≥ 10 ha: **21 tiles** (tier 1), listed with
   their grassy hectares in `$P5_WORK/tier1_tiles.csv` and
   `output/report_interim1/tables/p5_highdensity_tiles.gpkg`.

This was done inline on the login node on 2026-09-23. It is reproduced by
`python output/euc_sample/scripts/tiers.py --out <dir>`, which writes `all_tiles_index.csv`,
`ps_tiles.csv` and `tier1_tiles.csv`. Re-run on 2026-09-24, it gave the same tile sets: 3,376,
538 and 21. In the footprint helper `p5_db.ps_footprints`, the PlanetScope footprints are the
bounding boxes of each order's all-crown raster, dissolved by site.

## 4. Per-tile point-cloud processing (Stage 3) — `p5_canopy.py`

**Command:** `python -m treespec.p5_canopy --tiles <E>_<N>[+<E>_<N>...]`

It runs as PBS jobs, three tiles each: `jobs/p5_canopy.pbs`, `normalbw`, 4 cpus, 48 GB,
walltime 1.5 h. The tile list is `+`-separated because `qsub -v` splits values on commas.

**Smoke test:** tile 698000_6094000, PBS 179686406, 2.0 min, 8.6 GB peak, 0.23 SU. 951 crowns,
448 pass the size pre-filter. Checked for completeness only: zero columns > 20% missing among
pre-filter crowns.

For each 1 km tile:
1. Crowns = polygons from the crown layer whose centroid lies in the tile, read by bbox
   (tile ± 20 m).
2. Rasters at 0.5 m (row 0 = north):
   - `poly` = crown index;
   - `fp` = polygon + 2 m, each cell allocated to its nearest polygon by Euclidean distance
     transform;
   - `ring` = cells 2–8 m outside a polygon, allocated the same way.
3. For each epoch:
   - read the LAZ;
   - 0.5 m minimum-Z ground model from class 2, holes filled from the nearest ground cell
     (`lidar_chm.ground_model`);
   - normalised height *h*;
   - realised pulse density = unique GPS times / 10⁶ m².
4. **Common thinning target = the lower realised pulse density of the pair.** Each epoch is
   thinned by whole pulses (`lidar_chm.thin_to_density`, seed = epoch year). Pairs below 12
   pulses/m² are flagged (`pd_below_floor`). In the smoke tile, 2020 was 35.2 and 2025 was
   32.8 pulses/m², so both became 32.8.
5. Per crown and epoch (canopy = *h* > 2 m):
   - p50, p95, p99, max and mean height (≥ 20 canopy returns);
   - first-return gap fraction, **LAIₑ = −ln(max(gap, 0.01))**;
   - cover (all returns);
   - returns per canopy pulse;
   - profile shares relative to the crown's 2020 p95 (H20) in 0–0.2, 0.2–0.4, 0.4–0.6,
     0.6–0.8 and ≥ 0.8;
   - upper share (≥ 0.5 H20) and upper/lower ratio;
   - mean |scan angle|;
   - canopy return count;
   - CHM area > 2 m and > 0.5 H20 over `fp`; gap area inside the polygon; apex count (local
     maxima of a 6.5 m (13-cell) moving window, ≥ 0.5 H20);
   - segmentation IoU with the connected CHM > 2 m component at the apex, and the component
     id (`seg_cc`);
   - ring canopy fraction;
   - for 2025 only: mean point R, G, B of first canopy returns, excess green, and distance
     to class-6 (building) returns.
6. Voxels: 1 m voxels of canopy points over `fp`. Loss = share of 2020 voxels empty in 2025.
   Also gain, net, and upper-crown loss (voxel z ≥ 0.5 H20).
7. Split halves: pulses are split by the parity of their GPS-time rank, and LAIₑ, cover,
   upper share, upper/lower ratio and the voxel metrics are recomputed per half.
8. Outputs per tile:
   - `crowns_<tile>.parquet` (one row per crown, written atomically);
   - `chm_<tile>_{2020,2025}.npy` (float16);
   - `pts_<tile>.npz`: points in two 3 m strips (E–W and N–S, ± 30 m) through each pre-filter
     crown's centroid, thinned to ≈ 10 pts/m², for the chip side views.

**Tier-1 run:** 2026-09-23 23:59 → 2026-09-24 00:08.
- Seven PBS jobs (`p5_can0`–`p5_can6`, ids in `$P5_WORK/jobs/canopy_jobids.txt`), three
  tiles each. They were submitted at 48 GB and lowered to 24 GB with `qalter` while queued;
  the peak used was 10.4–13.3 GB.
- All exited 0. **4.71 SU in total**, 1.2–7.4 min per tile.
- **34,128 crowns** across the 21 tiles, matching the pre-run count exactly; 14,703 pass the
  size pre-filter.
- Common thinning targets per tile ranged 28.4–36.5 pulses/m², all above the 12 floor. In most
  tiles 2020 was the denser epoch and was thinned to 2025's density.
- Per-tile logs: `$P5_WORK/logs/canopy_*.log`.

## 5. Database, candidates, segmentation check — `p5_db.py`

**Command:** `python -m treespec.p5_db --expect-all`. The flag aborts if any tier-1 tile
output is missing.

**Known pitfall, fixed:** SQLite (GeoPackage) column names are case-insensitive, so `r_laie`
and `R_laie` collided and the write failed with "no such table". The relative ratio is now
`rel_laie_ratio`.

### 5a. First database, on the 2020 polygon layer: the segmentation check fails (superseded)

Built from the 21 tier-1 tiles with `python -m treespec.p5_db --expect-all`, it holds 34,128
crowns and 6,352 large crowns in the pools. The attrition was:

| Step | Crowns |
|---|---:|
| Large pool crowns | 6,352 |
| + stand-alone (ring ≤ 0.10, no polygon within 4 m) | 150 |
| + not excluded | 137 |
| + segmentation ok | 122 |

- **95.1% of the 6,054 large, non-excluded pool crowns fail the segmentation check.** IoU with
  the apex canopy component is < 0.6 for 92.5%, and 93.4% share their apex component with
  another polygon.
- **Every one of the 24,205 polygons within 4 m of a large crown touches it.** They are of
  similar size (median 174 m²) and height (0.93×).
- **Visual check** (`figures/diag_segmentation_examples.png`: six random large woodland
  crowns, 2025 RGB and 2020 CHM with every polygon): **in woodland the 2020 layer tiles the
  landscape into irregular cells** that include bare ground and split or merge crowns.

This was taken to protocol Amendment 2 (commit a794de2). The polygon-layer database is kept as
`euc_canopy_polygonlayer_tier1.gpkg`.
- **How it was made:** `python -m treespec.p5_db --expect-all` on the 21 tier-1 tiles, after
  the `p5_canopy` polygon pass, and before `p5_db --seg` moved it aside.
- **Its attrition table was overwritten** when the seg build wrote `candidate_attrition.csv`.
  The counts above can be recomputed from the archive's `large`, `alone`, `excluded` and
  `seg_*` columns.
- **`p5_db` no longer overwrites that archive:** a later re-run moves the current database to
  a timestamped file instead.

### 5b. Re-segmentation from the dense CHMs — `p5_segment.py` (Amendment 2)

- **Canopy mask per epoch:** density-matched 0.5 m CHM > 2 m. From Amendment 3 onward it is
  built from **vegetation-class returns only**: classes 1, 3, 4 and 5, excluding buildings (6),
  noise (7, 18) and bridges (17). Then a 3×3 binary closing, and holes filled.
- **Crown:** an 8-connected component of the 2020 mask, kept if ≥ 50 m² and ≥ 8 m tall.
- **Footprint:** the 2020 component ∪ the 2025 components overlapping it. A 2025 component
  overlapping two or more kept 2020 components flags `merged`.
- **Stand-alone (`alone`):** no canopy pixel (> 2 m, either epoch) outside the footprint lies
  within 3 m of it (a disk dilation of radius 6 px).
- **Large:** 2020 maximum ≥ 12 m and 2020 component area ≥ 100 m².
- **`multi_tree_suspect`:** more than 3 connected peak regions (local maxima of a 4.5 m window,
  ≥ 0.7·H) in the 2020 component.
- **Labels:** from the 2020 polygon with the greatest overlap (`crownID_2020`, `sp_list`,
  `n_sp`, and `label_overlap_frac`, the overlap ÷ footprint area). A register species is
  accepted only if overlap ≥ 0.3 and the polygon is single-species.
- **crownID** = (index of the tile in `$P5_WORK/all_tiles_index.csv` + 1) × 10⁶ + component
  id. That index is the 3,376 tiles with both epochs, sorted.

**Tier-1 result:** 21 tiles, 4,258 components, 2,439 large, but **only 164 large, stand-alone,
single trees** (≈ 8 per tile). Example tile map: `figures/diag_reseg_tile.png`. There, dense
woodland forms one continuous 22.6 ha canopy patch, and the stand-alone trees are the
scattered paddock trees beside it.

### 5c. Stand-alone census from the 1 m CHM products — `p5_census.py` (Amendment 3)

The existing per-tile 1 m CHMs of both epochs (`/scratch/xe2/cb8590/ACT2020_products/*_chm_crowns_res1_uint8.tif`,
`/scratch/xe2/cb8590/ACT2025_products/*_chm_crowns_res1_uint8.tif`; 255 = no data) are screened
with the same rules at 1 m.
- Apices are counted as **connected peak regions**, because the uint8 heights make flat
  tops.
- **Command:** `python -m treespec.p5_census --tiles-file $P5_WORK/ps_tiles.csv --out $P5_WORK/census_ps_tiles.csv --procs 6`,
  run on the login node, a few minutes.
- `ps_tiles.csv` holds the **538 tiles ≥ 90% inside the PlanetScope footprints**.
- **Result:**
  - 49,359 large canopy components;
  - 13,752 stand-alone;
  - **5,042 stand-alone and single**, median 8 per tile;
  - **231 tiles hold ≥ 10** (3,622 trees);
  - only 1,255 lie on tiles at or above the median density in both epochs.
- **Agreement with the 0.5 m point-cloud segmentation** on the same tiles: 24 vs 29 for
  684000_6096000, and 5 vs 4 for 698000_6094000.
- **Processing set (Amendment 3):** those 231 tiles ∪ the 21 tier-1 tiles = **247 tiles**
  (`$P5_WORK/seg_tiles.csv`), run with
  `python -m treespec.p5_canopy --seg --tiles <E>_<N>+...`. Each tile gets a single
  point-cloud pass (read, thin, CHMs, re-segment, metrics) under PBS `jobs/p5_seg.pbs`
  (4 cpus, 24 GB, 2 h, about 10 tiles per job).

### 5d. Formulas and standardisation, as coded (`p5_canopy`, `p5_segment`, `p5_db.main_seg`, `p5_robust`)

**Per crown and epoch** (`p5_canopy`; 0.5 m grid; canopy = height > 2 m):
- LAIₑ = −ln(max(gap, 0.01)), gap = first-return gap fraction.
- **r_laie** = LAIₑ₂₀₂₅ / LAIₑ₂₀₂₀, defined only where LAIₑ₂₀₂₀ > 0.05.
- **Changes:**
  - Δ = 2025 − 2020 for LAIₑ, cover, upper share and upper/lower ratio;
  - voxel loss, gain and upper loss are shares of the 2020 voxels.
- **Split halves A and B** are defined by the parity of each pulse's GPS-time rank.
- **Scan angle:** mean |scan angle| of canopy returns.
  - 2020: |`scan_angle_rank`|, integer degrees, point format 1.
  - 2025: |`scan_angle`| × 0.006°, point format 7.
  - Δscan = 2025 − 2020, in degrees.
- **Other flags:**
  - `edge_trunc`: the footprint lies within 2 m of the tile edge;
  - `hard_surface_2025`: returns per canopy pulse (rpp) in 2025 < 1.2;
  - `bld_dist_2025`: distance to the nearest 2025 class-6 return, **within the tile only**.

**Per crown in `p5_segment`:**
- `elongation` = √(λmax/λmin) of the covariance of the footprint's pixel coordinates;
- `n_apex20` = connected peak regions: local maxima of a 4.5 m (9-cell) window, ≥ 0.7·H.

**Database (`p5_db.main_seg`):**
- **Peer set `ok`** for tile medians and split-half σ: p95₂₀₂₀ ≥ 8 m and ≥ 200 canopy returns
  in 2020, all genera. The smallest tile has 28 crowns in `ok`, and no minimum is enforced.
- **Split-half z:**
  - z_m = sign_m · (Δ_m − median_tile(Δ_m | ok)) / σ_m;
  - σ_m = 1.4826 · MAD_tile(Δ_A − Δ_B | ok) / 2. This is the robust form of the protocol's
    √(var(A − B)/4).
  - Signs make loss negative: LAIₑ +, cover +, upper share +, upper/lower +, voxel loss −,
    voxel upper loss −, voxel gain +.
- **Relative ratio:** `rel_laie_ratio` = r_laie / median_tile(r_laie | ok), over **all genera**
  (Amendment 9 item 4).
- **Scan residualisation** (Amendment 4):
  - Spearman ρ(z, Δscan) is computed over provisional candidates: large, alone, in a
    footprint, not edge-truncated. n = 6,089 for LAIₑ and voxel loss, 6,044 for upper share.
  - Where |ρ| ≥ 0.10, within each tile with ≥ 10 crowns holding both values:
    z ← z − (b₀·Δscan + b₁) + median_tile(z). (b₀, b₁) is the ordinary least-squares line over
    **every** crown on the tile with both values.
  - The raw values are kept as `z_*_raw`.
- **`present_2025`:** rpp₂₀₂₅ ≥ 1.2, p95₂₀₂₅ ≥ 3 m and ≥ 100 canopy returns in 2025.
- **`excluded`:** `edge_trunc`, or `bld_dist_2025` < 5 m, or `hard_surface_2025`, or < 300
  canopy returns in 2020, or `merged`, or `multi_tree_suspect`.
- **Pools:**
  - U = a register *Eucalyptus* with sub-type OPEN SPACE TREE or RESERVE TREE;
  - W = `treesp1` starts with "Eucalyptus" and there is no non-eucalypt register label. Other
    register eucalypts inside eucalypt communities also fall here (Amendment 9 item 3);
  - P = no register genus and no register sub-type;
  - otherwise no pool.

**Peer-relative units** (`p5_robust`, Amendment 5):
- rz_m = (z_m − median_tile(z_m | large)) / (1.4826 · MAD_tile(z_m | large)), for m ∈ {LAIₑ,
  upper share, voxel loss}. It uses the scan-residualised z, with every `large` crown on the
  tile (all genera) as peers.
- **rz is a robust spread among peers. It is not a noise estimate.**
- `loss_composite` = mean(rz_laie, rz_upper_share, rz_vox_loss). The split-half version is kept
  as `loss_composite_sh`.
- `gain_composite` = mean(rz(z_vox_gain), rz(Δ CHM area), rz(Δp95)). **Voxel gain is not
  scan-residualised.**

## 6. Genus

**LiDAR genus model: fitted and evaluated, not used.** `python -m treespec.p5_genus` on the polygon-layer
database:
- **Training set:** 2,207 register-labelled crowns on 11 tiles, 75.4% *Eucalyptus*.
- **2020-structure model:** AUC **0.56** under 5-fold GroupKFold by tile, against **0.80**
  under random stratified folds.
- **With 2025 point colour added:** 0.67 against 0.86.
- **Per-tile standardisation made it worse** (0.40 and 0.43).

The model learns tile-specific patterns from 11 labelled tiles, not genus, so it is not used
for selection (Amendment 2). Genus then comes from:
- **pool U:** the register;
- **pool W:** the vegetation community's `treesp1` being a *Eucalyptus*. **98.3% of the 292
  register-labelled crowns inside grassy polygons on the tier-1 tiles are *Eucalyptus***.
- **pool P:** unlabelled trees outside eucalypt communities; genus **unverified** and checked
  by eye on chips.

Every selected tree is also checked on its chip.

### 6a. The re-segmented database — `python -m treespec.p5_db --seg --tiles-file $P5_WORK/seg_tiles.csv --expect-all`

**Run:** 247 tiles in 26 PBS jobs (`$P5_WORK/jobs/seg_jobids.txt`), all exit 0, **61.5 SU**,
2026-09-24 00:55–02:38. A few nodes ran slowly: the one-tile express smoke test took 26.8 min
for a tile that took 2.9 min on `normalbw`.

**Attrition** (`output/euc_sample/candidate_attrition.csv`):

| Step | Crowns |
|---|---:|
| Re-segmented crowns ≥ 8 m on the 247 tiles (all inside PlanetScope footprints) | 80,989 |
| Large (≥ 12 m, ≥ 100 m²) | 44,320 |
| + stand-alone (3 m clear) | 6,650 |
| + not excluded (see below) | 3,063 |
| + pool U / W / P | **2,814 candidates** |

Excluded crowns are edge-truncated, within 5 m of 2025 building returns, hard-surfaced in
2025, carry < 300 canopy returns in 2020, are merged, or are multi-tree suspects.
- **The canopy-return cut departs from the protocol,** which set 500. It is recorded as
  Amendment 9 item 1 and in `output/CONTRACT_VIOLATION.md`. No selected crown has fewer than
  500 returns.
- **Pool W does not require grassy structure** (Amendment 9 item 2).
- **The formulas are in §5d.**

By pool, the candidates are **W** 1,737 (eucalypt-dominated vegetation community), **P** 1,018
(unlabelled, genus unverified) and **U** 59 (register eucalypts in open space or reserves).

A register species is accepted only when the best-overlap 2020 polygon is single-species and
covers ≥ 30% of the footprint.

## 7. Distributions and blind tail purity

### 7.1 View geometry (Amendment 4) — `output/euc_sample/scan_angle_check.json`

Spearman ρ between Δscan (the change in mean |scan angle|, 2025 − 2020) and each loss z,
among 6,089 provisional candidates:

| Metric | ρ with Δscan | Residualised? |
|---|---:|---|
| ΔLAIₑ | **−0.49** | yes |
| Voxel loss | **+0.41** | yes |
| Upper-crown share | −0.10 | no (just under the pre-set 0.10) |

**View geometry is a large confound for stand-alone crowns, as Liu et al. (2018) warn.** The
residualisation is a within-tile linear regression on Δscan. The raw versions are kept as
`z_*_raw`.

### 7.2 Distributions, iteration 1 — `p5_dist describe --iter 1`

Outputs: `dist_quantiles_iter1.csv`, `dist_corr_iter1.csv`, `dist_pca_iter1.csv` and
`figures/fig_p5_dist_iter1.png`. All are for the 2,814 candidates.

- **One dominant loss axis.** PC1 explains 57.7% of the five loss z's, with near-equal loadings
  on LAIₑ, cover, upper share and voxel loss. PC2 (19.4%) is the upper/lower ratio alone.
  ΔLAIₑ correlates 0.85 with Δcover and 0.72 with ΔCHM crown area: part of the foliage-loss
  signal is lateral crown shrinkage, which the union footprint makes visible.
- **Split-half noise is tiny next to between-flight variation.**
  - Median σ per tile: LAIₑ 0.015, cover 0.003, upper share 0.004, voxel loss 0.007.
  - Candidate ΔLAIₑ spans an interquartile range of −0.17 to +0.35, so z spans −90 to +60.
  - Voxel turnover is large even in the median crown (loss 0.30, gain 0.27 of 2020 voxels): at
    ≈ 30 pulses/m², 1 m occupancy flickers.

  This was taken to **Amendment 5**: loss metrics are re-expressed relative to tile peers, as
  (z − tile median) ÷ (1.4826 · tile MAD) over all large crowns (`p5_robust.py`). Thresholds
  are restated in those units.
- **Relative foliage ratio:** 5th percentile 0.53, 10th 0.67, median 0.99.

### 7.3 Blind purity review — the QA loop (protocol §8; Amendments 6–7)

**Why.** The protocol requires that the affected tail be ≥ 80% true thinning, dieback or death,
judged blind on chips, before thresholds are final. Each iteration draws crowns, renders them
without their stratum, rates them, and only then opens the key.

**Draws.**
- **Iteration 1:** `python -m treespec.p5_dist draw --iter 1 --n 50`, seed 1001. 50 crowns each
  from the bottom 5% of the loss composite (loss tail), the 40–60% band (middle) and the top 5%
  (gain tail) of the 2,814 candidates.
- **Iterations 2 and 3:** `python output/euc_sample/scripts/review_iter23.py draw --iter {2,3}`.
  This script reproduces the inline draws of 2026-09-24 exactly (checked: identical keys).
  - Iteration 2: 40 of the 73 affected-rule crowns not in iteration 1, plus 25 healthy-rule
    crowns, seed 2002.
  - Iteration 3: every affected-rule crown not yet reviewed (33), plus 20 healthy-rule decoys,
    seed 3003.

Each draw is shuffled and given blind ids (`B<iter>-<nnn>`). The key goes to
`review_iterN_KEY.csv` and is not opened until the ratings file exists. Crown outlines for the
pages come from `python output/euc_sample/scripts/review_iter23.py geoms --iter N`.

**Pages.**
- **Command:** `python -m treespec.p5_chips review --sample output/euc_sample/review_iterN_sample.csv --out output/euc_sample/review/iterN --geoms $P5_WORK/review_iterN_geoms.gpkg --procs 8`.
- **Layout:** six crowns per page, four panels each: 2023-11 RGB, 2025 RGB, CHM 2025 − 2020
  (±5 m, diverging) and an E–W side view of both epochs' points. The crown outline is drawn;
  the only text is the blind id.

**Rating.**
- **Categories:** one per crown, from thinning/dieback, dead/stag, pruned, storm limb loss,
  removed/built, segmentation error, neighbour intrusion, fine, cannot tell. Each gets a
  one-line note (`review_iterN_ratings.csv`).
- **Decision rules used:**
  - a sector gone with the rest of the crown green → **storm limb loss**;
  - a lost sector that was visibly dead (grey, leafless) in the 2023 image, or whose dead
    branches still stand → **thinning/dieback**;
  - an outline over two or more crowns → **segmentation error**;
  - a crown that looks sparse but has no measured loss → recorded as seen (thinning), and in
    the healthy stratum it counts as a contaminant ("chronically thin").
- **The rater** was the AI agent running this pipeline, working from the rendered pages with
  the key unopened. There was **one rater and no inter-rater check**. The contact sheets (§9)
  are there for a human to re-rate.
- **How blind it was:**
  - The rater also wrote the rules.
  - It knew each iteration's design: for example, that iteration 3 held every remaining
    affected-rule crown plus 20 decoys (33 of 53).
  - The Wilson intervals leave out rater variance. They also treat each iteration as a random
    sample, although iteration 3 was the whole remainder.

**Scoring.**
- **Iteration 1:** `p5_dist score --iter 1`.
- **Iterations 2 and 3:** `review_iter23.py score --iter N`, which gives Wilson 95% CIs and,
  for iteration 3, the pooled out-of-sample estimate over iterations 2 and 3.
- **Purity** = share rated thinning/dieback or dead/stag.

| Iteration | Rules in force | Stratum | n | Result |
|---|---|---|---:|---|
| 1 | Amendment 5 | loss tail (bottom 5%) | 50 | purity **52%**. Contaminants: removed/built 15, storm limb loss 4, cannot tell 3, pruned 2 |
| 1 | | middle | 50 | 76% fine; 6 thinning, 1 dead, 4 cannot tell, 1 pruned |
| 1 | | gain tail | 50 | 90% fine; 4 segmentation errors |
| 2 | Amendment 6 | affected rule, fresh | 40 | **75%** (95% CI 60–86%). Storm limb loss 5, fine 2, cannot tell 2, segmentation error 1 |
| 2 | | healthy rule | 25 | 84% fine; 3 chronically thin, 1 segmentation error |
| 3 | Amendment 6 | affected rule, all remaining | 33 | **79%** (62–89%). Storm limb loss 5, removed/built 1, cannot tell 1 |
| 3 | | healthy rule | 20 | 75% fine; 3 segmentation errors, 1 storm limb loss, 1 cannot tell |
| **2 + 3** | Amendment 6 | **affected rule, out of sample** | **73** | **76.7% (65.8–84.9%)**; 80.0% (69.2–87.7%) excluding 3 cannot tell |
| **2 + 3** | | **healthy rule** | **45** | **80.0% fine (66.2–89.1%)** |

**Amendment 6 came from iteration 1**, fixed before iteration 2 was drawn:
- **QA rules for all crowns:** standing (p95₂₀₂₅ ≥ 0.5·p95₂₀₂₀); ≥ 50 m from 2025 building
  returns; elongation ≤ 2.0.
- **For affected:** relative LAIₑ ratio ≤ 0.75.
- **Thresholds:** affected loss_r ≤ −1.0 with ≥ 2 families ≤ −1.5; healthy every rz ≥ −0.75.

### 7.4 Rules tried and rejected (Amendment 7)

These were tested on iterations 1–2 (in-sample) before iteration 3.

- **Sector concentration of loss** — `python -m treespec.p5_sector --procs 8`, 16 s on the
  login node.
  - **Per candidate:** canopy cells (CHM₂₀₂₀ > 2 m inside the footprint) and loss cells (drop
    ≤ −2 m) on the saved 0.5 m vegetation CHMs, in 8 × 45° sectors about the 2020 canopy
    centroid.
  - **Metrics:** `sec_loss_frac`, `sec_n30` (sectors ≥ 30% loss), `sec_conc3` (the largest
    share of loss cells in 3 adjacent sectors; 0.375 if even) and `sec_min_frac`.
  - **Result:** `sec_conc3` ≥ 0.6 removes 4 of 9 limb losses but 9 of 56 dieback crowns. No
    threshold separates them, so it is not a rule. The metrics are in `sector_metrics.parquet`.
- **2020 crown state:** the robust z of LAIₑ₂₀₂₀ within the tile is the same for crowns rated
  chronically thin (median 0.00) and fine (−0.01), so it is not a rule.

**Decisions:**
- **The 80% target is recorded as not met** in `output/CONTRACT_VIOLATION.md`; it is not
  lowered.
- **Every affected crown is reviewed** (iteration 3 completes it).
- **The visual screen removes only segmentation errors.** Other ratings are carried as flags,
  because removing crowns on optical appearance would pre-select the treatments for the
  spectral difference prompt6 is to test.

## 8. Treatments and spatial design — `python -m treespec.p5_select --aff-thr -1.0`

Defaults: `--target 500 --healthy-min 500 --cap-frac 0.05 --spacing 30 --per-aff 3 --seed 0`.
Outputs: `sample.gpkg`, `sample.csv` (one row per tree with every database column plus the
design, visual and genus fields) and `sample_design.json`.

**QA and scope**, applied to all 2,814 candidates:

| Step | Crowns |
|---|---:|
| Candidates | 2,814 |
| + present in 2025 | 2,773 |
| + standing (p95₂₀₂₅ ≥ 0.5 p95₂₀₂₀) | 2,757 |
| + ≥ 50 m from 2025 building returns | 2,349 |
| + elongation ≤ 2.0 (Amendment 6) | 2,205 |
| − pool P crowns in mapped non-eucalypt stands (Amendment 8) | 2,184 |
| − visual segmentation errors (any iteration) | 2,178 |

The Amendment 8 stands are *Casuarina*, *Pinus*, *Salix* and *Populus* (`treesp1`).

**Treatments.** All units are peer-relative robust z, *rz* = (z − tile median) ÷ (1.4826 · tile
MAD).
- **Affected:** loss composite ≤ −1.0, **and** ≥ 2 of rz_laie, rz_upper_share, rz_vox_loss ≤
  −1.5, **and** relative LAIₑ ratio ≤ 0.75. **90 eligible.**
- **Healthy:** every one of those three rz ≥ −0.75. **1,301 eligible.**
- **Excellent:** the top 20% of the gain composite among eligible healthy (**261**), tagged `_EX`.

Before the scope and visual exclusions, the affected rule's attrition over the 2,205 QA crowns
was: loss composite ≤ −1.0 → 207; + two families → 114; + relative ratio → 94.

**Spatial design** (protocol §9):
- **Blocks** = the 1 km LiDAR tiles. Affected trees are taken block by block, in shuffled block
  order, most affected first. The cap is ⌈5% × 90⌉ = 5 per block; the largest block holds 4.
- **Spacing:** ≥ 30 m edge to edge between any two selected crowns.
- **Pairing:** each affected tree gets ≤ 3 healthy trees from its own block, nearest in
  standardised (log area, p95₂₀₂₀).
  - An affected tree whose block has no eligible healthy tree cannot be paired and is kept as
    a **reserve** (2 trees; listed with `role = reserve_unpaired`, not counted).
  - Healthy trees are then topped up to 500 from blocks without affected trees, round-robin
    over shuffled blocks. The cap is 25 per block; the largest holds 12.

**Result:**

| Group | Count |
|---|---:|
| Affected (paired) | **86** |
| Healthy paired | 241 |
| Healthy unpaired | 259 |
| Healthy total | **500**, of which 97 excellent |
| Blocks holding affected trees | 57 |
| Blocks in total | 171 |

Versus the first selection, made before Amendment 8, 576 trees are unchanged.
- **15 dropped out:**
  - 3 affected and 6 healthy lay in mapped *Pinus*, *Casuarina* or *Salix* stands;
  - 6 healthy were displaced by the changed pairing and spacing.
- **12 healthy were added.**

The dropped trees' chips are in `chips/_superseded_A8/`.

**Balance (SMD).**
- **Paired set:** p95₂₀₂₀ −0.09, footprint area −0.08, x −0.01, y −0.02. All are within the
  protocol's 0.1.
- **All healthy:** area −0.22. The unpaired healthy are larger, so use the paired set, or adjust
  for size, where size matters.

**Pools and genus basis** (`genus_flag`):
- **Affected:** W 63 (community prior), P 23 (unverified), U 0.
- **Healthy:** W 312, P 184, U 4 (register: 3 *E. mannifera*, 1 *E. polyanthemos*).

**Order regions** (a crown can lie in two footprints):
- **Affected:** ARBO 3, BELC 25, MJRA 23, WODN 38.
- **Healthy:** 36, 117, 134, 243.

**Visual flags carried in `sample.csv`** (`visual_rating`, `visual_note`, `visual_iter`,
`blind_id`, `visual_flag`):
- **Affected (all 86 reviewed):**
  - 70 `visual_confirms` (46 thinning/dieback, 24 dead/stag);
  - 11 `visual_structural` (10 storm limb loss, 1 removed/built);
  - 5 `visual_disagrees` (2 fine, 3 cannot tell).
- **Healthy (45 reviewed):** 40 fine, 2 `visual_chronic_thin`, 1 structural, 2 cannot tell; 455
  not reviewed.

## 9. Chips and contact sheets — `p5_chips.py`

1. **Chip list.** `python output/euc_sample/scripts/chip_list.py --superseded-tag A8` writes
   `sample_chips.csv`, one row per tree including the 2 reserves:
   - `treatment` = affected or healthy;
   - `label` = species field, pool, loss composite, relative LAIₑ, Δp95 and visual rating;
   - `fname_tag` from the flags:
     - `EX` excellent;
     - `LIMB` storm limb loss;
     - `RMV` removed;
     - `VF` visually fine;
     - `CT` cannot tell;
     - `CHR` chronically thin healthy;
     - `RES` reserve.

   It also writes `$P5_WORK/sample_geoms.gpkg`, and moves chips of trees no longer in the list
   to `chips/_superseded_<tag>/` (never deleted).
2. **2023 tiles.** The compute nodes have no internet, so the ACTmapi tiles are cached on the
   login node first: `python $P5_WORK/precache2023.py`, 6 threads, 591 of 591 crowns.
   `fetch_2023` now writes each tile atomically: a first, interrupted cache run left half-written
   tiles.
3. **Chips and sheets.** PBS `jobs/p5_chips.pbs` (copy in `scripts/jobs/`): `normalbw`, 28
   cpus, 120 GB. It runs:
   - `python -m treespec.p5_chips chips --sample output/euc_sample/sample_chips.csv --out output/euc_sample/chips --geoms $P5_WORK/sample_geoms.gpkg --procs 28`
   - then `python -m treespec.p5_chips sheets --sample output/euc_sample/sample_chips.csv --out output/euc_sample/chips`
   - **First run:** job 179692125, 3.7 min, 591 chips, 0 failures.
   - **After Amendment 8**, all chips were re-rendered with a shorter title, because long
     three-species priors had clipped the right end (the visual rating): job 179692410. The
     earlier renders are in `chips/_superseded_titles/`.

**Chip:** 60 × 60 m, north up, the crown outline drawn, eight panels:
- 2023-11 RGB 0.15 m;
- 2025 RGB and 2025 CIR from the 75 mm ECW. On the 21 tier-1 tiles they are windows of
  per-tile 0.15 m GeoTIFFs cut once (`p5_chips ortho`, PBS `jobs/p5_ortho.pbs`); elsewhere each
  crown is cut from the ECW (about 13 s) and cached in `$P5_WORK/chip_cache/`;
- CHM 2020 and CHM 2025 on a shared scale;
- CHM change (±5 m);
- side views E–W and N–S of both epochs' points in a 3 m strip.

The panel arrays are saved beside each PNG (`.npz`).

**Layout** (`output/euc_sample/chips/`):
- `affected/affected_<crownID>[_TAG].png` (88: 86 selected + 2 reserves);
- `healthy/healthy_<crownID>[_TAG].png` (500);
- contact sheets `contact_<treatment>_{rgb2025,chmdiff}_pNN.png`, 100 trees per page, titled with
  crownID and tag (affected 1 page each; healthy 5 each).

## 10. Species prediction — NOT RUN in this session

**Model to use** (runbook §4b; the project's best 1 km-blocked model at eucalypt species level):
- **Primary:** the pilot stage-3 `eucalyptus_only` **1-D CNN** over the ordered 12-month ×
  15-signal cube of 2023 whole-crown PlanetScope composites, 11 species.
  - Balanced accuracy **0.327** and macro-F1 0.220 under 1 km-blocked CV; BA **0.156** leaving
    one district out.
  - Per-species recall from 0.11 (*E. bridgesiana*) to 0.47 (*E. blakelyi*).
- **Alongside:** XGBoost on the same inputs, BA 0.270, macro-F1 0.244.

**Why not run.**
- The new crowns (re-segmented, §5b) have never had a PlanetScope series extracted.
- The runbook requires extraction v3: per-scene windowed reads over the processed tiles, the
  accepted co-registration shifts, and the all-crown ring exclusion actually applied. Nothing
  in the pipeline yet does that for the re-segmented crowns.
- Building and testing that extraction was ranked behind finishing the sample. Species
  prediction never enters selection (runbook "Never" list), so no selection result depends
  on it.

**Consequence.** The sample carries two species fields, never merged:
- `species_register` (pool U only; 4 healthy trees);
- `species_prior` (the vegetation community's `treesp1–3`; a prior, not an identification).

`species_pred` is absent. It should be the first job of prompt6, which needs the same
extraction anyway. At a BA of 0.33 the prediction will be weak per tree (§ Discussion).

## 11. Reproduction checklist

**Inputs.** Copy `output/euc_sample/inputs/` to `$P5_WORK` first; scratch is purged, and the
backfill can add rasters. It holds:
- `all_tiles_index.csv`, `ps_tiles.csv`, `tier1_tiles.csv`;
- `seg_tiles.csv`: census tiles with ≥ 10 stand-alone single trees, ∪ tier 1, **sorted by tile**;
- `census_ps_tiles.csv`, `census_all_act_tiles.csv`;
- `ecw_mosaic_extents.csv`: gdalinfo extents of the 2025 ECW mosaics, built inline;
- `ps_footprints.gpkg` and `ps_footprints_files.csv`;
- `lidar_tile_density.csv`.

**Row order matters.** crownIDs come from the row order of `all_tiles_index.csv` (sorted by
tile), and every draw is positional, so keep the files as they are.

**Code** is at commit b5e562d or later. Run from the repo root with the §1 environment.

1. **Tiles:** `python output/euc_sample/scripts/tiers.py --out $P5_WORK`, or use the frozen
   copies.
2. **Census:**
   - `python -m treespec.p5_census --tiles-file $P5_WORK/ps_tiles.csv --out $P5_WORK/census_ps_tiles.csv --procs 6`;
   - the same on `all_tiles_index.csv`, giving `census_all_act_tiles.csv`.
3. **Optional, for §5a and §6 only: the polygon-layer pass on tier 1.**
   - `qsub -v TILES=<E>_<N>+... jobs/p5_canopy.pbs`, which runs `p5_canopy --tiles`;
   - `python -m treespec.p5_db --expect-all`;
   - `python -m treespec.p5_genus`.
4. **Point clouds:** `qsub -v TILES=<E>_<N>+... jobs/p5_seg.pbs`, about 10 tiles per job,
   26 jobs. It runs `p5_canopy --seg`. Check that all 247 outputs exist.
5. **Database:** `python -m treespec.p5_db --seg --tiles-file $P5_WORK/seg_tiles.csv --expect-all`.
6. **Distributions**, in split-half units, before Amendment 5:
   `python -m treespec.p5_dist describe --iter 1`.
7. **Peer-relative units:** `python -m treespec.p5_robust`.
8. **Blind iteration 1:**
   - `python -m treespec.p5_dist draw --iter 1`;
   - `python output/euc_sample/scripts/review_iter23.py geoms --iter 1`;
   - render the pages (§7.3);
   - rate them into `review_iter1_ratings.csv`;
   - `python -m treespec.p5_dist score --iter 1`.
9. **Blind iterations 2 and 3:** `review_iter23.py draw --iter N`, render, rate, then
   `review_iter23.py score --iter N`.
10. **Descriptors:** `python -m treespec.p5_sector --procs 8 --merge`.
11. **Selection:** `python -m treespec.p5_select --aff-thr -1.0`.
12. **Chip list and imagery:**
    - `python output/euc_sample/scripts/chip_list.py`;
    - `python output/euc_sample/scripts/precache2023.py`, on the login node;
    - per-tile orthos for tier 1:
      `python -m treespec.p5_chips ortho --sample <tile>,<tile>,... --out /tmp`
      (`scripts/jobs/p5_ortho.pbs`).
13. **Chips and sheets:** `qsub scripts/jobs/p5_chips.pbs` (commands in §9).
14. **Numbers and figures:**
    - `python output/euc_sample/scripts/p5_numbers.py`, giving `results_numbers.json`;
    - `python output/euc_sample/scripts/p5_figures.py`.

**Expected counts:**

| Stage | Count |
|---|---:|
| Crowns | 80,989 |
| Candidates | 2,814 |
| After QA and scope | 2,178 |
| Affected-eligible | 90 |
| Affected selected | 86 (+ 2 reserves) |
| Healthy selected | 500 (97 excellent) |

**What will differ on a re-run:**
- **Blind ratings** are judgements. A new rater will produce different segmentation-error
  exclusions and flags.
- **The ACTmapi service** may be withdrawn ("may be taken offline").
