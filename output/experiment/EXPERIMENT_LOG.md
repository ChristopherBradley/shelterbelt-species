# EXPERIMENT_LOG — shelterbelt-species (chronological)

Environment: NCI Gadi login node (`gadi-login-05`) for CPU work; PBS `normal` for Sentinel-2 extraction; conda env
`/g/data/xe2/cb8590/miniconda/envs/species` (Python 3.12: geopandas 1.x, rasterio, xgboost, lightgbm, scikit-learn,
geotessera 0.10.x); `module load dea/20231204` inside PBS for the datacube. `LOCAL_GPU=none`. Analysis CRS EPSG:3577.

## 2026-09-25 23:48 — Sentinel-2 monthly composites (PBS 179882790 box A, 179882791 box B)
`output/idea-gen/pilots/s2_monthly_composites.py`: `load_ard` over `ga_s2am/bm/cm_ard_3`, s2cloudless mask,
`min_gooddata=0.2`, `group_by=solar_day`, 10 m EPSG:3577, monthly median of 10 NBART bands + clear-obs count, one
COG per month, restartable. Requested 8 cpu / 32 GB / 2.5 h each (≤ 40 SU each). Started running 23:42.

## 2026-09-25 23:50 — Label engine
`build_labels.py lat_34_lon_148` → `/g/data/xe2/cb8590/shelterbelt_species/data/labels/labels_lat_34_lon_148_pilot.parquet`
(22,003 patches in boxes A+B). Patch footprint = centreline buffered by skeleton_width/2 (the raster patch polygon is
not stored as vector). Sources and rules: see script header and `output/PROJ_NOTES.md`.

## 2026-09-26 00:00 — LiDAR structure features (login node)
`lidar_structure_features.py`: windowed reads of 1 m CHM (uint8 m, nodata 255) per patch; height stats, crown maxima
density, NN-distance CV, centreline Welch spectrum (2–12 m band) peak wavelength / prominence / spectral flatness / ACF.

## 2026-09-26 00:10 — VLM photo-interpretation protocol (FIXED BEFORE ANY CHIP WAS VIEWED)
Interpreter: the orchestrating Claude agent (claude-fable-5-1) reading PNG chips with the Read tool. No other model.
Chips: `render_wayback_chips.py` → Esri World Imagery Wayback release **26334 (2026-08-05)**, XYZ JPEG tiles, finest
available zoom (19 → 18 → 17), **160 m × 160 m** window centred on the patch centroid, patch footprint outlined in
1-px yellow, 50 m scale bar. Capture date/satellite NOT queried per chip (release date only) — limitation logged.
Draw: PREREGISTRATION.md (200 gold stratified-random by width bin within box; 40 blind calibration). Chips are labelled
in shuffled order; the interpreter does not see stratum, provenance or adjacency while labelling.

**Verbatim prompt applied to every chip** (self-instruction, recorded here so the method is reproducible):
> You are photo-interpreting a 160 m × 160 m sub-metre overhead image chip of agricultural land in south-eastern
> Australia (Wayback basemap, ~0.24–0.5 m ground pixel). The yellow outline marks a mapped woody patch. Classify the
> dominant canopy INSIDE the yellow outline as one of:
> `pine` — Pinus radiata: dark blue-green, dense, small tight conical/rounded crowns, often in planted rows, long
> shadows relative to crown width, uniform height; `broadleaf` — Eucalyptus / native broadleaf: grey-green to
> olive, open irregular crowns with visible gaps and branch structure, variable size, rarely in rows;
> `other` — non-tree or clearly other (Casuarina/Callitris/exotic deciduous, shrubland, dead/cleared, built);
> `unsure` — cannot decide.
> Also record: `acacia_present` (yes/no/unsure: pale yellow-green or fine-textured lower canopy, silver-grey
> foliage, or visible yellow flowering), `rows_visible` (yes/no), `mixed_within_outline` (yes/no), and
> `confidence` 1–3 (3 = would defend under review; 2 = probable; 1 = guess).
> Output one line: `pid, class, confidence, acacia_present, rows_visible, mixed_within_outline, <≤12-word rationale>`.

Gold entry rule: confidence 3 only. Calibration: the 40 blind chips are scored against their weak-label class after
all labelling is complete; confidence-3 precision must be ≥ 0.90 (PREREGISTRATION.md).

## 2026-09-25 23:38 – 2026-09-26 00:20 — Pilot infrastructure (generate-idea Phase 5, CPU only)
- 23:42–23:53 PBS 179882790 (box A S2 2024 monthly composites): 12/12 months, 10:55 walltime, **2.9 SU**, exit 0. Jan 2024 47 % nodata (1 clear pass).
- 23:42–~00:05 PBS 179882791 (box B): 12/12 months (epilogue SU to be recorded).
- 23:45 Tessera 2024 embeddings (geotessera 0.10, py3.12 env `species`): box A 16 tiles (27 GB), box B 16 tiles; login-node download.
- 23:50 `build_labels.py` v1 (22,003 patches; ABARES pine 1,590 = 1,068 interior + 522 edge; SVTM eucalypt 12,863; other 696). v2 rerun degraded (SVTM server 500s, ALA 503) → v1 frozen as the working set (`labels_v1_frozen.parquet`).
- 23:52 `lidar_structure_features.py`: 22,003/22,003 patches covered (7.5 min login node). Coverage audit: 87.3 % of 162,793 Canberra-region patches have 1 m CHM.
- 23:52 `svi_coverage_audit.py`: KartaView 21,507 photos; 2.0 % of patches within 50 m (box A 0 %); NOT viable per pre-registration.
- 23:55–00:20 `extract_patch_features.py`: S2 (10 bands × 12 months mean/median/std + 7 indices + seasonal aggregates), Tessera (128-d mean/median/core-eroded mean), percent cover; footprint shifts (0,0)/(+10,0)/(0,+10) m for the registration gate; merged `feat_AB_shift*.parquet` (22,003 × 960).
- 23:57–00:20 `render_wayback_chips.py` → 241 chips (release 26334; zoom 18 = 0.49 m rural, 19 = 0.24 m near Canberra); one crash on a dropped connection, resumed with retries.
- 00:00–00:20 VLM photo-interpretation of all 241 chips under the fixed protocol above (blind to stratum/provenance; chips read in shuffled order in batches of 8). Results: `output/experiment/data/vlm_labels.csv`; calibration and gold tables in `output/idea-gen/pilots/results/vlm_calibration.json`.
- 00:21 `acacia_separability.py`: n_acacia = 0 → INSUFFICIENT → mixed class not trained (pre-registered rule).
- 00:21 PBS gold evaluations submitted: 179885363 (box A primary), 179885364 (pooled A+B); weak-label pipeline check 179885228 (`pilot_eval.py`). Login-node `pilot_eval.py` attempt was killed after 22 min (CPU-time limit risk) and moved to PBS.
- 00:24 Stage-2 feature extraction for the Canberra region submitted: 12 S2 sub-box jobs 179885388–179885399; region patch table + LiDAR features 179885423; deployment chain (extract → `train_deploy.py` → `make_outputs.py`) submitted with `afterok` dependencies.

### Deviations from PREREGISTRATION.md so far
- None in thresholds. Label-source note: the v2 label rerun was discarded in favour of v1 (more SVTM coverage); ALA contributed no labels (server 503). S1 gate (a) FAILS on gold counts — reported as FAIL, not relaxed.
