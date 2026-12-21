# Project Dashboard — shelterbelt-species

NORA (Night Owl Research Agent) project dashboard. Skills read this file for control flags,
environment config, and canonical output paths.

**Authoritative brief: `RESEARCH_PLAN.md` (written 2026-09-26 11:20, direction set by the user).**
It outranks `BRIEF.md` and every framing written during the overnight run. In one line: *a shortage
of labels is a task to be solved, not a finding to report* — build more good labels, then train a
model, then ship the product.

## Control Flags

```yaml
AUTO_PROCEED: true
HUMAN_CHECKPOINT: false
COMPACT_MODE: false
EXTERNAL_REVIEW: false
REVIEWER_DIFFICULTY: medium
ARXIV_DOWNLOAD: false
```

**Autonomous working agreement (2026-09-26 15:05)**: the user is away ≥ 4 h and asked for no
questions until they return. `AUTO_PROCEED: true` / `HUMAN_CHECKPOINT: false` stand. Log gated
decisions to `output/PROJ_NOTES.md` instead of pausing. The **2 KSU ceiling is the one hard stop**
(147 SU spent as of 09:40). If genuinely blocked, write `handoff.json`, send a PushNotification and
stop cleanly rather than guessing.

**Known-bad artefact — do not ship**: `output/experiment/data/deploy_region/` (09:57) labelled 54 %
of patches pine. Cause: class-balanced training on a pool whose only negatives were SVTM eucalypt
woodland, thresholded at 0.5 over a region with a few per cent true pine. Superseded by
`output/experiment/data/deploy_v2/` (multi-class, natural prevalence, real other-exotic negatives).

## Key Files

- `RESEARCH_PLAN.md` — **authoritative brief** (user direction, 2026-09-26): label engine → model →
  product. Lists every label source with measured patch counts.
- `BRIEF.md` — superseded `/launcher` intake (2026-09-25); kept for the deliverables and constraints.
- `prompt.md` — the user's original one-paragraph task statement. `BRIEF.md` supersedes it but
  its concrete deliverables (below) are non-negotiable.
- `ACT_IMAGERY_ENDPOINTS.md` — probed (2026-09-24) ACT/NSW government aerial-imagery endpoints:
  ACTmapi ImageServer `exportImage` GeoTIFFs 2004→2023, ArcGIS tile cache 2023→2026, NSW SIX.
- `ESRI_WAYBACK_IMAGERY.md` — probed (2026-09-24) Esri World Imagery Wayback: 196 dated releases,
  0.24 m (Canberra, z19) / 0.49 m (rural NSW, z18), anywhere, no key; `wayback_imagery_timeseries.py`
  referenced there lives in the sibling repos (find it before assuming it is here).
- `tools/openalex_fetch.py` — OpenAlex literature fetcher used by `/lit-review` and
  `/novelty-check` (user prefers OpenAlex; keyless; verified working from gadi login 2026-09-25).
- `handoff.json` — session recovery state (stage, next step, resume skill). Not yet created.
- `memory/MEMORY.md` — pipeline-stage memory, updated after each stage. Not yet created.
- `configs/default.yaml` — `topic` and `journal` for the pipeline.

## Required deliverables (from `prompt.md` — every stage must keep these in view)

1. A species-group label for **every shelterbelt group** in
   `/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_<year>/indices/`
   (see Data below), at minimum the three classes *pine*, *eucalypt*, *mixed eucalypt/acacia*
   (an *other/unknown* class is acceptable; finer classes are welcome if supportable).
2. Precision, recall, accuracy, F1 (per class + overall) and **confusion matrices** against a
   held-out, spatially separated evaluation set. Report label provenance and its uncertainty.
3. **Example PNGs and GeoTIFFs** (with CRS, in `output/experiment/figures/` and
   `output/experiment/data/`) that open directly in QGIS: predicted class rasters/vectors over
   sample tiles, plus the imagery chips used as evidence.
4. Training data must be self-sourced: public species/vegetation datasets first; if none suffice,
   geolocated street-level imagery with vision-model species ID; LiDAR structural cues and manual
   photo-interpretation on high-res aerial imagery are permitted for labels/validation.

## Local Environment (this session runs *on* NCI Gadi via VSCode Remote-SSH)

- Host: `gadi-login-*.gadi.nci.org.au`. **gpu: none** on login nodes (`nvidia-smi` cannot reach
  a driver). `LOCAL_GPU=none` — any GPU work must go through PBS (`gpuvolta`, V100) and is
  charged at 36 SU per GPU-hour equivalent; see the `pbs-jobs` skill for sizing and costing.
- Login nodes: light CPU work only (a few cores, short, <~4 GB RAM); anything bigger → PBS
  `normal` (2 SU/core-hour) or `normalbw`. Login nodes and `copyq` have internet; **compute nodes
  do not** — all downloads (DEA STAC, OpenAlex, ACTmapi, Wayback, street-level imagery) must run on
  the login node or a `copyq` job.
- Storage: project `xe2`. Code here; data in `/g/data/xe2/cb8590/` (persistent) and
  `/scratch/xe2/cb8590/` (purged after 100 days idle). PBS jobs need
  `-l storage=gdata/xe2+scratch/xe2` (add `gdata/ob53` etc. if reading other projects).
- Conda: `source /g/data/xe2/cb8590/miniconda/etc/profile.d/conda.sh && conda activate
  /g/data/xe2/cb8590/miniconda/envs/shelterbelts`. That env has rasterio 1.4, geopandas 1.1,
  xarray, rioxarray, dask, sklearn 1.9, xgboost 3.2, scipy, scikit-image, laspy, pdal 3.5,
  odc.stac 0.5, pystac_client 0.9, matplotlib. **No torch / timm / lightgbm.** It prints a
  harmless `pj_obj_create ... share/proj failed` warning on import.
- **Do not modify the `shelterbelts` env.** If deep learning is needed, create a *new* env under
  `/g/data/xe2/cb8590/miniconda/envs/` (e.g. `species-dl`) or use NCI's `module load` ML stacks;
  record what was created in `output/experiment/EXPERIMENT_LOG.md`.
- Base `python3` (`/g/data/xe2/cb8590/miniconda/bin/python3`) has only `requests` + stdlib —
  fine for `tools/openalex_fetch.py`, useless for geospatial work.
- code_sync: n/a (session is already on gadi). Never `git push`; this directory is not a git repo
  — do not `git init` unless the user asks.

## Compute budget — HARD CEILING

- **2,000 SU (2 KSU) total for this task**, charged to PBS project `xe2` (quarter 2026.q3 has
  ~35.7 KSU available, so the ceiling is the user's choice, not the grant's). Track cumulative
  spend in `memory/MEMORY.md` after every PBS job (`qstat -fx <jobid>` → `resources_used`, or
  `nci_account -P xe2`). Plan Stage 2 for ≤ 1.5 KSU so the review loop has headroom.
- Queue reality on 2026-09-25 23:00: `gpuvolta` had ~2,600 jobs queued vs ~500 running — GPU jobs
  may not start within the overnight window. **Prefer CPU-side methods (gradient boosting /
  random forest on spectral-phenological + structural features, run on `normal`) and login-node
  pilots**; reserve `gpuvolta` for a single, clearly justified DL run and submit it early.
- Never exceed 2 KSU without stopping to ask the user first.

## Data already on disk (inspect before downloading anything)

- **Shelterbelt groups to classify** (the target population):
  `/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_<2017..2025>/`
  - `subfolders/lat_XX_lon_YYY_merged_predicted.tif` — binary tree raster, 10 m, 148 national
    2°×2° tiles per year (agricultural regions; EPSG:4326).
  - `indices/lat_XX_lon_YYY_merged_shelter_categories.tif` — shelter-category raster (linear
    patches, patch core, scattered trees, trees next to roads … the classes used in the prior
    repos), plus `_merged_shelter_distances.tif`, `_merged_opportunities.tif`,
    `_centrelines.gpkg` (shelterbelt centrelines), `_patch_metrics.csv` (per-patch metrics).
    2025 is the most recent; ~42 GB per year. The "groups" in `prompt.md` are these patches.
    Inspected 2026-09-25 (tile `lat_36_lon_148`, Canberra region): `patch_metrics.csv` has
    153,271 rows (one per patch) with columns `tile, label, ellipse_length, ellipse_width,
    ellipse len/width, perimeter, area, orientation_degrees, skeleton_width, skeleton_length,
    skeleton len/width, category_id, category_name` (e.g. `15 = Trees in Gullies`);
    `centrelines.gpkg` has the same attributes + LineString geometry, **EPSG:3857**; the
    categories tif is EPSG:3857, 10 m, uint8, nodata 255, values 0/11–80 (category codes —
    decode via `shelterbelts` package `indices` module or the `category_id`↔`category_name`
    pairs in the CSV). **A "group" = one `(tile, label)` patch row.**
  - `barra_trees_s4_nonag_noxy_df_4326_2021/` — same product, non-agricultural land.
  - `tree_change_2017_2025/`, `gch_v2_ag_indices/` — change and global-canopy-height-derived products.
- **LiDAR-derived rasters** (`/g/data/xe2/cb8590/shelterbelt_outputs/lidar_merged/`, 42 GB,
  766 files): `x*_y*_merged_chm_crowns_res1_uint8.tif` (1 m canopy-height / crown rasters) and
  `x*_y*_merged_percentcover_res10_height2m.tif` (10 m percent cover), EPSG:3577 Albers tiles.
- **More LiDAR + ACT products** in `/scratch/xe2/cb8590/`: `ACTGOV_LiDAR_2025*`,
  `ACT2015/2020/2025_products`, `crown_change_2020_2025`, `Adjacent_*`, `agriwebb*` (list it).
- **Sentinel-2**: DEA STAC (`https://explorer.dea.ga.gov.au/stac`, products `ga_s2[abc]m_ard_3`,
  10 NBART bands) via `~/Projects/shelterbelts/src/shelterbelts/classifications/sentinel_dea.py`
  (`download_ds2_bbox(bbox, start, end, outdir, stub)`) — works from the login node with the
  `shelterbelts` env. `sentinel_nci.py` reads the NCI datacube directly (needs the `dea` modules).
- **High-res imagery**: see `ACT_IMAGERY_ENDPOINTS.md` and `ESRI_WAYBACK_IMAGERY.md`.
- **Prior repos**: `~/Projects/shelterbelts` (main, pip `shelterbelts` package; tree detection +
  shelter categories; `pbs_scripts/` has the PBS conventions and `GADI_MEMORY_QUEUE_COSTS.md`),
  `~/Projects/shelterbelts2` (previous NORA run — reusable `output/paper-cache/`, `WRITING_STYLE.md`,
  and hard-won lessons in its `memory/MEMORY.md` about label provenance and reprojection artefacts),
  `~/Projects/shelterbelts3`.

## Writing Voice

`~/Projects/shelterbelts2/WRITING_STYLE.md` is the user's house style for all prose (reports,
papers). Read it before drafting prose in `generate-report`, `paper-draft`, `paper-review-loop`.

## Generator-Evaluator Separation

Never let the entity that wrote a section (idea, proposal, code, manuscript text) also score or
approve it. `/auto-review-loop` enforces this structurally — do not bypass it.

## Prohibited Behaviors

- Never fabricate results, metrics, numbers, labels, or citations. If a run fails, record it as
  FAILED — do not invent a plausible result. If a label source is weak, say so in the metrics.
- Never silently relax pass/fail criteria, review thresholds, or acceptance criteria to force a
  positive outcome. Write `output/CONTRACT_VIOLATION.md` and stop instead.
- Never exceed the 2 KSU allocation without asking the user first.
- Git: commit and push as you think appropriate (user, 21 Dec 2026: "you only need to ask me about commits in the main public shelterbelts repo"); run the scan_before_push.py check before every push (global CLAUDE.md).
- Never `pip install` into the shared `shelterbelts` env.
- Never send the user's email address to any service unless they have explicitly asked.

## Session Start Checklist

1. Read this file for control flags and environment config.
2. Read `handoff.json` if present, for pipeline stage and resume instructions.
3. Read `memory/MEMORY.md` (once created) for stage flags and cumulative SU spend.
4. Read `RESEARCH_PLAN.md` — the authoritative brief (`BRIEF.md` is superseded background).

## Where reports go

Markdown reports and artefacts go under `output/` in this directory (canonical NORA paths — see
`~/.claude/skills/full-pipeline/SKILL.md`). Large rasters/datasets go under
`/g/data/xe2/cb8590/shelterbelt_species/` (create it) with a pointer in `data/DATA_MANIFEST.md`,
not into this home-directory project.
