# Pipeline Memory — shelterbelt-species NORA run

## Status

- **Started**: 2026-09-25 ~23:15 AEST via `/launcher` → `full-pipeline`. Overnight autonomous
  authorisation from the user (asleep until ~2026-09-26 09:30 AEST) — see `CLAUDE.md` Control Flags.
- **Brief**: `BRIEF.md` (authoritative). `RESEARCH_PLAN.md` not yet written.
- **Stage**: Stage 1 (`idea-discovery-pipeline`) IN PROGRESS — lit-review DONE (2026-09-25 23:50,
  `output/LIT_REVIEW_REPORT.md`, 260 OpenAlex records cached) → generate-idea (next) → novelty-check
  → idea-review → experiment-design-pipeline.
- **Flags**: AUTO_PROCEED=true, HUMAN_CHECKPOINT=false, REVIEWER_DIFFICULTY=medium,
  ARXIV_DOWNLOAD=false, COMPACT_MODE=false.
- **Budget**: 2,000 SU ceiling on `xe2`. **0 SU spent** (no PBS jobs submitted yet).
- **Environment**: gadi login node, `LOCAL_GPU=none`; conda env `shelterbelts`; internet only on
  login/copyq. OpenAlex fetcher at `tools/openalex_fetch.py` (working).

## SU ledger

| Job ID | Purpose | Queue | Walltime | SU | Cumulative |
|---|---|---|---|---|---|
| 179882790 | s2 monthly composites box A 2024 | normal 8cpu/32GB | 0:10:55 | **2.9** (epilogue, exit 0, 23.5 GB used) | 2.9 |
| 179882791 | s2 monthly composites box B 2024 | normal 8cpu/32GB | 00:18:09 | **4.8** (epilogue) | 7.7 |

## Findings log

- 2026-09-25 23:15 — Target population inspected: a "group" = one `(tile, label)` row in
  `.../indices/lat_XX_lon_YYY_patch_metrics.csv` / `_centrelines.gpkg` (EPSG:3857, 10 m);
  Canberra tile `lat_36_lon_148` has 153,271 patches. See `CLAUDE.md` § Data.
- 2026-09-25 23:50 — Lit review: no satellite-scale shelterbelt species map exists anywhere; closest
  precedents Kattenborn 2019 (P. radiata + A. dealbata from S1/S2, UAV labels, Chile), Masemola 2020
  (Acacia phenology window), Alonso 2023 ISPRS (eucalypt spp from S2/WV3/LiDAR), Ball 2026 (AlphaEarth/
  Tessera species mapping saturates at 5 % labels), Marais 2022 AEE (Tasmania belts: same 3 classes).
  Top gaps: GeoFM embeddings on linear features; object-level belt classification; open-source label
  synthesis; multi-year consistency. OpenAlex `--sort cited` is noisy (generic reviews) — use default
  relevance or `--tight`.
- 2026-09-25 23:45 — Feasibility probes (generate-idea Phase 3 inputs): `LOCAL_GPU=none` (recorded).
  **GEE**: `ee` 1.7.41 + credentials exist in `shelterbelts` env but the refresh token is expired →
  AlphaEarth via Earth Engine BLOCKED until the user runs `earthengine authenticate`.
  **Tessera**: `geotessera` (Cambridge) offers open Zarr/GeoTIFF download of 10 m annual embeddings;
  needs Python ≥3.12 → building conda env `/g/data/xe2/cb8590/miniconda/envs/species` (py3.12 +
  geo/ML stack). **ABARES plantations 2020-21** downloaded to
  `/g/data/xe2/cb8590/shelterbelt_species/data/raw/abares_plantations/` (57,889 polygons, EPSG:3577,
  PLANT_TYPE Softwood/Hardwood/Other; Canberra box 147.5–150.5E/34–36.6S: 3,584 softwood, 18 hardwood).
  **NSW SVTM** REST feature layer works: `.../VIS/SVTM_NSW_Extant_PCT/MapServer/3` (PCTID, PCTName,
  vegClass, vegForm; NSW only, ACT = NoData). **ALA** (no key): P. radiata NSW 2,077 / ACT 102;
  A. dealbata NSW 3,649 / ACT 571 records since 2010. **KartaView** open API works (POST
  `/1.0/list/nearby-photos/`, radius ≤ 2000 m): Murrumbateman 2,339, Goulburn 2,336, Yass 1,704,
  Bungendore 1,200, Cooma 675, Braidwood/Gundaroo/Uriarra 0 → highway-town coverage only.
  **Mapillary** needs a token (none) → blocked tonight. Vision-model species ID = Claude reading
  photos via Read tool (no extra model needed).
- 2026-09-25 23:50 — generate-idea Phase 2 done (`output/idea-brainstorm-raw.md`, 12 ideas); Phase 3 survivors
  S1 width-curve (I5), S2 plantation→belt shift (I6), S3 LiDAR structure+periodicity (I7+I2), S4 Tessera
  embeddings on narrow features (I9), S5 provenance-weighted label fusion + VLM calibration (I11+I10),
  S6 conformal abstention (I4). Deferred I1 (ablation), I3, I8, I12. Novelty quick-check: no direct
  prior on any survivor; nearest = "Black Locust in Small Woody Features" (RS 2022, 10.3390/rs14040971).
  Devil's-advocate subagent running → `output/idea-gen/DEVILS_ADVOCATE_REVIEW.md`.
  **Prior related project**: `~/Projects/tree-species-full-nora` (PlanetScope urban crowns, Sept 2026):
  species macro-F1 0.22, genus OA 0.62; root cause 1–2 px misregistration; CONTRACT_VIOLATION for
  re-interpreting pilot thresholds → pre-register & honour thresholds here. Its label data
  `/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID_singles.gpkg` (118k crowns, 3,960
  Pinus radiata, mostly urban) and `ACTGOV_Tree_Assets.gpkg` (782k, GENUS) are readable via sqlite3.
- 2026-09-25 23:50 — Pilot infrastructure: boxes A (Wee Jasper/Tumut pine, EPSG:3577 1470060–1490070 /
  −3938620–−3918610) and B (Murrumbateman/Gundaroo, 1536280–1567810 / −3940870–−3911430). PBS jobs
  **179882790** (s2boxA24) and **179882791** (s2boxB24): normal, 8 cpu/32 GB/2.5 h → ≤ 40 SU each
  (running 23:48). Tessera 2024 tiles downloading to `/g/data/xe2/cb8590/shelterbelt_species/data/tessera/`.
  Env `species` (py3.12, geotessera 0.10.x, xgboost, lightgbm, geopandas) at
  `/g/data/xe2/cb8590/miniconda/envs/species`. Scripts in `output/idea-gen/pilots/`.
- 2026-09-25 23:50 — **LiDAR coverage is NOT sparse**: 1 m CHM tiles are ~32×34 km; 87.3 % of the 162,793
  Canberra-region patches are covered (Linear 93 %, Roads 79 %; B1 92 %, B3 84 %); both pilot boxes 100 % covered;
  structure features extracted for all 22,003 pilot patches (`lidar_features_lat_34_lon_148_pilot.parquet`, 7.5 min
  login node). Consequence: the devil's-advocate demotion of S3 rested on a wrong "one 4×10 km tile per box" fact;
  under PREREGISTRATION.md's own rule (≥150 gold with LiDAR in ≥4 blocks) LiDAR F1 claims are permitted — no
  deviation, the expectation was wrong. LiDAR block joins the width × feature-block matrix.
- 2026-09-25 23:50 — Box A S2 composites done (12/12) in 11 min = 2.9 SU; Jan 2024 has 47 % nodata (1 clear pass).
  Box B running (3/12 at 23:49). Tessera box A 14 tiles on disk, download continuing. Interim `output/IDEA_REPORT.md`,
  `output/idea-gen/PREREGISTRATION.md` (sha256 fe7b4656…) and `output/experiment/EXPERIMENT_LOG.md` (VLM protocol
  fixed before any chip viewed) written. NOTE: earlier doc timestamps "00:08/00:10" were ~20 min fast; real clock 23:48.
- 2026-09-25 23:52 — **SVI coverage audit (Idea 12-reduced) = NEGATIVE**: KartaView 21,507 photos / 60 sequences in
  boxes A+B; patches within 25/50/100/200 m: 1.5 / 2.0 / 2.8 / 4.4 %; box A 0 % at every radius; roadside patches 6.3 %
  within 50 m → pre-registered viability (≥5 % all or ≥25 % roads) FAILS. Lower bound (no Mapillary token).
  `output/idea-gen/pilots/results/svi_audit/svi_coverage.json`.
- 2026-09-26 00:25 — **VLM labelling complete**: 241 chips (165 broadleaf / 48 pine / 17 other / 11 unsure; conf 3:114,
  2:112, 1:15). Blind calibration n=40: conf-3 precision **1.00** (18/18), conf≥2 0.865 → gate PASS. Gold (conf-3
  pine/broadleaf, GOLD split) n=94: 83 broadleaf / 11 pine; per bin B1 22 (1 pine) / B2 34 (3) / B3 38 (7) →
  **S1 gate (a) FAILS** (needs ≥60/bin, ≥15 minority); conf≥2 sensitivity n=176 (27 pine) also fails. Weak-source
  reliability on gold chips: SVTM_eucalypt 63/64 broadleaf; ABARES 8/8 pine. Acacia bound: INSUFFICIENT (0 acacia
  patches) → mixed class not trained, emitted as `broadleaf-unresolved`. Files: `output/experiment/data/vlm_labels.csv`,
  `vlm_labels_joined.csv`, `output/idea-gen/pilots/results/vlm_calibration.json`, `acacia_separability.json`.
- 2026-09-26 00:25 — PBS queued: gold_A 179885363, gold_AB 179885364 (pre-registered gold evals), wk_chkA 179885228
  (weak-label pipeline check), 12× s2 Canberra sub-boxes 179885388–179885399 (~115 SU est.), reg_lidar 179885423
  (region patch table + LiDAR features). Features merged: `feat_AB_shift{0_0,10_0,0_10}.parquet` (22,003 × 960).
  Stage-2 deployment scope: Canberra-region box (162,793 patches), S2+LiDAR+GEOM block (no Tessera).
- 2026-09-26 00:45 — Novelty check done (`output/NOVELTY_REPORT.md`): C1 7, C2 7, C3 8, C4 6, C5 3, C6 2; retitled umbrella
  "How narrow can 10 m species attribution go?"; must-cite Radoux 2016 (10.3390/rs8060488), Orlowski 2026
  (arXiv:2607.08945), Corley 2026 (arXiv:2603.02080), Ratsakatika 2026 (arXiv:2609.28194). Pilot evals + region jobs
  still running (watcher bcywx6ote; monitor b6yqo9slr). Cumulative SU 7.7.
- 2026-09-26 00:58 — Pilot evals done (gold_A 33 min, gold_AB 26 min, wk_chkA 20 min ≈ 21 SU total, pending epilogues).
  PRELIMINARY (calib-contaminated gold): box A S2+GEOM pine-F1 0.974 [0.92,1], TES 1.0, LiDAR 0.89; pooled S2+LiDAR 0.927
  [0.81,1]; weak-CV S2+LiDAR macro-F1 0.819 (pine 0.96), ≤2px bin 0.63. Re-run goldv2 (GOLD split only + TESSTATS) submitted.
  idea-review subagent running → `output/IDEA_REVIEW_REPORT.md`. Region S2: 10/12 sub-boxes done; deploy chain held.

## 2026-09-26 afternoon — direction change: label engine → model → product
- **User direction (11:20)**: stop reporting a data shortage; make more good labels, then train. `RESEARCH_PLAN.md`
  is now the authoritative brief and outranks `BRIEF.md` + all overnight framing.
- **My overnight error**: excluded the ACT species datasets because the pilot boxes were NSW, but the deployment
  region contains Canberra. They are the best label source available.
- **Label engine built** (`merge_labels_v3.py` → `region_labels_v3.parquet`): **105,329 labelled patches of 199,039**
  — eucalypt 100,870, pine 2,378, other_exotic 2,078, acacia 3. Sources: SVTM region-wide 97,510 (0.60);
  ACT LiDAR single-species crowns 4,282 (0.90); ACT tree register 1,307 (0.80); ABARES softwood 2,230 (0.95/0.75).
  Pine spans 91 distinct 5 km blocks, eucalypt 744.
- **Region-wide SVTM lookup** (`svtm_region.py`): 102,458 patches got a PCT in 22 min. Two things mattered:
  centroid `sjoin` instead of `gpd.overlay` (the overlay version hung 4 h and produced nothing), and
  `maxAllowableOffset=0.00005` + `geometryPrecision=6` (13.6 MB → 0.6 MB per cell; dense cells were failing).
- **Label-noise check**: ABARES softwood polygons include harvested coupes. Chips suggested this was common, but the
  NDVI distribution over all 2,570 says only ~6 % have `s2_ndvi_annmed < 0.35`. Those 340 are dropped in v3. My
  chip-based impression over-generalised from 6 images — check the population before claiming a rate.
- **Class-prior lesson**: v1 (class-balanced, negatives = SVTM eucalypt only) predicted 54 % pine. v2 (natural
  prevalence + real other-exotic negatives) gave 12.3 % pine, CV macro-F1 0.812, pine F1 0.909. v3 caps
  SVTM_eucalypt at 20,000 because region-wide SVTM made eucalypt 98 % of labels, which would crush the minorities.
- **Independent test set**: 280 stratified region chips rendered; 56 photo-interpreted so far (28 eucalypt,
  11 other_exotic, 7 pine usable at conf≥2). The **whole 280-chip frame is held out of training** via
  `--exclude-pids`, so labelling more chips later cannot leak.
- **Mapillary** (user token, 0600 at `/g/data/xe2/cb8590/.mapillary_token`, never in the repo): 9 % of 400 rural
  roadside patches have a street-level image within 60 m; 8 labelled. Rural coverage is the binding limit, as the
  KartaView audit also found.
- Key scripts: `merge_labels_v3.py`, `svtm_region.py`, `train_deploy_v2.py` (multi-class, `--cap-source`,
  `--exclude-pids`, `--chips`), `render_region_chips.py`, `mapillary_labels.py`, `make_outputs_v2.py`.
- 2026-09-26 16:14 — **v4 model trained and deployed** (PBS 179911529, 9.5 min, 2.54 SU; cumulative 160 SU of 2,000).
  Pool 26,477 across 765 blocks. Blocked CV: OA 0.931, macro-F1 0.807 [0.770–0.837]; eucalypt F1 0.961, pine 0.848,
  other_exotic 0.611. **Independent 64-chip test: pine precision 1.000 / recall 0.706 / F1 0.828**, eucalypt 0.850,
  other_exotic 0.632, macro-F1 0.770. Deployed: eucalypt 180,650 / other-unknown 11,812 / other_exotic 3,976 /
  pine 2,601. Macro-F1 flat across width bins (0.81 / 0.76 / 0.82) — narrowness is not the limiting factor.
- 2026-09-26 16:14 — Products in `output/experiment/data/deploy_v4/`: predictions parquet+csv, `species_groups.gpkg`
  (+`.qml` style), `species_groups_10m.tif` (3 bands), class summaries, model json; figures in
  `output/experiment/figures/` incl. confusion matrices, four quicklooks, failure gallery, evidence chips.
- **Two bugs worth remembering**: (1) pandas 2.x `groupby.apply` drops the grouping column → NaN group ids →
  `GroupKFold: Input contains NaN`; use shuffle+`cumcount` instead. (2) The PBS `while read` wrapper exited 0 even
  when a step died, so two runs looked successful and produced nothing — it now aborts on non-zero rc.

## 2026-09-27 00:50 — SU tracking
Cumulative spend now tracked in `memory/SU_LEDGER.md` (~246 of 2,000 as of 00:50).
`qstat -fx` purges older finished jobs, so recounting from PBS under-reports; the ledger reconciles
against the figure recorded at the end of the v4b run instead.
