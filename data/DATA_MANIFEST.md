# Data manifest — shelterbelt-species

Large data lives under `/g/data/xe2/cb8590/shelterbelt_species/`; this repo holds only code, reports and label CSVs.

## Inputs (read-only, not copied)
| Path | What | Notes |
|---|---|---|
| `/g/data/xe2/cb8590/shelterbelt_outputs/barra_trees_s4_ag_noxy_df_4326_2025/indices/` | target patches (`*_centrelines.gpkg`, `*_patch_metrics.csv`) | a "group" = one `(tile, label)` row; EPSG:3857 |
| `/g/data/xe2/John/Data/ACTtrees/ACTGOV_Mature_Trees_2020_sppID_singles.gpkg` | 118,375 single-species LiDAR crowns, ACT | **species-level**; 64,973 Eucalyptus, 4,444 Pinus |
| `/g/data/xe2/John/Data/ACTtrees/ACTGOV_Tree_Assets.gpkg` | 782,339 tree-register points | genus; 553,254 fall in the region |
| DEA STAC `ga_s2[abc]m_ard_3` | Sentinel-2 ARD | read on PBS via `module load dea/20231204` |
| NSW SVTM `VIS/SVTM_NSW_Extant_PCT/MapServer/3` | Plant Community Type polygons | ArcGIS REST; needs `maxAllowableOffset` |
| ABARES *Australia's plantations 2020-21* | softwood/hardwood polygons | downloaded, see below |
| Esri World Imagery Wayback release 26334 | 0.24–0.49 m chips | keyless XYZ tiles |
| Mapillary Graph API | street-level images | token at `/g/data/xe2/cb8590/.mapillary_token` (mode 600, **not** in this repo) |

## Derived (produced by this project)
| Path | Rows / size | Produced by |
|---|---|---|
| `data/raw/abares_plantations/` | 57,889 polygons | download |
| `data/labels/region_patches_canberra.parquet` | 199,039 patches, 266 MB | `build_region_patches.py` |
| `data/labels/svtm_region_pct.csv` | 102,458 patches with a PCT | `svtm_region.py` (22 min, 203 cells) |
| `data/labels/act_crown_patch_all.csv` / `act_register_patch_all.csv` | 6,072 / 7,174 patches | crown + register spatial joins |
| `data/labels/region_labels_v4.parquet` | **104,922 labelled** of 199,039 | `merge_labels_v3.py` |
| `data/features/feat_region_s2_shift0_0.parquet` | 199,039 × 960, 470 MB | `extract_patch_features.py` |
| `data/s2/box{A,B,C00..C23}_2024/` | 167 monthly S2 COGs | `s2_monthly_composites.py` (PBS) |
| `data/chips_region/` | 280 Wayback chips + index | `render_region_chips.py` |
| `data/mapillary/` | 36 street-level images + index | `mapillary_labels.py` |
| `data/tessera/box{A,B}_2024/` | 32 embedding tiles, 27 GB | `geotessera` (pilot boxes only) |

## Labels produced by photo-interpretation (in this repo, small)
| File | Rows | Use |
|---|---|---|
| `output/experiment/data/region_chip_labels.csv` | 72 | independent test set (whole 280-chip frame held out of training) |
| `output/experiment/data/vlm_labels.csv` | 241 | pilot-box chips (boxes A/B), overnight run |
| `output/experiment/data/mapillary_labels.csv` | 8 | street-level farmland roadside |
