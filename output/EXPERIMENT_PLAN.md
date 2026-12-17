# Experiment Plan — scale-up and multi-source label validation

**Method thesis**: open, heterogeneous label sources (state vegetation mapping, LiDAR crown species, tree registers,
plantation inventory) joined to existing woody-patch objects and trained at natural prevalence give a genus map for
farm woody vegetation at 10 m, with photo-interpretation used to *measure* each source's reliability rather than
assume it.
**Date**: 2026-09-26. **Direction**: `RESEARCH_PLAN.md`. **Prior result**: `output/experiment/EXPERIMENT_RESULT.md`.

## Claim map
| Claim | Why it matters | Minimum convincing evidence | Blocks |
|---|---|---|---|
| C1 The label sources have measurably different reliability, and the weakest one can be repaired | pine is the class the user cares about and its inventory labels are only ~55 % correct | ≥100 photo-interpretations per imagery source, per-source confirmation rates with CIs | B1, B2, B3 |
| C2 The model trained on the repaired label set generalises across a large NSW area | a one-region result is not a product | blocked CV + independent chips on a ≫region area; class shares that match known geography | B4, B5 |

## Blocks
### B1 — Esri Wayback overhead interpretation (≥100)
280 chips rendered over the Canberra region, stratified by label source × width. 88 labelled. **Extend to ≥100.**
Decisive metric: per-source confirmation rate with Clopper–Pearson CI. MUST-RUN.

### B2 — Mapillary street-level interpretation (≥100)
1,600 roadside patches queried (~9 % have imagery within 60 m) → target ~140 images, label ≥100.
Tests whether street-level view resolves genus where overhead cannot, and measures rural SVI usefulness. MUST-RUN.

### B3 — ACTmapi aerial interpretation (≥100)
0.15 m chips from the ACT Government ImageServer (capture `2021_12_full_75mm`) over ACT patches, stratified by
label source. Tests whether 0.15 m resolves what 0.24–0.49 m Wayback cannot, and validates the ACT crown labels
against independent imagery. MUST-RUN.

### B4 — Scale-up Sentinel-2 + labels over four NSW tiles
Tiles `lat_32_lon_148`, `lat_34_lon_146`, `lat_34_lon_148`, `lat_36_lon_148` (~1.36 M patches, ~164,000 km²).
S2 2024 monthly composites in ~55 km sub-boxes on PBS; SVTM PCT lookup region-wide; ABARES pine with the winter-NDVI
filter. Budget gate: stop adding sub-boxes at 1,500 SU cumulative. MUST-RUN.

### B5 — Train once on the pooled label set and deploy to every patch
Same recipe as v4 (XGBoost, natural prevalence, provenance-weighted, SVTM capped, 5 km-blocked CV, Mondrian
conformal). Report blocked CV, the independent chip test, class shares by tile/category/width, and QGIS products.
MUST-RUN.

## Run order and gates
| Milestone | Runs | Gate | Est. cost |
|---|---|---|---|
| M0 | patch tables + sub-box definition | ≥ 40 sub-boxes with ≥200 patches | ~5 SU |
| M1 | S2 sub-boxes (parallel) | stop if cumulative SU > 1,500 | ~600–900 SU |
| M2 | SVTM lookup for the scale-up area | ≥ 50 % of patches get a PCT | 0 (login node) |
| M3 | features for all scale-up patches | non-null S2 for ≥ 90 % | ~30 SU |
| M4 | train + deploy + products | blocked-CV macro-F1 ≥ 0.75 | ~10 SU |
| M5 | photo-interpretation B1–B3 | ≥100 per source | 0 |

## Risks
- **Budget**: hard ceiling 2,000 SU; 160 used. S2 is the only large consumer — sub-boxes are submitted in waves and
  the cumulative epilogue total is checked between waves.
- **Wall clock**: ~10 h available. If M1 is incomplete, M4 runs on whatever sub-boxes finished; patches without
  features are emitted as `other-unknown` and counted.
- **Label domain**: SVTM is NSW-only and ACT crowns are ACT-only, so `other_exotic` will stay ACT-shaped. Reported,
  not hidden.
