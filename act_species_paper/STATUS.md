# Status: ACT four-source tree species paper

Updated 2026-12-22 20:36 AEDT.

## Design (fixed before any model was scored)
- 20,135 crowns, 24 classes (22 species, Platanus and Cupressus at genus level), 15 genera, native/exotic. Labels: ACT tree
  register names matched to 2020 lidar crowns; crowns kept only when lidar canopy is present in 2020 and 2025.
- Same crowns, classes and folds for all sources: Sentinel-2, PlanetScope 8-band, ACT Government aerial captures
  (7 dates, 2024-02 to 2025-12, 7.5 cm), Esri World Imagery Wayback (8 satellite releases, 2018 to 2025, 0.31-0.5 m).
- Splits: five folds of whole 2 km blocks (106 blocks) and leave-one-district-out (6 districts).
- Common classifier on crown means for all four, then the best sensible model for each source.

## Done
- [x] Crown table with 2020 and 2025 lidar checks, class rule, sample, folds
- [x] Pretrained weights (DINOv2 and ConvNeXt, Apache-2.0) downloaded
- [x] Sentinel-2 monthly crown means (144 scenes), PlanetScope crown means for 3 of 4 sites
- [x] Controls: coordinates alone score macro F1 0.054 for species in held-out blocks, the majority class 0.010
- [x] First Sentinel-2 result with the common classifier: species macro F1 0.33 (blocks) and 0.23 (held-out districts)
- [x] Old repos inspected (verdict goes in the final report)

## Running
| job | id | what |
|---|---|---|
| asp_act1, asp_act2 | 187406197, 187406198 | ACT aerial crown chips (copyq), expected to finish about 22:15 |
| asp_esri | 187406199 | Esri Wayback crown chips (copyq) |
| asp_ps_WODN | 187406456 | last PlanetScope site |
| asp_s2cnn | 187407679 | Sentinel-2 temporal network (1 GPU, short) |

## SU used
47 SU so far (budget 3,000).

## Next
PlanetScope and high-resolution models, image networks (GPU), label check by eye, figures, draft.
