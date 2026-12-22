# Status: ACT four-source tree species paper

Updated 2026-12-22 21:58 AEDT.

## Main finding so far: the register names are the weak point
- A blind look at 480 crowns in spring and winter aerial images found that 24 % have a leaf habit that contradicts the
  register name (for example eucalypts named as oaks). A quick Sentinel-2 test over the full crown layer gave 22 %, so the
  sampling did not cause it.
- The seasonal NDVI change of a crown separates evergreen from deciduous crowns almost perfectly (AUC 0.99 against the blind
  calls of the second round), so it can screen the names. 15,218 of 20,135 crowns pass, and 98 % of the passing crowns
  that were looked at have the right habit.
- All models now train on the crowns that pass. Scores are reported for these crowns, with four other test sets as a check.

## Design (fixed before the image networks were trained)
- 20,135 crowns, 24 classes (22 species, Platanus and Cupressus at genus level), 15 genera, native/exotic. Labels: ACT tree
  register names matched to 2020 lidar crowns; crowns kept only when lidar canopy is present in 2020 and 2025.
- Same crowns, classes and folds for all sources: Sentinel-2, PlanetScope 8-band, ACT Government aerial captures
  (7 dates, 2024-02 to 2025-12, 7.5 cm), Esri World Imagery Wayback (8 satellite releases, 2018 to 2025, 0.31-0.5 m).
- Splits: five folds of whole 2 km blocks (106 blocks) and leave-one-district-out (6 districts).
- Common classifier on crown means for all four, then the best sensible model for each source.

## Done
- [x] Crown table, sample, folds, pretrained weights, Sentinel-2 and PlanetScope crown series
- [x] Label check by eye (two rounds of 240 crowns), name screening rule
- [x] Old repos inspected (verdict goes in the final report)
- [x] Introduction, data and methods drafted in paper/draft.md

- [x] Satellite models retrained on the screened names (macro F1 for 24 species, held-out 2 km blocks): PlanetScope 0.51 and
  Sentinel-2 0.41 to 0.45 depending on the model, coordinates only 0.06
- [x] Third label check: 18 of 43 screened crowns named Pinus radiata look like eucalypts, so wrong names remain inside the
  evergreen group and all species scores are lower bounds

## Running
| job | id | what |
|---|---|---|
| asp_act1 | 187406197 | last ACT aerial capture (2024-09), expected about 22:15 |
| asp_hresri | 187410682 | Esri registration, crown statistics and network inputs |
| asp_embE, asp_ftE01 | 187410686, 187410687 | Esri image networks (1 GPU each), start after asp_hresri |

## SU used
See the end of this file for the last count. Budget 3,000.

## Next
ACT aerial models, remaining GPU folds, figures, results text.
SU at 21:58: 280.01
