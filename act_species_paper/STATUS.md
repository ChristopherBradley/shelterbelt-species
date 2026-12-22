# Status: ACT four-source tree species paper

Updated 2026-12-22 23:32 AEDT.

## Findings so far
Macro F1 for 24 species in held-out 2 km blocks, on crowns whose register name passes the leaf habit screening.

| Source | Common classifier | Best model |
|---|---|---|
| PlanetScope | 0.45 | 0.51 |
| Sentinel-2 | 0.42 | 0.48 |
| Esri satellite | 0.36 | 0.51 |
| ACT aerial | 0.36 | running (0.51 with a frozen network) |

- Coordinates only score 0.06. Native or exotic origin scores 0.90 to 0.94 for every source.
- Register names are the weak point. Images contradict the leaf habit of about 24 % of the names (465 crowns looked at
  by Claude, still to be repeated by a person). Models train on the 15,218 of 20,135 crowns that pass a screening by
  seasonal NDVI. Wrong names remain inside the evergreen group, for example 18 of 43 crowns named Pinus radiata.
- Number of dates and spectral bands matter more than pixel size. Crown size matters little for crowns above 100 m2.

## Design (fixed before the image networks were evaluated)
- 20,135 crowns, 24 classes, 15 genera. Names from the ACT tree register, crowns from 2020 lidar.
- Same crowns, classes and folds for Sentinel-2, PlanetScope 8-band, ACT Government aerial images (7 dates, 7.5 cm) and
  Esri World Imagery Wayback (8 satellite releases, 0.31-0.5 m).
- Splits: five folds of whole 2 km blocks (106 blocks) and leave one of six districts out.

## Done
- [x] All image data on /scratch, crown series, labels, folds
- [x] Label checks and name screening
- [x] Common classifier for all sources, pixel size, band and date tests, crown size test
- [x] Best models for Sentinel-2 and PlanetScope, Esri network for the block folds
- [x] Draft: introduction, data, methods, three of six results sections

## Running
| job | id | what |
|---|---|---|
| asp_ftA01, asp_ftA23, asp_ftA4 | 187411724, 187413789, 187415265 | aerial image network, block folds |
| asp_lE23, asp_lE45 | 187413571, 187417121 | Esri image network, district folds 2-5 |
| asp_lA01, asp_lA23 | 187416445, 187417169 | aerial image network, district folds 0-3 |
| asp_s2all | 187417477 | Sentinel-2 common classifier, repeated with the shifted scenes |

## SU used
619.57 SU at 23:32 (budget 3,000).

## Next
Remaining GPU folds, evaluation, figures, rest of the results, discussion and abstract.
