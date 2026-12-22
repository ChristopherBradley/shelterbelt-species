# Status: ACT four-source tree species paper

Updated 2026-12-23 01:25 AEDT. Finished: the draft is complete and no jobs are running.

## Results
Macro F1 for 24 species, on crowns whose register name passes the leaf habit screening.

| Source | Common classifier, held-out blocks | Best model, held-out blocks | Best model, held-out districts |
|---|---|---|---|
| ACT aerial (7.5 cm) | 0.36 | 0.55 | 0.47 |
| PlanetScope (3 m) | 0.45 | 0.51 | 0.40 |
| Esri satellite (0.31-0.5 m) | 0.36 | 0.51 | 0.41 |
| Sentinel-2 (10 m) | 0.42 | 0.48 | 0.38 |
| All four averaged | | 0.59 | 0.51 |

- Coordinates only score 0.06. Native or exotic origin scores 0.93 to 0.94, and 0.75 to 0.78 within the evergreen trees.
- Register names are the weak point. Images contradict the leaf habit of 24 % of 465 names that were looked at (by Claude,
  still to be repeated by a person). Models train on the 15,218 of 20,135 crowns that pass a screening by seasonal NDVI.
  Wrong names remain inside the evergreen group, for example 18 of 43 crowns named Pinus radiata.
- Dates and bands matter more than pixel size when only crown mean colour is used. Crown size matters little above 100 m2.
- One aerial survey (May 2025) with a frozen image network scores 0.43, as good as 24 months of Sentinel-2 with the common
  classifier.
- Giving the satellite networks the pixels around the crown (as the image networks have) adds under 0.01, so the lead of the
  aerial images holds.

## SU used
934 SU (budget 3,000).

## Outputs
- /home/147/cb8590/Projects/shelterbelt-species/act_species_paper/paper: draft.md (filled from draft_template.md by
  src/s14_fill.py), figures, numbers.csv (source of each number)
- /scratch/xe2/cb8590/act_species_paper (44 GB, 540 files): crowns, chips, features, predictions, crown_predictions.gpkg for
  QGIS and label_check_for_a_person (32 image sheets with an empty table)

## Left for a person
- Repeat the name checks, ideally with someone who knows Canberra's trees.
- Read the Esri terms of use before the paper relies on that image series.
- Authors, acknowledgements and target journal.
