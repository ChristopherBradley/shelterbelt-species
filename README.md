# Plant photo model

Names 879 plants of Canberra (878 species: *Epilobium billardierianum* and *billardiereanum* are the same plant listed twice, so add their chances) from a photo. Trained on 223,593 of 323,398 openly licensed iNaturalist photos; the rest are kept for testing or left out.

| Network | File | Right first time | In the top three |
|---|---|---|---|
| ConvNeXt-Base | `/g/data/xe2/cb8590/plant_photos/net.pt` (354 MB) | 92.4 % | 97.7 % |
| MobileNetV3-Large, for the web page | `/scratch/xe2/cb8590/plant_photos/models/mnv3/net.pt` (22 MB) | 87.6 % | 96.0 % |

Tested on 6,141 ACT photos by 366 photographers who are not in the training photos. `keys.json` beside each network gives the GBIF key of each class, in order.

- `src/p1_photos.py` downloads and packs the photos (copyq), `src/p2_net.py` trains and tests, `src/store.py` reads the packed photos.
- `pbs/`: `net.pbs` for downloads, `gpu.pbs` for training.
- Photos, lists and training files are in `/scratch/xe2/cb8590/plant_photos`.

## More photos of the same plants (30 December 2026)

2,392,363 more openly licensed photos of the 879 plants, from iNaturalist's open data tables of 27 December 2026 (19 million were available). Up to 5,000 per plant, the ACT and 300 km around it first, then Australia, then the rest. Plants with fewer than 100 photos to train on: 98 before, 18 now. The check of doubted names (step 2) took out 3,565 photos, and 19 could not be downloaded. The new networks also train on 63,109 of the first photos that had been left out (test share of photographers, no ACT test photo).

1. `src/p3_tables.py`: the tables as Parquet, and iNaturalist's name for each of our plants.
2. `src/p4_list.py`: the list. No photographer, sighting or photo of the test set is in it (`src/p4_check.py` checks this on its own). Sightings that are not research grade fill up plants with fewer than 400 photos, and only where the first big network has the plant among its first five names (`src/p4_doubt.py`).
3. `src/p4_get.py`: the photos, packed as before (copyq, 6 jobs).
4. `src/p5_more.py`: both networks again on 4 GPUs (`pbs/more_ye.pbs`). `--old --tag base_old` is the control: the big network on the old photos with as many training steps.
5. `src/p6_compare.py`: old, control and new on the same test photos.
6. `src/p7_plants.py`: the plants that gain and lose most.

| Network | File in /scratch/xe2/cb8590/yearend/gpu/models_more | Right first time | In the top three | Plants with 30 - 99 photos before |
|---|---|---|---|---|
| Big, first version | (see above) | 92.5 % | 97.7 % | 78.7 % |
| Big, old photos, as many steps (control) | `base_old/net.pt` | 92.7 % | 97.8 % | 78.0 % |
| Big, old and new photos | `base/net.pt` (354 MB) | 94.7 % | 98.8 % | 87.8 % |
| Small, first version | (see above) | 87.6 % | 96.1 % | 70.7 % |
| Small, old and new photos | `mnv3/net.pt` (22 MB) | 89.1 % | 96.7 % | 81.9 % |

Same 6,141 test photos; the two *Epilobium* names count as one here. The new small network has the same layers and the same plants in the same order as the first. Ranges and checks: /scratch/xe2/cb8590/yearend/results/100.md.

Both new networks are kept in /g/data/xe2/cb8590/plant_photos/models, in `base_more_photos_2026-12-30` and `mnv3_more_photos_2026-12-30` (net.pt, keys.json, result.json; same bytes as on scratch).

Data: /scratch/xe2/cb8590/yearend/gpu (`inat`, `photos_more`, `models_more`).
