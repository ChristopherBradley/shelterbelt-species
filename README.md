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
