# Tree species labels outside the ACT register

1. `c1_crowd_check.py`: iNaturalist and NatureMapr (Canberra Nature Map) tree records from the Atlas of Living Australia, compared with the ACT tree register at the same spot, and with the same records moved 200 m as a measure of chance.
2. `c2_cities.py`: council tree lists of Melbourne, Sydney, Burnside, Perth and Adelaide against the 49 kinds the ACT model knows.

Data: /scratch/xe2/cb8590/tree_labels.

| List | Trees | Licence |
|---|---|---|
| City of Melbourne, Trees with species and dimensions | 82,064 | CC BY |
| City of Sydney, Trees | 49,593 | none stated |
| City of Burnside, Street Trees | 38,599 | CC BY |
| City of Perth, Trees in the City | 17,116 | CC BY 4.0 |
| City of Adelaide, Street Trees | 6,031 | CC BY |

## Does the Canberra model work in Melbourne? (29 Dec 2026)

Doc with the figures: https://claude.ai/artifact/QMmYtKQB9BB5vygV4AD1Kb. Data: /scratch/xe2/cb8590/melbourne_trees (pictures, tree list and canopy outlines are City of Melbourne open data, CC BY).

Right species, average over the 24 species with 50 or more Melbourne trees:

| Melbourne picture | Canberra districts never seen, same months | Melbourne, model unchanged | Melbourne, last layer retrained there |
|---|---|---|---|
| May 2018 | 25 % | 6 % | 39 % |
| February 2019 | 23 % | 8 % | 33 % |
| May 2020 | 25 % | 11 % | 41 % |
| February 2019 and May 2020 | 30 % | 11 % | 44 % |

Last layer retrained on N Melbourne trees (60 kinds, tested on 500 m squares left out): 39 % of all trees right with 250, 47 % with 2,000, 53 % with 20,600. The same network before Canberra: 49 % at best.

Order: `pbs/melb_get.pbs` (downloads; the 2019 picture is ECW and was converted on the Mac), `m1_melbourne.py` (outlines), `m2_unpack.py` (2018) and `m2_reduce.py` (2020), `m3_windows.py` (`pbs/melb_win.pbs`), `m4_names.py` (`pbs/melb_gpu.pbs`), `m6_generic.py`, `m5_scores.py`, `m7_curve.py`, `m8_examples.py`.

Traps:
- The 2020 JPEG 2000 has 1.9 cm pixels (0.0189997964 m); `print(transform)` rounds it to 0.02, which moves the picture by up to 440 m. Look at the outlines on the picture before scoring.
- It is one 49 GB tile, over OpenJPEG's 4 GB limit. `m2_reduce.py` uses the packet lengths in the file to write smaller valid files.
- Averages of many uint8 pixels in float32 stop at 2^32: use float64.
