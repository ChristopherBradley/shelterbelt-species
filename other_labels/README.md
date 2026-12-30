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

## One model for both cities (30 Dec 2026)

One network (ConvNeXt-Base) trained on Canberra's and Melbourne's trees together, against networks trained on one city, all with the settings of `../act_species_big/src/b4_net.py`. 85 kinds: Canberra's 49 and Melbourne's 60, with 24 in both. Six folds: fold k leaves out ACT district k and a sixth of Melbourne's 500 m squares, so every tree of both cities is tested once. Melbourne trees within 30 m of the squares left out are used for neither.

| Network | Command of `m9_joint.py` | Output |
|---|---|---|
| Both cities | `--cities both --fold K` | `joint/both_K` |
| Melbourne alone | `--cities melb --fold K` | `joint/melb_K` |
| Canberra's network, trained further on Melbourne | `--cities melb --fold K --start new_base__lodo_K_0 --name a2m` | `joint/a2m_K` |
| Canberra alone | made earlier by `b4_net.py` | `act_species_big/runs/new_base__lodo_K_0` |

Order: `m9_joint.py` (`pbs/joint_ye.pbs`, one GPU: 3 hours for both cities, half an hour for one; a job that stops at `--limit` goes on when submitted again), then `m10_joint_scores.py` (`pbs/joint_cpu_ye.pbs`: scores, ranges and the figure). Data: /scratch/xe2/cb8590/yearend/gpu/joint.

| Right species, areas left out | City's own network | Both cities | Canberra's network, trained further |
|---|---|---|---|
| Canberra, average over all 49 kinds | 26.2 % | 25.5 % | |
| Canberra, average over the 24 shared kinds | 31.1 % | 30.6 % | |
| Melbourne, average over all 60 kinds | 54.4 % | 54.6 % | 53.9 % |
| Melbourne, average over the 24 shared kinds | 52.9 % | 53.8 % | 52.9 % |
| Melbourne, all trees | 69.3 % | 70.1 % | 70.1 % |

No real gain in either city: the changes are 1 % or less and go both ways between folds. For a city with its own tree list, train all layers on that list (28 minutes, 17 SU). Ranges and cautions: /scratch/xe2/cb8590/yearend/results/52.md.

The last layer retrained gives 31 % for the 24 shared kinds here and 44 % in the table above, because above the answer could only be a kind that Canberra also has.
