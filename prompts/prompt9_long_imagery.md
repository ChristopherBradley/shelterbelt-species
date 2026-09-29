# prompt9 Task A — dated high-resolution image sequences at every sequenced tree outside the ACT

*2026-09-30. Code: `src/treespec/p9_long_offsite.py` (fetch / roads / render), `src/treespec/p9_long_qa.py` (blind QA).
Mirror of `output/prompt9_long/REPORT.md` (output/ is not in git).*

## What was asked

> "Fetch 200 m (per-tree GPS) or 400 m (site-level), and display 150 m with the GPS cross, as in the demo. Put the current
> NSW aerial first in each row as the high-resolution reference. Flag clouded captures automatically. Add a per-sample
> road-reserve flag. I want one png per tree ID. Tree ID and spp name in filename. and on plot."

## Structural hole: the free archive has no image right after the 2019–20 drought over the Snowy Mountains / Monaro

**467 samples at 404 coordinates** in the block 148.27–149.02 E, 36.18–36.97 S have **no Esri Wayback capture between
March 2020 and December 2022**. The typical sequence jumps from 2018 straight to 2023–2025, a median gap of 5.6 years.
By species: E. pauciflora 228, E. dalrympleana 101, E. stellulata 68, E. rubida 56, E. melliodora 45,
E. sideroxylon 39. The same hole covers 39 samples in the Victorian Alps / East Gippsland (median gap 4.4 years), and
154 samples are scattered elsewhere.

This is not normal sparseness. Esri simply has no capture of that block in that window. As a result, the share of
samples with a clean capture on both sides of the drought is 40% for E. pauciflora and 51% for E. dalrympleana,
against 92–93% for E. melliodora and E. sideroxylon.

**An order that would fix it:** PlanetScope 4-band, 2020-03 to 2022-12, over roughly 148.2–149.1 E × 36.1–37.0 S (plus
the Victorian Alps block if the montane species matter). Per-sample gaps are in `drought_window_gap.csv`.

## What was produced

| Output | Where |
|---|---|
| One PNG per sample (3,019) | `output/prompt9_long/chips/<Genus_species>/<sampleID>_<Genus_species>.png` |
| Index, one row per sample | `output/prompt9_long/index.csv` |
| Road flags per coordinate | `output/prompt9_long/roads_by_coord.csv` |
| 2020–22 gap per sample | `output/prompt9_long/drought_window_gap.csv` |
| Fetched chips (200 m / 400 m, 4.1 GB) + `meta.json` per coordinate | `/scratch/xe2/jb5097/tree-species-full-nora/p9_long/cache/<lat>_<lon>/` |
| Blind QA sets, keys, labels | `output/prompt9_long/qa/` (tuning round), `output/prompt9_long/qa2/` (validation round) |

**Each PNG is one row of 150 × 150 m panels, north up, with a red + at the sample GPS and a 50 m scale bar:**
- The NSW Spatial Services best aerial comes first (NSW/ACT only, dated).
- Then every distinct Esri Wayback satellite capture, oldest to newest. Each panel is titled with its capture date,
  display m/px and source resolution, and flagged panels have a red border and label.
- The three-line header gives:
  - sample ID, species, state, coordinates, recorded locality;
  - GPS recording precision, per-tree or site-level, and replicate sequencing;
  - the road flag with its distance and road name.
  - It also says so when the NSW aerial is not served, and marks one coordinate as suspect.
- A file-name sample ID has characters outside `[A-Za-z0-9._-]` replaced; the header keeps the original
  (`MON0634*contaminated` → `MON0634_contaminated_…png`).

**Scope:** all 3,019 target-species samples from `genomic_target_wild_samples.csv` (Kowen progeny trial excluded), at
1,761 distinct coordinates. By state: NSW 2,357, VIC 481, QLD 75, SA 63, ACT 33, WA 8, NT 2.

## Coverage

| | |
|---|---|
| Wayback captures per coordinate | median 7 (IQR 7–8, max 12) |
| First capture | median 2011; 87% of coordinates have one before 2012 (earliest 2001) |
| ≥ 1 capture in 2017–2021 | 86% of coordinates; ≥ 2: 58% |
| Clean capture on both sides of the 2019–20 drought (2014–mid-2019 and Mar 2020–2022) | 78% of samples; E. melliodora 93%, E. sideroxylon 92%, E. albens 92%, E. camaldulensis 94%, E. pauciflora 40%, E. dalrympleana 51% |
| Clean capture in all four epochs (<2013, 2014–19, 2020–22, ≥2024) | 64% of samples; E. melliodora 80%, E. sideroxylon 81% |
| NSW best aerial at the point | 1,572 of 1,579 NSW/ACT coordinates. It is a 50 cm capture mostly from **2011–2015** (824 from 2011), not a recent one; 7 coordinates return a blank or no-data placeholder and have no NSW panel |
| Coordinates with no imagery | 1 (EB534, E. microcarpa, SA). It is in the sea; its locality "Norton Summit" suggests a mistyped latitude (−35.9 recorded, about −34.9 expected) |

**Resolution:** a capture's ground pixel is 0.24 m (z19), 0.49 m (z18) or 0.98 m (z17) at 35° S. Esri serves some
recent 0.3–0.5 m captures only at z17, so the panel title gives both the display m/px and the source resolution.
2010–2014 captures are often 1 m.

## GPS precision and what the cross means

GPS precision is taken from the coordinate values, not from the number of decimals stored. A coordinate on a
whole-minute grid is ±0.9 km however many decimals it is written with.

| Recorded precision | Samples |
|---|---|
| ±1 m | 2,337 |
| ±5.5 m | 489 |
| ±15 m | 57 |
| ±55 m | 14 |
| ±0.9 km | 97 |
| ±5.5 km | 25 |

**Per-tree** means precision ≤ 15 m and only one tree at the coordinate. Sequencing replicates of one tree
(`X`, `X_1`, `X_`) count as one tree. That gives 1,649 samples at 1,597 coordinates. The other 1,370 samples at 164
coordinates are **site-level**.

**The cross is often not on the tree:** in the blind road check (80 per-tree points), the + landed on a crown in 41
(51%), on open ground in 25 and was unclear in 14. Most of these are handheld GPS points by a road, so expect to find
the tree within ~10–20 m of the cross. The fetched chips (200 m / 400 m) allow that search.

**Registration:** panels in a row are not perfectly co-registered. Older 1 m Wayback captures can sit 20–30 m off the
later ones (visible at NSW0586_8W 2007). Each capture's date applies at the GPS point; a panel's edges can come from
another capture in Esri's mosaic (SEAM? flags the panchromatic case).

## Road flag

| Flag | Rule | Samples |
|---|---|---|
| ROAD RESERVE | ≤ 30 m from an OSM public-road centreline (rural road reserves are 20–60 m wide) | 1,899 (63%) |
| NEAR ROAD | 30–75 m | 265 |
| BESIDE SERVICE WAY | not in a reserve but ≤ 30 m from an OSM `service` way (driveway, access road) | 58 |
| BESIDE TRACK | otherwise ≤ 30 m from an OSM track | 320 |
| OFF-ROAD | none of the above | 477 |

E. melliodora: 463 of 701 samples are ROAD RESERVE. E. sideroxylon: 407 of 517.

For the 136 samples recorded no more finely than ±55 m, the header says **"not assessable at this GPS precision"**
and gives the distance from the recorded point only. OSM centrelines carry ~5–10 m error.

**Blind check** (80 images, labeller shown a 30 m circle and not the flag):
- ROAD RESERVE: a road visibly inside the circle in 14 of 15 decided cases.
- OFF-ROAD: no road in 13 of 14.
- NEAR ROAD: no road in 15 of 19.
- BESIDE SERVICE WAY: the labeller saw a road in 10 of 16. Many OSM `service` ways are formed access roads that look
  like public roads, so treat this class as roadside.

## Automatic panel flags

| Flag | Meaning |
|---|---|
| CLOUD? | cloud over part or all of the panel |
| HAZE? | whole panel veiled |
| B/W | panchromatic capture |
| SEAM? | part of the window comes from another capture |

The rules are in `flag_panels()`. They compare each panel with the point's other colour captures, which share the same
ground, so a veil shows as shadows and blue lifted above that point's usual level.

**Tuning round.** 255 panels were labelled blind by independent agents, stratified by flag. Where a labeller disagreed
with the flag, a second blind opinion was taken; if the two labellers disagreed, the panel was scored "uncertain" (9)
rather than resolved in the flag's favour. The first rules scored:

| | |
|---|---|
| CLOUD? precision | 0.38 |
| HAZE? precision | 0.53 |
| B/W precision | 1.00 |
| Unflagged panels actually clouded or hazy | 0.6% |

There were three causes:
- panchromatic captures set off the relative tests (111 of 176 B/W panels were also flagged CLOUD?);
- bright soil beside dark trees set off the bright-pixel rule;
- uniformly flat ground or canopy set off the low-contrast rule.

Fixing these raised in-sample cloud/haze precision to 0.74 and lowered recall from 0.93 to 0.85. In-sample figures
are optimistic.

**Validation round:** 210 fresh panels, none used for tuning, with the same blind two-labeller protocol; 1 was scored
uncertain. The results are out of sample. Intervals are 95% Clopper–Pearson.

| Flag | Precision (panels labelled cloud or haze among those flagged) | 95% CI |
|---|---|---|
| CLOUD? | 0.80 (24 of 30) | 0.61–0.92 |
| HAZE? | 0.72 (21 of 29) | 0.53–0.87 |
| B/W | 1.00 (30 of 30) | 0.88–1.00 |

- **Misses:** 2 of 120 unflagged panels were hazy (1.7%, 95% CI 0.2–5.9%), both mild. Scaled to the 13,617 unflagged
  panels, that is roughly 230 missed hazy panels. The interval allows anything from about 30 to about 800.
- **False flags:** about 1 in 4 flagged panels is fine. A flag therefore means "look before you trust it", not
  "discard".
- **Usability:** labellers judged 77% of CLOUD? panels and 69% of HAZE? panels unusable for judging crown condition,
  against 7.5% of unflagged panels. For unflagged panels the cause is mostly softness at 1 m, not cloud.

After revision the full set carries CLOUD? on 115 panels, HAZE? on 641, B/W on 74 and SEAM? on 18, out of about
14,400 panels. `index.csv` gives per-sample counts and `n_clean_wayback` (unflagged Wayback captures).

## How the capture list is built, and a defect that was caught

Captures come from walking the Wayback tile map back from the newest release separately at zoom 19, 18 and 17. Every
release found is then dated from the metadata layer of each zoom. Each capture (a distinct acquisition date) is
stitched at the finest zoom whose own metadata gives that date. It falls back to other releases showing the same date,
and failures are recorded rather than silently dropped.

**The first version (v1) was wrong, and an adversarial code review caught it before rendering.** v1 dated every release
from the finest metadata layer (zoom 19). Where Esri keeps an older capture at zoom 19 while refreshing zoom 18, the
newer capture got the older date and was discarded as a duplicate. On a nine-site check v1 missed 1–3 captures per
site, mostly **2017–2020**: exactly the drought window. The feasibility numbers given earlier (probe tables in
`output/prompt9_feasibility/`) came from the v1 method and undercount recent captures; use the numbers above. The
pitfall is written into `skills/knowledge/ESRI_WAYBACK_IMAGERY.md`.

**Other fixes from the review and the PNG check:**
- a coordinate is cached only if every request succeeded (0 errors in the final run);
- the NSW no-data checkerboard is no longer shown as a dated aerial;
- driveways no longer trigger ROAD RESERVE;
- replicates are handled per sample;
- GPS precision is taken from the coordinate grid;
- headers no longer clip.

## Reproduce

```
source /g/data/xe2/John/geospatenv/bin/activate; export PYTHONPATH=src      # login node (internet)
python -m treespec.p9_long_offsite fetch --workers 12     # ~55 min for 1,761 coordinates; re-run retries any failures
python -m treespec.p9_long_offsite roads                  # OSM roads.gpkg from the Geofabrik Australia extract (ogr2ogr, shelterbelts env)
python -m treespec.p9_long_offsite render --procs 6 --overwrite    # ~10 min
python -m treespec.p9_long_qa prep|score [--qa-dir ... --exclude ...]
```
