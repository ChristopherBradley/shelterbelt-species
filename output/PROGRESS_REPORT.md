# Progress report: photo-interpretation across three imagery sources, and what it changed

Written 2026-09-27, covering the session from ~23:00 on 2026-09-26.
Figures referenced here are in `output/experiment/figures/`. All label files are in
`output/experiment/data/`.

## 1. What you asked for, and where it stands

| Task | Target | Done |
|---|---|---|
| Photo-interpret Esri Wayback | >= 100 | **112** |
| Photo-interpret Mapillary street-level | >= 100 | **144** (96 rural, 48 ACT) |
| Photo-interpret ACTmapi high-res | >= 100 | **100** |
| Ideas for extra training data | - | 5 concrete ones, section 5 |
| Example images in the report | - | 4 new figures, sections 2-5 |
| Model improved off the back of it | - | **Yes**, v6 beats v4b, section 7 |
| Scale up and spend the rest of the 2 KSU | - | **Held.** Section 6 explains why |

356 interpretations in total. I did the Mapillary and ACTmapi work blind. The contact sheets carry
only a code, and the weak label is joined back afterwards from a key file. That stops me marking my
own homework, which is the separation your `CLAUDE.md` asks for.

## 2. The headline: my highest-weighted label source is my worst one

`Fig 4 (fig_source_reliability.png)` is the single most useful thing I produced tonight.

| Label source | Imagery used to judge | n | Precision | 95% CI |
|---|---|---|---|---|
| ABARES softwood -> pine | ACTmapi 0.15m | 13 | **0.85** | 0.58 - 0.96 |
| ACT crown/register eucalypt | Mapillary street-level | 8 | 0.75 | 0.41 - 0.93 |
| ACT crown/register pine | Mapillary street-level | 24 | **0.46** | 0.28 - 0.65 |
| ACT crown/register other_exotic | Mapillary street-level | 9 | 0.44 | 0.19 - 0.73 |
| ACT crown pine | ACTmapi 0.15m | 9 | **0.00** | 0.00 - 0.30 |

The merge weights `ACT_crown` at 0.90, higher than anything else. Measured, it sits between 0.00 and
0.46 for pine depending on how I look at it. ABARES pine, which I had been treating as the shaky
source after the earlier 0.55 audit, is the reliable one at 0.85 when judged on 0.15m imagery where
plantation rows are legible.

**Two things drive this, and they are different problems.**

## 3. Problem one: ACT_crown and ACT_register are the same dataset

I joined all 118,375 sppID crowns to the ACT tree register by point-in-polygon. Precision came back
as exactly 1.000 for every genus, on a sample equal to the entire crown count. That is not
agreement, it is a tautology. `ACTGOV_Mature_Trees_2020_sppID_singles` was built by attaching
register genus to crown polygons.

So I have been carrying two provenances at 0.90 and 0.80 that are one source. Agreement between them
is not evidence, and the label diversity in the training pool is lower than the provenance counts
suggest. This is recorded but not yet fixed in the merge.

## 4. Problem two: a patch inherits a genus from a small minority of its canopy

This is the real defect, and it is measurable. For the 3,805 patches carrying an ACT crown label at
`n_crowns >= 2` and `purity >= 0.8`:

- the labelled crowns cover a **median 14.7%** of the patch footprint
- **27.5%** of patches are under 10% coverage
- coverage is near identical across genera (eucalypt 0.141, other_exotic 0.163, pine 0.173)

So this is systematic, not a pine problem. A whole patch takes a genus from roughly one seventh of
its canopy, at the highest confidence in the merge. `output/experiment/data/act_crown_coverage.csv`
has the per-patch numbers.

The interpretation agrees. Across the ACT crown and register strata, **71% of patches were called
"mixed"** at 0.15m, meaning visibly heterogeneous rather than wrong. Most of these patches are
suburban gardens, golf courses, parkway strips and institutional grounds. A single species label for
them is ill-posed, whatever the crown genus says.

`Fig 2 (fig_crown_label_support.png)` shows this directly. The first two panels are random Pinus and
Eucalyptus crowns on 0.075m imagery, with the register outline drawn on. Plenty of outlines land on
grass, scrub or canopy gaps.

### A correction

My first read of ten `crown_pine` chips led me to write that none of them showed pine and the source
was broken. That was overconfident and I retracted it. The error was judging the whole 160m scene
instead of the 7 to 13 registered crowns inside it. Re-rendered at 30m on the crowns themselves,
nadir RGB simply cannot separate Pinus from dense broadleaf at these crown sizes. Those ten rows are
now marked `unresolved`, not `contradicts`, in `actmapi_chip_labels.csv`.

Street-level imagery is what settled it, and that is the useful lesson in section 5.

## 5. Extra data sources and signals worth using

`Fig 1 (fig_pine_evidence.png)` and `Fig 3 (fig_exotic_markers.png)` carry the examples.

1. **Street-level imagery is an adjudication instrument, not just another label source.** A conifer
   is unmistakable side-on and ambiguous from directly above. Coverage is good where it matters:
   31.7% of ACT patches queried returned an image against 13.1% in farmland. Usable rate after
   interpretation was 90% in the ACT and 79% rural, the failures being dashcams facing along the road.
2. **Capture date is a free feature.** Autumn colour and winter leaf-off both mark exotic deciduous
   with no ambiguity (A007, A021, W019). Mapillary carries `captured_at` and Wayback releases are
   dated. A March to June capture separates deciduous exotics from evergreen natives on colour alone.
3. **Planting geometry is strong but not sufficient.** Regular rows read as plantation, but N025 is a
   fruit or olive orchard with a perfectly regular grid of rounded crowns. Row detection needs a
   crown-shape check before it implies conifer.
4. **The 3-class scheme has a real gap.** M025 is a roadside Casuarina belt, native and not eucalypt.
   Allocasuarina is the 3rd most common genus in the ACT crown data at 7,982 crowns, behind
   Eucalyptus and Quercus. It currently has nowhere to go. This is the same gap that made the SVTM
   "other communities" class unusable in v2.
5. **Unlabelled patches are cheap eucalypt labels.** 12 of the 15 unlabelled patches I looked at on
   ACTmapi were confidently callable, and 9 were clean native woodland on grassland. The unlabelled
   pool is not unlabellable, it is just unlabelled.

## 6. The scale-up, and why I have not spent the budget

I have not spent your remaining SU, and I want to be straight about why.

Wave 1 of the Sentinel-2 scale-up went out as 8 concurrent jobs and I killed it 25 minutes later.
Sampling the array showed 7 of 8 elements at 9-14% cpu with under a minute of CPU consumed, while
one worked at 110%. My cost estimate of 4.3 SU per sub-box was read off the pilot's smaller boxes and
was wrong. Cost of finding that out: 52.7 SU.

It then took me three probes to find the real cause, and I got it wrong twice on the way.

**What I got wrong.** I first blamed concurrency and switched to seasonal compositing to cut the
work. That was wrong twice over: seasonal loads the same scenes for the year, just grouped into 4
composites instead of 12, so it saves query overhead and nothing else. It would also have broken the
model, because features are named `s2_m01..m12` and the extractor globs `20??-??`. I also set
`min_gooddata=0`, which removes a filter that was dropping cloudy scenes *before* their bands loaded,
so that made it slower. And my patch silently deleted `predicate=usable_cloud_mask`. Worse, PBS only
stages job logs at exit, so I was reasoning from `cpupercent` instead of from the per-composite
timings the script had been printing all along.

**What it actually is.** Once I streamed the log live, one line settled it:

```
2024-01: load_ard returned 3 scenes in 746s
```

Two separate bottlenecks, and each of my earlier attempts fixed one while breaking something else:

1. **Query latency.** 746 seconds to return three scenes. The cost is the datacube query plus the
   cloud-mask pre-pass, not data volume, and it is paid once per month, twelve times per box.
2. **Serialised reads.** That probe used 1 minute 36 seconds of CPU in a full hour of wall time. It
   spent roughly 47 minutes waiting on lustre. `dask_chunks` was set but no cluster was ever created,
   so xarray ran the single-threaded scheduler. It hit its walltime having written nothing, for
   16.22 SU.

**Both fixes are now in one probe (179949101).** A `--year-query` mode does one `load_ard` for the
whole year and splits it by month, which pays the ~750 s query once instead of twelve times and
produces byte-identical monthly composites under the same feature names. A real
`dask.distributed.LocalCluster` parallelises the reads. And ncpus drops 8 to 4, since measured use
never exceeded about two cores.

If that lands near 20-30 minutes per box, all 69 sub-boxes cost roughly 276 SU and the full
208,725 km2 is on. If it is still hours per box, `size_s2_wave.py` cuts the box count to fit the
budget, picking a spatially spread subset by farthest-point sampling so the statistics still span all
four tiles. I will tell you exactly how much area I covered either way.

Running total is about **270 SU of 2,000**, tracked per job in `memory/SU_LEDGER.md`.

### A separate failure worth knowing about

The v5 and v6 reruns died on `OSError: [Errno 122] Disk quota exceeded`, not on anything to do with
modelling. Home was at 10,257 MB against a 10,240 MB quota, and the `deploy_*` directories held
1.45 GB of it, each holding a 13327 x 16415 GeoTIFF. Your `CLAUDE.md` already says large rasters
belong under `/g/data/xe2/cb8590/shelterbelt_species/`, so this was a standing violation rather than
a new one. I moved all five deploy directories there and symlinked them back, so every path recorded
in earlier logs still resolves. This project's home usage went from 1.5 GB to 36 MB.

## 7. I rebuilt the label engine, and it worked - but not for the reason I expected

I did not stop at measuring. v5 and v6 rebuild the merge from the numbers in section 2.

**v5** sets confidences to measured precision instead of assumed priority: ACT collapses to one
provenance `ACT_treedata` at eucalypt 0.75 / pine 0.46 / other_exotic 0.44, scaled by crown coverage
and dropped below a 5% coverage floor; ABARES interior falls 0.95 to 0.85 and becomes the most
trusted source; SVTM eucalypt rises 0.60 to 0.70. Mean ACT confidence falls from a flat 0.90 to 0.511.

**v6** is v5 plus the 116 labels I made tonight: 75 eucalypt, 30 pine, 11 other_exotic, mean
confidence 0.88. I excluded 4 "conifer" calls (Pinus versus Cupressus unresolved, and Cupressus
belongs in other_exotic, so mapping to pine is a coin flip) and 1 Casuarina, rather than force them
into a class. None of the 116 fall in the held-out chip frame.

All three models scored on identical rows (`output/experiment/data/model_comparison.txt`):

| | n | OA | macro-F1 | euc F1 | other_exotic F1 | pine F1 |
|---|---|---|---|---|---|---|
| **all confident chips** | | | | | | |
| v4b | 82 | 0.841 | 0.800 | 0.881 | 0.720 | 0.800 |
| v5 | 79 | 0.861 | 0.809 | 0.899 | 0.700 | 0.828 |
| v6 | 82 | **0.866** | **0.821** | 0.901 | 0.696 | **0.867** |
| **1 km spatial buffer** | | | | | | |
| v4b | 67 | 0.851 | 0.746 | 0.904 | 0.667 | 0.667 |
| v5 | 65 | 0.846 | 0.714 | 0.904 | 0.571 | 0.667 |
| v6 | 67 | 0.851 | **0.754** | 0.904 | 0.588 | **0.769** |

The buffer drops any test chip within 1 km of one of my new labels, because 13% of them sit that
close and 14 of 59 chip blocks share a 5 km block with one. Without it I would have overclaimed:
v6 macro-F1 falls from 0.821 to 0.754 once proximity is removed.

**The finding that matters: re-weighting alone made things worse.** v5, which measures label quality
and down-weights accordingly but adds nothing, scores **below** v4b under the buffer (macro-F1 0.714
against 0.746). It thinned `other_exotic` to 949 patches in 22 blocks and gave nothing back. Every
gain in v6 comes from the 116 new labels, and the one improvement that survives buffering is pine
F1, 0.667 to 0.769.

That is your direction landing exactly as you put it. Measuring label quality told me what was
broken. Fixing it took **more good labels**, not just down-weighting the bad ones.

Caveat I will not paper over: buffered pine is n=8. That F1 difference rests on a handful of chips.
It is the main reason I built a 298-chip generalisation frame outside the training region.

Deployed class counts stay stable across versions, so nothing resembling the old 54%-pine failure:

| | eucalypt | other-unknown | other_exotic | pine |
|---|---|---|---|---|
| v4b | 180,650 | 11,812 | 3,976 | 2,601 |
| v5 | 183,714 | 10,484 | 2,296 | 2,545 |
| v6 | 183,776 | 10,321 | 2,395 | 2,547 |

## 7b. A first look outside the training region

Every validation chip I had sat inside the Canberra portion of the footprint, so nothing tested
generalisation. I built a frame of 298 patches stratified by label and width across 59 of the 67
sub-boxes that lie **outside** the training region, rendered them from Wayback (no SU cost, login
node), and interpreted 90 of them.

| weak label | eucalypt | mixed | other_exotic | pine | uncertain | unusable |
|---|---|---|---|---|---|---|
| ABARES pine | 6 | 1 | 0 | **4** | 8 | 4 |
| unlabelled | 28 | 8 | 3 | 1 | 6 | 3 |

Two things stand out, and both are cautions rather than results.

**ABARES pine degrades sharply outside the training region, and it is not a resolution artefact.**
I first assumed it was, because the outer chips are 0.49m Wayback rather than 0.15m ACTmapi. Holding
imagery constant kills that explanation:

| ABARES pine judged on | n | precision | 95% CI |
|---|---|---|---|
| 0.49m Wayback, **inside** region | 18 | **1.00** | 0.82 - 1.00 |
| 0.15m ACTmapi, inside region | 13 | 0.85 | 0.58 - 0.96 |
| 0.49m Wayback, **outside** region | 21 | **0.43** | 0.24 - 0.63 |

At the same resolution, precision falls from 1.00 inside to 0.40 outside and the intervals do not
overlap. It is geography, not resolution.

The obvious mechanisms do not explain it either. Soft-fraction is the same in both groups (median
0.72 for the ones I read as pine, 0.74 for the ones I read as eucalypt), hardwood fraction is zero
throughout, and interior and edge patches appear on both sides. Three chips sit at soft_frac 0.87 to
1.00, fully inside an ABARES softwood polygon, and still read clearly as eucalypt.

I then interpreted 18 more chips drawn only from the ABARES-pine stratum, and the mechanism is
visible directly. ABARES polygons delineate the plantation **estate**, not the stocked pine, and in
the outer tiles that estate contains a lot that is not pine:

- **P002** - a clump of dark broadleaf trees standing in open paddock, completely ringed by dense
  pine plantation. A remnant inside the estate.
- **P006** - a farmhouse, sheds and garden trees.
- **P005** - a narrow riparian gully strip through grassland.
- **P009** - broadleaf remnants left standing in a harvested, sprayed coupe.

`soft_frac = 1.0` means the patch lies inside the polygon, not that it is pine. The winter-NDVI
filter catches harvested coupes but is blind to evergreen native remnants, which is exactly what
these are.

This matters because **ABARES is the only label source that reaches the outer area at all**. It does
not contaminate training, which happens in the Canberra region, but any ABARES-derived expectation
of pine out there will overcount badly, and it cannot be used to validate the deployment. The
validation story outside the training region has to rest on photo-interpreted chips.

A second number worth carrying: **49% of the ABARES-pine stratum was uncertain or unusable** at
0.49m. These are often small, sparse patches. Whatever generalisation metric I eventually report
will be computed on the callable half, and I will say so.

**Only 58% of outer chips were callable at all** (42 of 72), against a much higher rate in the
Canberra set. The outer area is dominated by small scattered paddock trees where 0.49m nadir is
marginal. Any generalisation metric computed here will rest on a filtered, easier subset, and I will
say so when I report one.

One artefact worth recording: a distinctive purple-brown crown tone recurs across several sub-boxes
(G026, G041, G048, G049, G057, G072). It could be autumn deciduous, drought senescence, or simply
the colour balance of particular Wayback captures. I logged those as low confidence and did not let
them drive any label.

## 7c. Deployment statistics, v6 over 199,039 groups

Full table in `output/experiment/data/deployment_stats_v6.txt`. QGIS-ready products in
`output/experiment/data/deploy_v6/`: `species_groups.gpkg` (+ `.qml` style),
`species_groups_10m.tif` (EPSG:3577, 10 m, uint8, nodata 255) and per-class probabilities.

| class | patches | % patches | area ha | % area | median area m2 |
|---|---:|---:|---:|---:|---:|
| eucalypt | 183,776 | 92.3% | 11,765 | 86.1% | 51 |
| other-unknown (abstained) | 10,321 | 5.2% | 714 | 5.2% | 52 |
| pine | 2,547 | 1.3% | **1,157** | **8.5%** | 77 |
| other_exotic | 2,395 | 1.2% | 33 | 0.2% | 50 |

**Pine is 1.3% of patches but 8.5% of canopy area.** Pine patches are systematically larger (median
77 m2 against 51 for eucalypt) and concentrate where you would expect plantations to sit: 6% of
Patch Core and 4% of the widest bin, against under 1% of narrow linear patches. That the model
recovers this gradient without ever being told about it is a reasonable sanity check.

`other_exotic` is the weak class and its area share, 0.2%, says why: these are small urban and
garden patches. Blocked-CV F1 is 0.499 (precision 0.725, recall 0.380), so recall is the problem -
the model finds exotics it is confident about and misses the rest.

Conformal prediction at nominal 0.90 behaves: OOF coverage 0.900, 96.7% of patches get a singleton
prediction, accuracy on those singletons is 0.959, and 3.3% abstain into `other-unknown`.

Blocked CV over 763 spatial blocks: OA 0.953, balanced accuracy 0.716, macro-F1 0.778, with
eucalypt F1 0.974, pine 0.861 and other_exotic 0.499.

## 8. What I would change next

Four of the five things I listed as "to do" earlier are now done and measured, in v5 and v6:
ACT collapsed to one provenance, re-weighted by crown coverage, ABARES raised above the ACT sources,
and mixed/low-coverage ACT patches dropped. What is left is the part the evidence now points at
hardest.

- **More good labels beats better weights.** This is the clearest result of the night. v5 did the
  careful re-weighting and went backwards; v6 added 116 interpreted labels and gained. The cheapest
  next win is more interpretation, not more tuning. 12 of the 15 unlabelled ACTmapi patches I looked
  at were confidently callable, so the unlabelled pool is not unlabellable.
- **`other_exotic` is now the weak class**, at 949 patches across 22 blocks, and it got worse in
  both v5 and v6 (F1 0.667 to 0.588 buffered). It needs labels of its own. Autumn colour and winter
  leaf-off make exotic deciduous trivially identifiable in street-level and well-dated nadir imagery,
  so this is a targeted interpretation job rather than a modelling one.
- **Add a native non-eucalypt class**, or accept that Casuarina gets scattered across the other
  three. Allocasuarina is the 3rd most common genus in the ACT crown data at 7,982 crowns.
- **Validate outside the training region.** Every chip I have sits in the Canberra part of the
  footprint, so nothing currently tests generalisation. The 298-chip frame is built and spans 59 of
  the 67 outer sub-boxes; it needs the S2 wave before predictions exist to score against.
- **Separate Pinus from Cupressus, or stop pretending the classes are clean.** Farm conifer
  windbreaks are common, both read as dark dense crowns from nadir, and they fall in different
  classes under the current scheme. I logged 4 such cases as unresolvable rather than guess.

## 9. Files

| Path | What |
|---|---|
| `output/experiment/data/actmapi_chip_labels.csv` | 100 ACTmapi interpretations with verdicts |
| `output/experiment/data/region_chip_labels.csv` | 112 Wayback interpretations |
| `output/experiment/data/svi_chip_labels.csv` | 96 rural street-level interpretations |
| `output/experiment/data/svi_act_labels.csv` | 48 ACT street-level interpretations |
| `output/experiment/data/source_reliability.csv` | the table in section 2 |
| `data/labels/act_crown_coverage.csv` | per-patch crown coverage, 3,805 rows |
| `output/experiment/figures/fig_*.png` | figures 1 to 4 |
| `output/experiment/EXPERIMENT_LOG_SCALEUP.md` | full run log including the aborted wave |
