# Experiment Log — scale-up (deploy-experiment)

- LOCAL_GPU: **none**
- Device chosen: **cpu** (NCI Gadi PBS `normal` queue, 8 cores/job)
- GPU check command + output (verbatim):
  ```
  $ nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
  NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.
  $ python -c "import torch; ..."   -> torch not installed in the analysis env
  ```
- Track: **A+B** (tabular ML on spatial objects; no deep learning, so Track A reduces to CPU XGBoost)
- Started: 2026-09-26T23:13:11+10:00
- Plan: output/refine-logs/EXPERIMENT_PLAN.md
- Proposal: output/refine-logs/FINAL_PROPOSAL.md
- Environment: conda `/g/data/xe2/cb8590/miniconda/envs/species` (py3.12, xgboost, geopandas, rasterio); `dea/20231204` module inside S2 PBS jobs
- Budget: hard ceiling 2,000 SU; **159.8 SU spent before this run**; S2 submitted in waves with a cumulative check between waves, stop at 1,500.

## Run 1: scale-up patch tables + sub-box definition
- Command: `build_scaleup_patches.py ... lat_32_lon_148 lat_34_lon_146 lat_34_lon_148 lat_36_lon_148` (PBS 179927843)
- Status: submitted 23:13

## Block B3 — ACTmapi photo-interpretation (0.15 m, capture 2021_12_full_75mm)

150 chips rendered, 25 per stratum (crown_eucalypt, crown_exotic, crown_pine, register,
abares_pine, unlabelled). 16 interpreted so far → `output/experiment/data/actmapi_chip_labels.csv`.

### Finding B3.1 — retracted claim
First read of 10 `crown_pine` chips suggested none showed pine, and I recorded that as a broken
label source. **Retracted.** The error was judging the whole 160 m scene rather than the 7–13
registered crowns inside it. Re-rendered at 30 m on the crowns themselves
(`render_crown_montage.py`, `data/crown_montage/`): nadir RGB cannot separate *Pinus* from dense
broadleaf at these crown sizes. Those 10 rows are now `verdict=unresolved`, not `contradicts`.

### Finding B3.2 — ACT_crown and ACT_register are the SAME source
Joined all 118,375 sppID crowns to the tree register by point-in-polygon: precision = **1.000 for
every genus** (Eucalyptus 64,973; Quercus 11,096; Casuarina 7,982; Pinus 4,444; …), n equal to the
full crown count. This is a tautology — `ACTGOV_Mature_Trees_2020_sppID_singles` was *built by*
attaching register genus to crown polygons. They are not independent.
**Consequence:** the merge weights them as separate provenances (0.90 and 0.80). Agreement between
them is not evidence, and label diversity is lower than assumed. Recorded, not yet fixed.

### Finding B3.3 — patch labels are weakly supported by the crowns that produce them
`act_crown_coverage.csv` (3,805 patches, n_crowns>=2 & purity>=0.8): the labelled crowns cover a
**median 14.7 % of the patch footprint**; 27.5 % of patches are under 10 %. Coverage is near
identical across genera (eucalypt 0.141, other_exotic 0.163, pine 0.173), so this is systematic,
not pine-specific. A whole patch inherits a genus from a small minority of its canopy at the
highest weight in the merge (0.90). **This is the real label-quality defect found today.**

### Finding B3.4 — nadir imagery is the wrong instrument for conifer vs broadleaf
Follows from B3.1. Street-level side views separate them trivially; 0.15 m nadir does not.
Street-level imagery is therefore an adjudication tool, not just an extra label source.

## Block B2 — Mapillary street-level
Region fetch: 1,600 patches queried → 209 images (13.1 %), median 34 m, 12 panoramas.
By weak label: 140 unlabelled, 65 SVTM_eucalypt_PCT, 4 ABARES_soft_edge.
Blind 2×2 contact sheets (`make_svi_sheets.py`, codes only, no weak label shown) so calls are not
anchored by the label under audit. 32 of 120 interpreted → `output/experiment/data/svi_chip_labels.csv`.
Usable rate so far 25/32 (78 %) — dashcams face along the road, so distant/oblique patches fail.

New signals seen at street level, not available from nadir:
- **Autumn colour** (captures Mar–May) is an unambiguous exotic-deciduous marker (M002, M027).
- **Conifer windbreaks** (Pinus / Cupressus) are common and obvious side-on (M019, M020, M021).
  Cupressus falls in `other_exotic` under the current scheme but will look like pine spectrally.
- **Casuarina/Allocasuarina** roadside belts (M025) are native non-eucalypt and fit **no class**
  in the 3-class scheme — the same gap that made SVTM "other communities" unusable in v2.

### Bug fixed — stratified sampler dropped whole strata
First ACT-targeted Mapillary run returned 0 pine: `cand.groupby('stratum').apply(sample)` hit the
same pandas 2.x grouping-column drop that broke GroupKFold earlier. Replaced with shuffle +
per-stratum `cumcount`, and added `--priority-cls` to force scarce classes in whole. Relaunched
with `--priority-cls pine,acacia` (146 ACT pine patches now included).

## Block B4 — scale-up Sentinel-2
`scaleup_subboxes.json`: **69 sub-boxes**, 3,025 km² each, **208,725 km² total**, 4 tiles
(lat_32_lon_148, lat_34_lon_146, lat_34_lon_148, lat_36_lon_148).
Cost basis from the pilot's 26 completed S2 jobs: 8 cpus × ~16 min median ≈ **4.3 SU per sub-box**
→ ~295 SU for all 69.
`s2_monthly_composites.py` patched to read extents from the JSON when the box code is not in the
hardcoded `BOXES`. New `s2_scaleup_array.pbs` (needs `#PBS -r y`; gadi refuses non-rerunable arrays).
**Wave 1 submitted: array 179929516, indices 0–7.** Check epilogue SU before releasing the rest.

### Run: S2 scale-up wave 1 — ABORTED, cost model was wrong

- Command: `qsub -J 0-7 output/idea-gen/pilots/s2_scaleup_array.pbs` → array **179929516**
- Start → kill: 23:48 → 00:14 (24.7 min each, 8 elements)
- Exit status: **KILLED BY ME** (qdel) after diagnosis
- Produced: 1 monthly composite (`S0105_2024-01.tif`) from 8 jobs
- **Cost: 8 × 0.412 h × 8 cpus × 2 SU = 52.7 SU for one composite.**

**Diagnosis.** Sampling three array elements at 24 min:

| element | cpupercent | cput | walltime |
|---|---|---|---|
| [0] | 9 | 00:00:30 | 00:24:42 |
| [1] | 110 | 00:06:12 | 00:24:40 |
| [2] | 14 | 00:00:41 | 00:24:44 |

Seven of eight were idle; one worked. Two independent faults:
1. **Contention** — concurrent jobs serialise on the DEA datacube, so 8 jobs delivered roughly
   one job's throughput while charging for eight.
2. **No parallelism inside a job** — `dask_chunks` is set but no cluster is created, so xarray
   uses the single-threaded scheduler. `cpupercent=110` means ~1.1 of 8 requested cpus were used.
   `min_gooddata=0.2` with a `predicate` also forces an eager cloud-mask load over the whole
   3,025 km² box before any compositing.

**My earlier estimate of ~4.3 SU per sub-box was wrong.** It was read off the pilot's box-C jobs
(1,678 km²) and assumed the same per-area rate. Measured: 24 min for a *single* month, i.e. ~4.8 h
for 12 → ~77 SU per sub-box → **~5,300 SU for 69 boxes, 2.6× over the entire 2 KSU ceiling.**
Caught after 52.7 SU rather than after the ceiling was breached.

**Fixes applied to `s2_monthly_composites.py`** (new flags, old behaviour preserved by default):
- `--season` → 4 seasonal composites (DJF/MAM/JJA/SON) instead of 12 monthly. Defensible on the
  evidence: the discriminating feature in v4b was `s2_ndvi_JJA` (winter NDVI, AUC 0.807), a
  seasonal quantity. Cuts work ~3×. **Recorded as a deviation, not a silent relaxation.**
- `--mingood0` → `min_gooddata=0`, dropping the eager pre-pass; `median(skipna=True)` still
  handles cloud.
- `S2_WORKERS` env → real `dask.distributed.LocalCluster` so the requested cpus are used.

Test job **179931384** (one sub-box S0106, seasonal, 4 dask workers) submitted to measure a clean
per-box cost before any further wave. No more S2 submitted until that number is in hand.

**Running SU: 159.8 (prior) + 52.7 (aborted wave) + su_patch ≈ 219 of 2,000.**

## Label engine v5 and v6 — rebuilt from the measurements

Photo-interpretation produced numbers, so the merge no longer guesses its confidences.

### v5 (`merge_labels_v5.py` → `region_labels_v5.parquet`)
Five changes, each traceable to a measurement:
1. `ACT_crown` + `ACT_register` collapse into one provenance `ACT_treedata` (they are one dataset).
2. ACT confidences set to measured street-level precision: eucalypt 0.75, pine 0.46, other_exotic 0.44.
3. ACT confidence scaled by crown coverage (half at zero coverage, full at >=30%); patches under a
   5% coverage floor are dropped. **393 ACT patches dropped.**
4. `ABARES_soft_interior` 0.95 → **0.85** (measured, n=13). It is now the most reliable source.
5. `SVTM_eucalypt_PCT` 0.60 → **0.70** (6/6 here, 9/9 in the earlier audit).

Result: 102,748 labelled. Mean ACT confidence falls from a flat 0.90 to **0.511**.
Trade-off recorded: `other_exotic` thins to 949 patches across only 22 blocks, so that class may get
worse. I will report it either way.

### v6 (v5 + `--photointerp` → `region_labels_v6.parquet`)
Adds tonight's interpretations as a top-priority provenance. These are the only labels in the pool
where a human looked at the actual vegetation.
- **116 labels: 75 eucalypt, 30 pine, 11 other_exotic**, mean confidence 0.88.
- Confidence by source and certainty: street-level high 0.95 / med 0.85, ACTmapi nadir high 0.90 / med 0.80.
- **Excluded rather than guessed:** 4 `conifer` calls (Pinus vs Cupressus unresolved, and Cupressus
  belongs to `other_exotic`, so mapping to pine is a coin flip) and 1 `other_native` (Casuarina, no
  class exists).
- **Leak check: 0 of 116 pids fall in the held-out Wayback chip frame**, so the independent test set
  stays clean.
- Caveat: single observer, no independent check. High confidence, not ground truth.

Result: 102,795 labelled. 30 directly verified pine labels is material against a pine class whose
weak labels measure 0.46-0.85.

Runs submitted: **train_v5 179933335**, **train_v6 179933376**, both against the same held-out
112-chip test set as v4b, so the three are directly comparable.

### Correction to the seasonal-composite rationale, and to `--mingood0`

Two things I wrote earlier tonight were wrong, and the fixes matter more than the original claims.

**1. Seasonal compositing does not save ~3x.** I claimed it cuts the work threefold. It does not.
The dominant cost is loading and cloud-masking every S2 scene over the year, and grouping those
scenes into 4 composites instead of 12 loads exactly the same scenes. Seasonal saves per-call query
overhead only. The real saving I expected was never available.

**2. `--mingood0` probably made it slower, not faster.** `min_gooddata=0.2` costs an eager cloud-mask
pass, but it then *drops* bad scenes before their bands are loaded. Setting it to 0 removes the
pre-pass and loads every scene including the fully clouded ones. In a cloudy month that is more work,
not less. Test job 179931384 ran 16.5 min at 26% cpu on 8 cpus and produced zero composites, which is
consistent with having made the load bigger.

**3. I had no visibility.** PBS stages job logs at exit, so the per-composite timings the script
already prints were invisible while the job ran. That is why I was reasoning from cpupercent instead
of from measured seconds.

Killed 179931384 at 16.5 min (4.4 SU). Replaced with probe **179933707**:
- **monthly** compositing and the **default `min_gooddata=0.2`**, i.e. the configuration the
  v4b/v5/v6 models' features were actually built from. Switching to seasonal would also have broken
  the model chain, because features are named `s2_m01..m12` and the extractor globs `20??-??`, so a
  monthly-trained model cannot consume seasonal composites without re-deriving the training features.
- `ncpus=4`, `S2_WORKERS=2` (right-sized: the measured use was ~2 cores, not 8).
- `stdbuf` + `tee` to a live log at `logs/s2probe_live.log`, so per-composite seconds are readable
  while the job runs.

Band reduction was considered and rejected: the v4b top-40 importances span blue, red-edge-1, NDMI,
CIRE, green, red, SWIR2, NIR1 and NIR2, so dropping bands would cost the model its features.

**Revised hypothesis to test with the probe.** The pilot did 26 boxes covering ~40,000 km2 for
roughly 118 SU, which scales by area to ~590 SU for the planned 208,725 km2 - affordable. If the
probe reproduces the pilot's per-area rate when run with low concurrency, then wave 1's blowout was
concurrency, not area, and the fix is simply to cap concurrent S2 jobs at 2-3. If the probe is still
an order of magnitude slower, the area is genuinely more scene-dense and I will cut the number of
sub-boxes with `size_s2_wave.py`, which picks a spatially spread subset so the regional statistics
still span all four tiles.

**Running SU: ~224 of 2,000.**

### Bug: I broke the independent test set when I appended to it

First v5/v6 runs (179933335, 179933376) completed cross-validation then died with
`TypeError: Invalid comparison between dtype=str and int` at `train_deploy_v2.py:151`,
`ch[ch.cls.isin(CLASSES) & (ch.confidence >= 2)]`.

Cause: the original 88 chip labels encode confidence numerically (1/2/3). The 24 Wayback rows I
appended tonight used the string scale (low/med/high) I had been using for the new sheets. The mixed
column made the `>= 2` filter throw. My bug, introduced by appending to a file without matching its
existing encoding.

Fix: mapped low/med/high to 1/2/3 and wrote the column back as int (backup at
`/scratch/xe2/cb8590/tmp/region_chip_labels.bak.csv`). Cost: 2.89 + ~2.9 SU on two dead runs.

**Side effect worth noting: the independent test set grew from 68 to 85 usable rows** (50 eucalypt,
18 pine, 17 other_exotic), because 17 of my new Wayback interpretations are confident single-class
calls. v4b was originally reported against 68 rows, so it has been re-scored on the new 85 for a
like-for-like comparison, using `score_vs_chips.py` against its saved `predictions.parquet`.

**v4b re-baselined on the 85-row test set (82 with predictions):**

| class | n | precision | recall | F1 |
|---|---|---|---|---|
| eucalypt | 49 | 0.800 | 0.980 | 0.881 |
| other_exotic | 15 | 0.900 | 0.600 | 0.720 |
| pine | 18 | 1.000 | 0.667 | 0.800 |

OA 0.841, macro-F1 0.800. Confusion (rows true, cols pred, order eucalypt/other_exotic/pine):
`[[48 1 0] [6 9 0] [6 0 12]]`. The pine errors are all pine predicted as eucalypt, never the
reverse, which is why pine precision stays at 1.000.

v5 and v6 resubmitted as **179933921** and **179933922** against the fixed file.

### First-pass CV numbers from the dead runs (CV completed before the crash)
- v5: OA 0.951, macro-F1 0.770, bal-acc 0.707, n=24,374
- v6: OA 0.953, macro-F1 0.778, bal-acc 0.716, n=24,370
- v4b: OA 0.931, macro-F1 0.807, bal-acc 0.755, n=26,477

Higher OA, lower macro-F1. That is the expected shape: the honest re-weighting thinned
`other_exotic` to 949 patches in 22 blocks, so the minority class gets harder while the eucalypt-
dominated overall accuracy rises. The CV pools differ in size, so these are not directly comparable.
**The 85-chip independent test is the comparison that counts**, and it is the same rows for all three.

### S2 cost finally measured, and the actual bottleneck found

Probe 179933838 (exact pilot configuration: monthly, `min_gooddata=0.2`, predicate restored, no dask
cluster, 8 cpus) ran to its 1 h walltime and produced **zero composites**. 16.22 SU.

The live log gives the number I had been missing:

```
2024-01: querying...
2024-01: load_ard returned 3 scenes in 746s
```

- **746 s of query latency to return 3 scenes.** The cost is the datacube query plus the
  cloud-mask pre-pass, not data volume. That is paid once per month, twelve times per box.
- **CPU time 1:36 in a 1 h wall.** After the query it spent ~47 min on the January median without
  finishing, essentially all of it waiting on lustre reads. `dask_chunks` is set but no cluster
  exists, so xarray uses the single-threaded scheduler and the reads serialise.

So there were two independent bottlenecks and my earlier attempts each fixed one while breaking
something else. Both are now addressed together in probe **179949101**:

1. **`--year-query`** — one `load_ard` for the whole year, then split by month with `isel` and take
   per-month medians. Byte-identical monthly composites and the same `s2_m01..m12` feature names, so
   the trained models still apply. Pays the ~750 s query once instead of twelve times.
2. **`S2_WORKERS=4`** — a real `dask.distributed.LocalCluster`, so band reads parallelise instead of
   running one at a time.
3. **ncpus 8 -> 4** — the measured use never exceeded ~2 cores, so this halves the charge.

If this lands near 20-30 min per box, 69 boxes cost roughly 4 x 0.5 h x 2 SU x 69 = **276 SU** and
the full 208,725 km2 is affordable. If it is still hours per box, `size_s2_wave.py` will cut the box
count to fit, choosing a spatially spread subset by farthest-point sampling so the regional
statistics still span all four tiles.

### Unrelated failure fixed: home disk quota

The v5/v6 reruns died with `OSError: [Errno 122] Disk quota exceeded` in `make_outputs_v2.py`, not
from any modelling bug. Home was at 10,257 MB of a 10,240 MB quota, and the `deploy_*` directories
held 1.45 GB of it - a 13327 x 16415 GeoTIFF plus predictions per run.

`CLAUDE.md` says large rasters belong under `/g/data/xe2/cb8590/shelterbelt_species/`, not in the
home-directory project, so this was a standing violation rather than a new one. Moved
`deploy_region`, `deploy_v2`, `deploy_v4`, `deploy_v5` and `deploy_v6` to
`/g/data/xe2/cb8590/shelterbelt_species/deploy/` and symlinked them back, so every path recorded in
earlier logs and manifests still resolves. Home went from 1.5 GB to 36 MB for this project.
v5/v6 resubmitted as **179949099** and **179949100**.

### The S2 cost model, finally correct

The pilot logs carried the answer all along. Per-month compositing times:

| box | area | Jan | Feb | Mar | Apr |
|---|---|---|---|---|---|
| A | 400 km2 | 337s | 35s | 21s | 22s |
| B | 928 km2 | 493s | 46s | 53s | 56s |
| C00 | 1,676 km2 | 309s | 318s | 406s | 374s |

**Small boxes pay a one-off warm-up and then run at 20-60 s per month. Large boxes stay slow every
month.** Cost scales with box area, superlinearly somewhere past ~1,000 km2.

My scale-up sub-boxes are 3,025 km2, 1.8x box C00, and the measured 746 s per month is almost
exactly 1.8x C00's ~400 s. The model is consistent; I had simply been benchmarking against boxes A
and B, which are 3-7x smaller and therefore misleadingly fast.

**Corrected estimate.** ~93 min per 3,025 km2 sub-box at 12 months. At ncpus=4 that is
4 x 1.55 h x 2 SU = **12.4 SU per box**, so 69 boxes ~ **856 SU**. With ~287 already spent, ~180 for
feature extraction over 1.36 M patches and ~10 for training, the full 208,725 km2 lands near
**1,330 of 2,000**. It fits.

Two further levers, in order of value:
1. **Smaller sub-boxes.** Four boxes of ~756 km2 cover the same area as one 3,025 km2 box but each
   behaves like box A/B: one ~5 min warm-up then ~40 s per month, roughly 12 min each, about 48 min
   for the same ground against 93 min. Nearly 2x cheaper.
2. **`--year-query`** pays the warm-up once per box instead of twelve times.

What actually went wrong earlier was the combination of 8-way concurrency, 8 cpus where ~2 were
used, and my own broken edits - not an intractable cost. The ceiling was never really at risk once
the configuration was right.

### Resolution: the NCI datacube was the wrong access path

After the small-box probes also stalled, I tested the other route to the same data. DEA publishes the
identical ARD through a **STAC catalogue** (`explorer.dea.ga.gov.au/stac`), which the sibling repo's
`sentinel_dea.py` already uses. Measured on the same 756 km2 box:

| step | NCI datacube | DEA STAC |
|---|---|---|
| query, one month | **310 s** | **0.4 s** |
| full month composite | never finished in 30 min | **91 s** |

The cause is now clear. `load_ard(min_gooddata=0.2, predicate=...)` must **load the s2cloudless mask
for every candidate scene** before it can decide which to keep. STAC filters on `eo:cloud_cover`
scene metadata server-side and loads nothing. That single difference is ~500x on the query, and it
also removes the mask-loading I/O that was stalling the read.

**A/B result for the record** (both 756 km2, datacube, monthly, default settings):
- no dask cluster: 29.6 min walltime, cpupercent 7, **0 months**, 3.95 SU
- dask LocalCluster 4x2: 12.6 min walltime, cpupercent 44, **0 months**, 1.68 SU

The cluster genuinely engages the read path (7% -> 44% cpu) but cannot overcome the mask-loading
cost. Both killed.

### `s2_stac_composites.py`

Drop-in replacement producing **structurally identical** output so the existing `s2_m01..m12`
features and the trained models still apply. Verified against a datacube composite from the training
set: EPSG:3577, 10 m, 11 bands (10 NBART + nobs), int16, nodata -999.

Cloud masking is still per-pixel, using the same `oa_s2cloudless_mask` band, so the composites stay
comparable. Verified the mask convention directly rather than assuming it: value 1 = clear (98.5% of
pixels, red median 948), value 2 = cloud (1.5%, red median 1519). The brighter median on the cloud
class is the expected signature, so the mask is being applied the right way round.

Reflectance differs from boxC00 (red median 808 vs 409). That is **geography, not a bug**: S0107q10
is dry January cropland, boxC00 is the wetter Canberra region, and the centre-window check gives red
948 for clear pixels there.

**One real caveat.** STAC composites average ~7 clear observations per month against ~2 in the
training composites, because the datacube run used a stricter scene filter. More observations should
give a better median, but it is a mild distribution shift from what v6 was trained on. If it shows
up in the deployed class balance, the fix is to regenerate the training region through the same STAC
path so both sides match.

**Cost.** 91 s per month, single-threaded, so ~18 min per 756 km2 box. All 276 boxes on `copyq`
(which has internet; compute nodes do not) comes to roughly **170 SU** - cheaper than any estimate I
made today, and well inside the ceiling. Test wave **179951563[0-3]**, 6 boxes per element.

**Running SU: ~300 of 2,000.**

### Consistency check: STAC reproduces the datacube composites

I did not assume the two paths agree. I rebuilt **boxC00**, a box inside the training region with an
existing datacube composite, through STAC and compared pixel by pixel on the same grid.

2024-01 (6 scenes in both):

| band | datacube median | STAC median | diff | corr |
|---|---:|---:|---:|---:|
| blue | 267 | 267 | 0 | 0.981 |
| green | 420 | 420 | 0 | 0.987 |
| red | 409 | 409 | 0 | 0.982 |
| nir1 | 1827 | 1827 | 0 | 0.995 |
| swir2 | 1574 | 1574 | 0 | 0.995 |
| nobs | 2 | 2 | 0 | 1.000 |

Identical medians on all ten bands, correlations 0.981 to 0.997, identical bounds and grid.
2024-07 diverges slightly more, medians -7 to -29 (1 to 4%), correlations 0.85 to 0.98, which is
consistent with marginally different scene selection in a cloudier month.

**Conclusion: STAC is a valid drop-in.** v6 applies to STAC composites without retraining, and the
training region does not need regenerating.

This also corrects my earlier worry about nobs 7 vs 2. For boxC00 both paths give nobs 2. The higher
count at S0107q10 is scene *availability* at that location, not a difference between the methods.

Speed on the same 1,676 km2 box: STAC 137 s and 141 s per month against the datacube's 309 s and
~400 s, with the query at 0.4 s rather than ~300 s.
