# Prompt 6 — DRAFT RUNBOOK (was prompt5 v1): do crown time series carry a signal of eucalypt condition and growth?

**Status: DRAFT, parked 2026-09-23 when John re-scoped prompt5 to sample-finding. It will be updated to use the prompt5 sample (see prompts/prompt5_RUNBOOK.md) before it runs. Nothing here runs yet.**
Modelled on `prompts/prompt4_RUNBOOK.md`. The science is argued in §A below; everything
after §A is the agent-facing instruction set. Decisions John needs to make before GO are
collected in §B.

The deliverables are **two tested arms and an interpretation report**:

- **Arm A: the best-case test.** Take large, stand-alone eucalypts of the same species, split
  into trees that LiDAR shows **declined** between 2020 and 2025 and trees that stayed
  **healthy**. Ask whether their crown spectral time series differ. The sample is chosen so
  that if a dieback signal exists in 3 m crown time series, this is where it shows. It is
  sized so that a null, with the positive controls passing, **rejects a relevant signal**
  rather than merely failing to find one.
- **Arm B: the population test.** Across all eucalypts, ask whether a tree's persistent
  spectral departure from its conspecifics predicts its 2020→2025 LiDAR growth. The model
  is fitted per species where n is large enough, and pooled.

Arm A runs first. Its result decides how Arm B is read: a well-powered null in Arm A makes
a positive Arm B result suspect, and a clear Arm A signal makes Arm B worth pursuing.

---

## A. Why this experiment, and why in this order

**The question the project is working towards** is whether satellite time series,
aggregated to tree crowns, can characterise variation among individual eucalypts in
growth, health and performance. Eucalypts are the hard case: evergreen, spectrally similar
to one another, and without a leaf-off event to anchor the series. That is why the oak work
came first. The oak result (prompt4, pre-backfill, flagged `sample_defensible = no`) was
that a persistent canopy trait, peak NDRE (ICC 0.90), predicts five-year LiDAR growth by
+0.12 to +0.19 within-species SD. Season length does not. The effect is small (1–3% of
within-species variance) and not yet controlled for canopy density.

**Why a best-case contrast first.** Five-year height growth is a weak, noisy response. The
median eucalypt gained 0.53 m, while per-crown residual noise is about 1.5 m, so a
population regression can fail for reasons unrelated to the spectra. **Dieback is foliage
loss, not necessarily height loss** (John, 2026-09-23). So the condition index is **canopy
density from the LiDAR return profile**, not apex height:

- the primary index is effective leaf area, LAIₑ = −ln(gap fraction), where gap fraction is
  the share of returns below 2 m inside the crown polygon (Beer–Lambert, so the extinction
  coefficient cancels in a ratio);
- the upper/lower return ratio and relative-height profile metrics are secondary indices.

A ≥ 25% loss of LAIₑ relative to local conspecifics is a large, individually resolvable
change, and about half the trees that show it kept their height. If the crown series cannot
separate trees that visibly lost foliage from matched trees that did not, it will not resolve
subtle growth differences. If it can, Arm B is worth reading. This follows the standing
rule to test first where the signal should be strongest.

**What "definitively reject" means here.** No test proves an effect is zero. This one is
built to exclude any effect of a stated relevant size: the smallest effect size of
interest (SESOI) is **AUC = 0.60** (Cohen's d ≈ 0.36). It can do that only if three things
hold, and each is a gate in this runbook:

1. **Positive controls pass.** The same pipeline must detect removals and the most severe
   LiDAR canopy loss (Stage 3). Otherwise a null says nothing about dieback.
2. **The groups are what they claim to be.** Blind visual adjudication on 75 mm
   orthophotos estimates what share of the "decline" group is real dieback rather than
   pruning or storm damage. That share, the **purity**, dilutes any true effect, and the
   decision rule is purity-adjusted (Stage 4).
3. **Enough trees.** Power is computed now from counts, not after the fact (below).

**Feasibility, measured 2026-09-23 on LiDAR only; no spectra were looked at.**

| Quantity | Value |
|---|---|
| Eucalypt crowns (register-derived labels) | 64,973, of which 57,628 are named to species and 7,345 are *Eucalyptus sp.* |
| Named, **large** (crown ≥ 250 m², p95₂₀₂₀ ≥ 15 m) and **alone** (knn_d_med ≥ 36 m, no polygon overlap) | **5,911**; still present in 2025 (returns/pulse ≥ 1.2, p95₂₀₂₅ ≥ 3 m): **5,838** |
| Relative foliage ratio *R* = (LAIₑ₂₀₂₅ / LAIₑ₂₀₂₀) ÷ its median over same-species crowns on the same 1 km tile (absorbs the sensor, season and tile offsets between flights) | quantiles: 1% 0.33 · 5% 0.65 · 10% 0.78 · 50% 0.98 · 90% 1.13 |
| …**declined**: *R* ≤ 0.75 (≥ 25% relative foliage loss), height not required | **480**, of which **253 kept their height** (Δp95 > −1.5 m) |
| …**healthy**: *R* 0.95–1.10 and Δp95 −0.5 to +2.5 m | **2,608** (the remaining 2,750 are ambiguous) |
| Rank correlation of *R* with Δp95 | **0.17**: foliage loss and apex loss are largely different events |
| Declined / healthy by species | *E. mannifera* **279 / 1,253** · *E. melliodora* 40 / 300 · *E. polyanthemos* 30 / 204 · *E. bicostata* 27 / 222 · *E. blakelyi* 25 / 148 · *E. cinerea* 25 / 126 · *E. sideroxylon* 19 / 112 · *E. nicholii* 14 / 65 |
| For comparison, the height-or-cover definition of the first draft | 360 declined, of which 303 are also in the foliage set |
| Planting context of the large, alone sample | street 4,643 · open space 1,637 · median 154 · laneway 112 · reserve 15. Declined: street 396, open space 84 |
| Raw Stage A "dieback" class among eucalypts | 3,358; **25% have hard-surface returns in 2025 and 47% have an apex in the 3–8 m roof band**. It is contaminated by removal-then-construction and must not be used as-is |
| Declined 2015→2020 (3-epoch cells only, 4,319 of 5,911 covered) | 31, of which 23 did not recover. Too few for a primary test |

**Power.** 480 declined trees matched 1:4 to healthy conspecifics gives SE(d) ≈ 0.05 before
clustering. After a design effect of about 2 for 1 km blocks, it is about 0.07. With an
observed d ≈ 0 and purity ≥ 0.6, the purity-adjusted upper 90% bound is about 0.20, well
below the SESOI of 0.36. So the pooled test can reject a relevant signal.

*E. mannifera* alone (279 vs 1,116) gives SE ≈ 0.07 before clustering and about 0.10 after,
so it is decisive at purity ≥ 0.7. *E. melliodora* alone (40 cases) cannot be decisive at any
purity: its 90% half-width is ≥ 0.29 before clustering.

**Two structural problems, stated up front.**

- **The imagery stops before the 2025 LiDAR flight in three of four regions.** Planet
  imagery on disk ends 2024-02-28 for BELC and WODN and 2024-07-29 for MJRA. Only ARBO runs
  to 2025-03-15. Of the 480 declined trees, **451 have no imagery for the final 7–12 months
  before the Feb 2025 flight**, and only 29 have imagery through it. Decline that happened in
  that gap is invisible to the spectra. That dilutes Arm A and weakens a null.
  **No further imagery exists before this run.** John can extend the record to 2026 later
  this week, and only if this preliminary result makes it worth doing. So the run is built
  to answer that question as well as its own:
  - a **concurrent-state arm (A2)** compares LiDAR crown condition with spectra from the
    same period, so it needs no missing imagery;
  - an **imagery-reach split** compares ARBO, whose imagery runs to 2025, with the rest;
  - the report ends with an explicit **imagery-update verdict** (§8).
- **The background-ring bug.** `extract_ps` never applied the all-crown exclusion, so every
  "ring" contains neighbouring canopy (`output/reports/csiro_gate_tree/CSIRO_gate_tree_report.md`
  §7.1). The stand-alone sample minimises exposure by construction. Stage 1 also *measures*
  each crown's exposure from the 0.5 m CHMs and restricts Arm A to crowns whose ring is
  ≤ 10% other canopy. Arm B reports crown-only features beside crown-minus-ring throughout.

---

## B. Decisions for John before GO

| # | Decision | Default if John says "go with defaults" |
|---|---|---|
| **D1** | Species framing for Arm A | **Primary: the matched contrast pooled over species**, with matching *within* species so no species difference enters. **Pre-registered replicate: *E. mannifera* alone**, the only species with enough cases to be decisive on its own. *E. melliodora* is reported, and flagged underpowered at every appearance. |
| **D2** | Imagery after the record ends | **Settled by John, 2026-09-23: no further imagery before this run.** He may extend the dataset to 2026 later this week, conditional on this result. The run therefore uses the imagery on disk and ends with an **imagery-update verdict** (§8). Advice for any future order: it needs BELC and WODN from 2024-03-01 and MJRA from 2024-08-01. **Split it into windows of ≤ 400 scenes**: five existing orders hold exactly 500 scenes, which appears to be Planet's per-order item limit, so they may have been truncated. |
| **D3** | Who adjudicates the chip sheets | **The agent, blind to group, tonight; John spot-checks 20 chips in the morning.** If John's rating disagrees on more than 3 of 20, his ratings supersede and the purity-adjusted tests are recomputed. This is cheap: no model is refitted. |
| **D4** | SESOI | **AUC 0.60 (d ≈ 0.36).** |
| **D5** | Ring bug | **Proceed on the stand-alone sample with measured ring exposure**; re-extraction is a separate decision (≈ 100 SU, overnight). |

---

## 0. Settings (inherited from prompt4 unless stated)

| Setting | Value |
|---|---|
| Compute ceiling | 1 KSU project cap. Estimate for this run: **25–45 SU**. Halt and report if the projection exceeds 100. |
| Concurrent jobs | 40. The prompt4 backfill re-run (shards `p4_bf_C2`, final `p4_bf_D2`) is running; this run writes nowhere it writes. |
| Code | `src/treespec/`; new modules `euc_trees.py`, `euc_timeseries.py`, `euc_tests.py`, each with a docstring stating what it produces and why |
| Bulk / intermediate | `/scratch/xe2/jb5097/tree-species-full-nora/euc/` |
| Deliverables | `output/euc_condition/` (reports mirrored to `prompts/` when final) |
| Python | `/g/data/xe2/John/geospatenv` + `PYTHONPATH=src:/g/data/xe2/jb5097/pylibs`; `TREESPEC_SCRATCH=/scratch/xe2/jb5097/tree-species-full-nora` |
| LiDAR | `output/lidar/crown_structure_2020_2025.csv` (all 118,375 crowns, 2020/2025); `/scratch/xe2/jb5097/tree-species-full-nora/growth/intermediate/all_crowns_lidar_features.parquet` (3 epochs, 92,761 crowns in the 62 oak-bearing 2 km cells only); 0.5 m CHMs `/scratch/xe2/jb5097/tree-species-full-nora/chm/chm_<tile>_<year>.npy` (2020, 2025) |
| PlanetScope | raw per-scene `ts2_*.npz` under `features/`, **all 12 orders in `paths.CANBERRA_ORDERS` including the WODN backfill `a74286e6`**; monthly store rebuilt (P3) |
| Orthophotos | 2025 75 mm RGB/CIR ECW via `lidar_chips.py`. CIR order NIR/Red/Green is hard-coded; these are **not radiometric** and never yield an index |
| PBS | every job logs `python exit=$?` **and exits with it**; dependent jobs use `afterok`, never `afterany` (lesson of 2026-09-23) |
| Commits | code, runbook, pre-registration, final reports: locally, never push |
| Reporting | **stop and report** on any coverage shortfall, gate failure or unreadable input |
| Never | coordinates as predictors (the `xy_only` control arm excepted); any condition or growth quantity derived from PlanetScope; native/exotic anywhere; *Eucalyptus sp.* treated as a species; the raw Stage A "dieback" class used without the presence rule |
| Always | individual crown as the replication unit; species as a stratum or random effect, never as the unit; label-noise sensitivity (register `agree` and label-QA tier); every estimate from a sample that cannot defend it flagged **where it appears** |

## 1. Pre-flight (login node only; all must pass)

| Check | Pass condition | Output |
|---|---|---|
| P1 Tables | Eucalypt counts reproduce: 64,973 crowns / 57,628 named; the large-and-alone and decline/healthy counts in §A reproduce to ±1% | `preflight.json` |
| P2 PlanetScope coverage | With the WODN backfill, ≥ 95% of named eucalypts have ≥ 25 clear scenes in each of seasons 2021, 2022 and 2023 (1 Jul → 30 Jun, labelled by the January). Per region, write the last scene date and the "late window" it implies (Stage 2). **If any region falls short, stop.** | `preflight.json`, `coverage_by_region.csv` |
| P3 Monthly store | Rebuilt (`python -m treespec.store`) for 2020–2025, geometries crown / interior / ring / ring_veg, over all 12 orders; per-crown observation counts for WODN 2021–2022 now nonzero | `preflight.json` |
| P4 CHMs | 2020 and 2025 CHM present for every 1 km tile holding a candidate crown | `preflight.json` |
| P5 Orthophotos | One 60 m chip decodes from each of the RGB and CIR ECWs | `preflight.json` |
| P6 Isolation from prompt4 | Output paths disjoint from `output/growth_phenology/` | `preflight.json` |

## 2. Stage 0 — Pre-registration (write first, freeze, commit)

`prompts/PREREGISTRATION_EUC_CONDITION.md`, committed **before any spectral value is
summarised by condition group or regressed on growth**. Amendments go in a dated appendix
only. It fixes, in full:

- **Unit:** individual crown, fixed ACTGOV 2020 polygon.
- **Eligibility:** genus *Eucalyptus*, named species, `agree == True`, `n_sp == 1`, LiDAR QA
  flags clear (density any epoch, hard surface 2025, split across tiles).
- **Large:** area ≥ 250 m² and p95₂₀₂₀ ≥ 15 m. **Alone:** knn_d_med ≥ 36 m, no polygon
  overlap, **and CHM ring canopy fraction ≤ 0.10 in both 2020 and 2025** (Stage 1).
- **Present in 2025:** returns/pulse₂₀₂₅ ≥ 1.2 and p95₂₀₂₅ ≥ 3 m (excludes removal and
  removal-then-construction).
- **Condition, 2020→2025, defined on foliage, not height:**
  - LAIₑ = −ln(max(gap fraction, 0.01)), where gap fraction is the share of returns below 2 m
    within the 2020 polygon, on the density-matched clouds;
  - *R* = (LAIₑ₂₀₂₅ / LAIₑ₂₀₂₀) ÷ the median of that ratio over present same-species crowns on
    the same 1 km tile. The tile median absorbs sensor, flight-season and tile offsets, and
    conspecifics absorb species-typical seasonal leaf turnover;
  - **declined** = present and *R* ≤ 0.75, whatever the apex did;
  - **healthy** = present and *R* ∈ [0.95, 1.10] and Δp95 ∈ [−0.5, +2.5] m;
  - everything else **ambiguous** (dropped from the two-group contrast, kept in the
    dose–response);
  - **severity** = 1 − *R*, continuous, used for the dose–response;
  - **noise check (measured 2026-09-23, `output/report_interim1/tables/q1_lidar_reliability.csv`):**
    - per-flight LAIₑ noise for eucalypts is ≤ 0.08, from the 3-epoch curvature bound;
    - *R* ≤ 0.75 therefore sits about 2.2 noise SD below "no change", so roughly 1–2% of truly
      healthy trees can cross it by noise alone. That is part of what the adjudicated purity
      absorbs;
    - **pre-registered sensitivity threshold *R* ≤ 0.65** (≈ 3 noise SD) is reported beside the
      primary;
    - the reliability of a single crown's 5-year LAIₑ change is ≥ 0.40, against ≥ 0.64 for
      apex height: foliage change is individually noisier, which is why the groups are
      defined on *large* changes;
  - **secondary condition indices**, pre-listed and computed the same relative way:
    - **upper/lower return ratio**: returns in the upper half of the crown (≥ 0.5 · p95₂₀₂₀)
      over returns from 2 m to 0.5 · p95₂₀₂₀. Top-down thinning and epicormic regrowth both
      lower it;
    - **upper-crown share** of canopy returns;
    - **relative-height profile**: canopy returns in five layers normalised by p95₂₀₂₀ from
      the point clouds (Stage 1);
    - **Δp95** (apex loss);
    - **returns per pulse**, sensor-sensitive, so tile-relative only.
  - The **sensitivity definition** is the first draft's (Δp95 ≤ −1.5 m or Δcover ≤ −0.15),
    reported beside the primary.
- **Matching (Arm A1):** each declined tree gets up to 4 healthy controls of the same
  species, the same order region (the same acquisition set) and the same planting context
  (street / open space / other). Calipers are 0.25 SD on log area and on p95₂₀₂₀; the
  nearest in space wins; no replacement. Balance is reported as standardised mean
  differences (target < 0.1). **The ring's own spectral trajectory is not a matching
  variable.** It is the site-null outcome.
- **Spectral features:** per scene, crown, crown interior, ring and crown-minus-ring (cmr)
  for 8 bands and NDVI, NDRE, CIre, GNDVI, PSRI, kNDVI.
  - **Anomaly** = (value − median of healthy same-species crowns in the same order region
    and calendar month) / 1.4826·MAD of the same.
  - **Windows:** early = season 2021 (Jul 2020 → Jun 2021). Late = the last 12 months of
    imagery in the crown's region: ARBO Mar 2024 → Feb 2025; BELC and WODN Mar 2023 →
    Feb 2024; MJRA Aug 2023 → Jul 2024. State-2020 = Mar 2020 → Feb 2021.
  - Window value = median over clear scenes.
- **Primary predictor (Arm A):** late-window **cmr NDRE** anomaly. Red edge is the band most
  sensitive to canopy chlorophyll and least prone to saturation, and it carried the oak
  result. **Secondary, pre-listed:** cmr NDVI, CIre, GNDVI and PSRI; crown-only NDRE (the
  ring-bug sensitivity); interior NDRE; trajectory (late − early); the multivariate
  classifier.
- **Primary statistic:** AUC, declined vs matched healthy, with 90% and 95% CIs from a
  cluster bootstrap over 1 km blocks (matched sets kept intact, 4,999 reps).
- **Decision rule, applied separately to the pooled primary and the *E. mannifera* replicate.**
  Let *p* = purity from Stage 1 and AUC_adj = 0.5 + (AUC − 0.5)/*p*, with CI bounds scaled
  the same way.
  - **SIGNAL:** 95% lower bound of AUC > 0.5 and AUC_adj ≥ 0.60.
  - **NO RELEVANT SIGNAL:** upper 90% bound of AUC_adj < 0.60, and positive controls passed,
    and *p* ≥ 0.6.
  - **UNDETERMINED:** anything else, including *p* < 0.6.
- **Arm B model forms:** exact formulas, fixed here (template in §7).
- **Multiplicity:** one primary test per arm (A1 pooled, A1 *mannifera*, B pooled); every
  other test is reported as effect size with CI, not as a significance claim.
- **Placebo logic:** decided per predictor from its ICC (Stage 2), never assumed. For a
  trait-like anomaly (ICC ≥ 0.7), a pre-period difference is expected and is not a failed
  placebo. For a state-like one it is informative.

## 3. Stage 1 — LiDAR-only sample construction → `euc_trees.gpkg` (spectra blind)

**Module:** `src/treespec/euc_trees.py`. One row per eucalypt crown (64,973), EPSG:7855.

| Block | Columns |
|---|---|
| keys and labels | `lab`, `crownID`, `sp_list`, `agree`, `tier`, `n_stem`, `sub_type` (planting context), `district`, `order_region`, `late_window_start/end` |
| size and structure | `area_m2`, `p95_2015/2020/2025`, `cover_*`, `gapfrac_*`, `crown_volume_*`, `returns_per_pulse_*`, `knn_d_med` |
| change | `laie_2020/2025`, `R` (relative foliage ratio), `hl_ratio_2020/2025` (upper/lower returns), `upper_share_*`, `profile_rel_*` (5 relative-height layers), `d_p95`, `d_cover`, `d_crown_volume` (2020→2025); `d_p95_1520`, `d_cover_1520` where the 3-epoch table covers the crown (**2015 is GDA94 stored as GDA2020, offset ≈ 1 m E and 1 m N; exploratory only**) |
| profile pass | the relative-height profile needs the point clouds: one PBS pass over the 1 km tiles holding Arm A candidates. It reuses `lidar_chm.py`'s ground model, pulse thinning and polygon clipping, and writes returns in layers 0–2 m and 2 m→0.2·p95 … 0.8·p95→max, with p95₂₀₂₀ as the fixed reference height in both epochs. ≈ 2–4 SU |
| isolation | `ring_canopy_frac_2020/2025`: share of the 0–6 m annulus outside the polygon with CHM > 2 m; also a 6–12 m annulus. This is also each crown's **exposure to the ring bug** |
| QA | Stage A class, density flags, `hard_surface_2025`, `present_2025` |
| design | `large`, `alone`, `condition` (declined / healthy / ambiguous / removed), `severity`, `match_set`, `arm_A1`, `arm_A2`, `arm_B` |

**Arm A2 (concurrent state):** among large, stand-alone crowns, compute each crown's 2020
**crown transparency**: gap fraction within the polygon, and returns/pulse, as residuals
from a species × log-area × p95 model. **Sparse** = worst within-species decile and **full**
= best half. Match as for A1. Repeat on 2025 transparency for ARBO crowns only; theirs is
the only imagery concurrent with the 2025 flight.

**Blind adjudication chips** (`lidar_chips.py`, 2025 RGB + CIR, 60 m, crown outline drawn):
60 declined, 60 healthy and 20 removals are drawn at random from the matched set, shuffled,
and shown with no group label. Each is rated as one of: *full healthy crown / thinning /
dieback (dead limbs, stag-headed) / pruned or lopped / storm damage / removed or built /
cannot tell*.

- **Purity** *p* = share of declined chips rated thinning or dieback.
- **Healthy specificity** = share of healthy chips rated full.
- **Removal chips** calibrate the rater.

Sheets are written to `output/euc_condition/chips/`, and ratings to `adjudication.csv`, **before
Stage 2 runs**.

**Acceptance:** 64,973 rows, no duplicate `lab`, and the §A counts reproduce. Balance SMD
< 0.1 on matched covariates, otherwise report which fail and widen nothing post hoc.
Adjudication complete.

## 4. Stage 2 — Spectral series and signal characterisation → `euc_timeseries.nc`, `SIGNAL_CHARACTERISATION.md`

**Module:** `src/treespec/euc_timeseries.py`, modelled on `growth_timeseries.py`. Raw per-scene
values, dims (tree, time), for the Arm A trees, all removals, and a 10,000-crown random
draw of present eucalypts (the dose–response). Arm B uses the monthly store.

**Before any group or growth comparison** (standing rule: characterise the signal first),
write `SIGNAL_CHARACTERISATION.md` covering:

- the distribution of each anomaly (by species, region and planting context), its outliers,
  and the data failures behind them;
- **ICC** of each anomaly across seasons 2021–2023, which decides trait vs state (§2);
- the correlation between crown and ring anomalies, which shows how much of a crown's
  departure is its site;
- the **ring trajectories** (the "donut" series) for the matched set, plotted by month with
  no group labels: the site's wet/dry cycle, including the spring-2023 dry-down.

## 5. Stage 3 — Positive controls (gate before Stages 4–5)

| Control | Pass condition | If it fails |
|---|---|---|
| **PC1 Removals** | ≥ 50% of LiDAR removals show a sustained step in cmr NDVI to below the healthy 5th percentile before their region's imagery ends. The step dates are reported: they date the removals. | **Stop.** Per-crown tracking through time is broken |
| **PC2 Dose–response** | Late-window crown NDVI and NDRE anomalies fall across within-species deciles of LiDAR foliage loss (1 − *R*) (Spearman ρ of decile medians < −0.8), and the most severe decile differs from deciles 4–7 by d ≥ 0.5 | **Stop and report**: the instrument cannot see canopy loss, so any Arm A null is about the instrument, not biology |
| **PC3 Deciduous leaf-off** | Cited, not re-run: per-crown summer-minus-winter NDVI +0.13 deciduous vs −0.05 evergreen, and oak leaf-drop dates repeatable across years | — |

## 6. Stage 4 — Arm A tests (pre-registered forms only)

**Module:** `src/treespec/euc_tests.py`.

| Test | Form | Reported |
|---|---|---|
| **A1 primary (pooled)** | AUC of late-window cmr NDRE anomaly, declined vs matched healthy, all species (matched within species) | AUC, 90/95% CIs, AUC_adj, **verdict token** per §2 |
| **A1 replicate** | the same, *E. mannifera* only | the same |
| A1 per species | the same for each species with ≥ 10 declined trees | effect sizes; **every row with n declined < 100 flagged underpowered where it appears** |
| A1 trajectory | `anomaly ~ group × season + (1 \| match_set) + (1 \| tree)`, seasons 2021–2024 | per-season group difference with CI: **when** do declined trees diverge? Does divergence track the spring-2023 dry-down seen in the ring? |
| A1 site null | the same AUC on **ring-only** anomalies | if the ring separates the groups as well as the crown, the "signal" is site |
| A1 multivariate | HGB on late-window monthly anomalies (15 signals × 12 months) + trajectory, 5-fold CV grouped by 1 km block within the matched design; feature sets crown, cmr, ring-only, `xy_only` | CV AUC with CI per feature set; permutation importance by band and month (**which bands, which months**) |
| A1 imagery-reach split | primary AUC separately for ARBO (imagery to 2025) and the rest | shows whether the late-2024 gap dilutes the contrast |
| A2 state 2020 | AUC of state-2020 cmr NDRE anomaly, sparse vs full (matched) | as A1, verdict token |
| A2 state 2025 | the same, ARBO only, 2025 transparency vs Mar 2024 → Feb 2025 spectra | effect size, flagged if n < 100 per group |
| Label-noise | A1 primary restricted to label-QA tiers A+B | effect size beside the primary |

## 7. Stage 5 — Arm B, population growth and condition (pre-registered forms only)

**Eligible:** named eucalypts, present in 2025, LiDAR QA clear. **Per-species models** for
every species with ≥ 1,000 eligible crowns. The species list is fixed at Stage 0 from the
counts, not from results; expected to be *mannifera*, *polyanthemos*, *melliodora*,
*cinerea*, *blakelyi*, *sideroxylon*, *bicostata* and *nicholii*, subject to the QA drop.
Plus **pooled**.

- **Primary response:** Δp95 2020→2025 (m). The flight season is immaterial for evergreens,
  and the eucalypt-only 2015 control ratio is 0.995.
- **Secondary responses:**
  - Δcrown_volume;
  - relative foliage ratio *R* (LAIₑ), the health response, and the upper/lower return ratio;
  - declined (0/1), logistic;
  - `growth_p95_slope`, 3-epoch, oak-bearing cells only, with the 2015 datum caveat:
    **exploratory**.
- **Primary predictor:** persistent cmr NDRE anomaly, the mean of monthly anomalies over
  seasons 2021–2023. **ICC is reported before its coefficient.**
- **Secondary predictors:**
  - cmr NDVI, CIre and GNDVI anomalies;
  - crown-only NDRE, the ring-bug sensitivity;
  - **stress response**: each crown's spring-2023 drawdown (Oct+Nov vs Aug+Sep 2023) relative
    to conspecifics, computed both ways as in `euc_stress.py` (θ̂ and θ = 1). Its population
    mean is not identified, so only its between-tree variation is used.
- **Model:** `Δp95 ~ anomaly + log_area + p95_2020 + cover_2020 + ring_canopy_frac +
  planting_context + order_region + lidar_cell`, per species. Pooled adds
  `+ (1 + anomaly | species)`.
  - `cover_2020` separates leaf area from leaf chemistry, the open question left by the oaks.
- **Inference:** cluster bootstrap over **1 km blocks**, not species (the oak review's
  finding).
  - Site fixed-effect ladder at 1 km, 500 m and 250 m.
  - Block-CV and leave-district-out R² for any predictive claim.
  - Moran's I on residuals.
- **Effect sizes:** per within-species SD of predictor and response, with partial R².
- **Label-noise:** tiers A+B only.

## 8. Stage 6 — Interpretation report

`output/euc_condition/RESULTS_INTERPRETATION.md`, copied to `prompts/prompt5_RESULTS.md`.
It opens with **explicit verdict tokens on their own lines**:

- Arm A: **SIGNAL / NO RELEVANT SIGNAL / UNDETERMINED**;
- Arm B: GO / NO-GO / odds.

These are repeated identically in the message to John. Then:

1. **Arm A read against the outcome matrix:**

   | PCs pass? | Purity ≥ 0.6? | A1 | A2 | Reading |
   |---|---|---|---|---|
   | yes | yes | signal | signal | crown series see eucalypt decline; worth building on |
   | yes | yes | null | null | **relevant dieback signal rejected at 3 m**; say so plainly |
   | yes | yes | null | signal | a state is visible, but change is not caught; points at the imagery gap (D2) |
   | no | — | — | — | the instrument, not the biology; no dieback statement is made |

2. **Which bands and which months** carry any signal, and whether the ring carries it too.
3. **Arm B**, per species and pooled, read in the light of Arm A.
4. **Against the literature** (compiled with `lit-review`): eucalypt crown-condition and
   dieback remote sensing (e.g., the red-edge / chlorophyll work on eucalypt foliage and
   crowns), PlanetScope canopy-health studies, and the oak result.
5. **Limitations**, stated where each bites:
   - the imagery gap;
   - the ring bug;
   - register-derived labels;
   - purity;
   - street-tree pruning;
   - no field condition data (the only ground truth is 24 tape-measured *E. melliodora* with
     dieback notes in `survey-cal_joined-lidar-height.gpkg`).
6. **The imagery-update verdict.** State it as a token on its own line, **WORTH IT**,
   **NOT WORTH IT** or odds, then say what extending the record to 2026 would buy, in
   numbers:
   - how many declined trees gain imagery through the 2025 flight (334 of 360 lack it now);
   - whether the ARBO subset, which has that imagery, behaved differently from the rest
     (A1 imagery-reach split);
   - whether spring 2024, a second and apparently drier dry-down now seen only in ARBO,
     would give the stress-response predictor a replicate episode;
   - whether the within-tree design the oak study needs gains the seasons it lacks.

   Reason from A1 and A2 together. If A2, which needs no new imagery, is also null, the
   update is unlikely to rescue a dieback signal. If ARBO separates the groups and the rest
   does not, the update is the next step.
7. **What would make it definitive** if it is not already: the imagery update, and a field
   condition survey stratified on this sample.

**External review:** the `peer-reviewer` subagent scores the report in a fresh context; the
writer does not score its own work. Up to two revision rounds.

## 9. Required outputs

```
prompts/PREREGISTRATION_EUC_CONDITION.md           frozen before Stage 2
output/euc_condition/preflight.json, coverage_by_region.csv
output/euc_condition/euc_trees.gpkg                64,973 rows, design columns
output/euc_condition/chips/ + adjudication.csv     blind ratings, purity
output/euc_condition/euc_timeseries.nc             raw per-scene, crown/interior/ring/cmr
output/euc_condition/SIGNAL_CHARACTERISATION.md    before any test
output/euc_condition/positive_controls.csv + fig_pc_*.png
output/euc_condition/armA_tests.csv, armB_tests.csv, model_summaries/
output/figures/fig15_euc_*.png                     donut trajectories by group; AUC forest;
                                                    band x month importance; dose-response
output/euc_condition/RESULTS_INTERPRETATION.md     + prompts/prompt5_RESULTS.md
output/euc_condition/EXTERNAL_REVIEW.md
```

## 10. Order, gates and estimate

P1–P6 → Stage 0 (commit) → Stage 1 (LiDAR only, **adjudication before spectra**) → Stage 2
(characterisation) → Stage 3 (**positive-control gate**) → Stage 4 (Arm A) → Stage 5
(Arm B) → Stage 6 → external review → report to John.

Stage 1's CHM ring fractions run as PBS array jobs over the tiles holding candidates. The
store rebuild (P3) and Stage 1 can run concurrently.

Compute: store rebuild ≈ 5 SU; CHM ring fractions ≈ 3–8 SU; chips ≈ 1 SU; time series ≈ 5 SU;
tests and models ≈ 10–20 SU. **Total ≈ 25–45 SU.** Wall-clock: Stages 0–4 overnight; Stage 5
and the report by morning.

## 11. Stop conditions

- Any pre-flight failure.
- A coverage shortfall in any region.
- PC1 or PC2 failing.
- Adjudication impossible (chips unreadable).
- Matched-set balance failing on species or region. Those are exact matches, so this is a
  bug.
- Projected spend > 100 SU.
- Any threshold or filter that turns out to need choosing after an outcome is seen.
- Any Arm A or Arm B model not in the Stage 0 pre-registration. It is dropped or labelled
  exploratory, never promoted to a primary claim.
