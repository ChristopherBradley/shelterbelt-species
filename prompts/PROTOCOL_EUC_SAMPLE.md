# Protocol — LiDAR-defined sample of declining and healthy eucalypts (prompt5)

**Frozen:** 2026-09-23, before any canopy-change distribution was inspected. A one-tile code
smoke test (PBS 179686406, tile 698000_6094000) ran while this was being written. It was
checked only for completeness (row counts, share of missing values), never for its values.
**Amendments** go in a dated appendix; nothing above the appendix changes after commit.
**Runbook:** `prompts/prompt5_RUNBOOK.md`.

## 1. Unit, scope and firewall

- **Unit:** one crown polygon of `ACTGOV_Mature_Trees_2020_sppID.gpkg` (4,990,784 crowns,
  EPSG:7855), or its re-segmented replacement if §6 triggers.
- **Database scope:** every crown whose centroid lies in a processed 1 km tile, labelled or
  not, candidate or not.
- **Firewall:** candidates, treatments and the spatial design come from LiDAR, the vegetation
  map, the register and the PlanetScope *footprints* only. PlanetScope *values* enter only as
  inputs to the pre-trained species model. Its output `species_pred` is an attribute and is
  never used to select, assign or match. No PlanetScope value is summarised, plotted or
  compared by treatment.

## 2. Tiles

- **Tier 1:** first-return density ≥ its epoch's p75 in both 2020 (26.7 /m²) and 2025
  (32.5 /m²); inside a PlanetScope order footprint; ≥ 10 ha of grassy vegetation
  (grassyStructure ∈ {Woodland, Grassland, Other derived}). That gives 21 tiles, listed in
  `tier1_tiles.csv`.
- **Tier 2:** ≥ p50 in both epochs, otherwise the same.
- **Tier 3:** every tile inside a footprint with ≥ 10 ha grassy vegetation.

A new tier is opened only if §8's targets cannot be met under §9.

## 3. Point-cloud processing (per tile, identical for both epochs)

1. Own 0.5 m ground model from class-2 returns (minimum Z, holes filled from the nearest
   cell); normalised height *h*.
2. **Pulse-thin both epochs to the lower realised pulse density of the pair** (whole pulses,
   seed = epoch); pairs below 12 pulses/m² are flagged.
3. Canopy = *h* > 2 m. The crown polygon is rasterised at 0.5 m. The footprint = the polygon
   plus a 2 m nearest-polygon allocation.

## 4. Metrics (per crown, 2020 and 2025, and their change)

| Family | Metrics |
|---|---|
| Foliage density **(lead)** | first-return gap fraction; **LAIₑ = −ln(max(gap, 0.01))**; cover (all returns > 2 m); returns per canopy pulse |
| Profile (relative to the crown's 2020 p95, H20) | shares in 0–0.2, 0.2–0.4, 0.4–0.6, 0.6–0.8 and ≥ 0.8 · H20; upper share (≥ 0.5 H20); **upper/lower ratio** (≥ 0.5 H20 over 2 m–0.5 H20) |
| Voxels, 1 m, over the footprint | loss (share of 2020 voxels empty in 2025), gain, net, upper-crown loss |
| CHM, 0.5 m | area > 2 m and area > 0.5 H20 over the footprint; gap area inside the polygon; apex count (local maxima ≥ 0.5 H20, ≥ 3 m apart) |
| Apex **(secondary, never the definition)** | p50, p95, p99, max, mean |
| QA | pulse densities; mean \|scan angle\|; returns per pulse 2025 (< 1.2 = hard surface); distance to 2025 building returns; tile-edge truncation |
| 2025 colour | mean point R, G, B and excess green of first canopy returns |

**Relative foliage ratio R** = (LAIₑ₂₀₂₅ / LAIₑ₂₀₂₀) ÷ its median over crowns of the same
genus-or-prior group on the same tile.

## 5. Noise

- Pulses are split by the parity of their rank in GPS time. Every foliage, profile and voxel
  metric is computed on each half.
- For a change metric, σ²(full) ≈ var(Δ_A − Δ_B) / 4 across crowns of a tile. This is
  reported per metric and tile.
- Standardised change: **z = Δ / σ**.

## 6. Segmentation check

- A crown **fails** if its IoU with the connected CHM > 2 m component holding its apex is
  < 0.6, if it has ≥ 2 separated apices, or if it shares one apex component with another
  polygon, in either epoch.
- **If > 20% of candidates fail**, re-segment: marker-controlled watershed on the smoothed
  0.5 m CHM of each epoch, 2020 and 2025 segments matched by overlap, and the analysis
  footprint = the union of the matched segments. `crownID` and labels are kept by maximum
  overlap.
- Otherwise the failing crowns are excluded from candidates and counted.

## 7. Candidates

- **Pool W:** centroid in grassyStructure ∈ {Woodland, Grassland, Other derived}. **Pool U:**
  a register eucalypt with `sub_type` ∈ {OPEN SPACE TREE, RESERVE TREE}. Street trees are
  excluded.
- **Large:** p95₂₀₂₀ ≥ 12 m and area ≥ 150 m². **Preferred:** ≥ 15 m and ≥ 250 m².
- **Alone:** CHM canopy fraction ≤ 0.10 in the 2–8 m ring in both epochs, and no other
  polygon within 4 m edge to edge.
- **Exclusions:** edge-truncated; building returns within 5 m; hard surface in 2025; < 500
  canopy returns in 2020; a failed segmentation (unless re-segmented).
- **Genus:** register genus = *Eucalyptus* (U); otherwise P(eucalypt) from the LiDAR + point-RGB
  model at the threshold giving estimated precision ≥ 0.95.

## 8. Treatments (thresholds read from the distributions, logged with their plot)

- **Affected:** a composite loss index (the mean z of LAIₑ loss, upper-share loss and voxel
  loss) beyond a threshold chosen from the distribution, **and** ≥ 2 of those families each
  beyond −2σ. The tree must be present in 2025. Dead or stag trees are tagged.
- **Healthy:** every loss z within ±1, or gaining. **Excellent** = the top 20% of the gain
  composite (voxel gain, CHM-area gain, apex growth), tagged `_EX`.
- **Targets:** ~500 affected; ≥ 500 healthy, including excellent.
- **Tail purity**, judged blind on chips, must reach ≥ 80% (rated thinning, dieback or dead)
  before thresholds are finalised.

## 9. Spatial design

1. All trees inside a PlanetScope footprint.
2. Every 1 km block holding an affected tree also holds healthy trees (1:1 to 1:3).
3. No block holds more than 5% of either treatment.
4. ≥ 30 m between any two selected crowns' edges.
5. Balanced across order regions; size matched within blocks (SMD < 0.1).
6. Block, tile and region ids recorded.

## 10. Species fields (never merged)

- `species_register` (U).
- `species_prior` (treesp1–3 of the vegetation community).
- `species_pred`: the best model by 1 km-blocked BA, the pilot `eucalyptus_only` 1-D CNN
  (BA 0.327, leave-district-out 0.156), with `xgb_composites` alongside.

## Appendix — amendments

### Amendment 1 — 2026-09-24 ~00:05, before any canopy-change value was inspected

**What changed, and why.** Both changes follow from prior knowledge, not from data.

1. **Segmentation fail rule (§6).** "≥ 2 separated apices" is **removed as a failure
   criterion** and kept only as a reported flag. A single large eucalypt often has several
   crown lobes: the CSIRO gate tree (`output/reports/csiro_gate_tree/`) has four tops at
   20.7–22.6 m, and would have "failed". A crown now fails if its apex-component IoU is
   < 0.6 in either epoch, **or** if its apex component is shared with another polygon (a
   split or merged tree). The per-tile module records the component id at the apex
   (`seg_cc_2020/2025`) so sharing can be tested.
2. **Genus prediction features (§7; runbook D3).** The **primary** model uses **2020
   LiDAR structure only**. Features measured after the change would make a thinned crown
   look less like a eucalypt, and so bias selection *against* affected trees. That includes
   2025 structure and the 2025 point colour, which is greyer when foliage is lost. The model
   with 2025 colour is fitted as a **secondary**, and used only if the primary's precision
   is < 0.90. If it is used, a bias check must pass: among register eucalypts,
   P(eucalypt) must be unrelated to the canopy-loss composite (|Spearman ρ| < 0.1).

### Amendment 2 — 2026-09-24 ~00:25, after the tier-1 database was built and before any treatment threshold was chosen or any condition value was examined by group

**Trigger (§6).** The segmentation check failed for **95.1% of the 6,054 large, non-excluded
pool crowns**: 92.5% have IoU < 0.6 and 93.4% share their apex component with another polygon.
The rule was re-segment if > 20% fail.

A visual check (`output/euc_sample/figures/diag_segmentation_examples.png`, six random large
woodland crowns) shows why. **In woodland the 2020 layer tiles the landscape into irregular
cells.** They include bare ground, and they split or merge crowns. Only a roadside tree was
close to a single crown. Every polygon within 4 m of a large crown touches it (n = 24,205),
at similar size (median 174 m²) and height (0.93×).

**Consequence.** Metrics inside these polygons partly measure how much grass a polygon
contains. They cannot define stand-alone crowns: only 230 of 6,054 had no polygon within 4 m.

**Re-segmentation, replacing §6's watershed for the purpose this study needs (stand-alone
trees):**
- **Canopy mask per epoch:** 0.5 m CHM (density-matched) > 2 m, then a 3×3 closing, then holes
  filled.
- **Crown = a connected canopy component** (8-connectivity), in 2020 and in 2025.
- **Footprint** = the 2020 component ∪ every 2025 component overlapping it. A 2025 component
  overlapping more than one 2020 component flags a merge, and those crowns are not
  stand-alone.
- **Stand-alone** = no other canopy (> 2 m, either epoch) within **3 m** of the footprint.
- **Large** = 2020 maximum height ≥ 12 m and 2020 component area ≥ 100 m².
- **Single tree:** apex count and elongation are recorded, and components with more than 3
  apices (≥ 0.7·H, > 4 m apart) are flagged `multi_tree_suspect` and excluded.
- **Labels** transfer from the 2020 polygon with the greatest overlap (`crownID`, register
  species, `sub_type`). Vegetation context is taken at the footprint centroid.
- **All metrics are recomputed on the new footprints** by `p5_canopy`, from the same point
  clouds, with the same thinning.

**Genus (§7).** The 2020-structure genus model does not transfer between tiles. Its
tile-grouped CV AUC is 0.56 (0.67 with 2025 colour), against 0.80 and 0.86 under random CV, so
it is learning tile-specific patterns from 11 labelled tiles. It is **recorded and reported,
not used for selection**. Genus comes instead from:
- **pool U:** the register;
- **pool W:** the context prior. **98.3% of the 292 register-labelled crowns inside grassy
  polygons on these tiles are *Eucalyptus***. W candidates are also required to sit in a
  vegetation community whose `treesp1` is a *Eucalyptus* (excluding, e.g., *Allocasuarina
  verticillata* communities).

Every selected tree is checked by eye on its chip. The PlanetScope species model (§10) gives
an independent check later.

### Amendment 3 — 2026-09-24 ~00:55, before any treatment threshold was chosen or any condition value was examined

**Why.** Under Amendment 2's stand-alone definition, the 21 tier-1 tiles hold only **164**
large, stand-alone, single trees (≈ 8 per tile). A screening census of all **538** tiles ≥ 90%
inside the PlanetScope footprints was run from the existing 1 m CHM products of both epochs,
with the same rules at 1 m (`src/treespec/p5_census.py` → `$P5_WORK/census_ps_tiles.csv`). It
found **5,042** such trees of all genera, median 8 per tile. **231 tiles hold ≥ 10 (3,622
trees).** Only 1,255 are on tiles at or above the median density in both epochs. The grassy
vegetation hectares of §2 do not pick out where stand-alone trees are.

**Change to §2 (tiles).** The processed set becomes **every footprint tile with ≥ 10
stand-alone single large trees in the census** (231 tiles), plus the 21 tier-1 tiles already
processed. Pulse density is **recorded, not filtered on**. The split-half noise already puts
each crown's change on its own tile's noise scale, and selection may prefer denser tiles when
choosing among equivalent candidates.

**Expected consequence, stated now.** At the ≈ 6% prevalence of ≥ 25% foliage loss seen among
register eucalypts, the stand-alone eucalypt population will probably yield **~150–200
affected** trees, short of ~500. Per §9 and the runbook's stop conditions, the run will select
the best achievable sample under the stated rules and **report the binding constraint**
(stand-alone scarcity × low prevalence). It will not relax the stand-alone definition or the
affected threshold on its own authority. Relaxations are quantified for John instead:
- 1–2 m clearance;
- trees in small clumps;
- a lower affected threshold;
- PlanetScope coverage of rural ACT.

### Amendment 4 — 2026-09-24 ~01:35, before the re-segmented database was built (no condition value seen)

**Why.** Gap fraction is biased by view angle most strongly in open, discontinuous canopies
(Liu et al. 2018; see `output/euc_sample/LITERATURE_BRIEF.md`), and stand-alone trees are
exactly that case. Pulse thinning equalises density but not view geometry, and the split-half
noise cannot see it, because both halves share the survey's geometry.

**Rule, fixed now:**
1. Report Spearman ρ between Δscan (= mean |scan angle| 2025 − 2020, per crown) and each loss
   z-score, among candidates.
2. If |ρ| ≥ 0.10 for any of z_laie, z_upper_share or z_vox_loss, residualise **that** z-score
   on Δscan by within-tile linear regression before forming the loss composite. Both versions
   are kept.
3. **Sensitivity (reported, not used for selection):** repeat the treatment counts after
   excluding candidates with |Δscan| > 10°.

### Amendment 5 — 2026-09-24 ~02:55, after the candidate distributions (Stage 4, iteration 1) and before any chip was viewed or any threshold applied

**Finding.** Split-half noise is far smaller than real between-epoch variation. The median
per-tile split-half σ for ΔLAIₑ is 0.015, while candidate ΔLAIₑ has an interquartile range
of −0.17 to +0.35, so the "z" in §5 spans −90 to +60. Split halves share one flight, so they
capture pulse sampling but not what differs between flights: view geometry (Amendment 4
found |ρ| ≈ 0.4–0.5 with Δscan), wind, season and crown delineation. The 3-epoch curvature
bound put per-flight LAIₑ noise at up to 0.08, five times larger. So §8's "≥ 2 families
beyond −2σ" would pass almost any change.

**Change.** Each loss metric, after the Amendment 4 residualisation, is re-expressed **relative
to its peers**:

**rz = (z − tile median) ÷ (1.4826 · tile MAD)**, computed over all large crowns on the tile.

This is a robust population standard deviation, not the noise. The composite is then:

**loss_r = mean(rz_laie, rz_upper_share, rz_vox_loss)**

Within a tile the ranking is unchanged, and the metrics are equally weighted. **§8 is
restated in these units:**

- **affected** = loss_r ≤ T_aff, **and** ≥ 2 of the three rz ≤ −1.5;
- **healthy** = every rz ≥ −0.75;
- **excellent** = the top 20% of a peer-relative gain composite among healthy trees.

T_aff is read from the loss_r distribution, and the blind tail check (≥ 80% purity) decides
whether it holds. The split-half σ stays in the database as a measured property of the
instrument, reported in RESULTS.

### Amendment 6 — 2026-09-24 ~03:50, after blind review iteration 1 (the protocol's QA loop), before selection

**Iteration 1** (150 crowns: 50 loss tail, 50 middle, 50 gain tail; rated blind, then scored,
in `review_iter1_*`):
- **Loss-tail purity** (thinning/dieback or dead/stag) was **52%** overall, and **67%** among
  crowns passing the presence rule.
- **Contaminants among present loss-tail crowns:**
  - urban pruning or removal: 5, all within 50 m of 2025 building returns;
  - collapses or removals losing > 50% of height: 4;
  - sectoral limb losses retaining ≥ 80% of relative LAIₑ: 2.
- **Gain tail:** 90% fine, with 4 segmentation errors (clumps or rows, elongation 1.8–2.8).
- **Middle:** 76% fine.

**QA rules added, for every treatment:**
- **standing:** p95₂₀₂₅ ≥ 0.5 · p95₂₀₂₀;
- **away from buildings:** 2025 building returns ≥ 50 m away, which removes urban pruning and
  removal;
- **single-crown shape:** elongation ≤ 2.0.

**For affected, additionally:** relative LAIₑ ratio ≤ 0.75 (≥ 25% foliage loss against tile
peers, the first prompt5 draft's definition).

**Thresholds fixed now:**
- affected: loss_r ≤ **−1.0** and ≥ 2 families ≤ −1.5;
- healthy: every rz ≥ −0.75;
- excellent: the top 20% of the gain composite among healthy trees.

Applied to iteration 1's present loss tail, these rules give 20 of 24 = 83%. **That figure is
in-sample**, so **iteration 2** draws fresh crowns: up to 40 affected by the new rules, none
from iteration 1, mixed with 25 healthy and shuffled. They are rated blind. Its purity is
the figure reported.

### Amendment 7 — 2026-09-24 ~04:10, after blind iteration 2, before iteration 3 and before selection

**Iteration 2** (fresh crowns, Amendment 6 rules, blind; `review_iter2_*`):
- **Affected-rule purity: 30 / 40 = 75%** (Wilson 95% CI 60–86%), or 30 / 38 = 79% excluding
  "cannot tell". That is **below the 80% target** (§8).
- **Contaminants:** storm limb loss 5, visually fine 2, cannot tell 2, segmentation error 1.
- **Healthy-rule:** 21 / 25 fine (84%). Three crowns look sparse but did not lose canopy
  (chronically thin); one is a segmentation error.

**Two LiDAR-only rules were tried, in-sample on iterations 1 and 2, and rejected:**
- **Sector concentration of CHM loss** (`p5_sector.py`; share of loss cells in the worst 135°
  wedge). It removes 4 of 9 limb losses only at the cost of 9 of 56 dieback crowns. The metric
  is kept in the database as a descriptor, not as a rule.
- **2020 crown state against tile peers** (robust z of LAIₑ₂₀₂₀). Chronically thin crowns have
  a median of 0.0, the same as fine crowns (−0.01), so the rule is useless.

**Decisions:**
1. **The thresholds stay as fixed in Amendment 6. The purity target is recorded as not met**
   (`output/CONTRACT_VIOLATION.md`), not lowered.
2. **Iteration 3** reviews, blind, **every remaining affected-eligible crown not yet seen**.
   Healthy-rule decoys are mixed in, so the rater cannot infer the stratum. That gives a second
   out-of-sample purity estimate and completes a visual artefact screen for every affected
   crown.
3. **Treatments remain LiDAR-defined.**
   - The visual screen removes only **segmentation errors**, which are unit errors and say
     nothing about condition.
   - Crowns rated **storm limb loss, pruned or removed** stay in the primary sample, flagged
     `visual_structural`. Excluding them is a sensitivity variant, because that judgement is
     partly optical (whether the remaining crown is green), and optical pre-selection would
     bias the later spectral test towards a difference.
   - Crowns rated visually **fine** or **cannot tell** are kept and flagged, for the same reason.

### Amendment 8 — 2026-09-24 ~04:55, after the first selection, before any chip was reviewed by John

**Finding.** Pool P holds unlabelled crowns outside eucalypt-dominated communities; their genus
is unverified. Of the 1,018 P candidates:
- **26 lie in vegetation-map polygons whose dominant species (`treesp1`) is another genus:**
  *Casuarina* 13, *Pinus* 7, *Salix* 4, *Populus* 2. In the first selection they supplied 3
  affected and 6 healthy trees.
- **The other 992 lie outside any mapped community.**

**Rule.** P crowns whose mapped `treesp1` is not a *Eucalyptus* are excluded from both
treatments. The basis is a map attribute, not imagery or condition: the study is of
eucalypts, and a crown inside a mapped pine, she-oak, willow or poplar stand is more likely
that genus. Unmapped P crowns stay in, flagged `genus_unverified`; checking their genus by eye
on the chips is recommended before prompt6. The selection is re-run with the same seed.

### Amendment 9 — 2026-09-24 ~05:30, a record of departures found by the external review (after selection)

The review of METHODS and RESULTS found departures from this protocol that no amendment
covered. **They are recorded here as they happened, not endorsed after the fact.** The
counts are in `output/euc_sample/results_numbers.json`.

1. **Minimum canopy returns (exclusion).** §7 set 500 canopy returns in 2020; the
   re-segmentation build (`p5_db --seg`, Amendment 3 onward) used **300**. This lowered a
   pre-registered threshold without an amendment, so it is also recorded in
   `output/CONTRACT_VIOLATION.md`. **No selected crown has fewer than 500 canopy returns**, so
   the sample is unaffected.
2. **Pool W no longer requires grassy structure.**
   - Amendment 2 required a grassy `grassyStructure` as well as a *Eucalyptus* `treesp1`;
     the seg build dropped the grassy requirement.
   - In the sample, **44 of 63 affected W** and **220 of 312 healthy W** are in grassy
     structure. The rest are stand-alone trees in eucalypt forest communities, flagged
     `grassy_context = False`.
3. **Register eucalypts that are not open-space or reserve trees** (street and park
   sub-types) fall into W when inside a mapped eucalypt community. Their `species_register`
   is kept.
4. **Denominator of the relative LAIₑ ratio.** It is divided by the tile median over *all*
   genera (p95₂₀₂₀ ≥ 8 m, ≥ 200 canopy returns), not over the crown's genus or community
   group as §4 specified.
5. **Tile edges.** The building-distance and 3 m clearance tests cannot see into the
   neighbouring tile. **8 affected and 73 healthy** lie within 50 m of a tile edge, flagged
   `near_tile_edge_50m`.
6. **Amendment 4 step 3 was not reported until now.** It asks for treatment counts after
   excluding |Δscan| > 10°:
   - **affected 64 of 86** (22 exceed 10°);
   - **healthy 347 of 500** (153 exceed).

   `dscan_gt10` is a flag, not a filter.
7. **Apex window.** The per-tile apex count uses a 6.5 m (13-cell) window, not the 3.5 m that
   METHODS §4 stated.

**No selection was changed by this amendment.** The flags above are added to `sample.csv`,
and the selection re-run with them is identical, crown for crown, to the Amendment 8
selection.
