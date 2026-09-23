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
