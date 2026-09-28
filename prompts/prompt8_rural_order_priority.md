# Rural PlanetScope order priority — ranked AOIs outside the current footprints

*Computed from the LiDAR-only census (`census_all_act_tiles.csv`, ACT-wide, already run — no new
compute needed for this ranking). Table: `output/prompt8_prep/tables/rural_order_priority_aois.csv`.*

**Method.** All 2,838 1 km tiles entirely outside the 4 current PlanetScope order footprints
(ARBO/BELC/WODN/MJRA), restricted to tiles with ≥ 10 census-identified large stand-alone trees
(`n_single`), clustered by touch/diagonal tile-adjacency (DBSCAN, eps = 1,050 m) into contiguous
blobs, then filtered to clusters of ≥ 3 tiles. This gives practical order-sized AOIs rather than
2,838 scattered single tiles.

## Top 10 candidate AOIs, ranked by yield

| Rank | Cluster | Tiles | Stand-alone trees (n_single) | Near-alone pool (n_alone) | Bbox | Density (trees/km²) |
|---|---:|---:|---:|---:|---|---:|
| 1 | 35 | 139 | 2,777 | 8,693 | 13×30 km | 7.1 |
| 2 | 20 | 52 | 1,132 | 3,472 | 10×9 km | 12.6 |
| 3 | 3 | 47 | 1,011 | 3,331 | 12×13 km | 6.5 |
| 4 | 63 | 27 | 631 | 1,691 | 8×10 km | 7.9 |
| 5 | 49 | 37 | 628 | 1,626 | 6×11 km | 9.5 |
| 6 | 54 | 21 | 455 | 1,172 | 6×8 km | 9.5 |
| 7 | 5 | 19 | 333 | 940 | 5×8 km | 8.3 |
| 8 | 61 | 17 | 289 | 800 | 6×7 km | 6.9 |
| 9 | 28 | 16 | 286 | 840 | 5×8 km | 7.2 |
| 10 | 37 | 11 | 202 | 632 | 3×6 km | 11.2 |

Top 10 AOIs: 386 tiles, **7,744 stand-alone trees** (57% of the entire rural pool in 14% of the
outside-footprint tiles). Full ranked list of 31 AOIs (≥ 3 tiles) in the CSV; another ~500 trees
sit in smaller clusters (1–2 tiles) not listed here as they are below practical order-AOI size.

## Update: real counts now available (not projected)

The top 150 rural tiles by density were actually re-segmented tonight (LiDAR only, no imagery;
`p8_rural_db.py` + `p8_rural_robust.py` + `p8_rural_select.py`, the identical prompt5 pipeline
and affected/healthy rule, redirected to a separate output so the live 247-tile database was
never touched). Real result, on 43,848 re-segmented crowns / 10,399 QA-pass large clean crowns:

| | Rural (150 tiles, real) | In-footprint (247 tiles, prompt5) |
|---|---:|---:|
| Affected-eligible | **522** | 90 |
| Affected rate | **5.02%** of QA-pass pool | 4.1% |
| Affected selected (paired, spacing-enforced) | **450** | 88 |
| Healthy selected | **1,347** | 500 |

**The affected rate is higher outside the footprints, not lower.** This runs opposite to one
of the two possibilities flagged in §1 item 6 (that paddock trees get more supplemental water)
and consistent with the other (genuinely isolated paddock trees are more drought-exposed). It is
one uncontrolled comparison — different tile sets, no covariate adjustment — but it argues
strongly for prioritising the rural order rather than treating it as a lower-yield extension.

These 450 affected + 1,347 healthy rural trees are **LiDAR/aerial-dateable now** (no imagery
needed for that), but have **no PlanetScope series** until an order lands — they can be dated,
characterised by size/context, and used for the survival/hazard design (§5.1 of
`prompt8_preparation.md`), but not yet tested for a spectral departure signal.

## Recommendation

- **AOI 1 (cluster 35)** is the single biggest prize (2,777 trees) but also the biggest and most
  elongated order (390 km² bounding box) — likely spans multiple rural valleys south/southwest of
  the current footprints. Worth checking on a map before ordering as one polygon vs splitting.
- **AOI 2 (cluster 20)** has the best combination of size and density (12.6 trees/km² in a
  compact 90 km² box) — the best single "next order" if only one is wanted.
- **AOIs 2–10** together are 231 tiles, 4,967 trees, and collectively smaller and denser than
  AOI 1 — a good default "second wave" order set.
- At the same 4.1% affected-eligible rate measured in the current footprints, the top-10 AOIs
  project to roughly **280–320 affected-eligible trees** once imaged (§ below on the caveat that
  this rate is unvalidated outside the current sample's woodland-adjacent character).

**Coordinates** are 1 km tile origins in EPSG:7855 (GDA2020 / MGA Zone 55), the same CRS as every
other layer in this project; `xmin,xmax,ymin,ymax` in the CSV give each AOI's bounding box in that
CRS directly usable for an order polygon.

**Caveat on the affected-rate projection.** The 4.1% rate was measured on trees near the current
footprints, which are disproportionately woodland-edge and grassy-woodland context. Field
observation suggests genuinely isolated paddock trees may run a different rate in either
direction (§8.2, `prompt8_preparation.md`). Real counts will only come from LiDAR-only
resegmentation on these tiles — which needs no PlanetScope and could be run now, ahead of any
imagery order, exactly as done tonight for the top 150 rural tiles by raw density (a related but
not identical ranking to the AOI clusters above — see `RURAL_LIDAR_SEARCH_RESULTS.md`).
