ACT tree crowns, 2020 and 2025
==============================
Chris Bradley, Australian National University, December 2026
Christopher.Bradley@anu.edu.au

PLEASE NOTE: these files are made from the 2025 ACT lidar, which is not public yet. They are for the ACT Government and
our ANU project team only. Please don't put them on a public site until the ACT Government has released that lidar.

FILES
  act_urban_tree_crowns_2020_2025.gpkg   the 121 suburbs (1.1 GB). Start here.
  act_tree_crowns_2020_2025.gpkg         the whole ACT (19.6 GB)
  act_urban_tree_change_app.html         download it, then double click. Needs internet for the photos.
Both GeoPackages have the same four layers, in GDA2020 / MGA zone 55 (EPSG:7855), with an outline style for QGIS inside.

LAYERS                    whole ACT      suburbs
  crowns_2020            20,636,013  1,207,213   tree crowns from the lidar flown April-May 2020
  crowns_2025            21,059,005  1,187,481   tree crowns from the lidar flown February 2025
  removed_2020_2025         219,367     47,762   crowns that were removed, fell or lost their canopy
  new_2020_2025             766,982     45,065   crowns that appeared

FIELDS
  tree_id            the same tree has the same tree_id in both years
  height_m           height of the highest vegetation return in the crown, above ground
  area_m2            crown area
  status             matched      crown in both years
                     removed      in the removed layer
                     new          in the new layer
                     unclear      crown in one year only, but canopy is there in both (merged or split crowns, heavy pruning),
                                  or the crown is too small to be sure
                     one survey   the other year has no lidar there
  height_change_m    2025 minus 2020, corrected for point density (matched crowns)
  canopy_2025_pct    removed layer: % of the 2020 crown that still had canopy (2 m or taller) in 2025
  canopy_2020_pct    new layer: % of the 2025 crown that already had canopy in 2020
  suburb, district   ACTmapi divisions and districts, at the treetop. Suburb is empty outside the 121 suburbs.
For trees of at least 8 m with a canopy of at least 20 m2, filter on: "height_m" >= 8 AND "area_m2" >= 20

HOW THE CROWNS WERE MADE
  1. Canopy height models with 0.5 m cells from the ground (class 2) and vegetation (classes 3-5) points of each survey,
     with spikes, roof edges and wires filtered out.
  2. Treetops found in the 2015, 2020 and 2025 surveys, then linked between years, so a tree keeps one tree_id.
  3. Crowns grown from the same treetops in every year (watershed on the canopy height model).
  4. Trees that reach 3 m in either year are kept. Outlines are simplified by 0.5 m.
  Removed: at least 5 m tall and 20 m2 in 2020, with canopy on 25 % or less of the crown in 2025.
  New: 3-15 m tall and at least 10 m2 in 2025, with canopy on 25 % or less of the crown in 2020.

HOW ACCURATE ARE THEY
  - Removed crowns in the suburbs: in a quick visual check of 40 random crowns against ACTmapi photos from April 2020,
    November 2024 and December 2025, 37 were clearly gone and 3 were unclear.
  - New crowns in the suburbs are less reliable: of 40 random crowns, 24 were clearly new trees, 12 were unclear and 4 were
    wrong (a pergola, a roof edge, play equipment and a trampoline). New crowns of 20 m2 or more were the most reliable
    (8 of 10 clearly new, none wrong).
  - On a woodland test tile, all 20 field-surveyed trees had their own crown, and 90 % of trees over 5 m had a crown in
    all three surveys (86 % across the ACT). Trees under 5 m are less reliable.
  - No independent crown outlines were available, so crown areas have not been validated. For one tree, a height change
    under about 1 m is within the measurement error.

KNOWN LIMITS
  - In dense forest a crown can be part of a tree or a few trees together, and the outlines there have not been checked.
  - 2020 was flown in autumn, 2025 in late summer. Deciduous trees that had dropped leaves can look smaller in 2020.
  - Outside the suburbs, most new crowns are in the Kowen pine plantations, and in Namadgi where canopy is regrowing
    after the early 2020 fire. That fire was before the 2020 lidar, so many removed crowns there are burnt trees that fell.
  - Pine harvest shows as removed crowns. A dead tree that is still standing can be in the removed layer.
  - The tiles run slightly past the ACT border, where district is empty.
  - Some removed and new crowns are signs, lamp posts or cranes that the lidar classed as vegetation.
  - The counts are for looking at individual trees. For canopy cover, use a grid with the same cell size in both years.

LICENCE
  The 2020 lidar is (c) Australian Capital Territory and Aerometrex Limited, CC BY 4.0. The terms for the 2025 lidar, and
  for these layers, are for the ACT Government to decide. Aerial photos in the app: ACT Government and Aerometrex, CC BY 4.0.
