ACT tree crowns, 2020 and 2025
==============================
Chris Bradley, Australian National University, December 2026
Christopher.Bradley@anu.edu.au

PLEASE NOTE: these files are made from the 2025 ACT lidar, which is not public yet. They are for the ACT Government and
our ANU project team only. Please don't put them on a public site until the ACT Government has released that lidar.

FILES
  act_urban_tree_crowns_2020_2025.gpkg   the 121 suburbs (1.3 GB). Start here.
  act_tree_crowns_2020_2025.gpkg         the whole ACT (19.6 GB)
  act_urban_tree_change_app.html         download it, then double click. Needs internet for the photos.
  act_mature_trees_2020_checked_in_2025.gpkg   the ACT Government's 312,255 mature trees of 2020 in the suburbs, and their
                                         state in 2025
  suburb_canopy_cover_2020_2025.csv      canopy cover per suburb with 1 m cells, 0.5 m cells, and 1 m then 0.5 m cells
Both crown GeoPackages have the same four layers, in GDA2020 / MGA zone 55 (EPSG:7855), with an outline style for QGIS inside.

LAYERS                    whole ACT      suburbs
  crowns_2020            20,636,013  1,207,213   tree crowns from the lidar flown April-May 2020
  crowns_2025            21,059,005  1,187,481   tree crowns from the lidar flown February 2025
  removed_2020_2025         219,367     47,762   crowns that were removed, fell or lost their canopy
  new_2020_2025             413,309     16,571   crowns of 20 m2 or more that appeared

FIELDS
  tree_id            the same tree has the same tree_id in both years
  height_m           height of the highest vegetation return in the crown, above ground
  area_m2            crown area
  status             matched      crown in both years
                     removed      in the removed layer
                     new          in the new layer
                     unclear      crown in one year only, but canopy is there in both (merged or split crowns, heavy pruning),
                                  or the crown is too small to be sure (new crowns under 20 m2 are here)
                     one survey   the other year has no lidar there
  height_change_m    2025 minus 2020, corrected for point density (matched crowns)
  canopy_2025_pct    removed layer: % of the 2020 crown that still had canopy (2 m or taller) in 2025
  canopy_2020_pct    new layer: % of the 2025 crown that already had canopy in 2020
  suburb, district   ACTmapi divisions and districts, at the treetop. Suburb is empty outside the 121 suburbs.
  In the suburbs file only:
  origin             native, exotic or unclear. Native means native to Australia, as in the ACT tree register.
  origin_from        register     exactly one register tree is at the crown, and its name fits the seasons in the images
                     images, register name does not fit     the name says deciduous and the images say evergreen, or the reverse
                     images       no single register tree at the crown
  p_exotic           probability from the images that the tree is exotic (0-1). Unclear is 0.2 to 0.8.
  register_name      name in the ACT tree register
  species_guess, species_prob    the most likely species from the images and its probability (0-1). See the accuracy below.
For trees of at least 8 m with a canopy of at least 20 m2, filter on: "height_m" >= 8 AND "area_m2" >= 20

HOW THE CROWNS WERE MADE
  1. Canopy height models with 0.5 m cells from the ground (class 2) and vegetation (classes 3-5) points of each survey,
     with spikes, roof edges and wires filtered out.
  2. Treetops found in the 2015, 2020 and 2025 surveys, then linked between years, so a tree keeps one tree_id.
  3. Crowns grown from the same treetops in every year (watershed on the canopy height model).
  4. Trees that reach 3 m in either year are kept. Outlines are simplified by 0.5 m.
  5. Native or exotic, and the species guess (suburbs): a model trained on about 100,000 crowns with one register tree each, from
     monthly Sentinel-2 and PlanetScope images. A tree in both surveys has one label, from 2024-2025 images. A removed tree
     has its label from 2018-2019 Sentinel-2 images.
  Removed: at least 5 m tall and 20 m2 in 2020, with canopy on 25 % or less of the crown in 2025.
  New: 3-15 m tall and at least 20 m2 in 2025, with canopy on 25 % or less of the crown in 2020.

HOW ACCURATE ARE THEY
  - Removed crowns in the suburbs: in a quick visual check of 40 random crowns against ACTmapi photos from April 2020,
    November 2024 and December 2025, 37 were clearly gone and 3 were unclear.
  - New crowns in the suburbs are less reliable: of 60 random crowns, 40 were clearly new trees, 16 were unclear (mostly shrubs
    and hedges that were already there in 2020) and 4 were wrong (two roof edges, power wires and a shaded courtyard).
  - Native or exotic: 240 random crowns of 20 m2 or more were judged from aerial photos of November 2024 and August 2025 before
    they were compared with the labels. The origin could be told for 184. For these the label was right for 168 (91 %), unclear
    for 10 and wrong for 6. All 6 are exotic trees labelled native. Against the names in the register it is right for 82 %, and
    for 96 % of the names that fit the seasons.
  - Claude (an AI model) judged the photos for these three checks.
  - Only about half of the exotic evergreens in the register (pines, cedars, cypresses) are labelled exotic by the images.
  - Species: the guess is right for 42 % of crowns and the genus for 68 %. With species_prob of 0.7 or more (20 % of crowns),
    the species is right for 71 % and the genus for 84 %.
  - Compared with the ACT Government's mature trees of 2020 in the suburbs (312,255 crowns over 8 m and 100 m2): 80 % are one of
    our crowns with a similar outline, 20 % are in ours but split or drawn differently, and 345 trees are only in theirs. Of our
    220,381 crowns of that size, 5,253 (2 %) are only in ours. Our outlines are tighter (median 127 m2 against 162 m2).
  - On 3,955 building roofs the two surveys differ by 0.01 m (median), so the average growth is not a height offset.
  - On a woodland test tile, all 20 field-surveyed trees had their own crown, and 90 % of trees over 5 m had a crown in
    all three surveys (86 % across the ACT). Trees under 5 m are less reliable.
  - No crown outlines measured on the ground were available, so crown areas have not been validated. For one tree, a height
    change under about 1 m is within the measurement error.

KNOWN LIMITS
  - In dense forest a crown can be part of a tree or a few trees together, and the outlines there have not been checked.
  - 2020 was flown in autumn, 2025 in late summer. Deciduous trees that had dropped leaves can look smaller in 2020.
  - Outside the suburbs, most new crowns are in the Kowen pine plantations, and in Namadgi where canopy is regrowing
    after the early 2020 fire. That fire was before the 2020 lidar, so many removed crowns there are burnt trees that fell.
  - Pine harvest shows as removed crowns. A dead tree that is still standing is usually matched, and can be in the
    removed layer when it has lost most of its branches.
  - The tiles run slightly past the ACT border, where district is empty.
  - Some removed and new crowns are signs, lamp posts or cranes that the lidar classed as vegetation.
  - The counts are for looking at individual trees. For canopy cover, use a grid with the same cell size in both years.

MATURE TREES FILE
  mature_crownID     crownID in the ACT Government's mature tree dataset; the outline is theirs too
  state_2025         standing, mostly gone (canopy on 25-50 % of the outline) or gone (25 % or less)
  canopy_2025_pct    % of the outline with canopy of 2 m or taller in 2025
  height_2020_m, height_2025_m, height_change_m    highest vegetation return inside the outline
  our_tree_id, our_match     the crown of ours that fits best, and how it fits
  origin, p_exotic, register_name, species_guess, species_prob     from that crown, using the 2020 label

SUBURB TABLE
  Canopy of 3 m or taller, in % of the suburb. report_*: Table 3 of the ACT Government's 2025 report. lidar_1m_*, lidar_05m_*: our
  rerun with 1 m and 0.5 m cells. change_1m_then_05m_pct uses 1 m cells in 2020 and 0.5 m cells in 2025.

LICENCE
  The 2020 lidar is (c) Australian Capital Territory and Aerometrex Limited, CC BY 4.0. The terms for the 2025 lidar, and
  for these layers, are for the ACT Government to decide. Aerial photos in the app: ACT Government and Aerometrex, CC BY 4.0.
