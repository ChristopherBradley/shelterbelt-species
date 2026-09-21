# Pre-registration — LiDAR structural change 2020 → 2025 (Stage A)

**Frozen 2026-09-21, before any Δ was computed.** Written under `prompts/prompt3.md` §4 A0.
Amendments go in a dated appendix at the end; nothing above the appendix is edited.

Every threshold below was chosen from **covariate distributions only** — crown geometry,
isolation, label-QA fields — with no outcome inspected. This document exists because the
pilot once chose a scope of genera *because they classified well*, which made the reported
accuracy optimistic (`output/PROJ_NOTES.md`, 2026-09-18 "performance_scope ... SELECTED ON
OUTCOME so optimistic").

---

## 1. Unit of analysis

The **individual crown**, using the fixed ACTGOV 2020 single-species polygon
(`singles_2020_attrs.csv`, 118,375 crowns) for **both** epochs. Crowns are not
re-segmented from the 2025 cloud: independent segmentation would let delineation
differences masquerade as structural change.

## 2. Panels

Results are reported for both panels, always side by side, so the cost of filtering is visible.

**Panel F (full):** all 118,375 labelled crowns.

**Panel C (core):** crowns satisfying all of —

| Criterion | Threshold | Rationale / distribution |
|---|---|---|
| `n_sp == 1` | exact | true by construction for this layer |
| `agree == True` | exact | crown label agrees with the register majority |
| `n_stem == 1` | exact | 49.2% of crowns; multi-stem crowns confound apex attribution |
| `area_m2 >= 150` | m² | p25 = 130, p50 = 167; 150 sits below the median, keeps small crowns out without gutting n |
| `knn_d_med >= 36` | m | p25 = 35.7; the isolated three quarters, so a neighbour's canopy is less likely to intrude |
| returns > 2 m, each epoch | `>= 500` | provisional; confirmed against realised density in A2 |
| tile-edge distance | `>= 10 m` | avoids truncated crowns at tile boundaries |
| polygon overlap | none | crowns overlapping another crown polygon are excluded |

`tier` is carried as a **covariate, never a filter**. The pilot showed tier-C crowns are
spectrally *cleaner* than tier A because they sit among conspecifics (seasonal-contrast
AUC A 0.740 < B 0.877 < C 0.915), so filtering on tier would remove the easiest crowns
for the wrong reason.

## 3. Primary and secondary metrics

**Primary:** Δp95 of normalised height within the crown polygon, 2025 − 2020, on
density-matched clouds.

**Secondary:** Δ of p50, p99, mean, crown volume, canopy cover, gap fraction, rumple,
crown depth. Canopy-density metrics are declared **phenology-sensitive** in advance (§5).

## 4. Error budget and the gate (A3)

Apparent Δ is measured on surfaces that cannot have changed — buildings (class 6) and
pavement/ground — within the same tiles, after identical processing.

Let `bias` = median apparent Δ and `sigma` = 1.4826 × MAD of apparent Δ on stable surfaces.

| Outcome | Rule | Consequence |
|---|---|---|
| **Pass** | \|bias\| < 0.15 m and sigma < 0.25 m | proceed to A4 as planned |
| **Qualified** | \|bias\| < 0.40 m and sigma < 0.50 m | proceed, but every growth statement carries the noise floor, and thresholds in §6 rescale per the rule below |
| **Fail** | sigma >= 0.50 m | **stop**. Write `output/CONTRACT_VIOLATION.md`, report to John, do not interpret growth |

If bias has spatial structure (differs between tiles or districts by more than sigma), it
is removed per-tile before A4 and that correction is reported as applied.

## 5. Declared confound — flight phenology

Confirmed from GPS time in tile headers: **2020 flown 13 Apr – 6 May (DOY 104–127,
mid-autumn); 2025 flown 17–21 Feb (DOY 48–52, late summer).** Deciduous crowns are
partly defoliated in 2020 and fully leafed in 2025; evergreens are unaffected.

**Pre-registered prediction:** apparent structural gain in deciduous species scales with
how far each species' leaf-drop date precedes the 2020 flight window. Tested by
regressing per-species mean Δ against (flight midpoint DOY 115 − species leaf-drop DOY)
from `output/figures/fig06_oak_leafdrop_per_tree.csv`, with evergreens as the internal
control group.

- Prediction **confirmed** → the artefact is quantified and bounded; deciduous growth
  estimates are reported as bias-corrected or withheld.
- Prediction **not confirmed** → the confound is smaller than feared; reported as such,
  and apex metrics are treated as usable across leaf habits.

Either way this is reported. It is not a reason to drop deciduous species silently.

## 6. Classification thresholds

Fixed values, each rescaled to `max(value, 3 * sigma)` using sigma from A3, so a noisy
error budget cannot manufacture detections:

| Class | Rule |
|---|---|
| **Removal candidate** | Δp95 ≤ −3.0 m **and** 2025 p95 < 3.0 m |
| **Decline / dieback candidate** | Δp95 ≤ −1.5 m without meeting the removal rule |
| **Implausible growth (error candidate)** | Δp95 ≥ +5.0 m (> 1 m/yr apex growth on an already-mature crown) |
| **Stable** | everything else |

All four classes are adjudicated against 75 mm RGB/CIR imagery on a stratified sample
(A5). Removal candidates are additionally checked against `ACTGOV_Tree_Assets` if an
asset status or removal field exists.

## 7. What would falsify the exercise

- Stable-surface sigma ≥ 0.50 m → the instrument cannot see five-year growth here (gate).
- Growth distribution centred at zero within the noise floor for *evergreens* → no
  detectable growth signal, and the study becomes a removal/attrition product only.
- Removal candidates that the 75 mm imagery shows are standing, healthy trees → the
  Δ pipeline has a crown-attribution fault, not a biological result.

## 8. Analyses NOT permitted at this stage

No spectral data, no classifier, no drought analysis. Stage A is structural only, so the
growth signal is characterised on its own terms before it meets anything else.
Native/exotic is not a target anywhere in this project (`prompts/prompt3.md` §0).

---

## Appendix — amendments

*(none)*

### Amendment 1 — 2026-09-21, before any Δ was computed

**What changed.** §5's graded phenology test regresses per-species mean Δ against each
species' leaf-drop lead, taking leaf-drop dates from `output/figures/
fig06_oak_leafdrop_per_tree.csv`. That table covers *Quercus* only. When the Stage A2
crown table was assembled it became clear that the core panel contains just **three**
deciduous species with n ≥ 20 that have a leaf-drop date (*Q. palustris* 120,
*Q. borealis* 100, *Q. robur* 63; the full panel adds *Q. bicolor* for four). A
regression on four species means has two residual degrees of freedom and cannot detect
the artefact unless it is very large — the test as frozen is underpowered by
construction, not by accident of the data.

**The amendment.** The leaf-drop covariate is extended to the other deciduous genera in
the register — *Fraxinus, Ulmus, Populus, Platanus, Liquidambar, Pyrus, Gleditsia,
Prunus, Pistacia, Celtis, Zelkova, Styphnolobium, Acer, Crataegus, Robinia, Malus,
Castanea* — using `treespec.leafdrop_repeatability` unchanged, with the same NDVI
half-decline definition, the same `--min-obs 20`, and the same years. This is the same
measurement applied to more taxa. **No threshold, filter, panel definition, metric or
decision gate in this document is altered**, and nothing was chosen after inspecting a Δ.

**Why this is not outcome-driven.** The power problem was diagnosed from species *counts*
in the panel, before any Δ statistic was computed or examined. The project's own earlier
note reached the same conclusion independently from the latitude analysis: "the binding
constraint is SPECIES COUNT, so the next test is all 43 species (`--genus` flag), not
more oaks" (`output/PROJ_NOTES.md`, 2026-09-21 16:40).

**Reporting.** Three results are reported side by side, and the first is primary:

1. **Deciduous versus evergreen**, the two-group contrast. Well powered (31,698 vs
   82,648 crowns before panel filters) and independent of any leaf-drop estimate.
2. **The graded regression on the extended species set**, which is the §5 test with a
   larger covariate table. Reported with its species count and minimum detectable |r|.
3. **The graded regression restricted to the original four oak species**, so the
   pre-registered analysis is reported exactly as frozen alongside the amended one and a
   reader can see whether extending the covariate changed the conclusion.

**Approved by** John Burley, 2026-09-21, in session; the alternatives offered were to
report the underpowered test as frozen, or to drop the graded test and keep only the
two-group contrast.
