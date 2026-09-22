# NORA — Session Memory

> **Read this file at the start of every Claude Code session.**
> The stop hook updates it automatically. Archive older entries to `memory/archive/`.

---

## Current Research State

```
Topic:           Tree species classifier from PlanetScope 8-band imagery, ACT (BRIEF.md)
Mode:            full-pipeline (AUTO_PROCEED=true, HUMAN_CHECKPOINT=false, difficulty=medium)
Stage:           PILOT (prompts/Claude_prompt_v1.docx) — 7-stage crown-level PlanetScope pilot. ALL 7 STAGES COMPLETE + finalisation. See output/pilot/PILOT_REPORT.md and output/pilot/INTERPRETATION.md
Target journal:  Remote Sensing of Environment
Run ID:          —
Last updated:    2026-09-18
Overall status:  in progress
```

---

## Pipeline Stage Status

*(Updated by orchestrator and stop hook after each completed stage)*

- [x] Stage 1: Literature Search (2026-09-17, output/LIT_REVIEW_REPORT.md, 66 papers)
- [ ] Stage 2: Synthesis
- [ ] Stage 3: Gap Analysis
- [x] Stage 4: Hypothesis Generation (2026-09-17, output/IDEA_REPORT.md; 12 ideas, 4 CPU pilots, 49 SU)
- [ ] Stage 5: Outline
- [ ] Stage 6: Section Writing
  - [ ] Abstract
  - [ ] Introduction
  - [ ] Literature Review
  - [ ] Methodology
  - [ ] Results
  - [ ] Discussion
  - [ ] Conclusion
- [ ] Stage 7: References

---

## Active Paper Draft

```
File:                    —
Sections completed:      0 / 7
Sections accepted:       —
Review round:            —
Review decision:         —
Final paper path:        —
```

---

## Section Quality Scores

*(Track iterative improvement — accept if score ≥ 7.5)*

| Section | Draft 1 | Draft 2 | Draft 3 | Final | Status |
|---------|---------|---------|---------|-------|--------|
| Abstract | — | — | — | — | pending |
| Introduction | — | — | — | — | pending |
| Literature Review | — | — | — | — | pending |
| Methodology | — | — | — | — | pending |
| Results | — | — | — | — | pending |
| Discussion | — | — | — | — | pending |
| Conclusion | — | — | — | — | pending |

---

## Token Usage (Last Run)

```
Input tokens:       —
Output tokens:      —
Cache read tokens:  —
Total tokens:       —
API calls:          —
Estimated cost:     —
Cache hit rate:     —
```

---

## Key Papers Retrieved


| # | Authors | Year | Title (short) | Venue | Method | Gap addressed |
|---|---------|------|--------------|-------|--------|--------------|
| 1 | Latil et al. | 2025 | Urban trees species classification S2 + PlanetScope SITS | JURSE | InceptionTime fusion, 0.69 OA 20 spp | Direct competitor (4-band, random split) |
| 2 | Bressant et al. | 2025 | Urban tree species benchmark dataset (Strasbourg) | Data in Brief | Dual-InceptionTime 0.727/0.656 | Open benchmark for comparison |
| 3 | Neyns et al. | 2024 | Fusion multi-temporal PS + VHR aerial, Brussels | UFUG | CNN intermediate fusion 0.88/0.84 | Fusion ceiling; aerial at inference |
| 4 | Thapa et al. | 2024 | Multi-temporal PS urban species, Chicago | UFUG | SVM 0.60 (18 spp)/0.71 genera | Inventory-scale PS precedent |
| 5 | Gašparović et al. | 2023 | Allergenic species Zagreb, 8-band PS | Forests | XGBoost 73.1% | Only 8-band urban study |
| 6 | Jiang et al. | 2025 | Multi-seasonal S2 + LiDAR urban species, Shanghai | Sci. Rep. | Hierarchical RF 63–77%; LiDAR +18.75 pp | LiDAR value, hierarchy |
| 7 | Kim et al. | 2025 | Leaf-on/off LiDAR + HSI city-scale | JAG | LGBM 90.6%, Hmax top | Structure importance |
| 8 | Alonzo et al. | 2014 | HSI + LiDAR crown-scale, 29 spp | RSE | CDA 83.4% | Classic urban fusion |
| 9 | Ishikawa et al.; Koukos et al. | 2025–26 | GFM embeddings vs spectral-temporal features | arXiv | AlphaEarth/TESSERA | FM baseline, label efficiency |
| 10 | Saha et al. | 2026 | Cross-scale representation gaps, tropical UAV | ML4RS ICLR | Teacher–student alignment | Distillation motivation |
| 11 | Mouret et al.; Weinstein et al. | 2024; 2023 | Imbalanced SITS DL; long-tailed hierarchical | arXiv; RSEC | macro-F1 0.80 vs 0.60; 14 spp >75% | Long-tail handling |
| 12 | Karasiak et al.; Gagnier | 2022; 2026 | Spatial CV inflation; urban transfer collapse | Mach. Learn.; MPJ | — | Evaluation rigour, train locally |
| 13 | Tu et al. | 2022 | SuperDove 8-band radiometric accuracy | JAG | — | Preprocessing/harmonisation |
| 14 | Youngentob et al. | 2011 | Eucalyptus subgenera imaging spectrometry | RSE | MESMA | Eucalypt difficulty |

---

## Identified Research Gaps

*(Updated by lit-review 2026-09-17; see output/LIT_REVIEW_REPORT.md)*

1. G4 (8.10) Eucalypt-dominated Southern-Hemisphere urban forest — no 3 m satellite species study in any Australian city; hierarchical leaf-habit→genus→species test.
2. G2 (7.85) LiDAR/VHR as training-time-only privileged information → PlanetScope-only student (cross-modal distillation); all prior fusion needs LiDAR/aerial at inference.
3. G3 (7.85) Inventory label noise + 3 m mixed-pixel ceiling quantified with LiDAR crown polygons; crown-size-stratified accuracy; noise-robust losses.
4. G1 (7.70) Full 8-band SuperDove multi-year dense series for urban species (prior work 4-band or few dates).
5. G5 (7.63) Spatially blocked evaluation, cross-year (2015/2020) label consistency, calibrated/conformal abstention.

---

## Hypotheses Evaluated

| # | Hypothesis (short) | Dataset | Model | Score | Decision |
|---|-------------------|---------|-------|-------|---------|
| A | Deliverable taxonomic level in eucalypt city (genus OA 0.69, species F1 0.24 blocked) | ACT crowns × PS 8-band 2020-22 | HistGB | novelty 8, pilot POSITIVE | RECOMMENDED (headline) |
| D | Avenue effect: random-split inflation +21–23 pp; LODO collapse | same | HistGB | novelty 6.5, pilot POSITIVE | RECOMMENDED (co-headline) |
| E | Temporal representation (16-day, per-year, 1D-CNN) under blocked eval | same | HistGB + DL | novelty 6, no pilot | METHOD COMPONENT |
| F | Mondrian conformal species→genus fallback | same | calibrated HistGB | novelty 6, no pilot | PRODUCT |
| C | Extraction geometry crown/interior/centroid | same | HistGB | pilot MIXED (1.9–2.7 pp) | SUPPLEMENTARY |
| B | LiDAR crown structure as privileged info (KD) | same + crown attrs | HistGB teacher | pilot NEGATIVE (+0.1 pp) | ELIMINATED |


---

## Issues Log

*(API limits, blockers, human review flags)*

- 2026-09-17: Idea-review gate E0 FAILED on v1 features (known-answer pairs 0.78–0.92 < 0.95; leaf-habit BA 0.74). Root cause: PlanetScope scenes misregistered 1–2 px per scene (0/9 scenes aligned). Fix: per-scene FFT co-registration + ring stats (extract_ps v2, ps_extract_v2/, ts2_*.npz). All v1 pilot numbers are provisional. See output/CONTRACT_VIOLATION.md.
- Human decisions pending: (1) Planet licensing for releasing per-crown reflectance series as an open benchmark; (2) confirm 1 KSU budget is still the cap (~65 SU spent by 21:30).

## Last Action

- 2026-09-17 21:30: novelty-check (combined 6.5/10) and idea-review (Minor Revision 7.2, package E0–E12 ≈ 225 SU) complete; gate E0 failed on v1 → v2 co-registered extraction launched (19 jobs); next: assemble --v2, re-run P5 gate + P4-2023 with TREESPEC_TS=ts2, then experiment-design-pipeline (running in parallel)

---

## Long-term Memory Highlights

*(Summarized from `.memory/long_term.json` — key facts worth surfacing)*

- —

---

## Patterns Learned

*(What has worked / not worked — update when something surprising happens)*

- —

---

## Successful Search Queries

*(Record high-yield queries for reuse)*

- arXiv (needs field prefixes; tool now has curl fallback for HTTP 406): `abs:"tree species" AND (abs:"foundation model" OR abs:embeddings OR abs:"self-supervised")`; `abs:"tree species" AND abs:classification AND abs:"time series" AND abs:satellite`
- Semantic Scholar: API rate-limited (429) from gadi without key — use Consensus MCP instead: "PlanetScope tree species classification"; "urban tree species classification satellite time series municipal tree inventory deep learning"; "individual tree species classification LiDAR multispectral fusion urban trees"

---


---

## Pilot (prompts/Claude_prompt_v1.docx) — state at 2026-09-18 16:25

The brief reframed the project: the objective is **not** accuracy maximisation but "which properties
of the spectral-temporal trajectory contain biological information, and whether persistent
within-species variation can be distinguished from sensor, spatial and environmental noise".

### Stage status

| stage | state | key output |
|---|---|---|
| 1 dataset / QC | **done** | `output/pilot/stage1/` — 4 figs, 6 tables, summary.json |
| 2 phenotype + ordination | **done** | `output/pilot/stage2/` — 6 figs, 189-feature interpretation table |
| 3 taxonomic information | **done** | `output/pilot/stage3/` — 5 figs, results.csv, separability.csv |
| 4 individual phenotype | **done** | `output/pilot/stage4/` — 2 figs, repeatability_by_signal.csv |
| 5 structural change | **done** (inconclusive) | `output/pilot/stage5/` |
| 6 extraction geometry | **done** | `output/pilot/stage6/` — geometry + repeatability tables, subset gpkg |
| 6b spatial jitter | **done** | `output/pilot/stage6_jitter/` |
| 7 preprocessing need | **done** | `output/pilot/stage7/summary.json` |

Every stage caches per-cell JSON and skips existing cells, so re-running any of them is cheap.
**Never clear the cells unless a model definition changed** (they are shared by stages 3, 6 and 7).

Regenerate the assembled outputs at any time with `bash jobs/finalise_pilot.sh`.

### Headline findings so far

1. **The leading ordination axis is not biology.** PC1 = 54.5% of variance, η² 0.065 with functional
   type; PC2 = 16.2%, η² 0.336. Crown size is essentially absent (η² 0.013).
2. **The separation lives in mid-winter.** Functional PCA puts the functional-type eigen-curve's
   strongest loading in **July** for NDRE/NDVI/GNDVI — deciduous exotics bare, eucalypts not.
3. **A persistent individual spectral phenotype exists and survives its controls.** Raw crown ICC
   ~0.69 is misleading because the background ring scores higher (0.84); `crown − ring` still gives
   ICC 0.56–0.84 with cross-year r 0.89–0.96, and fixed crown geometry predicts it at R² ≈ 0.00.
4. **Temporal order matters, increasingly with taxonomic difficulty.** Blocked Δ from annual-mean-only:
   native/exotic −0.046, functional type −0.059, Eucalyptus-only −0.081, genus −0.183, species −0.190.
   At genus and below almost all of it is ORDERING (shuffled ≈ annual mean). The CNN beats gradient
   boosting by +0.045 to +0.061 at genus/Eucalyptus/species and ties or loses at the coarse levels —
   its apparent coarse-level win under random CV was spatial leakage.
5. **Co-registration beyond what exists is not worth funding.** ±1 px moves each feature column by
   0.22 sd yet moves no conclusion; the reference footprint is not the best-scoring one.
6. **Stage 5 is inconclusive, not negative** — the response is noise-dominated (baseline R² −0.127
   while the same baseline predicts 2025 *height* at R² 0.892).
7. **The crown beats its background by +0.151 at genus but only +0.028 at native/exotic** — at the
   funders' priority level most of the skill is planting context, not canopy. The interior purity mask
   buys nothing at any level, and a single centre pixel costs only 0.002–0.011 vs the full polygon.
8. **ICC rises monotonically with background contamination** (centre 0.635 → core 0.650 → crown 0.692
   → edge 0.710 → ring 0.843), which is why stage 4's headline is crown−ring, not raw crown ICC.
9. **The binding constraint is the labels**, not compute or method: crown labels agree with the ACT
   register's own majority name for 97.5% of crowns, i.e. they derive from the planting register.

### Cost

Cost: ~215 SU of useful work (242.8 SU total including restarts). Stage 3 (101 SU) and stage 6 (83 SU)
are essentially the whole bill — both are per-cell model grids. Extraction and the composite store are
nearly free. Budget future work in units of "(level x CV scheme x model arm) fits", not data volume.

### New code this session

`src/treespec/`: `store.py` (per-year/per-geometry composite cache), `pilotlib.py`, `spectempfeat.py`,
`stage1_qc.py`, `stage1_fig.py`, `stage2_ordination.py`, `stage3_taxonomy.py`, `stage3_fig.py`,
`stage4_individual.py`, `stage5_structure.py`, `stage6_geometry.py`, `stage6_jitter.py`,
`stage7_preproc.py`, `chm2025.py`, `jitter_extract.py`, `pilot_trajectories.py`, `pilot_gis.py`,
`pilot_report.py`. Jobs: `jobs/submit_pilot.sh`, `jobs/run_conda.pbs`, `jobs/finalise_pilot.sh`.

### Gotchas worth not rediscovering

- Adding many columns to a large DataFrame one at a time fragments the block manager and dominated
  every stage's runtime. Both hot spots are now single `pd.concat` / block assignments.
- XGBoost is **not** class-balanced by default while HistGB (`class_weight="balanced"`) and the CNN
  (weighted loss) are. Stages 3, 6 and 7 all share `stage3_taxonomy.cv_oof`, so a change there
  invalidates all three caches.
- `jobs/run_conda.pbs` must not use `set -u` — the shelterbelts env's PDAL activate hook references
  an unbound variable.
- xgboost lives in `/scratch/xe2/cb8590/tree-species-full-nora/pylibs` (pip `--no-deps --target`) and
  reaches jobs via `PYEXTRA` in `jobs/run_py.pbs`; a plain `--target` install breaks sklearn's ABI.
