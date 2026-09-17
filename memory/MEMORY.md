# NORA — Session Memory

> **Read this file at the start of every Claude Code session.**
> The stop hook updates it automatically. Archive older entries to `memory/archive/`.

---

## Current Research State

```
Topic:           Tree species classifier from PlanetScope 8-band imagery, ACT (BRIEF.md)
Mode:            full-pipeline (AUTO_PROCEED=true, HUMAN_CHECKPOINT=false, difficulty=hard)
Stage:           Stage 1 idea-discovery — lit-review, generate-idea (5 pilots), novelty-check, idea-review DONE; v2 co-registered extraction running; experiment-design-pipeline next
Target journal:  Remote Sensing of Environment
Run ID:          —
Last updated:    2026-09-17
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

