# Final Proposal — multi-source open-label genus mapping for farm woody vegetation

**Status**: READY (direction set by the user in `RESEARCH_PLAN.md`; prior result in `output/experiment/EXPERIMENT_RESULT.md`)

## Problem Anchor
- **Bottom-line problem**: assign a species group (pine / eucalypt / other) to every woody patch in the national
  shelterbelt product, using only open data, and report honest accuracy with confusion matrices and QGIS products.
- **Must-solve bottleneck**: no genus labels exist for Australian farm woody vegetation.
- **Non-goals**: field campaigns; commercial imagery; exceeding 2 KSU; individual-species taxonomy.
- **Success condition**: a model whose accuracy is credible on independent photo-interpreted data, and a labelled
  layer for every patch over a large area.

## Method thesis
Join heterogeneous open label sources to the existing patch objects, *measure* each source's reliability by
photo-interpretation, repair the weakest source with a mechanistically-motivated filter, then train one tabular
model at natural prevalence on Sentinel-2 seasonal features and deliver it with conformal abstention.

- **Dominant contribution**: the label engine and its measured reliability, which is what makes the map trustworthy.
- **Supporting contribution**: the genus layer itself.
- **Explicit non-contributions**: no new architecture; no foundation-model claim; no width-threshold claim.

## Core mechanism
Per-patch zonal statistics of 2024 monthly Sentinel-2 composites (10 NBART bands + 7 indices + seasonal aggregates)
plus patch geometry → XGBoost (3 classes) weighted by per-source label confidence, no class balancing, the dominant
weak source capped → Mondrian split conformal at 0.90 → `pine | eucalypt | other_exotic | other-unknown`.

## Claims
See `output/EXPERIMENT_PLAN.md` C1 and C2, with their decisive metrics and gates.
