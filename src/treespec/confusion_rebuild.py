"""Rebuild output/confusion/ so it shows the DELIVERABLE model at each level, not the aggregate.

The matrices in output/confusion/ were originally all derived from one 43-class species model, with
genus / leaf habit / native-exotic obtained by summing species probabilities. Step 1 showed that
training directly at each level is much better (+8.9 to +13.0 pp balanced accuracy), so those
aggregated matrices are now superseded and would mislead anyone who opened the folder.

This moves the superseded files to output/confusion/superseded_aggregated/ (kept, because the
aggregated-vs-direct comparison is itself a result) and rebuilds the three coarse levels from the
step-1 out-of-fold predictions - for all FOUR cv schemes, including the two step 1 did not plot.

Species matrices are left in place: at species level the 43-class model IS the direct model.
"""
import os
import shutil

import numpy as np
import pandas as pd

from treespec import paths
from treespec.confusion import plot_cm, SCHEME_NOTE

OUT = "output/confusion"
OLD = os.path.join(OUT, "superseded_aggregated")
LEVELS = ("native_exotic", "leaf_habit", "genus")
SCHEMES = ("random", "block1km", "street", "lodo")


def log(*a):
    print(*a, flush=True)


def move_superseded():
    os.makedirs(OLD, exist_ok=True)
    moved = 0
    for lvl in LEVELS:
        for sch in ("random", "block1km", "lodo"):        # what the aggregated run produced
            for ext in ("png", "csv"):
                src = os.path.join(OUT, f"cm_{lvl}_{sch}.{ext}")
                if os.path.exists(src):
                    shutil.move(src, os.path.join(OLD, f"cm_{lvl}_{sch}_AGGREGATED.{ext}"))
                    moved += 1
    with open(os.path.join(OLD, "README.md"), "w") as fh:
        fh.write(
            "# Superseded — aggregated 43-class model\n\n"
            "These genus / leaf-habit / native-exotic matrices were produced by summing the 43-class\n"
            "species model's probabilities into coarser bins. Step 1 replaced that with a model trained\n"
            "directly at each level, which is substantially better:\n\n"
            "| level | aggregated | direct | change |\n|---|---|---|---|\n"
            "| native / exotic | 0.730 | 0.819 | +0.089 |\n"
            "| leaf habit | 0.630 | 0.755 | +0.125 |\n"
            "| genus | 0.278 | 0.408 | +0.130 |\n\n"
            "Balanced accuracy, 1 km blocked CV. They are kept because the aggregated-vs-direct gap is\n"
            "itself a finding, not because they describe a deliverable product.\n\n"
            "**The current matrices are in the parent folder.**\n")
    log(f"moved {moved} superseded files -> {OLD}/")


def _best_source(lvl, sch):
    """Prefer the tuned model (step 6) where it exists, else the step-1 direct model.

    Step 6 only ran block1km and lodo, so random and street still come from step 1. The provenance
    is recorded per file rather than assumed, because the two differ by up to +0.018.
    """
    for step, note in (("step6", "tuned (step 6)"), ("step1", "direct, default hyperparameters (step 1)")):
        f = os.path.join(paths.FEATURES_DIR, f"oof_{step}_{lvl}_{sch}.npz")
        if os.path.exists(f):
            return f, note
    return None, None


def build_direct():
    built = []
    for lvl in LEVELS:
        for sch in SCHEMES:
            f, prov = _best_source(lvl, sch)
            if f is None:
                log(f"  missing oof for {lvl}/{sch}, skipped")
                continue
            d = np.load(f, allow_pickle=True)
            y, P, classes, scored = d["y"], d["P"], d["classes"].astype(str), d["scored"]
            n = len(classes)
            yt, yp = y[scored], P[scored].argmax(1)
            cm = np.zeros((n, n), np.int64)
            np.add.at(cm, (yt, yp), 1)
            rec = np.divide(np.diag(cm), cm.sum(1), out=np.zeros(n), where=cm.sum(1) > 0)
            oa = float(np.trace(cm) / cm.sum())
            ba = float(rec[cm.sum(1) > 0].mean())
            pd.DataFrame(cm, index=classes, columns=classes).to_csv(
                os.path.join(OUT, f"cm_{lvl}_{sch}.csv"))
            plot_cm(cm, classes,
                    f"{lvl.replace('_',' ')} — direct model — {sch}",
                    f"co-registered PlanetScope, 2023, four ACT districts, {int(cm.sum()):,} crowns\n"
                    f"OA {oa:.3f}   balanced accuracy {ba:.3f}\n"
                    f"trained directly at this level (step 1) — {SCHEME_NOTE.get(sch, sch)}",
                    os.path.join(OUT, f"cm_{lvl}_{sch}.png"))
            built.append((lvl, sch, round(oa, 3), round(ba, 3), prov))
            log(f"  {lvl:14s} {sch:9s} OA {oa:.3f} BA {ba:.3f}   [{prov}]")
    return built


CONTRASTS = ("oak_vs_eucalypt", "deciduous_vs_evergreen")


def build_contrasts():
    """Replace the aggregation-derived contrast matrices with the step-7 dedicated binaries."""
    old_dir = os.path.join(OLD, "contrasts_from_species_model")
    os.makedirs(old_dir, exist_ok=True)
    moved = 0
    for name in CONTRASTS:
        for flav in ("forced", "unrestricted"):
            for sch in ("random", "block1km", "lodo"):
                for ext in ("png", "csv"):
                    src = os.path.join(OUT, f"cm_{name}_{flav}_{sch}.{ext}")
                    if os.path.exists(src):
                        shutil.move(src, os.path.join(old_dir, os.path.basename(src)))
                        moved += 1
    with open(os.path.join(old_dir, "README.md"), "w") as fh:
        fh.write(
            "# Superseded \u2014 two-group contrasts from the 43-class species model\n\n"
            "`forced` restricted that model's probabilities to two groups; `unrestricted` let it\n"
            "answer freely. Step 7 trained a model directly on each contrast, which is far better,\n"
            "most of all under district transfer:\n\n"
            "| contrast | scheme | derived | dedicated |\n|---|---|---|---|\n"
            "| oak vs eucalypt | block1km | 0.786 | 0.905 |\n"
            "| oak vs eucalypt | LODO | 0.598 | 0.859 |\n"
            "| deciduous vs evergreen | block1km | 0.737 | 0.820 |\n"
            "| deciduous vs evergreen | LODO | 0.687 | 0.799 |\n\n"
            "Balanced accuracy. The oak collapse under LODO reported from the derived version\n"
            "(oak recall 0.355) was largely an artefact of asking a 43-class model a two-class\n"
            "question: the dedicated binary gives oak recall 0.752.\n")
    log(f"moved {moved} aggregation-derived contrast files -> {old_dir}/")

    built = []
    for name in CONTRASTS:
        for sch in SCHEMES:
            f = os.path.join(paths.FEATURES_DIR, f"oof_step7_{name}_{sch}.npz")
            if not os.path.exists(f):
                continue
            d = np.load(f, allow_pickle=True)
            y, P, classes, scored = d["y"], d["P"], d["classes"].astype(str), d["scored"]
            n = len(classes)
            cm = np.zeros((n, n), np.int64)
            np.add.at(cm, (y[scored], P[scored].argmax(1)), 1)
            rec = np.divide(np.diag(cm), cm.sum(1), out=np.zeros(n), where=cm.sum(1) > 0)
            oa = float(np.trace(cm) / cm.sum()); ba = float(rec[cm.sum(1) > 0].mean())
            pd.DataFrame(cm, index=classes, columns=classes).to_csv(
                os.path.join(OUT, f"cm_{name}_{sch}.csv"))
            plot_cm(cm, classes,
                    f"{name.replace('_',' ')} \u2014 dedicated binary \u2014 {sch}",
                    f"co-registered PlanetScope, 2023, four ACT districts, {int(cm.sum()):,} crowns\n"
                    f"OA {oa:.3f}   balanced accuracy {ba:.3f}\n"
                    f"trained directly on this contrast (step 7) \u2014 {SCHEME_NOTE.get(sch, sch)}",
                    os.path.join(OUT, f"cm_{name}_{sch}.png"))
            built.append((name, sch, round(oa, 3), round(ba, 3), "dedicated binary (step 7)"))
            log(f"  {name:24s} {sch:9s} OA {oa:.3f} BA {ba:.3f}")
    return built


def main():
    move_superseded()
    built = build_direct()
    built += build_contrasts()
    note = [
        "", "---", "",
        "## Provenance of the matrices in this folder", "",
        "| file group | model | status |", "|---|---|---|",
        "| `cm_native_exotic_*`, `cm_leaf_habit_*`, `cm_genus_*` | trained **directly** at that level (step 1) | current |",
        "| `cm_species_*` | the 43-class model | current (it *is* the direct model at species level) |",
        "| `cm_oak_vs_eucalypt_*`, `cm_deciduous_vs_evergreen_*` | trained **directly** on the contrast (step 7) | current |",
        "| `superseded_aggregated/` | 43-class probabilities summed into coarse bins | superseded by step 1 |",
        "",
        "Direct-model scores now in this folder:", "",
        "| level | scheme | OA | balanced accuracy | model |", "|---|---|---|---|---|",
    ]
    for lvl, sch, oa, ba, prov in built:
        note.append(f"| {lvl} | {sch} | {oa} | {ba} | {prov} |")
    with open(os.path.join(OUT, "SUMMARY.md"), "a") as fh:
        fh.write("\n".join(note) + "\n")
    log(f"\nrebuilt {len(built)} direct matrices in {OUT}/")


if __name__ == "__main__":
    main()
