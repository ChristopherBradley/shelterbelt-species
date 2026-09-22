"""Consolidate output/experiment/steps/step*.json into output/reports/STEPS_RESULTS.md.

Reads whatever steps have completed, so it can be run mid-sequence. Every table states the CV scheme,
because the scheme matters more than any modelling choice in this project.
"""
import json
import os
import glob

STEP_DIR = "output/experiment/steps"
OUT = "output/reports/STEPS_RESULTS.md"
FIG = "output/figures/steps"
LEVELS = ("native_exotic", "leaf_habit", "genus")


def m(d, *keys, fmt="{:.3f}"):
    for k in keys:
        if d is None:
            return "—"
        d = d.get(k) if isinstance(d, dict) else None
    return fmt.format(d) if isinstance(d, (int, float)) else "—"


def load(tag):
    p = os.path.join(STEP_DIR, f"{tag}.json")
    if os.path.exists(p):
        return json.load(open(p))
    p2 = p + ".partial.json"
    return json.load(open(p2)) if os.path.exists(p2) else None


def sec_step1(d, L, title, baseline=None):
    if not d:
        return
    L += [f"\n## {title}", "", f"{d.get('n', 0):,} crowns · {d.get('n_features','?')} features"
          + (f" · {d['note']}" if d.get("note") else ""), "",
          "Balanced accuracy. `xy only` is the coordinates-only control — where it approaches the",
          "PlanetScope column, location rather than canopy is doing the work.", "",
          "| level | scheme | PlanetScope | xy only | majority OA |", "|---|---|---|---|---|"]
    for lvl in LEVELS:
        lv = d.get("levels", {}).get(lvl)
        if not lv:
            continue
        for sch in ("random", "block1km", "street", "lodo"):
            ps = lv["cv"].get(f"{sch}|planetscope")
            xy = lv["cv"].get(f"{sch}|xy_only")
            if not ps:
                continue
            L.append(f"| {lvl} | {sch} | **{ps['balanced_acc']:.3f}** | {m(xy,'balanced_acc')} | "
                     f"{lv['majority_oa']:.3f} |")
    if baseline:
        L += ["", "Change against the aggregated 43-class model (block1km balanced accuracy):", "",
              "| level | aggregated | this step | change |", "|---|---|---|---|"]
        for lvl in LEVELS:
            lv = d.get("levels", {}).get(lvl)
            if not lv or not lv["cv"].get("block1km|planetscope"):
                continue
            new = lv["cv"]["block1km|planetscope"]["balanced_acc"]
            old = baseline.get(lvl)
            if old:
                L.append(f"| {lvl} | {old:.3f} | {new:.3f} | {new-old:+.3f} |")


def build():
    L = ["# Steps 1–6 — results", "",
         "Improvements to discrimination accuracy, following the ranked next steps in",
         "`METHODS_AND_FINDINGS.md`. Each step was run so its contribution is separately measurable.",
         "All runs: co-registered (ts2) PlanetScope, 2023, four ACT districts.", ""]

    AGG = {"native_exotic": 0.730, "leaf_habit": 0.630, "genus": 0.278}   # aggregated 43-class model
    sec_step1(load("step1"), L, "Step 1 — train directly at each deliverable level", baseline=AGG)

    d = load("step2")
    if d:
        L += ["\n## Step 2 — scope the genus product, and the Casuarina binary", "",
              "| scope | genera | block1km BA | LODO BA | macro-F1 (block1km) | selected on outcome |",
              "|---|---|---|---|---|---|"]
        for k, v in d.get("scopes", {}).items():
            L.append(f"| {k} | {len(v['genera'])} | {m(v['cv'].get('block1km'),'balanced_acc')} | "
                     f"{m(v['cv'].get('lodo'),'balanced_acc')} | {m(v['cv'].get('block1km'),'macro_f1')} | "
                     f"{'yes — optimistic' if v.get('selected_on_outcome') else 'no'} |")
        if d.get("casuarina_binary"):
            L += ["", "Casuarina vs Eucalyptus, dedicated binary (the largest single leak in the genus matrix):", "",
                  "| scheme | OA | balanced accuracy |", "|---|---|---|"]
            for k, v in d["casuarina_binary"].items():
                if v:
                    L.append(f"| {k} | {v['oa']:.3f} | {v['balanced_acc']:.3f} |")

    d3 = load("step3")
    sec_step1(d3, L, "Step 3 — add phenology features (seasonal contrast + annual harmonics)")
    if d3 and d3.get("phenology_only"):
        L += ["", f"Phenology block alone ({len(d3.get('phenology_features',[]))} features, block1km):", "",
              "| level | OA | balanced accuracy |", "|---|---|---|"]
        for k, v in d3["phenology_only"].items():
            if v:
                L.append(f"| {k} | {v['oa']:.3f} | {v['balanced_acc']:.3f} |")

    d = load("step4")
    if d:
        L += ["\n## Step 4 — geography-aware evaluation", "",
              f"`lodo_fair` scores a class in a district fold only when at least {d.get('fair_min_train','?')} of its",
              "training crowns lie outside that district. Plain LODO grades genera that live in one",
              "district on the district holding nearly all of them, which measures planting history.", "",
              "| level | LODO BA | LODO-fair BA | crowns scored (fair / plain) |", "|---|---|---|---|"]
        for lvl in LEVELS:
            lv = d.get("levels", {}).get(lvl, {})
            a, b = lv.get("lodo"), lv.get("lodo_fair")
            if a:
                L.append(f"| {lvl} | {a['balanced_acc']:.3f} | {m(b,'balanced_acc')} | "
                         f"{b['n_scored'] if b else '—'} / {a['n_scored']} |")

    d = load("step5")
    if d:
        L += ["\n## Step 5 — re-derive leaf habit from measured phenology", "",
              f"Species whose measured summer−winter NDVI contrast contradicts their assumed habit "
              f"(evergreen/conifer 90th percentile = {d.get('evergreen_90th_pct_contrast', float('nan')):+.3f}):",
              "", "`" + ", ".join(d.get("reclassified") or ["none found"]) + "`", "",
              "| habit mapping | scheme | OA | balanced accuracy | macro-F1 |", "|---|---|---|---|---|"]
        for name, v in d.get("levels", {}).items():
            for sch, r in v.get("cv", {}).items():
                if r:
                    L.append(f"| {name} | {sch} | {r['oa']:.3f} | {r['balanced_acc']:.3f} | {r['macro_f1']:.3f} |")

    d = load("step6")
    if d:
        L += ["\n## Step 6 — tuning and alternative classifiers", ""]
        b = d.get("best")
        if b:
            L += [f"Best of {len(d.get('search', [])) - 1} random configurations, searched on a "
                  f"{d.get('search_n','?')}-crown subsample at k=3:", "",
                  f"`{b['params']}`", "",
                  f"search macro-F1 {b['macro_f1']:.4f} vs default {b['macro_f1']-b['gain_vs_default']:.4f} "
                  f"(**{b['gain_vs_default']:+.4f}**)", ""]
        if d.get("alternatives"):
            L += ["| classifier | genus macro-F1 (search set) |", "|---|---|"]
            for k, v in d["alternatives"].items():
                L.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | — |")
        if d.get("final"):
            L += ["", "Tuned model on the full set:", "",
                  "| level | scheme | OA | balanced accuracy | macro-F1 |", "|---|---|---|---|---|"]
            for lvl, v in d["final"].items():
                for sch, r in v.items():
                    if r:
                        L.append(f"| {lvl} | {sch} | {r['oa']:.3f} | {r['balanced_acc']:.3f} | {r['macro_f1']:.3f} |")
        if d.get("multi_year"):
            L += ["", f"**Multi-year:** {d['multi_year']}"]

    figs = sorted(glob.glob(os.path.join(FIG, "*.png")))
    L += ["\n## Figures", "", f"{len(figs)} figures in `{FIG}/` — per step, a confusion matrix per level",
          "and CV scheme, and the monthly NDVI trajectory per class (`*_spectra_*.png`).", ""]
    for f in figs:
        L.append(f"- `{os.path.basename(f)}`")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT} ({len(L)} lines, {len(figs)} figures)")


if __name__ == "__main__":
    build()
