"""What did the WODN backfill actually change? A before/after diff, not an assertion.

WHY THIS EXISTS. The re-run overwrites every result in place, so without a snapshot the effect
of the backfill could only be described from memory. `pre_backfill_snapshot/` holds the state
computed on the 54%-retention sample; this module diffs the current outputs against it and
writes the comparison as a report.

WHAT TO LOOK AT, in order of what it decides:

  1. THE GATE. Retention was 63.7% core / 54.1% full against an 80% pre-registration gate, and
     every primary test carried `sample_defensible = no`. If the backfill crosses the gate,
     those flags clear and the results become defensible for the first time. This is the single
     number that changes the status of everything else.

  2. THE DURATION BOUND. The pre-registered null was real but loose: +3.5 kg per SD of leaf-on
     length, CI (-12.5, +19.6), which does not exclude an effect as large as the intensity one.
     Roughly doubling the sample should tighten it. If it does, the null becomes publishable on
     its own terms; if it does not, that is informative too.

  3. H2 SPECIES COUNT. Six species cleared n >= 300 before. The within-species arm is where the
     replication actually is, so going to nine matters more than any single p-value.

  4. THE NDRE TRAIT EFFECT. The backfilled crowns are a HELD-OUT CONFIRMATION SAMPLE for it --
     they took no part in the exploratory finding. If the effect holds on roughly double the
     data it can be promoted honestly; if it collapses, it was an artefact of which crowns
     happened to survive the imagery gap.

  5. H1 / H3. Expected to stay indeterminate. The ceiling is the number of species, which more
     imagery does not raise. A change here would be surprising and should be distrusted before
     it is believed.

A caution the report repeats: the loss being repaired was NON-RANDOM by species, so a shift in
any species-level result may reflect the composition change rather than a better estimate of
the same quantity.

Usage: python -m treespec.compare_backfill [--snapshot DIR] [--out DIR]
"""
import argparse
import json
import os
import numpy as np
import pandas as pd

OUT = "output/growth_phenology"
SNAP = "output/growth_phenology/pre_backfill_snapshot"
REPORT = "output/growth_phenology/BACKFILL_COMPARISON.md"


def _load(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p)) if name.endswith(".json") else pd.read_csv(p)


def arrow(old, new, better="up", pct=False):
    """Signed change with a direction marker, or '—' when either side is missing."""
    if old is None or new is None or (isinstance(old, float) and not np.isfinite(old)) \
       or (isinstance(new, float) and not np.isfinite(new)):
        return "—"
    d = new - old
    if abs(d) < 1e-12:
        return "unchanged"
    up = d > 0
    good = (up and better == "up") or (not up and better == "down")
    mark = "▲" if up else "▼"
    fmt = f"{d:+.1%}" if pct else f"{d:+.4g}"
    return f"{mark} {fmt}" + ("" if better == "none" else ("" if good else "  ⚠"))


def gate_section(snap, cur):
    L = ["## 1. The retention gate — the number that changes everything else\n"]
    so, cu = _load(snap, "validation.json"), _load(cur, "validation.json")
    if not (so and cu):
        L.append("_validation.json missing on one side._\n")
        return L, None
    rows = []
    for k, lab in (("gate_stage7", "Stage 7 gate"),):
        rows.append((lab, so.get(k), cu.get(k), ""))
    for side, d in (("before", so), ("after", cu)):
        pass
    v5o, v5c = so.get("V5", {}), cu.get("V5", {})
    co, cc = v5o.get("core_convergence_2021_2023"), v5c.get("core_convergence_2021_2023")
    L.append("| | before | after | change |")
    L.append("|---|---|---|---|")
    L.append(f"| Stage 7 gate | `{so.get('gate_stage7')}` | `{cu.get('gate_stage7')}` | |")
    if co is not None and cc is not None:
        L.append(f"| Core convergence 2021–2023 | {co:.1%} | {cc:.1%} | {arrow(co, cc, 'up', pct=True)} |")
    L.append("")
    crossed = bool(cu.get("gate_stage7")) and not bool(so.get("gate_stage7"))
    if crossed:
        L.append("**The gate is now met.** Every `sample_defensible = no` flag carried by the "
                 "pre-registered tests clears, and the results are defensible for the first "
                 "time. Amendment 3's flagging condition is discharged.\n")
    elif not cu.get("gate_stage7"):
        L.append("**The gate is still not met.** Every result below remains flagged, and "
                 "Amendment 3's condition still applies — the flags stay on every table row, "
                 "figure subtitle and quoted estimate.\n")
    return L, crossed


def primaries_section(snap, cur):
    L = ["## 2. The eight pre-registered primary tests\n"]
    a, b = _load(snap, "hypothesis_tests.csv"), _load(cur, "hypothesis_tests.csv")
    if a is None or b is None:
        return L + ["_hypothesis_tests.csv missing on one side._\n"]
    key = ["hypothesis", "panel"]
    A = a[a.claim == "primary"].set_index(key)
    B = b[b.claim == "primary"].set_index(key)
    L.append("| H | panel | n before → after | estimate before → after | p before → after | defensible |")
    L.append("|---|---|---|---|---|---|")
    for idx in B.index:
        if idx not in A.index:
            continue
        ra, rb = A.loc[idx], B.loc[idx]
        pa = "—" if not np.isfinite(ra.get("p", np.nan)) else f"{ra['p']:.3f}"
        pb = "—" if not np.isfinite(rb.get("p", np.nan)) else f"{rb['p']:.3f}"
        flip = ""
        if np.isfinite(ra.get("p", np.nan)) and np.isfinite(rb.get("p", np.nan)):
            if (ra["p"] >= 0.05) and (rb["p"] < 0.05):
                flip = " **← now significant**"
            elif (ra["p"] < 0.05) and (rb["p"] >= 0.05):
                flip = " **← no longer significant**"
        # A primary that fitted before and not after (or vice versa) has n / estimate = NaN on
        # that side. Print a dash rather than crash: the missing fit is itself worth seeing.
        n_ = lambda v: f"{int(v):,}" if np.isfinite(v) else "—"
        e_ = lambda v: f"{v:+.4g}" if np.isfinite(v) else "—"
        L.append(f"| {idx[0]} | {idx[1]} | {n_(ra['n'])} → {n_(rb['n'])} | "
                 f"{e_(ra['estimate'])} → {e_(rb['estimate'])} | {pa} → {pb}{flip} | "
                 f"{ra.get('sample_defensible')} → {rb.get('sample_defensible')} |")
    L.append("")
    nsig = sum(1 for idx in B.index if idx in A.index
               and np.isfinite(B.loc[idx].get("p", np.nan)) and B.loc[idx]["p"] < 0.05)
    L.append(f"Significant at p < 0.05 after the backfill: **{nsig} of {len(B)}**.\n")
    return L


def within_species_section(snap, cur):
    L = ["## 3. The within-species arm — where the replication is\n"]
    a, b = _load(snap, "hypothesis_tests.csv"), _load(cur, "hypothesis_tests.csv")
    if a is None or b is None:
        return L + ["_missing._\n"]
    out = []
    for nm, d in (("before", a), ("after", b)):
        per = d[d.label.str.startswith("per-species", na=False) & (d.panel == "full")]
        sp = per.label.str.replace("per-species ", "", regex=False).nunique()
        counts = {}
        for pred, e, p in (("duration", "estimate", "p"),
                           ("integral", "est_integral", "p_integral"),
                           ("peak NDRE", "est_ndre", "p_ndre")):
            if e in per and p in per:
                s = per[[e, p]].dropna()
                counts[pred] = (len(s), int((s[p] < 0.05).sum()), int((s[e] > 0).sum()))
        out.append((nm, sp, counts))
    L.append(f"| | species fitted | duration sig/total | integral sig/total | NDRE sig/total (positive) |")
    L.append("|---|---|---|---|---|")
    for nm, sp, c in out:
        def f(k):
            if k not in c:
                return "—"
            n, s, pos = c[k]
            return f"{s}/{n}" + (f" ({pos} +ve)" if k == "peak NDRE" else "")
        L.append(f"| {nm} | {sp} | {f('duration')} | {f('integral')} | {f('peak NDRE')} |")
    L.append("")
    if len(out) == 2 and out[1][1] > out[0][1]:
        L.append(f"Species fitted rose from {out[0][1]} to {out[1][1]}. **The crowns added are a "
                 "held-out confirmation sample for the peak-NDRE finding** — they took no part in "
                 "the exploratory result, so if it holds here it can be promoted honestly.\n")
    return L


def derived_section(snap, cur):
    L = ["## 4. Effect sizes and the duration bound\n"]
    a, b = _load(snap, "stage8_derived_quantities.csv"), _load(cur, "stage8_derived_quantities.csv")
    if a is None or b is None:
        return L + ["_stage8_derived_quantities.csv missing on one side (run ndre_robustness)._\n"]
    A = a.set_index(["quantity", "response"]) if "response" in a else a.set_index("quantity")
    B = b.set_index(["quantity", "response"]) if "response" in b else b.set_index("quantity")
    L.append("| quantity | before | after | change |")
    L.append("|---|---|---|---|")
    for idx in B.index:
        if idx not in A.index:
            continue
        ra, rb = A.loc[idx], B.loc[idx]
        name = " · ".join(str(x) for x in idx) if isinstance(idx, tuple) else str(idx)
        if "duration bound" in name:
            lo_a, hi_a = ra.get("ci_lo"), ra.get("ci_hi")
            lo_b, hi_b = rb.get("ci_lo"), rb.get("ci_hi")
            wa = (hi_a - lo_a) if np.isfinite(hi_a) and np.isfinite(lo_a) else np.nan
            wb = (hi_b - lo_b) if np.isfinite(hi_b) and np.isfinite(lo_b) else np.nan
            L.append(f"| {name} | {ra['beta']:+.2f} ({lo_a:+.1f}, {hi_a:+.1f}) | "
                     f"{rb['beta']:+.2f} ({lo_b:+.1f}, {hi_b:+.1f}) | "
                     f"CI width {wa:.1f} → {wb:.1f}, {arrow(wa, wb, 'down')} |")
        else:
            L.append(f"| {name} | {ra.get('standardised', np.nan):+.3f} SD "
                     f"(R²={ra.get('partial_r2', np.nan):.3f}) | "
                     f"{rb.get('standardised', np.nan):+.3f} SD "
                     f"(R²={rb.get('partial_r2', np.nan):.3f}) | "
                     f"{arrow(ra.get('standardised'), rb.get('standardised'), 'none')} |")
    L.append("")
    L.append("A **narrower** duration CI is the win here. The pre-backfill interval did not "
             "exclude a duration effect as large as the intensity one, which is what kept the "
             "null from standing on its own.\n")
    return L


def stability_section(snap, cur):
    L = ["## 5. Predictor stability (ICC) — is peak NDRE still a trait?\n"]
    a, b = _load(snap, "predictor_temporal_stability.csv"), _load(cur, "predictor_temporal_stability.csv")
    if a is None or b is None:
        return L + ["_predictor_temporal_stability.csv missing on one side._\n"]
    A, B = a.set_index("variable"), b.set_index("variable")
    L.append("| predictor | ICC before | ICC after | change |")
    L.append("|---|---|---|---|")
    for v in B.index:
        if v not in A.index:
            continue
        L.append(f"| `{v}` | {A.loc[v, 'ICC']:.3f} | {B.loc[v, 'ICC']:.3f} | "
                 f"{arrow(A.loc[v, 'ICC'], B.loc[v, 'ICC'], 'none')} |")
    L.append("")
    L.append("The trait/state reading depends on these. If `ndre_peak` stays near 0.9 it remains "
             "a trait, and the pre-period placebo still cannot refute it. A large drop would mean "
             "the earlier ICC was inflated by the surviving subsample.\n")
    return L


def coverage_section(snap, cur):
    L = ["## 6. Coverage\n"]
    a, b = _load(snap, "coverage_by_season.csv"), _load(cur, "coverage_by_season.csv")
    if a is None or b is None:
        return L + ["_coverage_by_season.csv missing on one side._\n"]
    pa = a.pivot_table(index="season", columns="region", values="share_fittable")
    pb = b.pivot_table(index="season", columns="region", values="share_fittable")
    regions = [c for c in pb.columns if c in pa.columns]
    L.append("| season | " + " | ".join(f"{r} before → after" for r in regions) + " |")
    L.append("|---" * (len(regions) + 1) + "|")
    for s in sorted(set(pa.index) & set(pb.index)):
        cells = []
        for r in regions:
            x, y = pa.loc[s, r], pb.loc[s, r]
            mark = " ▲" if np.isfinite(x) and np.isfinite(y) and y - x > 0.02 else ""
            cells.append(f"{x:.0%} → {y:.0%}{mark}")
        L.append(f"| {int(s)} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=SNAP)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report", default=REPORT)
    a = ap.parse_args()
    if not os.path.isdir(a.snapshot):
        raise SystemExit(f"no snapshot at {a.snapshot}")

    L = ["# Backfill comparison — before and after the WODN 2021-03 → 2022-12 imagery\n",
         "*Generated by `python -m treespec.compare_backfill`. "
         "'Before' is `pre_backfill_snapshot/`, computed at 54.1% retention; "
         "'after' is the current output directory.*\n",
         "> **Read every species-level change with care.** The imagery loss being repaired was "
         "non-random by species — *Q. macrocarpa* retained 25% and *Q. borealis* 35% against "
         "*Q. cerris* 82% — so a shifted species-level estimate may reflect the change in "
         "composition rather than a better estimate of the same quantity.\n"]
    gl, crossed = gate_section(a.snapshot, a.out)
    L += gl
    L += primaries_section(a.snapshot, a.out)
    L += within_species_section(a.snapshot, a.out)
    L += derived_section(a.snapshot, a.out)
    L += stability_section(a.snapshot, a.out)
    L += coverage_section(a.snapshot, a.out)
    L += ["## 7. What this does not change\n",
          "H1 and H3 are limited by the **number of species**, not the number of crowns. The "
          "backfill raises crowns, not species, so both should remain indeterminate. A newly "
          "significant H1 or H3 here should be distrusted and checked against the wild cluster "
          "bootstrap in `h1_wild_cluster_bootstrap.csv` before it is believed.\n"]
    open(a.report, "w").write("\n".join(L))
    print(f"wrote {a.report}")
    if crossed is True:
        print("GATE CROSSED — the pre-registered flags clear.")
    elif crossed is False:
        print("gate still not met — Amendment 3 flagging still applies.")


if __name__ == "__main__":
    main()
