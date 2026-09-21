"""Stage A driver: run A4, the figures, the GIS exports and the report in one command.

  python -m treespec.stage_a [--skip-gis] [--out output]

The order is fixed and the gate is honoured: if the A3 error budget FAILS, this writes
output/CONTRACT_VIOLATION.md and stops before computing or plotting anything that would
invite a growth interpretation. That is the pre-registration's rule, and encoding it here
rather than leaving it to a human reading a number is the point — a gate that depends on
someone noticing is not a gate.
"""
import argparse, json, os, time

from treespec.lidar_chm import WORK


def _violation(out, summary):
    os.makedirs(out, exist_ok=True)
    p = f"{out}/CONTRACT_VIOLATION.md"
    with open(p, "w") as f:
        f.write(f"""# Contract violation — Stage A error-budget gate FAILED

Written {time.strftime('%Y-%m-%d %H:%M')} by `treespec.stage_a`.

The pre-registration (`output/reports/PREREGISTRATION_LIDAR_GROWTH.md` §4) sets a hard
gate on the stable-surface error budget:

> **Fail** — sigma >= 0.50 m -> **stop**. Write `output/CONTRACT_VIOLATION.md`, report to
> John, do not interpret growth.

Measured on building cells, normalised height:

- sigma = **{summary['sigma_norm_h']:.3f} m**
- bias  = **{summary['bias_norm_h']:+.3f} m**
- gate verdict = **{summary['gate']}**
- coverage = {json.dumps(summary.get('gate_coverage', {}), indent=2)}

The noise floor is comparable to or larger than plausible five-year apex growth on a
mature urban tree, so a growth distribution computed from these data would be a
distribution of measurement error. Stage A4 has NOT been interpreted and no growth figure
has been produced.

The threshold was NOT lowered to let the analysis proceed. What happens next is a
decision for John: the options are to investigate the ground-model step (the normalised
budget carries the ground model's error on top of the sensor's), to fall back to a
removal/attrition product which is far more robust to this noise than a growth increment,
or to abandon the structural-change question for these two epochs.
""")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default=f"{WORK}/crown_stats")
    ap.add_argument("--eb", default=f"{WORK}/errorbudget")
    ap.add_argument("--chm", default=f"{WORK}/chm")
    ap.add_argument("--out", default="output")
    ap.add_argument("--skip-gis", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from treespec import lidar_growth as LG, lidar_fig as LF
    lid, figs, reps = f"{a.out}/lidar", f"{a.out}/figures", f"{a.out}/reports"
    for d in (lid, figs, reps, f"{a.out}/gis"):
        os.makedirs(d, exist_ok=True)

    t0 = time.time()
    print("[A4] assembling per-crown change table ...", flush=True)
    LG.run_delta(a.stats, a.eb, lid,
                 "output/figures/fig06_oak_leafdrop_per_tree.csv",
                 "output/figures/fig06_oak_leafdrop_per_tree.csv,"
                 "output/figures/leafdrop/ld_*_per_tree.csv")
    summary = json.load(open(f"{lid}/delta_summary.json"))
    print(f"[A4] gate = {summary['gate']}  sigma = {summary['sigma_norm_h']:.3f} m", flush=True)

    if summary["gate"] == "FAIL":
        p = _violation(a.out, summary)
        print(f"\n*** GATE FAILED — wrote {p} and stopped. Growth not interpreted. ***")
        return

    w = pd.read_csv(f"{lid}/crown_structure_2020_2025.csv")
    eb = pd.concat([pd.read_csv(f) for f in
                    __import__("glob").glob(f"{a.eb}/eb_*.csv")], ignore_index=True)
    sigma, thr = summary["sigma_norm_h"], summary["thresholds"]

    print("[figures] error budget, growth distribution, phenology, removals ...", flush=True)
    LF.fig_error_budget(eb, figs, sigma, summary["bias_norm_h"], summary["gate"])
    LF.fig_growth_distribution(w, figs, sigma, thr)
    LF.fig_removals(w, figs, thr)
    per_sp = None
    psp = f"{lid}/phenology_by_species_core.csv"
    if os.path.exists(psp):
        per_sp = pd.read_csv(psp)
    res = summary["phenology"]["core"].get("graded_extended", {})
    # the figure needs lead_days per crown, which run_delta computes internally
    ld = LG.load_leafdrop("output/figures/fig06_oak_leafdrop_per_tree.csv,"
                          "output/figures/leafdrop/ld_*_per_tree.csv")
    if ld is not None:
        wl = w.merge(ld, on="sp_list", how="left")
        wl["lead_days"] = LG.FLIGHT_2020_MID_DOY - wl["leafdrop_doy"]
        LF.fig_phenology(wl[wl.core_panel], per_sp, figs, res)

    if not a.skip_gis:
        from treespec import lidar_gis as GG
        print("[gis] crown geopackage ...", flush=True)
        n, p = GG.write_crown_gpkg(f"{lid}/crown_structure_2020_2025.csv",
                                   f"{a.out}/gis/crown_growth_2020_2025.gpkg")
        print(f"[gis] {n:,} crowns -> {p}", flush=True)
        print("[gis] delta CHM rasters by district ...", flush=True)
        for dist, nt, path in GG.write_delta_rasters(
                a.chm, f"{lid}/crown_structure_2020_2025.csv", f"{a.out}/gis"):
            print(f"       {dist}: {nt} tiles -> {os.path.basename(path)}", flush=True)

    print(f"\n[done] {time.time()-t0:.0f}s. Summary at {lid}/delta_summary.json")
    print(json.dumps({k: summary[k] for k in
                      ("n_crowns", "n_core", "gate", "sigma_norm_h", "bias_norm_h")}, indent=2))


if __name__ == "__main__":
    main()
