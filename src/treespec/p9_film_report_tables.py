"""Small derived tables for the prompt9 film pilot report (no network; reads pilot outputs and caches).

    python -m treespec.p9_film_report_tables

1. method_agreement.csv: for each pilot tree, the distance on the ground between where method A (features) and
   method B (area) put the tree in the scan. Method A's scan position (tree_scan_x/y) is mapped through method B's
   local affine (ground E/N metres about the tree -> scan px; both use OpenCV pixel centres), so the offset is in
   ground metres. Joined to the independent verifiers' per-tree error estimates and to method B's significance.
2. Adds `stored_le25k_1996_2000` to tables/scale_coverage.csv (stored 1:25,000-or-finer frame flown 1996-2000),
   using the cached thumbnail-bucket listings.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from treespec import p9_film_route as FR
from treespec.p9_film_scale_count import _scale_den, index

OUT = Path("output/prompt9_film_pilot")


def agreement():
    a = pd.read_csv(OUT / "area" / "area_results.csv").set_index("sample_id")
    f = pd.read_csv(OUT / "features" / "results.csv").set_index("sample_id")
    va = pd.read_csv(OUT / "verify_area.csv").set_index("sample_id")
    vf = pd.read_csv(OUT / "verify_features.csv").set_index("sample_id")
    rows = []
    for s in a.index:
        r = {"sample_id": s, "scale_den": int(a.loc[s, "scale_den"]), "area_success": bool(a.loc[s, "success"]),
             "features_success": bool(f.loc[s, "success"]),
             "area_log10_nfa_final": round(float(a.loc[s, "log10_nfa_final"]), 2),
             "area_verified_err_m": va.loc[s, "err_est_m"], "area_verified_range": f"{va.loc[s, 'err_lo_m']:g}-{va.loc[s, 'err_hi_m']:g}",
             "features_verified_err_m": vf.loc[s, "err_est_m"], "features_verified_range": vf.loc[s, "err_range_m"],
             "tree_identifiable_verify_area": va.loc[s, "tree_identifiable"],
             "tree_identifiable_verify_features": vf.loc[s, "tree_identifiable"]}
        A = a.loc[s, "A_ground_to_film"]
        fx, fy = f.loc[s, "tree_scan_x"], f.loc[s, "tree_scan_y"]
        if isinstance(A, str) and np.isfinite(fx):
            A = np.array(json.loads(A))
            g = np.linalg.solve(A[:, :2], np.array([fx - a.loc[s, "tree_u_px"], fy - a.loc[s, "tree_v_px"]]))
            r |= {"A_minus_B_E_m": round(g[0], 2), "A_minus_B_N_m": round(g[1], 2),
                  "A_vs_B_m": round(float(np.hypot(*g)), 2)}
        rows.append(r)
    df = pd.DataFrame(rows)
    df["area_tier"] = np.where(~df.area_success, "rejected",
                               np.where(df.area_log10_nfa_final <= -6, "strong (NFA<=1e-6, post hoc)", "weak"))
    df.to_csv(OUT / "tables" / "method_agreement.csv", index=False)
    both = df[df.area_success & df.features_success]
    print(f"both accepted: {len(both)}; A-vs-B median {both.A_vs_B_m.median():.2f} m, max {both.A_vs_B_m.max():.2f} m")
    print(df[["sample_id", "scale_den", "area_success", "features_success", "A_vs_B_m", "area_tier",
              "area_verified_err_m", "features_verified_err_m"]].to_string())
    print(df.groupby("area_tier").area_verified_err_m.describe())


def stored_1996_fine():
    p = OUT / "tables" / "scale_coverage.csv"
    df = pd.read_csv(p, dtype={"pick_film": str, "fine_film": str})
    idx = index()
    idx["film"], idx["image_name"] = idx.film.astype(str).str.strip(), idx.image_name.astype(str).str.strip()
    meta = idx.drop_duplicates(["film", "image_name"]).set_index(["film", "image_name"])
    sc = meta.scale.map(_scale_den)
    yr = (pd.to_datetime(meta.year.astype(float), unit="ms") + pd.Timedelta(hours=10)).dt.year
    out = []
    for s in df.all_flight_frames:
        ok = False
        for p_ in (s.split(";") if isinstance(s, str) else []):
            k = tuple(p_.split("|", 1))
            if sc.get(k, np.inf) <= 25_000 and yr.get(k, 0) >= 1996 and FR.resolve_all({"film": k[0], "image_name": k[1]}):
                ok = True
                break
        out.append(ok)
    df["stored_le25k_1996_2000"] = out
    df.to_csv(p, index=False)
    for kind, g in df.groupby("kind"):
        print(kind, len(g), "stored 1:25k 1996-2000:", int(g.stored_le25k_1996_2000.sum()))
    for sp in ("Eucalyptus melliodora", "Eucalyptus sideroxylon"):
        g = df[(df.kind == "per-tree") & (df.species == sp)]
        print(sp, len(g), "any stored", int((g.n_flights_stored > 0).sum()), "1:25k", int(g.stored_le25k.sum()),
              "1:25k 1996-2000", int(g.stored_le25k_1996_2000.sum()), "1996-2000 any", int(g.stored_1996_2000.sum()))


if __name__ == "__main__":
    agreement()
    stored_1996_fine()
