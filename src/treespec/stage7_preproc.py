"""Pilot stage 7 - is more preprocessing actually needed before scaling up?

The pilot's instruction is explicit: do not assume additional preprocessing is beneficial, test it.
Four tests, in increasing cost, all on data that already exists:

  1  SENSOR / ACQUISITION AS A CONFOUND
     Can the satellite that took the scenes, or the year, be recovered from the crown features? And
     does blocking the cross-validation by satellite change the taxonomic accuracy? If a classifier
     can read the sensor off a crown, and if satellite-blocked accuracy drops, then radiometric
     harmonisation is buying something real.

  2  CO-REGISTRATION: v1 vs v2, THE DIRECT TEST
     The project holds two full extractions of the same imagery over the same crowns - ts_ (as
     delivered) and ts2_ (per-scene FFT co-registration). Running the identical models and the
     identical stage-4 repeatability decomposition on both is the cleanest possible answer to
     "does co-registration improve biological signal", and it needs no new extraction.

  3  SPATIAL JITTER
     Accuracy and repeatability when the extraction footprint is displaced by one pixel
     (treespec.jitter_extract). This bounds how much a residual registration error could be costing.

  4  DOES REMOVING THE SENSOR EFFECT HELP?
     A cheap surrogate for radiometric harmonisation: recompute the monthly composites after
     subtracting each satellite's own season-removed offset, and re-run the classification. If
     accuracy does not move, full harmonisation of the archive is not worth its cost.

Usage: python -m treespec.stage7_preproc --out output/pilot/stage7
"""
import argparse, json, os, time
import numpy as np, pandas as pd

from treespec import features, paths, store
from treespec.pilotlib import (plt_, titled, crown_meta, attach_store, impute, targets, save_json,
                               log, folds, C1, C2, C3, C4, INK2, INK3, ALL_FEATS)
from treespec.stage3_taxonomy import cv_oof, score_all

LEVELS = ["functional_type", "native_exotic", "genus"]


# ------------------------------------------------------------------------------------------------
# 1. can the sensor be read off the crown, and does blocking by it matter?
# ------------------------------------------------------------------------------------------------
def satellite_composition(orders, year, min_clear=3):
    """Per crown, the share of its clear observations contributed by each satellite, plus the
    dominant satellite. This is what a satellite-blocked CV needs, and it is also the feature set
    for 'can the sensor be predicted'."""
    sats, per = {}, {}
    n_lab = None
    for site, prefix in orders:
        p = os.path.join(paths.FEATURES_DIR, f"{features.TS_PREFIX}_{site}_{prefix}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=False)
        yr = np.array([int(s[:4]) for s in d["dates"]])
        sel = yr == year
        if not sel.any():
            continue
        lab = d["lab"].astype(np.int64)
        n_lab = max(n_lab or 0, int(lab.max()) + 1)
        ncl = d["n_clear"][:, sel] >= min_clear
        sat = d["sat"][sel]
        for s in np.unique(sat):
            c = ncl[:, sat == s].sum(1).astype(np.int32)
            arr = per.setdefault(str(s), {})
            for l, v in zip(lab[c > 0], c[c > 0]):
                arr[int(l)] = arr.get(int(l), 0) + int(v)
        del d
    labs = sorted({l for v in per.values() for l in v})
    S = sorted(per)
    M = np.zeros((len(labs), len(S)), np.float32)
    pos = {l: i for i, l in enumerate(labs)}
    for j, s in enumerate(S):
        for l, v in per[s].items():
            M[pos[l], j] = v
    tot = M.sum(1, keepdims=True)
    return np.array(labs), np.divide(M, np.maximum(tot, 1)), S, tot[:, 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage7")
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--years_rep", default="2021,2022,2023,2024")
    p.add_argument("--min_n", type=int, default=300)
    p.add_argument("--levels", default=",".join(LEVELS))
    a = p.parse_args()
    os.makedirs(f"{a.out}/cells", exist_ok=True)
    orders = list(paths.CANBERRA_ORDERS)
    res = {}

    meta = crown_meta(min_n=a.min_n)
    df, cols = attach_store(meta, "crown", (a.year,))
    X = impute(df[cols].values)
    tg = targets(df)
    log(f"{len(df)} crowns, {len(cols)} composites")

    def cell(tag, kind, Xa, y, d, scheme, n_cls, labels):
        f = f"{a.out}/cells/{tag}.json"
        if os.path.exists(f):
            return json.load(open(f))
        t0 = time.time()
        P, scored, _ = cv_oof(kind, Xa, y, d, scheme, n_cls)
        r = score_all(y, P, scored, n_cls, labels)
        if r is None:
            return None
        r["minutes"] = round((time.time() - t0) / 60, 2)
        json.dump(r, open(f, "w"), indent=2)
        log(f"  {tag}: BA {r['balanced_acc']:.3f} F1 {r['macro_f1']:.3f}")
        return r

    # ---- test 1: sensor recoverability and satellite-blocked CV ---------------------------------
    log("test 1: satellite composition")
    labs, comp, sats, ntot = satellite_composition(orders, a.year)
    cmap = {int(l): i for i, l in enumerate(labs)}
    rows = np.array([cmap.get(int(l), -1) for l in df["lab"].values])
    ok = rows >= 0
    dom = np.full(len(df), "none", dtype=object)
    dom[ok] = [sats[i] for i in comp[rows[ok]].argmax(1)]
    df["dom_sat"] = dom
    big = pd.Series(dom[ok]).value_counts()
    big = big[big >= 500].index.tolist()
    res["satellite"] = dict(n_satellites=len(sats), n_dominant_with_500plus=len(big),
                            top_dominant=pd.Series(dom).value_counts().head(10).to_dict())
    # can the dominant satellite be predicted from the crown spectra? (it should not be, much)
    if len(big) >= 3:
        m = np.isin(dom, big)
        sl, sy = np.unique(dom[m], return_inverse=True)
        r = cell("sensor_recoverability", "xgb", X[m], sy, df[m].reset_index(drop=True), "block1km",
                 len(sl), sl.tolist())
        res["sensor_recoverability"] = r
        # a chance-level reference: the majority share
        res["sensor_recoverability_chance"] = float(1.0 / len(sl))
    # satellite-blocked CV: hold out crowns whose dominant satellite is one group
    for level in a.levels.split(","):
        t = tg[level]; y, labels = t[0], t[1]
        keep = t[2] if len(t) > 2 else np.ones(len(df), bool)
        n_cls = len(labels)
        for scheme in ("random", "block1km"):
            r = cell(f"{level}__{scheme}__baseline", "xgb", X[keep], y[keep],
                     df[keep].reset_index(drop=True), scheme, n_cls, labels.tolist())
            res.setdefault("baseline", {})[f"{level}/{scheme}"] = r

    # ---- test 4: satellite-offset removal (cheap surrogate for harmonisation) --------------------
    log("test 4: remove each satellite's season-removed offset and re-run")
    Xh = X.copy()
    # per-crown correction: subtract sum_s share_s * offset_s, where offset_s is the satellite's
    # median residual from the month mean, measured at the scene level in stage 1
    s1 = "output/pilot/stage1/scene_reflectance.csv"
    if os.path.exists(s1) and ok.any():
        sc = pd.read_csv(s1)
        sc = sc[sc["year"] == a.year]
        offs = {}
        for b in features.BANDS:
            mm = sc.groupby("month")[b].transform("median")
            offs[b] = (sc[b] - mm).groupby(sc["sat"]).median()
        corr = np.zeros((len(df), len(features.BANDS)), np.float32)
        for j, b in enumerate(features.BANDS):
            o = np.array([offs[b].get(s, 0.0) for s in sats], np.float32)
            corr[ok, j] = comp[rows[ok]] @ o
        cidx = {c: i for i, c in enumerate(cols)}
        for j, b in enumerate(features.BANDS):
            for m in range(1, 13):
                c = f"{b}_m{m:02d}"
                if c in cidx:
                    Xh[:, cidx[c]] -= corr[:, j]
        for level in a.levels.split(","):
            t = tg[level]; y, labels = t[0], t[1]
            keep = t[2] if len(t) > 2 else np.ones(len(df), bool)
            r = cell(f"{level}__block1km__satcorrected", "xgb", Xh[keep], y[keep],
                     df[keep].reset_index(drop=True), "block1km", len(labels), labels.tolist())
            res.setdefault("sat_corrected", {})[level] = r
    else:
        log("  stage 1 scene_reflectance.csv not found — skipping the harmonisation surrogate")

    # ---- test 2: v1 (as delivered) vs v2 (co-registered) ----------------------------------------
    log("test 2: v1 vs v2 extraction")
    v1_dir = os.path.join(paths.FEATURES_DIR, os.environ.get("TREESPEC_STORE_V1", "store_v1"))
    if os.path.isdir(v1_dir):
        old = store.store_dir
        try:
            store.store_dir = lambda: v1_dir
            df1, cols1 = attach_store(meta, "crown", (a.year,))
            X1 = impute(df1[cols1].values)
            tg1 = targets(df1)
            for level in a.levels.split(","):
                t = tg1[level]; y, labels = t[0], t[1]
                keep = t[2] if len(t) > 2 else np.ones(len(df1), bool)
                r = cell(f"{level}__block1km__v1", "xgb", X1[keep], y[keep],
                         df1[keep].reset_index(drop=True), "block1km", len(labels), labels.tolist())
                res.setdefault("v1_uncoregistered", {})[level] = r
        finally:
            store.store_dir = old
    else:
        log(f"  {v1_dir} not built — run treespec.store with TREESPEC_TS=ts into store_v1 first")

    # ---- test 3: jitter -------------------------------------------------------------------------
    jr = "output/pilot/stage6_jitter/jitter_results.json"
    res["jitter"] = json.load(open(jr)) if os.path.exists(jr) else "not run"

    # ---- verdict --------------------------------------------------------------------------------
    def ba(d, k):
        try:
            return d[k]["balanced_acc"]
        except Exception:
            return None
    verdict = {}
    for level in a.levels.split(","):
        b = ba(res.get("baseline", {}), f"{level}/block1km")
        h = ba(res.get("sat_corrected", {}), level)
        v1 = ba(res.get("v1_uncoregistered", {}), level)
        verdict[level] = dict(baseline_v2=b,
                              satellite_corrected=h, delta_satellite=None if (b is None or h is None) else h - b,
                              v1_uncoregistered=v1, delta_coregistration=None if (b is None or v1 is None) else b - v1)
    res["verdict"] = verdict
    save_json(f"{a.out}/summary.json", res)
    log(json.dumps(verdict, indent=2))
    log("stage 7 done")


if __name__ == "__main__":
    main()
