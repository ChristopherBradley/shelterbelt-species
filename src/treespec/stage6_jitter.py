"""Spatial-jitter arm of pilot stage 6 / test 3 of stage 7.

Reads the shifted-footprint extraction of treespec.jitter_extract and asks, for a +-1 pixel
displacement of the extraction footprint:

  how much does the measured crown reflectance itself move?      (per-crown correlation and RMS shift)
  does taxonomic accuracy drop?                                  (classification per offset)
  does the persistent individual signal survive?                 (stage-4 ICC per offset)

One PlanetScope pixel is 3 m, comparable to the residual displacement measured in
output/experiment/coreg_quadrant_*.json, so this bounds what a remaining registration error could
cost - which is the evidence stage 7 needs before spending compute on archive-wide coregistration.

Usage: python -m treespec.stage6_jitter --out output/pilot/stage6_jitter
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd

from treespec import features, paths
from treespec.jitter_extract import OFFSETS, OUT_ROOT
from treespec.pilotlib import (plt_, titled, crown_meta, impute, targets, save_json, log,
                               C1, C2, C3, INK3, ALL_FEATS)
from treespec.stage3_taxonomy import cv_oof, score_all
from treespec.stage4_individual import demean, variance_components

LEVELS = ["functional_type", "genus"]


def assemble(order_dir, offset, years):
    """Per-crown monthly composites for one offset: {year: (labs, X, cols)}."""
    jx, jy = offset
    files = sorted(f for f in os.listdir(order_dir) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    if not files:
        return {}
    per = {}
    for f in files:
        d = np.load(os.path.join(order_dir, f), allow_pickle=False)
        stem = str(d["stem"]); year = int(stem[:4]); month = int(stem[4:6])
        if year not in years:
            continue
        per.setdefault(year, []).append((month, d["lab"], d[f"mean_all_{jx}_{jy}"], d[f"n_clear_{jx}_{jy}"]))
    out = {}
    n_lab = int(pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"), usecols=["lab"])["lab"].max()) + 1
    for year, recs in per.items():
        vals = {m: [] for m in range(1, 13)}
        for month, lab, mean, ncl in recs:
            m = mean.astype(np.float32) * features.SR_SCALE
            m[ncl < 3] = np.nan
            full = np.full((n_lab, 8), np.nan, np.float32)
            full[lab] = m
            vals[month].append(full)
        sig = {}
        cube = np.full((n_lab, 12, 8), np.nan, np.float32)
        for month in range(1, 13):
            if vals[month]:
                with np.errstate(all="ignore"):
                    cube[:, month - 1] = np.nanmedian(np.stack(vals[month], 0), 0)
        idx = features._indices(cube)
        names = list(features.BANDS) + list(idx)
        big = np.concatenate([cube] + [idx[k][..., None] for k in idx], axis=2)
        keep = np.isfinite(big).any(axis=(1, 2))
        keep[0] = False
        cols = [f"{n}_m{m:02d}" for m in range(1, 13) for n in names]
        X = big[keep].transpose(0, 1, 2).reshape(keep.sum(), -1)
        out[year] = (np.nonzero(keep)[0].astype(np.int32), X.astype(np.float32), cols, big[keep])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage6_jitter")
    p.add_argument("--order", default="ARBO_7578f778")
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--years_rep", default="2021,2022,2023,2024")
    p.add_argument("--min_n", type=int, default=100)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    od = os.path.join(OUT_ROOT, a.order)
    if not os.path.isdir(od) or not os.listdir(od):
        save_json(f"{a.out}/jitter_results.json", dict(status="NOT RUN", reason=f"no files in {od}")); return
    years = [int(y) for y in a.years_rep.split(",")]
    meta = crown_meta(min_n=a.min_n)
    log(f"{len(os.listdir(od))} jitter scene files in {a.order}")

    per_offset, res = {}, {}
    for off in OFFSETS:
        t0 = time.time()
        per_offset[off] = assemble(od, off, set(years))
        log(f"  offset {off}: {len(per_offset[off])} years, {time.time()-t0:.0f}s")

    ref = per_offset[(0, 0)]
    if a.year not in ref:
        save_json(f"{a.out}/jitter_results.json", dict(status="NO DATA", year=a.year)); return

    # ---- 1. how much does the measurement itself move? ------------------------------------------
    move = {}
    lab0, X0, cols, cube0 = ref[a.year]
    for off in OFFSETS[1:]:
        if a.year not in per_offset[off]:
            continue
        lab1, X1, _, cube1 = per_offset[off][a.year]
        common = np.intersect1d(lab0, lab1)
        i0 = np.searchsorted(lab0, common); i1 = np.searchsorted(lab1, common)
        A, B = X0[i0], X1[i1]
        ok = np.isfinite(A) & np.isfinite(B)
        with np.errstate(invalid="ignore"):
            # per COLUMN, then summarised: the 180 columns mix reflectances (~0.03-0.3) with indices
            # (~0.6), so a single sd over the whole matrix is set by the largest-scale columns and
            # makes the shift look negligible whatever it is.
            rms_c = np.sqrt(np.nanmean((A - B) ** 2, axis=0))
            sd_c = np.nanstd(A, axis=0)
            ratio = rms_c / np.maximum(sd_c, 1e-9)
            r_c = []
            for j in range(A.shape[1]):
                k = ok[:, j]
                r_c.append(np.corrcoef(A[k, j], B[k, j])[0, 1] if k.sum() > 50 else np.nan)
            r_c = np.array(r_c, float)
        move[str(off)] = dict(n=int(len(common)),
                              rms_over_sd_median=float(np.nanmedian(ratio)),
                              rms_over_sd_p90=float(np.nanpercentile(ratio, 90)),
                              corr_median=float(np.nanmedian(r_c)),
                              corr_p10=float(np.nanpercentile(r_c, 10)))
        log(f"  {off}: per-column RMS change {np.nanmedian(ratio):.3f} sd (p90 "
            f"{np.nanpercentile(ratio, 90):.3f}), median r {np.nanmedian(r_c):.3f}")
    res["measurement_shift"] = move

    # ---- 2. classification per offset -------------------------------------------------------------
    cls = {}
    for off in OFFSETS:
        if a.year not in per_offset[off]:
            continue
        lab, X, cols, _ = per_offset[off][a.year]
        d = meta[meta["lab"].isin(lab)].sort_values("lab").reset_index(drop=True)
        if len(d) < 500:
            log(f"  only {len(d)} labelled crowns in this order — jitter classification skipped"); break
        pos = np.searchsorted(lab, d["lab"].values)
        Xi = impute(X[pos])
        tg = targets(d)
        for level in LEVELS:
            t = tg[level]; y, labels = t[0], t[1]
            keep = t[2] if len(t) > 2 else np.ones(len(d), bool)
            if len(np.unique(y[keep])) < 2:
                continue
            f = f"{a.out}/cell_{level}_{off[0]}_{off[1]}.json"
            if os.path.exists(f):
                r = json.load(open(f))
            else:
                P, scored, _ = cv_oof("xgb", Xi[keep], y[keep], d[keep].reset_index(drop=True),
                                      "block1km", len(labels))
                r = score_all(y[keep], P, scored, len(labels), labels.tolist())
                json.dump(r, open(f, "w"), indent=2)
            cls.setdefault(level, {})[str(off)] = None if r is None else r["balanced_acc"]
            log(f"  {level} {off}: BA {None if r is None else round(r['balanced_acc'],3)}")
    res["classification_block1km"] = cls

    # ---- 3. repeatability per offset --------------------------------------------------------------
    rep = {}
    for off in OFFSETS:
        blocks, rows = [], []
        for y in years:
            if y not in per_offset[off]:
                continue
            lab, X, cols, cube = per_offset[off][y]
            keep = np.isin(lab, meta["lab"].values)
            if keep.sum() < 200:
                continue
            blocks.append(cube[keep]); rows.append(pd.DataFrame(dict(lab=lab[keep], year=y)))
        if len(blocks) < 2:
            continue
        rws = pd.concat(rows, ignore_index=True); Y = np.concatenate(blocks, 0)
        mm = meta.set_index("lab")
        rws["sp_list"] = mm.loc[rws["lab"].values, "sp_list"].values
        rws["size_class"] = mm.loc[rws["lab"].values, "size_class"].astype(str).values
        nyr = rws.groupby("lab")["year"].transform("nunique")
        k = (nyr >= 2).values
        rws = rws[k].reset_index(drop=True); Y = Y[k]
        if len(rws) < 400:
            continue
        R, _ = demean(Y, [rws["sp_list"].values, rws["year"].values, rws["size_class"].values])
        lu, lc = np.unique(rws["lab"].values, return_inverse=True)
        cu, cc = np.unique(rws["lab"].astype(str) + "_" + rws["year"].astype(str), return_inverse=True)
        vc = variance_components(R, lc, len(lu), cc, len(cu))
        rep[str(off)] = dict(n_crowns=int(len(lu)), icc=dict(zip(ALL_FEATS, vc["icc"].tolist())))
        log(f"  ICC {off}: ndvi {vc['icc'][ALL_FEATS.index('ndvi')]:.3f}")
    res["repeatability"] = rep

    # ---- figure ------------------------------------------------------------------------------------
    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ks = [str(o) for o in OFFSETS]
    if move:
        ax[0].bar(range(1, len(ks)), [move[k]["rms_over_sd_median"] for k in ks[1:] if k in move], color=C1, width=0.6)
        ax[0].set_xticks(range(1, len(ks))); ax[0].set_xticklabels(ks[1:], fontsize=7)
        ax[0].set_ylabel("per-column RMS change / column sd (median)")
        ax[0].set_title("how far the measurement moves")
    for j, (lv, c) in enumerate(zip(LEVELS, (C1, C3))):
        if lv in cls:
            v = [cls[lv].get(k) for k in ks]
            ax[1].plot(range(len(ks)), v, "o-", color=c, ms=4, lw=1.3, label=lv)
    ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels(ks, fontsize=7)
    ax[1].set_ylabel("balanced accuracy (1 km blocked)"); ax[1].set_title("classification"); ax[1].legend(fontsize=7)
    if rep:
        for j, s in enumerate(("ndvi", "nir", "brightness")):
            v = [rep[k]["icc"].get(s) if k in rep else None for k in ks]
            ax[2].plot(range(len(ks)), v, "o-", ms=4, lw=1.3, label=s)
        ax[2].set_xticks(range(len(ks))); ax[2].set_xticklabels(ks, fontsize=7)
        ax[2].set_ylabel("individual ICC"); ax[2].set_title("persistent individual signal"); ax[2].legend(fontsize=7)
    titled(fig, "Stage 6/7 — sensitivity to a one-pixel extraction shift",
           f"order {a.order}; offsets applied on top of the accepted per-scene co-registration; 1 px = 3 m")
    fig.tight_layout(); fig.savefig(f"{a.out}/fig6_2_jitter.png"); plt.close(fig)

    save_json(f"{a.out}/jitter_results.json", res)
    log("jitter analysis done")


if __name__ == "__main__":
    main()
