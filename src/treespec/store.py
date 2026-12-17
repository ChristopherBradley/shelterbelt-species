"""Build the per-year, per-geometry monthly composite store used by pilot stages 2, 4 and 6.

The step1-7 work of METHODS_AND_FINDINGS.md used a single table: 2023 only, crown geometry, 180
monthly-composite columns. Three of the pilot stages in prompts/Claude_prompt_v1.docx need more
than that and all need the SAME thing, so it is built once and cached rather than rebuilt per stage:

  stage 4 (individual spectral phenotype)  needs the same crown in several YEARS
  stage 6 (crown core vs background)       needs several GEOMETRIES for the same crown/year
  stage 2 (ordination)                     needs whichever of those a given panel is coloured by

Output, one file per (geometry, year) in <FEATURES_DIR>/store/:
    comp_<geometry>_<year>.npz  with lab (C,), X (C, 180) float32, cols (180,), n_obs (C,)
and one shared  store/index.npz  listing the labs and the per-(geometry, year) observation counts.

Crowns seen in several orders are averaged NaN-aware, exactly as features.build_table does, so a
store column is directly comparable with the step1-7 tables.

Usage:  python -m treespec.store [--geometries crown,interior,ring,ring_veg] [--years 2021,2022,2023,2024]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
from treespec import features, paths

DEF_GEOMS = ("crown", "interior", "ring", "ring_veg", "centroid")
DEF_YEARS = (2020, 2021, 2022, 2023, 2024, 2025)


def _n_labels():
    """One past the highest crown label, so dense label-indexed arrays can be allocated."""
    a = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"), usecols=["lab"])
    return int(a["lab"].max()) + 1


def store_dir():
    # TREESPEC_STORE lets a second store be built from the SAME code against a different extraction
    # (e.g. TREESPEC_TS=ts TREESPEC_STORE=store_v1), which is what stage 7's v1-vs-v2 test needs.
    d = os.path.join(paths.FEATURES_DIR, os.environ.get("TREESPEC_STORE", "store"))
    os.makedirs(d, exist_ok=True)
    return d


def path_for(geometry, year):
    return os.path.join(store_dir(), f"comp_{geometry}_{year}.npz")


def build(orders, years, geometries, min_clear=3, force=False):
    todo = [(g, y) for g in geometries for y in years if force or not os.path.exists(path_for(g, y))]
    if not todo:
        print("store already complete", flush=True)
        return
    for geom in geometries:
        yrs = [y for g, y in todo if g == geom]
        if not yrs:
            continue
        # accumulate sum / count across orders so several orders covering the same crown average
        acc, cnt, nob, cols = {}, {}, {}, None
        n_lab = _n_labels()
        for site, prefix in orders:
            p = os.path.join(paths.FEATURES_DIR, f"{features.TS_PREFIX}_{site}_{prefix}.npz")
            if not os.path.exists(p):
                print(f"  skip missing {p}", flush=True)
                continue
            t0 = time.time()
            ts = np.load(p, allow_pickle=False)
            dates = ts["dates"]
            have = {int(d[:4]) for d in dates}
            if not (have & set(yrs)):
                continue
            mean, ncl = features._select_geometry(ts, geom)
            mean = mean.astype(np.float32)          # (C, S, 8) materialised once per (order, geometry)
            ncl = ncl[:]
            lab = ts["lab"]
            yr_s = np.array([int(d[:4]) for d in dates])
            mon_s = np.array([int(d[4:6]) for d in dates])
            for year in yrs:
                sel = yr_s == year
                if not sel.any():
                    continue
                X, cols_, nobs = _composites(mean[:, sel], ncl[:, sel], mon_s[sel], min_clear)
                cols = cols_ if cols is None else cols
                _accumulate(acc, cnt, nob, year, lab, X, nobs, n_lab)
            del mean, ncl
            print(f"  {geom} {site}/{prefix}: {time.time()-t0:.0f}s", flush=True)
        for year in yrs:
            if year not in acc:
                print(f"  {geom} {year}: no data", flush=True)
                continue
            _write(geom, year, acc[year], cnt[year], nob[year], cols)
        acc.clear(); cnt.clear(); nob.clear()


def _composites(mean, ncl, mon, min_clear):
    """(C,S,8) clear-masked scene means -> (C, 12*15) monthly medians + per-crown clear-scene count."""
    m = mean * features.SR_SCALE
    m[ncl < min_clear] = np.nan
    feats = {n: m[..., i] for i, n in enumerate(features.BANDS)}
    feats.update(features._indices(m))
    names = list(feats.keys())
    C = m.shape[0]
    out = np.full((C, 12, len(names)), np.nan, np.float32)
    with np.errstate(all="ignore"):
        for k in range(1, 13):
            sel = mon == k
            if sel.any():
                for j, n in enumerate(names):
                    out[:, k - 1, j] = np.nanmedian(feats[n][:, sel], axis=1)
    cols = [f"{n}_m{k:02d}" for k in range(1, 13) for n in names]
    return out.reshape(C, -1), cols, (ncl >= min_clear).sum(axis=1).astype(np.int32)


def _accumulate(acc, cnt, nob, year, lab, X, nobs, n_lab):
    """NaN-aware running sum/count in dense label-indexed arrays, so orders can be averaged.

    Dense rather than dict-of-crowns: the label space is only ~118k rows and this runs 11 orders x
    6 years x 5 geometries, where a Python loop over crowns dominated the runtime.
    """
    if year not in acc:
        acc[year] = np.zeros((n_lab, X.shape[1]), np.float32)
        cnt[year] = np.zeros((n_lab, X.shape[1]), np.int16)
        nob[year] = np.zeros(n_lab, np.int32)
    ok = np.isfinite(X)
    rows = lab.astype(np.int64)
    np.add.at(acc[year], rows, np.where(ok, X, 0.0).astype(np.float32))
    np.add.at(cnt[year], rows, ok.astype(np.int16))
    np.add.at(nob[year], rows, nobs)


def _write(geom, year, A, N, O, cols):
    keep = np.where(N.sum(1) > 0)[0]
    labs = keep.astype(np.int32)
    with np.errstate(invalid="ignore"):
        X = np.where(N[keep] > 0, A[keep] / np.maximum(N[keep], 1), np.nan).astype(np.float32)
    nobs = O[keep]
    p = path_for(geom, year)
    np.savez_compressed(p + ".tmp.npz", lab=labs, X=X, cols=np.array(cols), n_obs=nobs)
    os.replace(p + ".tmp.npz", p)
    print(f"Saved {p}: {len(labs)} crowns, NaN {np.isnan(X).mean():.3f}, median n_obs {np.median(nobs):.0f}", flush=True)


def load(geometry, year, as_frame=False):
    d = np.load(path_for(geometry, year), allow_pickle=False)
    if not as_frame:
        return d["lab"], d["X"], [str(c) for c in d["cols"]], d["n_obs"]
    df = pd.DataFrame(d["X"], columns=[str(c) for c in d["cols"]])
    df.insert(0, "lab", d["lab"]); df["n_obs"] = d["n_obs"]
    return df


def available():
    """[(geometry, year)] present in the store."""
    out = []
    for f in sorted(os.listdir(store_dir())):
        if f.startswith("comp_") and f.endswith(".npz"):
            g, y = f[5:-4].rsplit("_", 1)
            out.append((g, int(y)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orders", default=",".join(f"{s}/{x}" for s, x in paths.CANBERRA_ORDERS))
    p.add_argument("--years", default=",".join(str(y) for y in DEF_YEARS))
    p.add_argument("--geometries", default=",".join(DEF_GEOMS))
    p.add_argument("--min_clear", type=int, default=3)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]
    build(orders, [int(y) for y in a.years.split(",")], a.geometries.split(","), a.min_clear, a.force)
    print("store:", available(), flush=True)


if __name__ == "__main__":
    main()
