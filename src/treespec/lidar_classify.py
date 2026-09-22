"""Stage B — do LiDAR structural features help the classifier on top of spectral-temporal?

WHY THIS IS NOT A REPEAT OF "IDEA B"
------------------------------------
The pilot dropped LiDAR-as-predictor after finding it added <= 0.5 pp and that
structure-only macro-F1 was 0.04. That test used TWO SCALARS: crown `max_height` and
`area_m2`. It is not evidence about a real structural feature set, and it must not be
cited as if it settled the question. Here the 2020 point cloud supplies ~30 per-crown
metrics, and they are split into three blocks that make different scientific claims:

  SIZE   p95, hmax, hmean, crown area. The old test's information, kept separate so the
         marginal value of everything else is visible rather than absorbed.
  ARCH   architecture: rumple, crown depth, the SHAPE of the height distribution
         (percentile ratios, skew, kurtosis, sd), returns per pulse. These describe how a
         crown is built and should transfer to any survey.
  PHEN   canopy density: cover, gap fraction, the vertical density profile, return
         density. DECLARED PHENOLOGY-SENSITIVE IN ADVANCE (pre-registration §3/§5): the
         2020 flight was mid-autumn (DOY 104-127) and 2025 late summer, so a leaf-off
         deciduous crown passes far more pulses to the ground. Stage A confirmed the
         artefact (per-crown mixed model, +0.0103 m/day of leaf-drop lead, p=0.0018) and
         measured it as 2.6x larger on cover than on apex height.

The split is the point. A gain carried by PHEN is substantially a phenology signal that
a summer-flown LiDAR elsewhere would not reproduce; a gain carried by ARCH is
architecture and should generalise. Reporting a single "LiDAR helps" number would hide
exactly the distinction that determines whether the result is portable.

Percentile SHAPE is used rather than raw percentiles inside ARCH (p25/p95, p50/p95,
p75/p95), so ARCH cannot win by smuggling in tree size, which is SIZE's job.

TARGETS. leaf_habit (the measured trait from the crown table, not a native/exotic proxy),
genus, species, and eucalyptus_only. NATIVE/EXOTIC IS NOT A TARGET in this project: John
retracted it as "an artificial distinction [with] not necessarily a biological basis".
`improve.targets()` still builds it for older code; this module does not call that.

SPECTRAL FEATURES are crown-minus-ring (prompt3 rule 5). The background ring alone
classifies at 97% of crown skill at the coarsest level and is the most temporally
repeatable footprint of the six, so raw crown spectra partly measure the ground a tree
was planted in rather than the tree.

CV. `block1km` is the headline and `lodo` the transfer test. `random` is diagnostic only
and is reported, where run, as optimistic. `xy_only` is the shortcut control that
quantifies how much of any result is just "species are planted in patches".

Usage:
  python -m treespec.lidar_classify --target genus --scheme block1km --out <dir>
  python -m treespec.lidar_classify --collect --out <dir>
"""
import argparse, json, os, re, time
import numpy as np, pandas as pd

from treespec import paths
from treespec.pilots import clf, folds, metrics, EXCLUDE

WORK = os.environ.get("TREESPEC_LIDAR_WORK", "/scratch/xe2/jb5097/tree-species-full-nora")
STRUCT_CSV = "output/lidar/crown_structure_2020_2025.csv"
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


# ------------------------------------------------------------------ feature assembly
SIZE_COLS = ["p95_2020", "hmax_2020", "hmean_2020", "area_m2"]
ARCH_BASE = ["rumple_2020", "crown_depth_2020", "hskew_2020", "hkurt_2020", "hsd_2020",
             "mean_returns_per_pulse_2020"]
PHEN_COLS = ["cover_2020", "gapfrac_2020", "density_2020", "n_returns_2020", "n_canopy_2020",
             "strat_0_2_2020", "strat_2_5_2020", "strat_5_10_2020", "strat_10_15_2020",
             "strat_15_20_2020", "strat_20_100_2020"]


def add_shape(df):
    """Scale-free percentile ratios, so ARCH describes form rather than size."""
    made = []
    p95 = df["p95_2020"].replace(0, np.nan)
    for p in ("p10", "p25", "p50", "p75", "p90"):
        c = f"shape_{p}_over_p95"
        df[c] = df[f"{p}_2020"] / p95
        made.append(c)
    return made


def load_structural():
    s = pd.read_csv(STRUCT_CSV, low_memory=False)
    shape = add_shape(s)
    blocks = {"size": [c for c in SIZE_COLS if c in s.columns],
              "arch": [c for c in ARCH_BASE if c in s.columns] + shape,
              "phen": [c for c in PHEN_COLS if c in s.columns]}
    keep = ["lab", "sp_list", "genus", "leaf_habit", "district", "tier", "core_panel",
            "cx", "cy", "area_m2"]
    keep = [c for c in keep if c in s.columns]
    cols = sorted(set(sum(blocks.values(), []) + keep))
    return s[cols].copy(), blocks


def load_spectral(labs, years=(2021, 2022, 2023), min_obs=20):
    """Crown-minus-ring monthly composites, averaged over the fully covered years.

    2020 and 2024/25 are excluded: Stage A established that only 2021-2023 have full
    autumn coverage, and mixing a sparse year in would put acquisition depth into the
    features.
    """
    from treespec.pilotlib import attach_store
    meta = pd.DataFrame({"lab": np.asarray(sorted(set(int(l) for l in labs)))})
    crown, cols = attach_store(meta, geometry="crown", years=years, min_obs=min_obs)
    ring, _ = attach_store(meta, geometry="ring", years=years, min_obs=min_obs)
    ring = ring.set_index("lab")
    common = [c for c in cols if c in ring.columns]
    out = crown[["lab", "n_obs"]].copy()
    cr = crown.set_index("lab")
    diff = cr[common].subtract(ring.reindex(cr.index)[common])
    diff.columns = [f"cmr_{c}" for c in common]
    out = out.join(diff.reset_index(drop=True))
    log(f"spectral: {len(out)} crowns x {len(diff.columns)} crown-minus-ring features")
    return out, list(diff.columns)


def build(min_n=300):
    s, blocks = load_structural()
    sp, spec_cols = load_spectral(s.lab.values)
    df = s.merge(sp, on="lab", how="inner")
    df = df[~df.sp_list.isin(EXCLUDE) & ~df.sp_list.astype(str).str.endswith("_sp.")]
    vc = df.sp_list.value_counts()
    df = df[df.sp_list.isin(vc[vc >= min_n].index)].reset_index(drop=True)

    # block_1km / block_500m / street are needed by pilots.folds
    qa = os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv")
    if os.path.exists(qa):
        q = pd.read_csv(qa)
        df = df.merge(q[[c for c in ("lab", "street") if c in q.columns]], on="lab", how="left")
    for size, col in ((1000, "block_1km"), (500, "block_500m")):
        df[col] = (np.floor(df.cx / size).astype(int).astype(str) + "_" +
                   np.floor(df.cy / size).astype(int).astype(str))
    if "street" not in df.columns:
        df["street"] = df["block_500m"]

    blocks["spectral"] = spec_cols
    blocks["xy_only"] = ["cx", "cy"]
    log(f"{len(df)} crowns, {df.sp_list.nunique()} species; blocks "
        f"{ {k: len(v) for k, v in blocks.items()} }")
    return df, blocks


def feature_sets(blocks):
    """The comparisons that answer the question, in increasing order of information."""
    st = blocks["size"] + blocks["arch"] + blocks["phen"]
    return {
        "xy_only": blocks["xy_only"],
        "size_only": blocks["size"],                       # the old two-scalar test, fairly
        "structural": st,
        "structural_arch": blocks["size"] + blocks["arch"],  # portable structure
        "spectral": blocks["spectral"],
        "spectral+structural": blocks["spectral"] + st,
        "spectral+arch": blocks["spectral"] + blocks["size"] + blocks["arch"],
    }


def targets(df):
    """Deliverable levels. Native/exotic is deliberately absent — see the module docstring."""
    out = {}
    hab = df["leaf_habit"].fillna("unknown").values
    ok = np.isin(hab, ["deciduous", "evergreen"])
    l, y = np.unique(hab[ok], return_inverse=True)
    yy = np.full(len(df), -1); yy[ok] = y
    out["leaf_habit"] = (yy, l, ok)
    for name, col in (("genus", "genus"), ("species", "sp_list")):
        l, y = np.unique(df[col].values, return_inverse=True)
        out[name] = (y, l, np.ones(len(df), bool))
    euc = df["genus"].values == "Eucalyptus"
    if euc.sum() > 100:
        l, y = np.unique(df.loc[euc, "sp_list"].values, return_inverse=True)
        yy = np.full(len(df), -1); yy[euc] = y
        out["eucalyptus_only"] = (yy, l, euc)
    return out


# ------------------------------------------------------------------ evaluation
def run(df, feats, y, usable, scheme, k=5, iters=200, seed=0, perm_groups=None, n_rep=3):
    """Blocked CV plus permutation importance measured on the held-out fold only.

    Importance is computed out-of-fold because in-fold importance rewards a feature for
    memorising the training split, which with spatially clustered plantings is exactly the
    failure mode this project has fallen into before.
    """
    sub = df[usable].reset_index(drop=True)
    yy = y[usable]
    X = sub[feats].to_numpy(np.float32)
    n_cls = int(yy.max()) + 1
    yp = np.full(len(yy), -1)
    imp = {g: [] for g in (perm_groups or {})}
    rng = np.random.default_rng(seed)
    for tr, te in folds(scheme, sub, yy, k=k, seed=seed):
        m = clf(seed, iters=iters).fit(X[tr], yy[tr])
        yp[te] = m.predict(X[te])
        if perm_groups:
            base = metrics(yy[te], yp[te], n_cls)["macro_f1"]
            for g, cols in perm_groups.items():
                idx = [feats.index(c) for c in cols if c in feats]
                if not idx:
                    continue
                drops = []
                for _ in range(n_rep):
                    Xp = X[te].copy()
                    for j in idx:
                        Xp[:, j] = Xp[rng.permutation(len(te)), j]
                    drops.append(base - metrics(yy[te], m.predict(Xp), n_cls)["macro_f1"])
                imp[g].append(float(np.mean(drops)))
    res = metrics(yy, yp, n_cls)
    res["n"] = int(len(yy)); res["n_classes"] = n_cls
    if perm_groups:
        res["perm_importance_macro_f1_drop"] = {g: float(np.mean(v)) for g, v in imp.items() if v}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="genus")
    ap.add_argument("--scheme", default="block1km")
    ap.add_argument("--out", default=f"{WORK}/stageb")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--min-n", type=int, default=300)
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.collect:
        rows = []
        for f in sorted(os.listdir(a.out)):
            if f.endswith(".json"):
                rows.append(json.load(open(f"{a.out}/{f}")))
        pd.json_normalize(rows).to_csv("output/lidar/feature_importance.csv", index=False)
        log(f"collected {len(rows)} cells -> output/lidar/feature_importance.csv")
        return

    df, blocks = build(min_n=a.min_n)
    tg = targets(df)
    if a.target not in tg:
        log(f"target {a.target} unavailable"); return
    y, labels, usable = tg[a.target]
    sets = feature_sets(blocks)
    groups = {"spectral": blocks["spectral"], "size": blocks["size"],
              "arch": blocks["arch"], "phen": blocks["phen"]}
    for name, feats in sets.items():
        pg = groups if name == "spectral+structural" else None
        r = run(df, feats, y, usable, a.scheme, iters=a.iters, perm_groups=pg)
        r.update({"target": a.target, "scheme": a.scheme, "feature_set": name,
                  "n_features": len(feats)})
        log(f"{a.target:16s} {a.scheme:9s} {name:22s} "
            f"BA {r['balanced_acc']:.3f} F1 {r['macro_f1']:.3f} OA {r['oa']:.3f}")
        json.dump(r, open(f"{a.out}/{a.target}__{a.scheme}__{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
