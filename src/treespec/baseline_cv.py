"""Baseline species classification with gradient boosting under random vs spatially blocked CV.

Usage: python -m treespec.baseline_cv --orders ARBO/7578f778,ARBO/47bcb1be --years 2021,2022,2023 \
         --min-n 200 --bands 8 --cv block1km,random --out results/baseline_arbo.json
"""
import argparse, json, os, re, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import f1_score, accuracy_score, classification_report
from treespec import features, paths


def make_folds(scheme, y, groups, k, seed):
    if scheme == "random":
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    g = groups[scheme]
    rng = np.random.RandomState(seed); ug = np.unique(g); perm = rng.permutation(len(ug))
    remap = dict(zip(ug, perm))
    return list(GroupKFold(k).split(np.zeros(len(y)), y, np.array([remap[v] for v in g])))


def run(args):
    t0 = time.time()
    orders = [tuple(o.split("/")) for o in args.orders.split(",")]
    years = [int(y) for y in args.years.split(",")]
    df = features.build_table(orders, years, bands=args.bands, geometry=args.geometry, with_indices=not args.no_indices)
    meta = features.load_meta()
    df = df.merge(meta, on="lab", how="inner")
    df = df[df["n_obs"] >= args.min_obs]
    df = df[~df["sp_list"].isin(["Unknown_sp."]) & ~df["sp_list"].str.endswith("_sp.")]
    vc = df["sp_list"].value_counts(); keep = vc[vc >= args.min_n].index
    df = df[df["sp_list"].isin(keep)].reset_index(drop=True)
    feat_cols = [c for c in df.columns if re.fullmatch(r".+_m(0[1-9]|1[0-2])", c)]
    X = df[feat_cols].values.astype(np.float32); y_lab, y = np.unique(df["sp_list"].values, return_inverse=True)
    groups = {"block1km": df["block_1km"].values, "block500m": df["block_500m"].values,
              "street": df["street"].fillna(df["block_500m"]).values if "street" in df else df["block_500m"].values}
    print(f"table: {len(df)} crowns, {len(y_lab)} species, {X.shape[1]} features, nan frac {np.isnan(X).mean():.3f}, {time.time()-t0:.0f}s", flush=True)
    results = {"n": int(len(df)), "n_species": int(len(y_lab)), "species": y_lab.tolist(), "class_counts": vc[keep].to_dict(),
               "features": X.shape[1], "orders": args.orders, "years": years, "bands": args.bands, "cv": {}}
    for scheme in args.cv.split(","):
        oas, f1s, per_class = [], [], []
        for seed in range(args.seeds):
            for fi, (tr, te) in enumerate(make_folds(scheme, y, groups, args.k, seed)):
                clf = HistGradientBoostingClassifier(max_iter=args.iters, learning_rate=0.1, max_leaf_nodes=31,
                                                     class_weight="balanced" if args.balanced else None, random_state=seed, early_stopping=False)
                clf.fit(X[tr], y[tr]); p = clf.predict(X[te])
                oa = accuracy_score(y[te], p); f1 = f1_score(y[te], p, average="macro")
                oas.append(oa); f1s.append(f1); per_class.append(f1_score(y[te], p, average=None, labels=range(len(y_lab))))
                print(f"  {scheme} seed{seed} fold{fi}: OA {oa:.3f} macroF1 {f1:.3f} ({time.time()-t0:.0f}s)", flush=True)
        results["cv"][scheme] = {"oa_mean": float(np.mean(oas)), "oa_sd": float(np.std(oas)), "f1_mean": float(np.mean(f1s)),
                                 "f1_sd": float(np.std(f1s)), "per_class_f1": dict(zip(y_lab.tolist(), np.mean(per_class, axis=0).round(3).tolist()))}
        print(f"== {scheme}: OA {np.mean(oas):.3f}±{np.std(oas):.3f} macroF1 {np.mean(f1s):.3f}±{np.std(f1s):.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(results, open(args.out + ".tmp", "w"), indent=1); os.replace(args.out + ".tmp", args.out)
    print(f"Saved: {args.out} total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", required=True); ap.add_argument("--years", default="2021,2022,2023")
    ap.add_argument("--min-n", type=int, default=200); ap.add_argument("--min-obs", type=int, default=20)
    ap.add_argument("--bands", type=int, default=8); ap.add_argument("--geometry", default="crown", choices=features.GEOMETRIES); ap.add_argument("--no-indices", action="store_true")
    ap.add_argument("--cv", default="block1km,random"); ap.add_argument("--k", type=int, default=5); ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--out", required=True)
    run(ap.parse_args())
