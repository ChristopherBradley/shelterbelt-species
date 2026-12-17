"""Pilot stage 3 - how much taxonomic information is in the trajectory, and which part of it carries it.

Four progressively harder problems (functional type -> genus -> common species -> common Eucalyptus
species only), each under random and geographically blocked validation, with four model arms:

  xgb_composites    XGBoost on the 180 monthly composites          (feature-based, interpretable)
  hgb_composites    HistGradientBoosting, the tuned step6 config    (continuity with steps 1-7)
  xgb_features      XGBoost on the ~200 named spectral-temporal     (the interpretable arm proper -
                    features of spectempfeat.py                      every column has a stated meaning)
  cnn_series        1-D CNN over the (12 month x 15 signal) cube    (time-series model; convolves in
                                                                     calendar time, so it can use
                                                                     temporal ORDER, which the tree
                                                                     models cannot)

and a temporal-information ablation, which is the part that decides whether the time series is doing
anything at all:

  annual_mean       the 15 signals averaged over the year - no temporal information whatsoever
  summer_winter     two seasonal means - minimal temporal information
  shuffled          the 12 months randomly permuted per crown - same marginal distribution, no order
  bands4            only blue/green/red/NIR monthly composites - what the 4 extra SuperDove bands buy
  single month m    one month's 15 signals, scanned over all 12 months
  xy_only           the crown's x and y coordinates and nothing else - the planting-location
                    shortcut measured rather than assumed. This is the ONLY place in the project
                    where coordinates enter a feature matrix, and it exists so every spectral
                    number can be read against it.

Accuracy alone is explicitly not the deliverable, so every arm saves out-of-fold probabilities and
the tree arms save gain importance aggregated to (signal x calendar month), which is the
"which bands and which time of year" answer.

Every sub-analysis writes its own JSON and skips if that file exists, so the job is resumable.

Usage: python -m treespec.stage3_taxonomy --out output/pilot/stage3
"""
import argparse, json, os, time
import numpy as np, pandas as pd

from treespec import features, spectempfeat, store
from treespec.pilotlib import (plt_, titled, crown_meta, attach_store, monthly_cube, impute, targets,
                               save_json, log, folds, metrics, C1, C2, C3, C4, INK2, INK3, MONTHS, ALL_FEATS)

LEVELS = ["functional_type", "native_exotic", "genus", "eucalyptus_only", "species"]
SCHEMES = ["random", "block1km", "lodo"]

# Cost control. A 44-class fit on ~97k crowns costs roughly eight times a 3-class one, and the full
# 5 levels x 3 schemes x 8 arms grid does not fit in a sensible walltime. The species level therefore
# runs the two arms that answer the question the pilot actually asks there - is a time-series model
# better than a feature model - plus the ablations under blocked validation only. Everything coarser
# runs the complete grid. Species is ordered LAST so that a timeout costs the most expensive and least
# decision-relevant cells, not the cheap ones.
FULL_GRID = ("functional_type", "native_exotic", "genus", "eucalyptus_only")


# ------------------------------------------------------------------------------------------------
# models
# ------------------------------------------------------------------------------------------------
def make_xgb(n_cls, seed=0, n_jobs=None, n_features=None):
    """Gradient-boosted trees. `n_features` relaxes two defaults that are sensible for the 180-column
    composite matrix and crippling for a very narrow one.

    colsample_bytree=0.7 on a TWO-column matrix (the xy_only control) gives each tree ~1.4 columns, so
    many trees see only cx or only cy and cannot partition 2-D space at all; max_depth=6 then caps the
    spatial resolution on top of that. A control arm handicapped by the main arm's hyperparameters
    understates the shortcut it exists to measure, so below 10 columns we use every column and allow
    deeper trees. This is the same failure mode as leaving the control unbalanced while the other arms
    are balanced.
    """
    import xgboost as xgb
    narrow = n_features is not None and n_features < 10
    return xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.06, max_depth=10 if narrow else 6, subsample=0.8,
        colsample_bytree=1.0 if narrow else 0.7,
        reg_lambda=1.0, min_child_weight=5, tree_method="hist", n_jobs=n_jobs or int(os.environ.get("NCPUS", 8)),
        objective="multi:softprob" if n_cls > 2 else "binary:logistic", num_class=n_cls if n_cls > 2 else None,
        random_state=seed, verbosity=0, eval_metric="mlogloss" if n_cls > 2 else "logloss")


def make_hgb(n_cls, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    # step6's tuned configuration (output/experiment/steps/step6.json)
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.03, max_leaf_nodes=31,
                                          min_samples_leaf=50, l2_regularization=1.0, max_features=0.7,
                                          class_weight="balanced", random_state=seed, early_stopping=False)


class CNN:
    """Small 1-D CNN over the calendar-month axis.

    Kept deliberately small (3 conv blocks, ~40k parameters): with 96k crowns and 12 time steps the
    question is whether temporal ORDER helps, not whether a large network can be fitted. Circular
    padding, because the calendar year wraps - December is adjacent to January.
    """

    def __init__(self, n_cls, n_sig, seed=0, epochs=30, bs=512, lr=3e-3, weight=None):
        self.n_cls, self.n_sig, self.seed, self.epochs, self.bs, self.lr = n_cls, n_sig, seed, epochs, bs, lr
        self.weight = weight

    def _build(self):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed)
        ch = 64
        return nn.Sequential(
            nn.Conv1d(self.n_sig, ch, 3, padding=1, padding_mode="circular"), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=2, dilation=2, padding_mode="circular"), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1, padding_mode="circular"), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(ch, self.n_cls))

    def fit(self, X, y):
        import torch, torch.nn as nn
        torch.set_num_threads(int(os.environ.get("NCPUS", 8)))
        self.mu = X.reshape(-1, X.shape[-1]).mean(0); self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        Xt = torch.tensor(((X - self.mu) / self.sd).transpose(0, 2, 1), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)
        self.net = self._build()
        cnt = np.bincount(y, minlength=self.n_cls).astype(np.float32)
        w = torch.tensor(np.where(cnt > 0, cnt.sum() / (self.n_cls * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * max(1, len(Xt) // self.bs + 1))
        lossf = nn.CrossEntropyLoss(weight=w)
        self.net.train()
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.bs):
                b = perm[i:i + self.bs]
                opt.zero_grad()
                loss = lossf(self.net(Xt[b]), yt[b])
                loss.backward(); opt.step()
                try: sched.step()
                except Exception: pass
        return self

    def predict_proba(self, X):
        import torch
        self.net.eval()
        Xt = torch.tensor(((X - self.mu) / self.sd).transpose(0, 2, 1), dtype=torch.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(Xt), 4096):
                out.append(torch.softmax(self.net(Xt[i:i + 4096]), 1).numpy())
        return np.vstack(out)


# ------------------------------------------------------------------------------------------------
# cross-validation that keeps OOF probabilities and importance
# ------------------------------------------------------------------------------------------------
def cv_oof(kind, X, y, df, scheme, n_cls, k=5, seed=0, want_importance=False):
    P = np.zeros((len(y), n_cls), np.float32)
    scored = np.zeros(len(y), bool)
    imp = np.zeros(X.shape[1] if X.ndim == 2 else 0, np.float64)
    for fi, (tr, te) in enumerate(folds("lodo" if scheme.startswith("lodo") else scheme, df, y, k, seed)):
        if len(np.unique(y[tr])) < 2:
            continue
        cls = np.unique(y[tr])
        remap = -np.ones(n_cls, int); remap[cls] = np.arange(len(cls))
        ytr = remap[y[tr]]
        if kind == "xgb":
            # balanced sample weights, to match HistGB's class_weight="balanced" and the CNN's
            # weighted loss. Without this the arms are not comparable on balanced accuracy: the
            # unweighted XGBoost scored 0.757 against HistGB's 0.806 on the same features purely
            # because the other two arms were reweighting the classes.
            cnt = np.bincount(ytr, minlength=len(cls)).astype(np.float64)
            w = np.where(cnt > 0, len(ytr) / (len(cls) * np.maximum(cnt, 1)), 0.0)[ytr]
            m = make_xgb(len(cls), seed, n_features=X.shape[1]).fit(X[tr], ytr, sample_weight=w)
            pr = m.predict_proba(X[te])
            if want_importance:
                # feature_importances_ rather than get_booster().get_score(): the booster's score dict
                # is keyed by feature name and comes back empty for a numpy-fed multiclass model,
                # which silently produced an all-zero importance grid.
                gains = np.asarray(m.feature_importances_, np.float64)
                imp[: len(gains)] += gains
        elif kind == "hgb":
            m = make_hgb(len(cls), seed).fit(X[tr], ytr)
            pr = m.predict_proba(X[te])
        elif kind == "cnn":
            m = CNN(len(cls), X.shape[2], seed).fit(X[tr], ytr)
            pr = m.predict_proba(X[te])
        else:
            raise ValueError(kind)
        pr = np.atleast_2d(pr)
        if pr.shape[1] == 1:
            pr = np.c_[1 - pr, pr]
        P[np.ix_(te, cls)] = pr
        scored[te] = True
        log(f"    {kind}/{scheme} fold{fi}: train {len(tr)} test {len(te)}")
    return P, scored, imp


def score_all(y, P, scored, n_cls, labels):
    if scored.sum() == 0:
        return None
    yp = P[scored].argmax(1); yt = y[scored]
    from sklearn.metrics import f1_score, recall_score
    out = metrics(yt, yp, n_cls) | {"n_scored": int(scored.sum())}
    out["per_class_recall"] = dict(zip(labels, recall_score(yt, yp, average=None, labels=range(n_cls), zero_division=0).tolist()))
    out["per_class_f1"] = dict(zip(labels, f1_score(yt, yp, average=None, labels=range(n_cls), zero_division=0).tolist()))
    # top-k, the "is the evidence present but outranked" diagnostic
    if n_cls > 3:
        ordr = np.argsort(-P[scored], 1)
        for kk in (2, 3, 5):
            out[f"top{kk}"] = float(np.mean([yt[i] in ordr[i, :kk] for i in range(len(yt))]))
    return out


# ------------------------------------------------------------------------------------------------
# feature matrices
# ------------------------------------------------------------------------------------------------
def build_views(df, cols, st_names, seed=0):
    """{name: (X, kind, column names)} for every model arm and ablation."""
    cube = monthly_cube(df)                       # (C, 12, 15)
    Xc = impute(df[cols].values)
    sig = ALL_FEATS
    views = {}
    views["composites"] = (Xc, "2d", cols)
    views["features"] = (impute(df[st_names].values), "2d", st_names)
    views["series"] = (np.nan_to_num(cube - np.nanmean(cube, axis=(0, 1)), nan=0.0).astype(np.float32), "3d", sig)
    with np.errstate(invalid="ignore"):
        views["annual_mean"] = (impute(np.nanmean(cube, 1)), "2d", [f"{s}_annualmean" for s in sig])
        sw = np.concatenate([np.nanmean(cube[:, [11, 0, 1], :], 1), np.nanmean(cube[:, [5, 6, 7], :], 1)], 1)
        views["summer_winter"] = (impute(sw), "2d", [f"{s}_summer" for s in sig] + [f"{s}_winter" for s in sig])
    rng = np.random.default_rng(seed)
    perm = np.argsort(rng.random((len(df), 12)), axis=1)
    sh = np.take_along_axis(cube, perm[:, :, None], axis=1)
    views["shuffled"] = (impute(sh.reshape(len(df), -1)), "2d", [f"shuf{i}" for i in range(12 * len(sig))])
    keep4 = [c for c in cols if c.split("_m")[0] in ("blue", "green", "red", "nir")]
    views["bands4"] = (impute(df[keep4].values), "2d", keep4)
    # The coordinate control. Canberra was planted street by street, so crown x/y predicts species
    # without any canopy information at all. This arm exists ONLY to measure that shortcut: it is the
    # reference against which every spectral number has to be read, and it is the one place in the
    # project where coordinates are allowed into a feature matrix.
    views["xy_only"] = (np.c_[df["cx"].values, df["cy"].values].astype(np.float32), "2d", ["cx", "cy"])
    for m in range(12):
        views[f"month{m+1:02d}"] = (impute(cube[:, m, :]), "2d", [f"{s}_m{m+1:02d}" for s in sig])
    return views


def importance_grid(imp, colnames, sig=ALL_FEATS):
    """Gain importance folded onto (signal x calendar month)."""
    G = np.zeros((len(sig), 12))
    for v, c in zip(imp, colnames):
        if "_m" in c and c.rsplit("_m", 1)[1].isdigit():
            s, m = c.rsplit("_m", 1)
            if s in sig:
                G[sig.index(s), int(m) - 1] += v
    return G / max(G.sum(), 1e-9)


# ------------------------------------------------------------------------------------------------
def run_cell(out, tag, kind, X, y, df, scheme, n_cls, labels, colnames, want_imp):
    f = f"{out}/cells/{tag}.json"
    if os.path.exists(f):
        return json.load(open(f))
    os.makedirs(f"{out}/cells", exist_ok=True)
    t0 = time.time()
    P, scored, imp = cv_oof(kind, X, y, df, scheme, n_cls, want_importance=want_imp)
    r = score_all(y, P, scored, n_cls, labels)
    if r is None:
        return None
    r["minutes"] = round((time.time() - t0) / 60, 2)
    if want_imp and imp.size:
        r["importance_grid"] = importance_grid(imp, colnames).tolist()
        r["top_features"] = sorted(zip(colnames, imp.tolist()), key=lambda z: -z[1])[:30]
    np.savez_compressed(f"{out}/cells/oof_{tag}.npz", lab=df["lab"].values, y=y, P=P, scored=scored,
                        classes=np.array(labels, dtype=object))
    json.dump(r, open(f, "w"), indent=2)
    log(f"  {tag}: BA {r['balanced_acc']:.3f} F1 {r['macro_f1']:.3f} OA {r['oa']:.3f} ({r['minutes']:.1f} min)")
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage3")
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--min_n", type=int, default=300)
    p.add_argument("--levels", default=",".join(LEVELS))
    p.add_argument("--schemes", default=",".join(SCHEMES))
    p.add_argument("--skip_month_scan", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    meta = crown_meta(min_n=a.min_n)
    df, cols = attach_store(meta, "crown", (a.year,))
    st_names, interp = spectempfeat.build(df)
    interp.to_csv(f"{a.out}/feature_table.csv", index=False)
    log(f"{len(df)} crowns, {df.sp_list.nunique()} species, {len(cols)} composites, {len(st_names)} named features")

    views = build_views(df, cols, st_names)
    tg = targets(df)
    results = {}

    ARMS = [("xgb_composites", "xgb", "composites", True),
            ("hgb_composites", "hgb", "composites", False),
            ("xgb_features", "xgb", "features", True),
            ("cnn_series", "cnn", "series", False)]
    ABL = [("annual_mean", "xgb", "annual_mean", False), ("summer_winter", "xgb", "summer_winter", False),
           ("shuffled", "xgb", "shuffled", False), ("bands4", "xgb", "bands4", True),
           ("xy_only", "xgb", "xy_only", False)]

    for level in a.levels.split(","):
        t = tg[level]
        y, labels = t[0], t[1]
        keep = t[2] if len(t) > 2 else np.ones(len(df), bool)
        d = df[keep].reset_index(drop=True); yy = y[keep]
        if len(np.unique(yy)) < 2:
            continue
        n_cls = len(labels)
        full = level in FULL_GRID
        log(f"LEVEL {level}: {len(d)} crowns, {n_cls} classes ({'full grid' if full else 'reduced grid'})")
        for scheme in a.schemes.split(","):
            plan = ARMS + ABL if full else (
                [x for x in ARMS if x[0] in ("xgb_composites", "cnn_series")] +
                (ABL if scheme == "block1km" else []))
            for name, kind, view, want_imp in plan:
                X, vk, cn = views[view]
                Xs = X[keep]
                r = run_cell(a.out, f"{level}__{scheme}__{name}", kind, Xs, yy, d, scheme, n_cls,
                             labels.tolist(), cn, want_imp)
                if r:
                    results[(level, scheme, name)] = r
        if not a.skip_month_scan and level in ("functional_type", "genus"):
            for m in range(12):
                X, vk, cn = views[f"month{m+1:02d}"]
                r = run_cell(a.out, f"{level}__block1km__month{m+1:02d}", "xgb", X[keep], yy, d,
                             "block1km", n_cls, labels.tolist(), cn, False)
                if r:
                    results[(level, "block1km", f"month{m+1:02d}")] = r

    rows = [dict(level=l, scheme=s, arm=n, **{k: v for k, v in r.items()
                 if isinstance(v, (int, float))}) for (l, s, n), r in results.items()]
    pd.DataFrame(rows).to_csv(f"{a.out}/results.csv", index=False)
    save_json(f"{a.out}/summary.json", dict(n_crowns=int(len(df)), n_species=int(df.sp_list.nunique()),
                                            levels=a.levels.split(","), schemes=a.schemes.split(",")))
    log("stage 3 cells done -> figures via treespec.stage3_fig")


if __name__ == "__main__":
    main()
