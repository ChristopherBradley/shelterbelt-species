"""Figures and the separability analysis for pilot stage 3.

Reads the cells treespec.stage3_taxonomy wrote (JSON metrics + out-of-fold probabilities), so it can
be re-run without refitting anything. Produces:

  fig3_1  model comparison across the taxonomic hierarchy and both validation schemes
  fig3_2  temporal-information ablation, including the single-month scan
  fig3_3  gain importance folded onto signal x calendar month
  fig3_4  confusion structure at every level
  fig3_5  species separability: which taxa are easy or hard, and what explains it

and separability.csv, the per-species table behind fig3_5.

Usage: python -m treespec.stage3_fig --out output/pilot/stage3
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

from treespec.pilotlib import (plt_, titled, crown_meta, attach_store, save_json, log,
                               C1, C2, C3, C4, INK2, INK3, MONTHS, ALL_FEATS)

ARMS = ["xgb_composites", "hgb_composites", "xgb_features", "cnn_series"]
ABL = ["xgb_composites", "summer_winter", "annual_mean", "shuffled", "bands4"]
ABL_NICE = {"xgb_composites": "12 monthly composites\n(full time series)", "summer_winter": "summer + winter\nmeans only",
            "annual_mean": "annual mean\n(no temporal info)", "shuffled": "months shuffled\n(order destroyed)",
            "bands4": "4 bands only\n(blue/green/red/NIR)"}
LEVEL_NICE = {"functional_type": "functional type (3)", "native_exotic": "native / exotic (2)",
              "genus": "genus", "species": "species", "eucalyptus_only": "Eucalyptus species only"}


def load_cells(out):
    rows = []
    for f in sorted(glob.glob(f"{out}/cells/*.json")):
        b = os.path.basename(f)[:-5]
        if b.count("__") != 2:
            continue
        level, scheme, arm = b.split("__")
        r = json.load(open(f))
        rows.append(dict(level=level, scheme=scheme, arm=arm, balanced_acc=r["balanced_acc"],
                         macro_f1=r["macro_f1"], oa=r["oa"], n_scored=r.get("n_scored"),
                         minutes=r.get("minutes"), file=f))
    return pd.DataFrame(rows)


def fig_models(out, t):
    plt = plt_()
    schemes = [s for s in ("random", "block1km", "lodo") if s in set(t["scheme"])]
    fig, axes = plt.subplots(1, len(schemes), figsize=(4.4 * len(schemes), 4.0), squeeze=False)
    levels = [l for l in LEVEL_NICE if l in set(t["level"])]
    for k, sc in enumerate(schemes):
        ax = axes[0][k]
        sub = t[(t["scheme"] == sc) & (t["arm"].isin(ARMS))]
        x = np.arange(len(levels)); w = 0.8 / len(ARMS)
        for j, arm in enumerate(ARMS):
            v = [sub[(sub.level == l) & (sub.arm == arm)]["balanced_acc"].max() if
                 len(sub[(sub.level == l) & (sub.arm == arm)]) else np.nan for l in levels]
            ax.bar(x + j * w - 0.4 + w / 2, v, w, label=arm, color=[C1, C2, C3, C4][j])
        ax.set_xticks(x); ax.set_xticklabels([LEVEL_NICE[l] for l in levels], rotation=25, fontsize=7)
        ax.set_ylabel("balanced accuracy"); ax.set_title(sc)
        if k == 0:
            ax.legend(fontsize=7)
    titled(fig, "Stage 3 — taxonomic information, by model family and validation scheme",
           "the interpretable feature arm uses ~200 named spectral-temporal statistics; "
           "the CNN convolves in calendar time and is the only arm that can use temporal ORDER")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_1_models.png"); plt.close(fig)


def fig_ablation(out, t):
    plt = plt_()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0))
    levels = [l for l in LEVEL_NICE if l in set(t["level"])]
    sub = t[(t["scheme"] == "block1km") & (t["arm"].isin(ABL))]
    x = np.arange(len(levels)); w = 0.8 / len(ABL)
    for j, arm in enumerate(ABL):
        v = [sub[(sub.level == l) & (sub.arm == arm)]["balanced_acc"].max() if
             len(sub[(sub.level == l) & (sub.arm == arm)]) else np.nan for l in levels]
        ax[0].bar(x + j * w - 0.4 + w / 2, v, w, label=ABL_NICE[arm])
    ax[0].set_xticks(x); ax[0].set_xticklabels([LEVEL_NICE[l] for l in levels], rotation=25, fontsize=7)
    ax[0].set_ylabel("balanced accuracy (1 km blocked)"); ax[0].legend(fontsize=6.6, ncols=2)
    ax[0].set_title("does the time series add anything?")
    mon = t[t["arm"].str.startswith("month") & (t["scheme"] == "block1km")]
    for lv, c in zip(("functional_type", "genus"), (C1, C3)):
        s = mon[mon["level"] == lv].copy()
        if not len(s):
            continue
        s["m"] = s["arm"].str[5:].astype(int)
        s = s.sort_values("m")
        ax[1].plot(s["m"], s["balanced_acc"], "o-", color=c, ms=4, lw=1.4, label=lv)
        full = t[(t.level == lv) & (t.scheme == "block1km") & (t.arm == "xgb_composites")]["balanced_acc"]
        if len(full):
            ax[1].axhline(full.max(), color=c, ls="--", lw=0.9)
    ax[1].set_xticks(range(1, 13)); ax[1].set_xticklabels(MONTHS)
    ax[1].set_xlabel("single month used on its own"); ax[1].set_ylabel("balanced accuracy (1 km blocked)")
    ax[1].set_title("which single month carries most information\n(dashed = the full 12-month series)")
    ax[1].legend(fontsize=7)
    titled(fig, "Stage 3 — temporal-information ablation",
           "shuffling the months keeps every marginal distribution and destroys only the ORDER, "
           "so the gap between it and the full series is what temporal ordering is worth")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_2_ablation.png"); plt.close(fig)


def fig_importance(out):
    plt = plt_()
    cells = [(l, f"{out}/cells/{l}__block1km__xgb_composites.json")
             for l in ("functional_type", "native_exotic", "genus", "species")]
    cells = [(l, f) for l, f in cells if os.path.exists(f)]
    if not cells:
        return
    fig, axes = plt.subplots(1, len(cells), figsize=(3.3 * len(cells), 3.9), squeeze=False)
    for k, (lv, f) in enumerate(cells):
        r = json.load(open(f))
        if "importance_grid" not in r:
            axes[0][k].axis("off"); continue
        G = np.array(r["importance_grid"])
        ax = axes[0][k]
        im = ax.imshow(G, cmap="magma_r", aspect="auto")
        ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS, fontsize=7)
        ax.set_yticks(range(len(ALL_FEATS))); ax.set_yticklabels(ALL_FEATS, fontsize=6.6)
        ax.set_title(LEVEL_NICE.get(lv, lv), fontsize=8.5); ax.grid(False)
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    titled(fig, "Stage 3 — which spectral bands and which months the model actually uses",
           "XGBoost gain importance summed over folds and folded onto signal x calendar month, "
           "normalised to sum to 1 within each panel")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_3_importance.png"); plt.close(fig)


def fig_confusion(out):
    plt = plt_()
    want = [("functional_type", "block1km"), ("genus", "block1km"), ("species", "block1km"),
            ("eucalyptus_only", "block1km")]
    have = [(l, s) for l, s in want if os.path.exists(f"{out}/cells/oof_{l}__{s}__xgb_composites.npz")]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(4.0 * len(have), 4.2), squeeze=False)
    for k, (lv, sc) in enumerate(have):
        z = np.load(f"{out}/cells/oof_{lv}__{sc}__xgb_composites.npz", allow_pickle=True)
        y, P, scored = z["y"], z["P"], z["scored"]
        cls = [str(c) for c in z["classes"]]
        yp = P[scored].argmax(1); yt = y[scored]
        n = len(cls)
        M = np.zeros((n, n))
        np.add.at(M, (yt, yp), 1)
        M = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax = axes[0][k]
        im = ax.imshow(M, cmap="magma_r", vmin=0, vmax=1)
        step = max(1, n // 25)
        ax.set_xticks(range(0, n, step)); ax.set_xticklabels([cls[i].replace("_", " ")[:18] for i in range(0, n, step)],
                                                            rotation=90, fontsize=5.5)
        ax.set_yticks(range(0, n, step)); ax.set_yticklabels([cls[i].replace("_", " ")[:18] for i in range(0, n, step)],
                                                            fontsize=5.5)
        ax.set_title(f"{LEVEL_NICE.get(lv, lv)} — {sc}", fontsize=8.5); ax.grid(False)
        if n <= 6:
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if M[i, j] > 0.5 else "#333")
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    titled(fig, "Stage 3 — confusion structure",
           "rows = true class, normalised to sum to 1; out-of-fold predictions from the XGBoost composites arm")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_4_confusion.png"); plt.close(fig)


# ------------------------------------------------------------------------------------------------
# separability: which taxa are unusually easy or hard, and what explains it
# ------------------------------------------------------------------------------------------------
def separability(out, year=2023, min_n=300):
    f = f"{out}/cells/oof_species__block1km__xgb_composites.npz"
    if not os.path.exists(f):
        log("no species OOF — separability skipped"); return None
    z = np.load(f, allow_pickle=True)
    y, P, scored, labs = z["y"], z["P"], z["scored"], z["lab"]
    cls = [str(c) for c in z["classes"]]
    from sklearn.metrics import f1_score, recall_score
    yp = P[scored].argmax(1); yt = y[scored]
    f1 = f1_score(yt, yp, average=None, labels=range(len(cls)), zero_division=0)
    rec = recall_score(yt, yp, average=None, labels=range(len(cls)), zero_division=0)

    meta = crown_meta(min_n=min_n)
    df, cols = attach_store(meta, "crown", (year,))
    df = df[df["lab"].isin(labs)].reset_index(drop=True)
    X = df[cols].values
    sp = df["sp_list"].values
    cent, spread = {}, {}
    for c in cls:
        m = sp == c
        if m.sum() < 5:
            continue
        with np.errstate(invalid="ignore"):
            cent[c] = np.nanmean(X[m], 0); spread[c] = np.nanstd(X[m], 0)
    keys = [c for c in cls if c in cent]
    C = np.vstack([cent[c] for c in keys])
    S = np.vstack([spread[c] for c in keys])
    ok = np.isfinite(C).all(0)
    D = np.sqrt(((C[:, None, ok] - C[None, :, ok]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nearest = [keys[i] for i in D.argmin(1)]
    nn_dist = D.min(1)
    rows = []
    for i, c in enumerate(keys):
        j = cls.index(c)
        m = sp == c
        rows.append(dict(species=c, genus=c.split("_")[0], n_crowns=int(m.sum()),
                         f1=float(f1[j]), recall=float(rec[j]),
                         median_area_m2=float(np.nanmedian(df["area_m2"].values[m])),
                         median_height_m=float(np.nanmedian(df["max_height"].values[m])),
                         n_districts=int(pd.Series(df["district"].values[m]).nunique()),
                         top_district_share=float(pd.Series(df["district"].values[m]).value_counts(normalize=True).iloc[0]),
                         within_sd=float(np.nanmean(S[i][ok])),
                         nearest_species=nearest[i], nearest_distance=float(nn_dist[i]),
                         separation_ratio=float(nn_dist[i] / max(np.nanmean(S[i][ok]) * np.sqrt(ok.sum()), 1e-9))))
    t = pd.DataFrame(rows).sort_values("f1", ascending=False)
    t.to_csv(f"{out}/separability.csv", index=False)

    # which band-months separate each extreme species from its nearest neighbour
    detail = []
    idx = {c: i for i, c in enumerate(keys)}
    for c in list(t["species"][:5]) + list(t["species"][-5:]):
        i = idx[c]; jn = idx[t.set_index("species").loc[c, "nearest_species"]]
        with np.errstate(invalid="ignore"):
            d = np.abs(C[i] - C[jn]) / np.maximum(np.sqrt((S[i] ** 2 + S[jn] ** 2) / 2), 1e-9)
        top = np.argsort(-np.nan_to_num(d))[:8]
        detail.append(dict(species=c, easy=c in list(t["species"][:5]),
                           nearest=keys[jn],
                           top_discriminating=[(cols[k], round(float(d[k]), 3)) for k in top]))
    save_json(f"{out}/separability_detail.json", detail)

    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    ts = t.sort_values("f1")
    ax[0].barh(range(len(ts)), ts["f1"], color=[C3 if g == "Eucalyptus" else C1 for g in ts["genus"]], height=0.75)
    ax[0].set_yticks(range(len(ts))); ax[0].set_yticklabels(ts["species"].str.replace("_", " "), fontsize=5.6)
    ax[0].set_xlabel("per-species F1 (1 km blocked)")
    ax[0].set_title("green = Eucalyptus")
    for k, (xcol, lab) in enumerate([("n_crowns", "crowns (log)"), ("separation_ratio", "separation ratio\n(distance to nearest species / within-species spread)")]):
        v = t[xcol].values
        if xcol == "n_crowns":
            v = np.log10(v)
        ax[k + 1].plot(v, t["f1"], "o", ms=4, color=C1, alpha=0.75)
        r = np.corrcoef(v[np.isfinite(v)], t["f1"].values[np.isfinite(v)])[0, 1]
        ax[k + 1].set_xlabel(lab); ax[k + 1].set_ylabel("F1")
        ax[k + 1].set_title(f"r = {r:.2f}")
    titled(fig, "Stage 3 — which species are easy, which are hard, and why",
           "separation ratio is a purely geometric quantity computed from the feature space, "
           "independent of the classifier")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_5_separability.png"); plt.close(fig)
    log(f"separability: easiest {list(t['species'][:3])}, hardest {list(t['species'][-3:])}")
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/stage3")
    p.add_argument("--year", type=int, default=2023)
    a = p.parse_args()
    t = load_cells(a.out)
    if not len(t):
        log("no cells found"); return
    t.to_csv(f"{a.out}/results.csv", index=False)
    fig_models(a.out, t); fig_ablation(a.out, t); fig_importance(a.out); fig_confusion(a.out)
    sep = separability(a.out, a.year)
    temporal = {}
    for lv in t["level"].unique():
        s = t[(t.level == lv) & (t.scheme == "block1km")]
        full = s[s.arm == "xgb_composites"]["balanced_acc"].max()
        for arm in ("annual_mean", "shuffled", "summer_winter", "bands4"):
            v = s[s.arm == arm]["balanced_acc"].max()
            if np.isfinite(v) and np.isfinite(full):
                temporal.setdefault(lv, {})[arm] = dict(ba=float(v), delta_vs_full=float(v - full))
        best_m = s[s.arm.str.startswith("month")].sort_values("balanced_acc", ascending=False).head(1)
        if len(best_m):
            temporal.setdefault(lv, {})["best_single_month"] = dict(
                month=str(best_m["arm"].iloc[0]), ba=float(best_m["balanced_acc"].iloc[0]),
                delta_vs_full=float(best_m["balanced_acc"].iloc[0] - full))
    save_json(f"{a.out}/temporal_ablation.json", temporal)
    log("stage 3 figures done")


if __name__ == "__main__":
    main()
