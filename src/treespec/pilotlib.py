"""Shared pieces for the pilot stages of prompts/Claude_prompt_v1.docx.

Kept separate from treespec.improve because the pilot asks a different question. improve.py is about
maximising discrimination at the deliverable levels; the pilot asks which properties of the
spectral-temporal trajectory carry biological information, and whether persistent within-species
variation survives sensor, spatial and acquisition noise. Both need the same crown table, the same
spatial folds, and the same house plotting style, so those live here.
"""
import os, time
import numpy as np, pandas as pd

from treespec import features, paths, phenofeat, store
from treespec.pilots import NATIVE_GENERA, CONIFER_GENERA, clf, folds, metrics, EXCLUDE

T0 = time.time()

# house style, matching output/figures/steps
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#8b5cd6"
INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#e4e4e0"
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
IDX = ("ndvi", "ndre", "gndvi", "ndyi", "cire", "psri", "brightness")
ALL_FEATS = list(features.BANDS) + list(IDX)


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
    })
    return plt


def titled(fig, title, subtitle, wrap=150):
    """Left-aligned title with a wrapped subtitle beneath it.

    The two are placed on separate lines above the axes rather than both anchored at y~1.0, where an
    11.5 pt title and an 8.5 pt subtitle overlapped. Offsets are in figure fractions, so they scale
    with figure height; long subtitles are wrapped so they do not run off the canvas.
    """
    import textwrap
    lines = textwrap.wrap(subtitle, wrap) if subtitle else []
    h = fig.get_size_inches()[1]
    dy = 0.20 / h                      # ~0.2 inch per text line, expressed as a figure fraction
    top = 1.0 + dy * (len(lines) + 1.15)
    fig.suptitle(title, x=0.0, ha="left", fontsize=11.5, weight="semibold", y=top)
    for i, ln in enumerate(lines):
        fig.text(0.0, top - dy * (i + 1.15), ln, ha="left", va="top", fontsize=8.5, color=INK2)


# ------------------------------------------------------------------------------------------------
# crown table
# ------------------------------------------------------------------------------------------------
def crown_meta(min_n=300, drop_unknown=True):
    """Crown attributes with the derived grouping columns every stage needs. No feature columns."""
    m = features.load_meta()
    m["genus"] = m["sp_list"].astype(str).str.split("_").str[0]
    qa = os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv")
    if os.path.exists(qa):
        m = m.merge(pd.read_csv(qa)[["lab", "tier", "street_purity", "knn_purity", "knn_d_med"]],
                    on="lab", how="left")
        m["tier"] = m["tier"].fillna("B")
    if drop_unknown:
        m = m[~m["sp_list"].isin(EXCLUDE) & ~m["sp_list"].astype(str).str.endswith("_sp.")]
    if min_n:
        vc = m["sp_list"].value_counts()
        m = m[m["sp_list"].isin(vc[vc >= min_n].index)]
    m["size_class"] = pd.cut(m["area_m2"], [0, 25, 50, 100, 200, 400, 1e9],
                             labels=["<25", "25-50", "50-100", "100-200", "200-400", ">400"], right=False)
    m["functional_type"] = functional_type(m["genus"].values, m["sp_list"].values)
    return m.reset_index(drop=True)


def functional_type(genus, species=None):
    """evergreen native / conifer / deciduous exotic, the 3-class habit split step5 validated
    against measured summer-minus-winter NDVI (output/experiment/steps/step5.json)."""
    return np.where(np.isin(genus, list(NATIVE_GENERA)), "evergreen native",
                    np.where(np.isin(genus, list(CONIFER_GENERA)), "conifer", "deciduous exotic"))


def attach_store(meta, geometry="crown", years=(2023,), min_obs=3):
    """Join monthly composites from the store for one geometry, averaging NaN-aware over `years`."""
    frames = []
    for y in years:
        lab, X, cols, nobs = store.load(geometry, y)
        frames.append((lab, X, cols, nobs))
    cols = frames[0][2]
    n_lab = int(max(max(f[0].max() for f in frames), meta["lab"].max())) + 1
    acc = np.zeros((n_lab, len(cols)), np.float32); cnt = np.zeros((n_lab, len(cols)), np.int16)
    nob = np.zeros(n_lab, np.int32)
    for lab, X, _, nobs in frames:
        ok = np.isfinite(X)
        np.add.at(acc, lab, np.where(ok, X, 0.0)); np.add.at(cnt, lab, ok.astype(np.int16))
        np.add.at(nob, lab, nobs)
    rows = meta["lab"].values
    with np.errstate(invalid="ignore"):
        Xm = np.where(cnt[rows] > 0, acc[rows] / np.maximum(cnt[rows], 1), np.nan).astype(np.float32)
    # one concat rather than 180 individual column inserts: inserting into a 100k-row frame column by
    # column re-copies the block manager each time and dominated the runtime of every stage.
    out = meta.copy()
    out["n_obs"] = nob[rows]
    out = pd.concat([out.reset_index(drop=True),
                     pd.DataFrame(Xm, columns=list(cols))], axis=1)
    out = out[out["n_obs"] >= min_obs].reset_index(drop=True)
    return out, list(cols)


def monthly_cube(df, feats=ALL_FEATS):
    """(C, 12, F) cube from the flat monthly-composite columns, in month order."""
    C = len(df)
    cube = np.full((C, 12, len(feats)), np.nan, np.float32)
    for j, f in enumerate(feats):
        for m in range(12):
            c = f"{f}_m{m+1:02d}"
            if c in df.columns:
                cube[:, m, j] = df[c].values
    return cube


def targets(df):
    """{level: (y, class labels)} for the hierarchy the pilot asks about."""
    out = {}
    ft = df["functional_type"].values
    l, y = np.unique(ft, return_inverse=True); out["functional_type"] = (y, l)
    reg = df["native"].fillna("NA").values
    keep = reg != "NA"
    out["native_exotic"] = (np.where(reg == "NATIVE", 1, 0), np.array(["EXOTIC", "NATIVE"]), keep)
    l, y = np.unique(df["genus"].values, return_inverse=True); out["genus"] = (y, l)
    l, y = np.unique(df["sp_list"].values, return_inverse=True); out["species"] = (y, l)
    euc = df["genus"].values == "Eucalyptus"
    sp = df["sp_list"].values
    l, y = np.unique(sp[euc], return_inverse=True)
    yy = np.full(len(df), -1); yy[euc] = y
    out["eucalyptus_only"] = (yy, l, euc)
    # oak-only counterpart, so the within-Quercus confusion comes from a model trained among oaks
    # rather than from the 43-class species model restricted after the fact (the aggregation
    # penalty measured in steps 1 and 7 applies to that restriction)
    oak = df["genus"].values == "Quercus"
    l, y = np.unique(sp[oak], return_inverse=True)
    yy = np.full(len(df), -1); yy[oak] = y
    out["quercus_only"] = (yy, l, oak)
    return out


def impute(X):
    """Column-median fill. HistGB handles NaN natively but PCA, torch and XGBoost's default do not,
    and every stage that needs a filled matrix should fill it the same way."""
    X = np.asarray(X, np.float32).copy()
    med = np.nanmedian(X, axis=0)
    med[~np.isfinite(med)] = 0.0
    bad = ~np.isfinite(X)
    X[bad] = np.take(med, np.nonzero(bad)[1])
    return X


def save_json(path, obj):
    import json
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    def d(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (pd.Series, pd.Index)): return o.tolist()
        return str(o)
    json.dump(obj, open(path, "w"), indent=2, default=d)
    log(f"wrote {path}")
