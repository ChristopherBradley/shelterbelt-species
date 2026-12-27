"""Native or exotic, genus and species for every tree crown of the 121 suburbs, from satellite image series.

Labels: ACT Government tree register (ACTGOV_Tree_Assets). A crown gets a register name when exactly one register tree is inside
it, that tree has a botanical name, and it is within 45 % of the crown's equivalent radius of the crown centre.
Images: Sentinel-2 (10 m, whole area) and PlanetScope (3 m, about 88 % of the crowns), monthly medians of 2024-2025. For crowns that
were gone by 2025, Sentinel-2 of 2018-2019. Every scene is moved onto the crown layer before the crown means are taken, as in
shelterbelt-species/act_species_paper (s03b, s04), whose helpers are used here.

Parts (PBS, conda env species):
  table                 crowns.parquet (one row per crown of a layer: 2025 or 2020), cells_<layer>.npz (1 m cells of every crown)
  s2 2025|2020          s2_<layer>.npy: crown x 24 months x 10 bands (uint16 reflectance x 10,000, 0 = none), purity in s2_<layer>_pix.npz
  ps SITE               ps_<site>.npz: the same from PlanetScope, 8 bands
  model 2025|2020       cross-validation over 2 km blocks -> cv_<layer>.parquet, then the models of all named crowns, then predict
  predict 2025|2020     the label of every crown from the saved models -> pred_<layer>.parquet
"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.expanduser("~/Projects/shelterbelt-species/act_species_paper/src"))
import config as C
C.GX0, C.GY0, C.GX1, C.GY1 = 673980, 6066000, 703500, 6111480                  # wider than the paper's grid: all 121 suburbs
import grids

S = "/scratch/xe2/cb8590"
OUT = f"{S}/act_lidar/crown_species"
GPKG = f"{S}/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg"
ASSETS = "/g/data/xe2/John/Data/ACTtrees/ACTGOV_Tree_Assets.gpkg"
YEARS = {2025: (2024, 2025), 2020: (2018, 2019)}
NW = int(os.environ.get("PBS_NCPUS", 2))
G = {}


# ------------------------------------------------------------------------------------------------------------ crowns and names
def register():
    import geopandas as gpd, pyogrio
    r = pyogrio.read_dataframe(ASSETS, columns=["ASSET_ID", "ASSET_SUB_TYPE", "LOCATION", "BOTANICAL_NAME", "GENUS", "SPECIES", "NATIVE_OR_EXOTIC"])
    return r.to_crs(7855)


def table():
    import geopandas as gpd, pyogrio
    from rasterio import features
    from rasterio.transform import from_origin
    reg = register(); out = []
    for layer in (2025, 2020):
        c = pyogrio.read_dataframe(GPKG, layer=f"crowns_{layer}"); c = c[c.area_m2 >= 5].reset_index(drop=True)
        cen = c.geometry.centroid; c["x"], c["y"], c["layer"] = cen.x, cen.y, layer
        j = gpd.sjoin(reg[["geometry"]], c[["geometry"]], predicate="within"); j = j[~j.index.duplicated()]
        n = j.groupby("index_right").size(); one = j[j.index_right.map(n) == 1]
        r = reg.loc[one.index]; k = one.index_right.values
        d = np.hypot(r.geometry.x.values - c.x.values[k], r.geometry.y.values - c.y.values[k]) / np.sqrt(c.area_m2.values[k] / np.pi)
        c["n_register"] = n.reindex(c.index).fillna(0).astype(int)
        for a, b in (("reg_id", "ASSET_ID"), ("reg_name", "BOTANICAL_NAME"), ("reg_genus", "GENUS"), ("reg_species", "SPECIES"), ("reg_origin", "NATIVE_OR_EXOTIC"), ("reg_place", "LOCATION"), ("reg_type", "ASSET_SUB_TYPE")):
            v = pd.Series(None, index=c.index, dtype=object); v.iloc[k] = r[b].values; c[a] = v
        v = np.full(len(c), np.nan); v[k] = d; c["reg_off"] = v.round(3)
        c["strict"] = c.reg_name.notna() & (c.reg_off <= .45)
        g = c.geometry.to_crs(32755); H, W = grids.shape(1)
        lab = features.rasterize(zip(g.values, np.arange(1, len(g) + 1)), out_shape=(H, W), transform=from_origin(C.GX0, C.GY1, 1, 1), dtype="int32").ravel()
        idx = np.flatnonzero(lab).astype(np.int64); np.savez(f"{OUT}/cells_{layer}.npz", idx=idx, lab=lab[idx] - 1); del lab
        print(layer, len(c), "crowns", len(idx) / 1e6, "M cells; one register tree", int((c.n_register == 1).sum()), "strict", int(c.strict.sum()), c[c.strict].reg_origin.value_counts().to_dict(), flush=True)
        out.append(pd.DataFrame(c.drop(columns="geometry")))
    t = pd.concat(out, ignore_index=True); b = (t.x // 2000).astype(int).astype(str) + "_" + (t.y // 2000).astype(int).astype(str)
    u = np.sort(b.unique()); f = dict(zip(u, np.random.default_rng(20261228).permutation(len(u)) % 5)); t["block"], t["fold"] = b, b.map(f)
    t.to_parquet(f"{OUT}/crowns.parquet"); s = t[t.strict & (t.layer == 2025)]
    print(s.reg_name.value_counts().head(60).to_string()); print(pd.crosstab(pd.cut(s.area_m2, [5, 20, 50, 100, 200, 2000]), s.reg_origin))


def pairs(idx, lab, n, res, shift=(0, 0), win=None):
    """Sparse (crowns x cells of `res` m) matrix of crown area, with the crowns moved by shift (m east, m north); win = (r0, c0, h, w) in cells of res."""
    from scipy import sparse
    W1 = grids.shape(1)[1]; r, c = idx // W1 - shift[1], idx % W1 + shift[0]; r, c = r // res, c // res
    h, w = grids.shape(res) if win is None else win[2:]
    if win is not None:
        r, c = r - win[0], c - win[1]
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w); k = lab[ok].astype(np.int64) * (h * w) + r[ok] * w + c[ok]
    u, v = np.unique(k, return_counts=True)
    return sparse.csr_matrix((v.astype(np.float32), (u // (h * w), u % (h * w))), shape=(n, h * w))


# --------------------------------------------------------------------------------------------------------------- Sentinel-2
def scenes(years):
    out = {}
    for sat in ("ga_s2am_ard_3", "ga_s2bm_ard_3", "ga_s2cm_ard_3"):
        for t in ("HFA", "HFB"):
            for y in years:
                for d in glob.glob(f"{C.S2_ARD}/{sat}/55/{t}/{y}/*/*/*"):
                    if glob.glob(d + "/*nbart*band02.tif"):
                        p = d.split("/"); out.setdefault((f"{p[-4]}-{p[-3]}-{p[-2]}", sat[3:6]), []).append((t, d))
    return sorted(out.items())


SH = [(dx, dy) for dy in range(-9, 10, 3) for dx in range(-9, 10, 3)]


def s2_weight(k):
    return pairs(G["idx"], G["lab"], G["n"], 10, SH[k])


def s2_cover(k):
    W1 = grids.shape(1)[1]; h, w = grids.shape(10); r, c = (G["idx"] // W1 - SH[k][1]) // 10, (G["idx"] % W1 + SH[k][0]) // 10
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w); return (np.bincount(r[ok] * w + c[ok], minlength=h * w) / 100).astype(np.float32)


def s2_one(it):
    import s03_sentinel2 as S2
    (date, sat), parts = it; H, W = grids.shape(10); bands = np.zeros((10, H, W), np.float32); valid = np.zeros((H, W), bool)
    for t, d in parts:
        try:
            use = (S2.read(glob.glob(d + "/*_fmask.tif")[0])[0] == 1) & ~valid
            if use.sum() < 1000:
                continue
            use &= S2.read(glob.glob(d + "/*nbart-contiguity.tif")[0])[0] == 1
            for i, b in enumerate(C.S2_FILES):
                a, nd = S2.read(glob.glob(d + f"/*nbart*_{b}.tif")[0]); use &= a != nd; bands[i][use] = a[use]
            valid |= use
        except Exception as e:
            print("FAILED", date, sat, t, repr(e)[:150], flush=True)
    v = valid.ravel()[G["near"]]
    if v.sum() < 20000:
        return date, sat, None, 0., (0, 0), np.nan
    x = (bands[6] - bands[2]) / np.maximum(bands[6] + bands[2], 1); x = x.ravel()[G["near"]][v]; x = (x - x.mean()) / x.std(); F = G["F"][:, v]
    r = ((F - F.mean(1, keepdims=True)) * x).mean(1) / F.std(1); k = int(r.argmax()); k = SH.index((0, 0)) if max(map(abs, SH[k])) == 9 else k
    m, share = grids.crown_means(G["W"][k], bands, valid); bad = ~(share >= .9); m = np.nan_to_num(np.clip(m, 1, 65535)).astype(np.uint16); m[bad] = 0
    return date, sat, m, float((~bad).mean()), SH[k], float(r.max())


def s2(layer):
    layer = int(layer); t = pd.read_parquet(f"{OUT}/crowns.parquet", columns=["layer"]); G["n"] = int((t.layer == layer).sum())
    z = np.load(f"{OUT}/cells_{layer}.npz"); G["idx"], G["lab"] = z["idx"], z["lab"]
    with ProcessPoolExecutor(min(NW, 14)) as ex:
        F = np.stack(list(ex.map(s2_cover, range(len(SH))))); G["near"] = F.max(0) > 0; G["F"] = F[:, G["near"]]; F0 = F[SH.index((0, 0))]; del F
        G["W"] = list(ex.map(s2_weight, range(len(SH))))
    W0 = G["W"][SH.index((0, 0))]; tot = np.asarray(W0.sum(1)).ravel(); own = W0.copy(); own.data = own.data ** 2 / 100
    np.savez(f"{OUT}/s2_{layer}_pix.npz", canopy=(W0 @ F0 / np.maximum(tot, 1)).astype(np.float32), own=(np.asarray(own.sum(1)).ravel() / np.maximum(tot, 1)).astype(np.float32))
    sc = scenes(YEARS[layer]); print(len(sc), "scenes", G["n"], "crowns", flush=True); by, log = {}, []
    with ProcessPoolExecutor(min(NW, 24)) as ex:
        for d, sat, m, sh, k, r in ex.map(s2_one, sc):
            log.append((d, sat, round(sh, 3), *k, round(r, 3)))
            if m is not None and sh > 0:
                by.setdefault(d[:7], []).append(m)
    pd.DataFrame(log, columns=["date", "sat", "clear", "east", "north", "r"]).to_csv(f"{OUT}/s2_{layer}_scenes.csv", index=False)
    save_monthly(f"{OUT}/s2_{layer}.npy", by, YEARS[layer], G["n"], 10)


def med(ms):
    X = np.stack(ms); X = np.where(X == 0, np.nan, X.astype(np.float32))
    with np.errstate(all="ignore"):
        return np.nan_to_num(np.nanmedian(X, 0)).round().astype(np.uint16)


def save_monthly(path, by, years, n, nb):
    import warnings; warnings.simplefilter("ignore")
    mon = [f"{y}-{m:02d}" for y in years for m in range(1, 13)]; A = np.zeros((n, 24, nb), np.uint16)
    for i, m in enumerate(mon):
        if m in by:
            for a in range(0, n, 200000):
                A[a:a + 200000, i] = med([x[a:a + 200000] for x in by[m]])
    np.save(path, A); print(path, A.shape, "missing by month", (A[..., 0] == 0).mean(0).round(2).tolist(), flush=True)


# -------------------------------------------------------------------------------------------------------------- PlanetScope
def ps_one(it):
    import s04_planet as P
    stem, d, share = it
    try:
        b = P.read_scene(stem, d, "sr").astype(np.float32); valid = (P.read_scene(stem, d, "udm")[0] == 1) & (b > 0).all(0)
        dx, dy, con = P.shift_of((b[7] - b[5]) / np.maximum(b[7] + b[5], 1), valid)
        if max(abs(dx), abs(dy)) >= 3:
            dx = dy = 0
        b, valid = P.roll(b, dx, dy), P.roll(valid, dx, dy); m, s = grids.crown_means(G["W3"], b, valid); bad = ~(s >= .9)
        m = np.nan_to_num(np.clip(m, 1, 65535)).astype(np.uint16); m[bad] = 0
        return stem, m, (dx, dy), float((~bad).mean())
    except Exception as e:
        print("FAILED", stem, repr(e)[:200], flush=True); return None


def ps(site):
    import s04_planet as P
    from scipy import ndimage
    t = pd.read_parquet(f"{OUT}/crowns.parquet", columns=["layer", "x", "y"]); t = t[t.layer == 2025]; x0, y0, x1, y1 = P.site_window(site); B = C.PS_SITE_BOX[site]
    rows = np.flatnonzero((t.x.between(B[0] + 20, B[2] - 20) & t.y.between(B[1] + 20, B[3] - 20)).values); new = np.full(len(t), -1, np.int64); new[rows] = np.arange(len(rows))
    P.G.update(site=site, H=(y1 - y0) // 3, W=(x1 - x0) // 3); win = (int((C.GY1 - y1) / 3), int((x0 - C.GX0) / 3), P.G["H"], P.G["W"])
    z = np.load(f"{OUT}/cells_2025.npz"); idx, lab = z["idx"], z["lab"]; k = new[lab]; allc = pairs(idx, np.zeros(len(idx), np.int64), 1, 3, win=win)
    G["W3"] = pairs(idx[k >= 0], k[k >= 0], len(rows), 3, win=win); m = np.asarray(allc.todense()).reshape(P.G["H"], P.G["W"]) >= 4.5; d = ndimage.distance_transform_cdt(~m, metric="chessboard")
    P.G["crown"], P.G["ring"] = m, (d > 1) & (d <= 4); sc = P.list_scenes(site); print(site, len(rows), "crowns", len(sc), "scenes, canopy", m.mean().round(3), flush=True)
    with ProcessPoolExecutor(min(NW, 24)) as ex:
        q = list(ex.map(P.screen, sc, chunksize=4)); keep = []
        for mo in C.MONTHS:
            keep += sorted((s for s in q if f"{s[0][:4]}-{s[0][4:6]}" == mo and s[2] > .05), key=lambda s: -s[2])[:6]
        by, log = {}, []
        for r in ex.map(ps_one, keep):
            if r is not None:
                by.setdefault(f"{r[0][:4]}-{r[0][4:6]}", []).append(r[1]); log.append((r[0], *r[2], round(r[3], 3)))
    pd.DataFrame(log, columns=["scene", "dx", "dy", "clear"]).to_csv(f"{OUT}/ps_{site}_scenes.csv", index=False); np.save(f"{OUT}/ps_{site}_rows.npy", rows); save_monthly(f"{OUT}/ps_{site}.npy", by, (2024, 2025), len(rows), 8)


# -------------------------------------------------------------------------------------------------------------------- models
DECIDUOUS = set("Acer Aesculus Ailanthus Alnus Betula Carpinus Carya Castanea Catalpa Celtis Cercis Cladrastis Cornus Corylus Crataegus Diospyros Fagus Ficus Fraxinus Ginkgo Gleditsia "
                "Juglans Koelreuteria Lagerstroemia Larix Liquidambar Liriodendron Malus Melia Metasequoia Morus Nyssa Parrotia Paulownia Pistacia Platanus Populus Prunus Pterocarya Pyrus "
                "Quercus Robinia Salix Sapium Triadica Sophora Styphnolobium Sorbus Taxodium Tilia Toona Ulmus Zelkova".split())
MIXED = ("Quercus ilex", "Quercus suber", "Quercus virginiana", "Quercus coccifera", "Ulmus parvifolia", "Prunus laurocerasus", "Prunus lusitanica", "Prunus ilicifolia", "Ficus")   # evergreen or half evergreen
SUMMER, WINTER = [0, 1, 11, 12, 13, 23], [6, 7, 18, 19]
PAR = dict(learning_rate=.08, num_leaves=31, max_bin=63, min_data_in_leaf=40, feature_fraction=.3, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., verbosity=-1, num_threads=NW, seed=1)


def series(A, bands):
    """uint16 monthly stack -> float reflectance and vegetation indices, flat, with gaps as NaN; and NDVI."""
    X = np.where(A == 0, np.nan, A.astype(np.float32) / 1e4); d = {k: X[..., i] for i, k in enumerate(bands)}; nd = lambda a, c: (d[a] - d[c]) / (d[a] + d[c]); re = "rededge" if "rededge" in d else "re1"
    ix = [nd(a, c) for a, c in (("nir", "red"), ("nir", "green"), ("nir", re), (re, "red"), ("nir", "swir1"), ("green", "red"), ("green", "blue"), ("red", "blue")) if a in d and c in d]
    return np.concatenate([X.reshape(len(X), -1), np.stack(ix, -1).reshape(len(X), -1)], 1), ix[0]


def features(layer, rows):
    """Feature matrix of the given rows of a layer, and the summer minus winter NDVI (PlanetScope where there is any, else Sentinel-2)."""
    f, n2 = series(np.load(f"{OUT}/s2_{layer}.npy", mmap_mode="r")[rows], C.S2_BANDS); z = np.load(f"{OUT}/s2_{layer}_pix.npz"); parts = [f, z["canopy"][rows, None], z["own"][rows, None]]
    amp = lambda n: np.nanmean(n[:, SUMMER], 1) - np.nanmean(n[:, WINTER], 1); a2 = amp(n2); ap = np.full(len(rows), np.nan, np.float32)
    if layer == 2025:
        P = np.zeros((len(rows), 24, 8), np.uint16); pos = np.full(len(z["own"]), -1); pos[rows] = np.arange(len(rows)); have = np.zeros(len(rows), bool)
        for s in C.PS_SITE_BOX:
            r = np.load(f"{OUT}/ps_{s}_rows.npy"); k = pos[r]; m = (k >= 0); m[m] = ~have[k[m]]; P[k[m]] = np.load(f"{OUT}/ps_{s}.npy", mmap_mode="r")[np.flatnonzero(m)]; have[k[m]] = True
        f, n = series(P, C.PS_BANDS); parts.append(f); ap = amp(n)
    return np.concatenate(parts, 1).astype(np.float32), a2, ap


def leaf_check(t, a2, ap):
    """True where the leaf habit of the register name fits the seasonal change of the crown (thresholds of act_species_paper s02b); None where it can't be tested."""
    gen = t.reg_genus.astype("string").str.split().str[0].fillna(""); nm = t.reg_name.astype("string").fillna(""); mix = nm.apply(lambda v: v.startswith(MIXED)).values
    dec = gen.isin(DECIDUOUS).values; seen = np.where(np.isfinite(ap), ap > .0568, a2 > .1095); known = (np.isfinite(ap) | np.isfinite(a2)) & ~mix
    return np.where(known, seen == dec, np.nan), dec & ~mix


def clean_name(v):
    w = str(v).replace(" x ", " ").split(); return " ".join(w[:2]) if len(w) > 1 else (w[0] if w else "")


def model(layer):
    import lightgbm as lgb, warnings
    from sklearn.metrics import f1_score
    warnings.simplefilter("ignore"); layer = int(layer); t = pd.read_parquet(f"{OUT}/crowns.parquet"); t = t[t.layer == layer].reset_index(drop=True); n = len(t)
    lab = np.flatnonzero((t.strict & (t.status == "matched") & t.reg_origin.notna() & ~t.reg_name.astype("string").str.startswith("Unknown").fillna(True)).values); X, a2, ap = features(layer, lab); L = t.iloc[lab].reset_index(drop=True)
    ok, dec = leaf_check(L, a2, ap); L["leaf_ok"], L["amp_s2"], L["amp_ps"], L["deciduous_name"] = ok, a2, ap, dec; L["name"] = L.reg_name.map(clean_name); use = L.leaf_ok.fillna(1).values == 1
    cnt = L[use].name.value_counts(); keep = cnt.index[cnt >= 150]; L["cls"] = np.where(L.name.isin(keep), L.name, "Other " + L.reg_origin.str.lower()); cl = np.array(sorted(L.cls.unique())); y = np.searchsorted(cl, L.cls); yo = (L.reg_origin == "EXOTIC").values.astype(int)
    org = np.array([L.reg_origin[L.cls == c].mode()[0] for c in cl]); print(len(L), "named crowns, leaf habit fits", round(float(np.nanmean(ok)), 3), "of those tested;", len(cl), "classes;", X.shape[1], "columns", flush=True)
    wo = np.where(yo == 1, .5 / yo[use].mean(), .5 / (1 - yo[use].mean())); f = np.bincount(y[use], minlength=len(cl)); ws = np.sqrt(f.mean() / np.maximum(f, 1))[y]

    def fit(tr, which):
        if which == "origin":
            return lgb.train({**PAR, "objective": "binary"}, lgb.Dataset(X[tr], yo[tr], weight=wo[tr]), 300)
        return lgb.train({**PAR, "objective": "multiclass", "num_class": len(cl)}, lgb.Dataset(X[tr], y[tr], weight=ws[tr]), 150)
    po, ps_ = np.zeros(len(L)), np.zeros((len(L), len(cl)), np.float32)
    for k in range(5):
        tr, te = np.flatnonzero((L.fold.values != k) & use), np.flatnonzero(L.fold.values == k); po[te] = fit(tr, "origin").predict(X[te]); ps_[te] = fit(tr, "species").predict(X[te]); print("fold", k, len(tr), len(te), flush=True)
    L["p_exotic"], L["species_pred"], L["species_prob"] = po, cl[ps_.argmax(1)], ps_.max(1); L.to_parquet(f"{OUT}/cv_{layer}.parquet"); report(L)
    mo, ms = fit(np.flatnonzero(use), "origin"), fit(np.flatnonzero(use), "species"); mo.save_model(f"{OUT}/origin_{layer}.txt"); ms.save_model(f"{OUT}/species_{layer}.txt"); del X
    predict(layer)


def predict(layer):
    """Labels for every crown of a layer, from the saved models. Named crowns keep the prediction made without their own block."""
    import lightgbm as lgb
    layer = int(layer); t = pd.read_parquet(f"{OUT}/crowns.parquet", columns=["layer", "tree_id"]); t = t[t.layer == layer].reset_index(drop=True); n = len(t); L = pd.read_parquet(f"{OUT}/cv_{layer}.parquet"); cl = np.array(sorted(L.cls.unique()))
    mo, ms = (lgb.Booster(model_file=f"{OUT}/{k}_{layer}.txt") for k in ("origin", "species")); P, R, A, B = (np.full(n, np.nan, np.float32) for _ in range(4)); Q = np.full(n, None, object)
    for a in range(0, n, 100000):
        r = np.arange(a, min(a + 100000, n)); x, a2, ap = features(layer, r); P[r] = mo.predict(x, num_threads=NW); q = ms.predict(x, num_threads=NW); Q[r], R[r], A[r], B[r] = cl[q.argmax(1)], q.max(1), a2, ap; seen = np.isfinite(x[:, :240]).any(1); P[r[~seen]] = np.nan; print(a, flush=True)
    d = pd.DataFrame(dict(tree_id=t.tree_id, p_exotic=P, species_pred=Q, species_prob=R, amp_s2=A, amp_ps=B)); m = d.tree_id.map(L.drop_duplicates("tree_id").set_index("tree_id").p_exotic); k = m.notna().values; v = L.drop_duplicates("tree_id").set_index("tree_id").loc[d.tree_id[k]]
    for c in ("p_exotic", "species_pred", "species_prob"): d.loc[k, c] = v[c].values.astype(d[c].dtype)
    assert d.tree_id.is_unique; d.to_parquet(f"{OUT}/pred_{layer}.parquet"); print("predicted", d.p_exotic.notna().sum(), "of", n, "exotic share of crowns", (d.p_exotic > .5).mean().round(3), "named", k.sum())


def report(L):
    from sklearn.metrics import f1_score
    y, p = (L.reg_origin == "EXOTIC").values, (L.p_exotic > .5).values; bins = pd.cut(L.area_m2, [5, 20, 35, 50, 100, 200, 5000])

    def line(m, lab):
        if m.sum() > 50:
            e, k = y[m], p[m]; print("  %-34s n %6d  exotic %.2f  right %.3f  exotic found %.3f  native found %.3f  F1 %.3f" % (lab, m.sum(), e.mean(), (e == k).mean(), k[e].mean(), (~k[~e]).mean(), f1_score(e, k, average="macro")))
    for nm, s in (("all register names", np.ones(len(L), bool)), ("names whose leaf habit fits", (L.leaf_ok == 1).values)):
        print("ORIGIN,", nm); line(s, "all")
        for b in bins.cat.categories:
            line(s & (bins == b).values, f"area {b}")
        line(s & ~L.deciduous_name.values, "evergreen names only"); line(s & L.p_exotic.between(.2, .8).values, "probability 0.2 - 0.8"); line(s & ~L.p_exotic.between(.2, .8).values, "probability outside 0.2 - 0.8"); line(s & L.amp_ps.isna().values, "without PlanetScope")
    s = L[L.leaf_ok == 1]; h = s.species_pred == s.cls; g = s.species_pred.str.split().str[0] == s.cls.str.split().str[0]
    print("SPECIES (leaf habit fits): right %.3f, genus right %.3f, macro F1 %.3f" % (h.mean(), g.mean(), f1_score(s.cls, s.species_pred, average="macro")))
    for a in (.3, .5, .7, .9):
        m = s.species_prob >= a; print("  probability >= %.1f: %.3f of crowns, species right %.3f, genus right %.3f" % (a, m.mean(), h[m].mean(), g[m].mean()))
    for b in bins.cat.categories:
        m = (pd.cut(s.area_m2, [5, 20, 35, 50, 100, 200, 5000]) == b).values; print("  area", b, m.sum(), "species right %.3f genus right %.3f" % (h[m].mean(), g[m].mean()))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); globals()[sys.argv[1]](*sys.argv[2:])
