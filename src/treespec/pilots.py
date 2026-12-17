"""Pilot experiments P1-P3 (CPU, HistGradientBoosting) on assembled PlanetScope crown time series.

P1 extraction geometry + baseline:  crown / interior / centroid features x {block1km, random, LODO} CV,
   plus train-geometry x test-geometry transfer; native/exotic sanity accuracy.
P2 teacher gain + recoverability:   PS-only vs PS + structure (max_height, area, shape, stems); R2 of
   structure regressed from PS features.
P3 eucalypt hard core:              8 named Eucalyptus spp (E. mannifera capped), pairwise balanced
   accuracy for the 6 field-confusable pairs; max-probability on 'Eucalyptus_sp.' vs named crowns.
Usage: python -m treespec.pilots {p1,p2,p3} --orders A/x,B/y --years 2020,2021,2022 --out file.json
"""
import argparse, json, os, re, time
import numpy as np, pandas as pd, geopandas as gpd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, r2_score, confusion_matrix, recall_score
from treespec import features, paths

T0 = time.time()
def log(msg): print(f"[{(time.time()-T0)/60:6.1f} min] {msg}", flush=True)

EXCLUDE = {"Unknown_sp."}
HARD_EUC = ["Eucalyptus_mannifera", "Eucalyptus_blakelyi", "Eucalyptus_melliodora", "Eucalyptus_polyanthemos"]
NAMED_EUC = HARD_EUC + ["Eucalyptus_cinerea", "Eucalyptus_sideroxylon", "Eucalyptus_bicostata", "Eucalyptus_nicholii"]


def clf(seed, iters=300):
    return HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.1, max_leaf_nodes=31, class_weight="balanced",
                                          random_state=seed, early_stopping=False)


def load(orders, years, geometry, min_obs, min_n, drop_sp=True):
    df = features.build_table(orders, years, geometry=geometry)
    meta = features.load_meta()
    df = df.merge(meta, on="lab", how="inner")
    df = df[df["n_obs"] >= min_obs]
    df = df[~df["sp_list"].isin(EXCLUDE)]
    if drop_sp:
        df = df[~df["sp_list"].str.endswith("_sp.")]
    vc = df["sp_list"].value_counts(); df = df[df["sp_list"].isin(vc[vc >= min_n].index)].reset_index(drop=True)
    feat = [c for c in df.columns if re.fullmatch(r".+_m(0[1-9]|1[0-2])", c)]
    return df, feat


def folds(scheme, df, y, k=5, seed=0):
    if scheme == "random":
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    if scheme == "lodo":                       # leave-one-district-out (districts with >= 5% of samples)
        g = df["district"].values; big = pd.Series(g).value_counts(); big = big[big >= 0.05 * len(g)].index
        return [(np.nonzero(g != d)[0], np.nonzero(g == d)[0]) for d in big]
    col = {"block1km": "block_1km", "block500m": "block_500m", "street": "street"}[scheme]
    g = df[col].fillna(df["block_500m"]).values
    ug, inv = np.unique(g, return_inverse=True); perm = np.random.RandomState(seed).permutation(len(ug))
    return list(GroupKFold(k).split(np.zeros(len(y)), y, perm[inv]))


def metrics(yt, yp, n_cls):
    return {"oa": float(accuracy_score(yt, yp)), "macro_f1": float(f1_score(yt, yp, average="macro", labels=range(n_cls))),
            "balanced_acc": float(balanced_accuracy_score(yt, yp))}


def p1(a):
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]; years = [int(y) for y in a.years.split(",")]
    tabs = {}
    for g in features.GEOMETRIES:
        df, feat = load(orders, years, g, a.min_obs, a.min_n); tabs[g] = (df, feat)
        log(f"{g}: {len(df)} crowns, {df.sp_list.nunique()} species, nan frac {np.isnan(df[feat].values).mean():.3f}")
    # common crown set across geometries so comparisons are paired
    common = set.intersection(*[set(d["lab"]) for d, _ in tabs.values()])
    for g in tabs:
        d, f = tabs[g]; tabs[g] = (d[d["lab"].isin(common)].sort_values("lab").reset_index(drop=True), f)
    base, feat = tabs["crown"]
    y_lab, y = np.unique(base["sp_list"].values, return_inverse=True); n_cls = len(y_lab)
    log(f"paired set: {len(base)} crowns, {n_cls} species")
    out = {"n": int(len(base)), "n_species": int(n_cls), "species": y_lab.tolist(), "class_counts": base.sp_list.value_counts().to_dict(),
           "years": years, "orders": a.orders, "results": {}, "transfer": {}, "strata": {}}
    # native/exotic sanity on crown features (random CV)
    if "native" in base and base["native"].notna().mean() > 0.5:
        ne = base["native"].fillna("NA").values; keep = ne != "NA"; yne = (ne[keep] == "NATIVE").astype(int)
        Xc = base[feat].values[keep]; accs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xc, yne):
            m = clf(0, 150).fit(Xc[tr], yne[tr]); accs.append(accuracy_score(yne[te], m.predict(Xc[te])))
        out["native_exotic_acc"] = float(np.mean(accs)); log(f"native/exotic acc {np.mean(accs):.3f}")
    schemes = a.cv.split(",")
    X = {g: tabs[g][0][feat].values.astype(np.float32) for g in tabs}
    for scheme in schemes:
        fl = folds(scheme, base, y, a.k, 0)
        for gtr in features.GEOMETRIES:
            res = {gte: [] for gte in features.GEOMETRIES}; strata = {"single_stem": [], "multi_stem": []}
            for fi, (tr, te) in enumerate(fl):
                m = clf(0, a.iters).fit(X[gtr][tr], y[tr])
                for gte in features.GEOMETRIES:
                    p = m.predict(X[gte][te]); res[gte].append(metrics(y[te], p, n_cls))
                    if gte == gtr:
                        ns = base["n_stem"].values[te]
                        for name, msk in (("single_stem", ns == 1), ("multi_stem", ns > 1)):
                            if msk.sum() > 50: strata[name].append(metrics(y[te][msk], p[msk], n_cls))
                log(f"{scheme} train={gtr} fold{fi}: " + " ".join(f"{gte}:F1={res[gte][-1]['macro_f1']:.3f}" for gte in res))
            for gte in res:
                key = f"{scheme}|train={gtr}|test={gte}"
                out["transfer"][key] = {k: float(np.mean([r[k] for r in res[gte]])) for k in res[gte][0]}
                if gte == gtr: out["results"][f"{scheme}|{gtr}"] = out["transfer"][key]
            out["strata"][f"{scheme}|{gtr}"] = {k: {m_: float(np.mean([r[m_] for r in v])) for m_ in v[0]} for k, v in strata.items() if v}
            log(f"== {scheme} {gtr}: OA {out['results'][f'{scheme}|{gtr}']['oa']:.3f} macroF1 {out['results'][f'{scheme}|{gtr}']['macro_f1']:.3f}")
            save(a.out + ".partial.json", out)
    # per-species F1 for crown/block1km for later per-class CIs
    fl = folds(schemes[0], base, y, a.k, 0); pc = []
    for tr, te in fl:
        m = clf(0, a.iters).fit(X["crown"][tr], y[tr]); pc.append(f1_score(y[te], m.predict(X["crown"][te]), average=None, labels=range(n_cls)))
    out["per_class_f1_crown"] = dict(zip(y_lab.tolist(), np.mean(pc, axis=0).round(3).tolist()))
    save(a.out, out)


def structure_table(df):
    g = gpd.read_file(os.path.join(paths.CROWNS_DIR, "singles_2020_32755.gpkg"))[["lab", "geometry"]]
    g = g[g["lab"].isin(df["lab"])]
    mrr = g.geometry.minimum_rotated_rectangle()
    def dims(poly):
        xs, ys = poly.exterior.coords.xy; import math
        e = [math.hypot(xs[i+1]-xs[i], ys[i+1]-ys[i]) for i in range(2)]; return max(e), min(e)
    d = np.array([dims(p) for p in mrr]); per = g.geometry.length.values; area = g.geometry.area.values
    st = pd.DataFrame({"lab": g["lab"].values, "s_area": area, "s_perim": per, "s_compact": 4*np.pi*area/np.maximum(per, 1)**2,
                       "s_elong": d[:, 0]/np.maximum(d[:, 1], 1), "s_maxdim": d[:, 0]})
    st = st.merge(df[["lab", "max_height", "n_stem"]], on="lab"); st["s_single"] = (st["n_stem"] == 1).astype(int)
    return st


def p2(a):
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]; years = [int(y) for y in a.years.split(",")]
    df, feat = load(orders, years, "crown", a.min_obs, a.min_n)
    st = structure_table(df); df = df.merge(st.drop(columns=["max_height", "n_stem"]), on="lab"); df = df.reset_index(drop=True)
    scols = ["max_height", "s_area", "s_perim", "s_compact", "s_elong", "s_maxdim", "n_stem", "s_single"]
    y_lab, y = np.unique(df["sp_list"].values, return_inverse=True); n_cls = len(y_lab)
    X = df[feat].values.astype(np.float32); S = df[scols].values.astype(np.float32); XS = np.hstack([X, S])
    log(f"{len(df)} crowns, {n_cls} species; structure cols {scols}")
    out = {"n": int(len(df)), "n_species": int(n_cls), "years": years, "orders": a.orders, "cv": {}, "recoverability": {}, "struct_only": {}}
    for scheme in a.cv.split(","):
        fl = folds(scheme, df, y, a.k, 0); r = {"ps": [], "ps_struct": [], "struct": []}; pcs = {"ps": [], "ps_struct": []}
        for fi, (tr, te) in enumerate(fl):
            for name, M in (("ps", X), ("ps_struct", XS), ("struct", S)):
                m = clf(0, a.iters).fit(M[tr], y[tr]); p = m.predict(M[te]); r[name].append(metrics(y[te], p, n_cls))
                if name in pcs: pcs[name].append(f1_score(y[te], p, average=None, labels=range(n_cls)))
            log(f"{scheme} fold{fi}: " + " ".join(f"{k}:F1={v[-1]['macro_f1']:.3f}" for k, v in r.items()))
        out["cv"][scheme] = {k: {m_: float(np.mean([x[m_] for x in v])) for m_ in v[0]} for k, v in r.items()}
        gain = out["cv"][scheme]["ps_struct"]["macro_f1"] - out["cv"][scheme]["ps"]["macro_f1"]
        out["cv"][scheme]["teacher_gain_macro_f1"] = float(gain)
        out["cv"][scheme]["per_class_gain"] = dict(zip(y_lab.tolist(), (np.mean(pcs["ps_struct"], 0) - np.mean(pcs["ps"], 0)).round(3).tolist()))
        log(f"== {scheme}: PS F1 {out['cv'][scheme]['ps']['macro_f1']:.3f}  PS+struct {out['cv'][scheme]['ps_struct']['macro_f1']:.3f}  gain {gain:+.3f}  struct-only {out['cv'][scheme]['struct']['macro_f1']:.3f}")
        # recoverability of structure from PS
        for sc in ["max_height", "s_area", "s_elong", "s_compact"]:
            t = df[sc].values.astype(np.float32); r2 = []
            for tr, te in fl:
                reg = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X[tr], t[tr]); r2.append(r2_score(t[te], reg.predict(X[te])))
            out["recoverability"][f"{scheme}|{sc}"] = float(np.mean(r2)); log(f"   R2 PS->{sc}: {np.mean(r2):.3f}")
        save(a.out + ".partial.json", out)
    save(a.out, out)


def p3(a):
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]; years = [int(y) for y in a.years.split(",")]
    df, feat = load(orders, years, "crown", a.min_obs, 1, drop_sp=False)
    euc = df[df["sp_list"].isin(NAMED_EUC)].copy(); sp = df[df["sp_list"] == "Eucalyptus_sp."].copy()
    vc = euc["sp_list"].value_counts(); euc = euc[euc["sp_list"].isin(vc[vc >= a.min_n].index)]
    rng = np.random.RandomState(0)
    cap = euc[euc["sp_list"] == "Eucalyptus_mannifera"]; rest = euc[euc["sp_list"] != "Eucalyptus_mannifera"]
    if len(cap) > a.cap: cap = cap.iloc[rng.permutation(len(cap))[: a.cap]]
    euc = pd.concat([cap, rest]).reset_index(drop=True)
    y_lab, y = np.unique(euc["sp_list"].values, return_inverse=True); n_cls = len(y_lab)
    X = euc[feat].values.astype(np.float32); Xsp = sp[feat].values.astype(np.float32)
    log(f"within-Eucalyptus: {len(euc)} crowns, {n_cls} species {dict(euc.sp_list.value_counts())}; Eucalyptus_sp. crowns {len(sp)}")
    out = {"n": int(len(euc)), "species": y_lab.tolist(), "class_counts": euc.sp_list.value_counts().to_dict(), "years": years, "orders": a.orders, "cv": {}, "pairs": {}, "abstention": {}}
    for scheme in a.cv.split(","):
        fl = folds(scheme, euc, y, a.k, 0); r = []; cms = np.zeros((n_cls, n_cls)); maxp_named = []; maxp_sp = []
        for fi, (tr, te) in enumerate(fl):
            m = clf(0, a.iters).fit(X[tr], y[tr]); cls = m.classes_.astype(int); P = np.zeros((len(te), n_cls), np.float32); P[:, cls] = m.predict_proba(X[te]); p = P.argmax(1)
            r.append(metrics(y[te], p, n_cls)); cms += confusion_matrix(y[te], p, labels=range(n_cls))
            maxp_named.append(P.max(1)); maxp_sp.append(m.predict_proba(Xsp).max(1) if len(sp) else np.array([]))
            log(f"{scheme} fold{fi}: F1 {r[-1]['macro_f1']:.3f} OA {r[-1]['oa']:.3f}")
        out["cv"][scheme] = {k: float(np.mean([x[k] for x in r])) for k in r[0]}
        tp = np.diag(cms); rec = tp / np.maximum(cms.sum(1), 1); prec = tp / np.maximum(cms.sum(0), 1)
        out["cv"][scheme]["per_class_f1"] = dict(zip(y_lab.tolist(), (2 * prec * rec / np.maximum(prec + rec, 1e-9)).round(3).tolist()))
        out["cv"][scheme]["confusion"] = cms.astype(int).tolist()
        # pairwise balanced accuracy among the hard four, from the multiclass confusion restricted to each pair
        idx = {s: i for i, s in enumerate(y_lab)}
        for i in range(len(HARD_EUC)):
            for j in range(i + 1, len(HARD_EUC)):
                s1, s2 = HARD_EUC[i], HARD_EUC[j]
                if s1 in idx and s2 in idx:
                    a1, a2 = idx[s1], idx[s2]; sub = cms[np.ix_([a1, a2], [a1, a2])]
                    ba = 0.5 * (sub[0, 0] / max(sub[0].sum(), 1) + sub[1, 1] / max(sub[1].sum(), 1))
                    out["pairs"][f"{scheme}|{s1}~{s2}"] = float(ba)
        mn = np.concatenate(maxp_named); ms = np.concatenate(maxp_sp) if len(sp) else np.array([np.nan])
        out["abstention"][scheme] = {"median_maxp_named": float(np.median(mn)), "median_maxp_eucsp": float(np.nanmedian(ms)),
                                     "frac_named_maxp_lt_0.5": float((mn < 0.5).mean()), "frac_eucsp_maxp_lt_0.5": float(np.nanmean(ms < 0.5))}
        log(f"== {scheme}: F1 {out['cv'][scheme]['macro_f1']:.3f}; pairs " + " ".join(f"{k.split('|')[1]}={v:.2f}" for k, v in out["pairs"].items() if k.startswith(scheme)) + f"; maxp named {np.median(mn):.2f} vs Euc_sp {np.nanmedian(ms):.2f}")
    # dedicated pairwise binary classifiers (cleaner pair test)
    for i in range(len(HARD_EUC)):
        for j in range(i + 1, len(HARD_EUC)):
            s1, s2 = HARD_EUC[i], HARD_EUC[j]; sel = euc["sp_list"].isin([s1, s2]).values
            if sel.sum() < 100: continue
            yb = (euc["sp_list"].values[sel] == s2).astype(int); Xb = X[sel]; sub = euc[sel].reset_index(drop=True); bas = []
            for tr, te in folds("block1km", sub, yb, a.k, 0):
                m = clf(0, 200).fit(Xb[tr], yb[tr]); bas.append(balanced_accuracy_score(yb[te], m.predict(Xb[te])))
            out["pairs"][f"binary_block1km|{s1}~{s2}"] = float(np.mean(bas)); log(f"   binary {s1}~{s2}: BA {np.mean(bas):.3f} (n={sel.sum()})")
    save(a.out, out)


def save(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(obj, open(path + ".tmp", "w"), indent=1, default=float); os.replace(path + ".tmp", path); log(f"Saved: {path}")


# ---------------------------------------------------------------------------------------------
# P4: taxonomic-level deliverability — one species model, out-of-fold probabilities aggregated to
# genus and to native/exotic; where do 'Eucalyptus_sp.' / 'Unknown_sp.' crowns land?
# ---------------------------------------------------------------------------------------------
NATIVE_GENERA = {"Eucalyptus", "Corymbia", "Angophora", "Casuarina", "Allocasuarina", "Acacia", "Callitris", "Brachychiton", "Melaleuca", "Banksia", "Grevillea", "Lophostemon", "Syncarpia", "Tristaniopsis", "Araucaria"}


def p4(a):
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]; years = [int(y) for y in a.years.split(",")]
    df_all, feat = load(orders, years, "crown", a.min_obs, 1, drop_sp=False)
    unk = df_all[df_all["sp_list"].str.endswith("_sp.")].copy()
    df = df_all[~df_all["sp_list"].str.endswith("_sp.")]
    vc = df["sp_list"].value_counts(); df = df[df["sp_list"].isin(vc[vc >= a.min_n].index)].reset_index(drop=True)
    y_lab, y = np.unique(df["sp_list"].values, return_inverse=True); n_cls = len(y_lab)
    genus_of = np.array([s.split("_")[0] for s in y_lab]); g_lab, g_idx = np.unique(genus_of, return_inverse=True)
    nat_of = np.array([g in NATIVE_GENERA for g in genus_of]).astype(int)
    X = df[feat].values.astype(np.float32); Xu = unk[feat].values.astype(np.float32)
    log(f"{len(df)} crowns, {n_cls} species, {len(g_lab)} genera; unnamed crowns {len(unk)}")
    out = {"n": int(len(df)), "n_species": int(n_cls), "n_genera": int(len(g_lab)), "species": y_lab.tolist(), "genera": g_lab.tolist(),
           "class_counts": vc[vc >= a.min_n].to_dict(), "years": years, "orders": a.orders, "levels": {}, "unnamed": {}}
    for scheme in a.cv.split(","):
        fl = folds(scheme, df, y, a.k, 0); P = np.zeros((len(df), n_cls), np.float32); Pu = np.zeros((len(unk), n_cls), np.float32)
        for fi, (tr, te) in enumerate(fl):
            m = clf(0, a.iters).fit(X[tr], y[tr]); cls = m.classes_.astype(int)
            P[np.ix_(te, cls)] = m.predict_proba(X[te]); Pu[:, cls] += m.predict_proba(Xu) / len(fl)   # folds may lack classes
            log(f"{scheme} fold{fi} done")
        covered = P.sum(1) > 0
        ps = P.argmax(1)
        Pg = np.zeros((len(df), len(g_lab)), np.float32)
        for j in range(n_cls): Pg[:, g_idx[j]] += P[:, j]
        pg = Pg.argmax(1); yg = g_idx[y]
        pn = (P @ nat_of > 0.5).astype(int); yn = nat_of[y]
        lv = {"species": metrics(y[covered], ps[covered], n_cls),
              "genus_from_species_probs": metrics(yg[covered], pg[covered], len(g_lab)),
              "native_vs_exotic_from_species_probs": metrics(yn[covered], pn[covered], 2),
              "genus_direct_model": None}
        # genus-level model trained directly
        fl2 = folds(scheme, df, yg, a.k, 0); pgd = np.zeros(len(df), int)
        for tr, te in fl2:
            m = clf(0, a.iters).fit(X[tr], yg[tr]); pgd[te] = m.predict(X[te])
        lv["genus_direct_model"] = metrics(yg, pgd, len(g_lab))
        # per-genus F1 and eucalypt-only species F1
        lv["per_genus_f1"] = dict(zip(g_lab.tolist(), f1_score(yg[covered], pg[covered], average=None, labels=range(len(g_lab))).round(3).tolist()))
        euc = genus_of[y] == "Eucalyptus"
        lv["species_f1_within_Eucalyptus"] = float(f1_score(y[euc & covered], ps[euc & covered], average="macro"))
        lv["species_f1_exotics_only"] = float(f1_score(y[(nat_of[y] == 0) & covered], ps[(nat_of[y] == 0) & covered], average="macro"))
        out["levels"][scheme] = lv
        log(f"== {scheme}: species F1 {lv['species']['macro_f1']:.3f} | genus(agg) F1 {lv['genus_from_species_probs']['macro_f1']:.3f} OA {lv['genus_from_species_probs']['oa']:.3f} | genus(direct) F1 {lv['genus_direct_model']['macro_f1']:.3f} | native/exotic OA {lv['native_vs_exotic_from_species_probs']['oa']:.3f} | euc-species F1 {lv['species_f1_within_Eucalyptus']:.3f} exotics F1 {lv['species_f1_exotics_only']:.3f}")
        # unnamed crowns: where do they land?
        if len(unk):
            pu = Pu.argmax(1); lab_u = unk["sp_list"].values
            for tag in ["Eucalyptus_sp.", "Unknown_sp."]:
                sel = lab_u == tag
                if sel.sum():
                    top = pd.Series(y_lab[pu[sel]]).value_counts(normalize=True).head(6).round(3).to_dict()
                    out["unnamed"][f"{scheme}|{tag}"] = {"n": int(sel.sum()), "top_predicted": top, "median_maxp": float(np.median(Pu[sel].max(1))),
                                                          "frac_pred_Eucalyptus_genus": float(np.mean(genus_of[pu[sel]] == "Eucalyptus"))}
                    log(f"   {tag}: n={sel.sum()} → {top} (frac Eucalyptus genus {np.mean(genus_of[pu[sel]]=='Eucalyptus'):.2f})")
        np.savez_compressed(os.path.join(paths.FEATURES_DIR, f"p4_oof_{scheme}.npz"), lab=df["lab"].values, y=y, P=P, species=y_lab)
    save(a.out, out)


# ---------------------------------------------------------------------------------------------
# P5: pipeline validation (idea-review C2/C11): dedicated 3-class leaf-habit model, per-crown NDVI
# amplitude by habit, known-answer species pairs, class-weight ablation.
# ---------------------------------------------------------------------------------------------
CONIFER_GENERA = {"Pinus", "Cedrus", "Cupressus", "Callitris", "Araucaria", "Picea", "Sequoia", "Taxodium", "Juniperus"}
KNOWN_PAIRS = [("Pinus_radiata", "Populus_alba"), ("Eucalyptus_mannifera", "Platanus_occidentalis"), ("Cedrus_atlantica", "Quercus_palustris"), ("Casuarina_cunninghamiana", "Fraxinus_angustifolia")]


def p5(a):
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]; years = [int(y) for y in a.years.split(",")]
    df, feat = load(orders, years, "crown", a.min_obs, a.min_n)
    gen = df["sp_list"].str.split("_").str[0]
    hab = np.where(gen.isin(NATIVE_GENERA), 0, np.where(gen.isin(CONIFER_GENERA), 1, 2))   # 0 evergreen native, 1 conifer, 2 deciduous exotic
    X = df[feat].values.astype(np.float32)
    out = {"n": int(len(df)), "years": years, "orders": a.orders, "habit_counts": {"evergreen_native": int((hab == 0).sum()), "conifer": int((hab == 1).sum()), "deciduous_exotic": int((hab == 2).sum())}, "leaf_habit": {}, "amplitude": {}, "known_pairs": {}, "weighting": {}}
    log(f"{len(df)} crowns; habit counts {out['habit_counts']}")
    for scheme in a.cv.split(","):
        fl = folds(scheme, df, hab, a.k, 0); bas = []; rec = []
        for tr, te in fl:
            m = clf(0, a.iters).fit(X[tr], hab[tr]); p = m.predict(X[te])
            bas.append(balanced_accuracy_score(hab[te], p)); rec.append(recall_score(hab[te], p, average=None, labels=[0, 1, 2]))
        out["leaf_habit"][scheme] = {"ba_mean": float(np.mean(bas)), "ba_sd": float(np.std(bas)), "recall_mean": np.mean(rec, 0).round(3).tolist(), "constant_oa": float(np.mean(hab == 0))}
        log(f"== leaf habit {scheme}: BA {np.mean(bas):.3f} ± {np.std(bas):.3f}; recall {np.mean(rec,0).round(3).tolist()}")
    # per-crown NDVI amplitude by habit
    nd = df[[f"ndvi_m{m:02d}" for m in range(1, 13)]]
    amp = (nd.max(axis=1) - nd.min(axis=1)).values; wint = nd[[f"ndvi_m{m:02d}" for m in (6, 7, 8)]].mean(axis=1).values; summ = nd[[f"ndvi_m{m:02d}" for m in (12, 1, 2)]].mean(axis=1).values
    for h, name in enumerate(["evergreen_native", "conifer", "deciduous_exotic"]):
        sel = hab == h
        out["amplitude"][name] = {"amp_q05_50_95": np.nanquantile(amp[sel], [.05, .5, .95]).round(3).tolist(), "winter_ndvi_q05_50_95": np.nanquantile(wint[sel], [.05, .5, .95]).round(3).tolist(), "summer_ndvi_median": float(np.nanmedian(summ[sel]))}
    ovl = float(np.mean(amp[hab == 2] < np.nanmedian(amp[hab == 0])))
    out["amplitude"]["frac_deciduous_amp_below_evergreen_median"] = ovl
    log(f"amplitude: {out['amplitude']}")
    # known-answer pairs (binary, blocked)
    for s1, s2 in KNOWN_PAIRS:
        sel = df["sp_list"].isin([s1, s2]).values
        if sel.sum() < 100: continue
        yb = (df["sp_list"].values[sel] == s2).astype(int); Xb = X[sel]; sub = df[sel].reset_index(drop=True); bas = []
        for tr, te in folds("block1km", sub, yb, a.k, 0):
            m = clf(0, 200).fit(Xb[tr], yb[tr]); bas.append(balanced_accuracy_score(yb[te], m.predict(Xb[te])))
        out["known_pairs"][f"{s1}~{s2}"] = {"ba": float(np.mean(bas)), "sd": float(np.std(bas)), "n": int(sel.sum())}; log(f"   known pair {s1}~{s2}: BA {np.mean(bas):.3f} ± {np.std(bas):.3f} (n={sel.sum()})")
    # missingness fingerprint: can the NaN pattern alone predict species? (should be near chance; else common-date features needed)
    Xm = np.isnan(X).astype(np.float32); y_lab_m, y_m = np.unique(df["sp_list"].values, return_inverse=True)
    if Xm.std(0).max() > 0:
        bas = []
        for tr, te in folds("block1km", df, y_m, a.k, 0):
            m = clf(0, 100).fit(Xm[tr], y_m[tr]); bas.append(balanced_accuracy_score(y_m[te], m.predict(Xm[te])))
        out["missingness_fingerprint_ba"] = float(np.mean(bas)); log(f"== missingness-only species BA (block1km): {np.mean(bas):.3f} (chance ~{1/len(y_lab_m):.3f})")
    # co-registration shift distribution (v2 series only)
    try:
        sh = []; con = []
        for site, prefix in orders:
            ts = features.load_ts(site, prefix)
            if "shifts" in ts: sh.append(ts["shifts"]); con.append(ts["contrasts"])
        if sh:
            sh = np.concatenate(sh); con = np.concatenate(con); mag = np.abs(sh).max(1)
            out["coregistration"] = {"n_scenes": int(len(sh)), "frac_zero_shift": float((mag == 0).mean()), "frac_shift_ge2": float((mag >= 2).mean()), "frac_at_bound6": float((mag >= 6).mean()),
                                     "mean_contrast_gain": float(np.mean(con[:, 1] - con[:, 0]))}
            log(f"== co-registration: {len(sh)} scenes, zero-shift {(mag==0).mean():.2f}, |shift|>=2 {(mag>=2).mean():.2f}, at bound {(mag>=6).mean():.3f}, mean contrast gain {np.mean(con[:,1]-con[:,0]):.4f}")
    except Exception as e:
        log(f"coregistration summary skipped: {e!r}")
    # class-weight ablation on the species problem (block1km only)
    y_lab, y = np.unique(df["sp_list"].values, return_inverse=True); n_cls = len(y_lab); fl = folds("block1km", df, y, a.k, 0)
    for name, cw in (("balanced", "balanced"), ("unweighted", None)):
        r = []
        for tr, te in fl:
            m = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=0.1, max_leaf_nodes=31, class_weight=cw, random_state=0, early_stopping=False).fit(X[tr], y[tr])
            r.append(metrics(y[te], m.predict(X[te]), n_cls))
        out["weighting"][name] = {k: float(np.mean([x[k] for x in r])) for k in r[0]}; log(f"== species block1km {name}: OA {out['weighting'][name]['oa']:.3f} macroF1 {out['weighting'][name]['macro_f1']:.3f}")
    save(a.out, out)



# ---------------------------------------------------------------------------------------------
# P6: deliverable targets (native/exotic, leaf habit, genus) under two controls the funders' use
# case depends on:
#   (a) LOCATION CONTROL. Urban trees are planted in single-species streets, so a model given only
#       the crown coordinates scores well under a random split. Every target is therefore also run
#       with an xy-only feature set and with leave-street-out folds, so the imagery's contribution
#       is what is left after location is taken away. The delivered model never sees coordinates.
#   (b) LABEL CONTROL. Tiers from treespec.labelqa: C = crowns whose species label looks like a
#       blanket street label rather than a field identification. Each target is run on all labels,
#       on A+B, and evaluated on tier A alone.
# ---------------------------------------------------------------------------------------------
TARGETS = ("native_exotic", "leaf_habit", "genus", "species")


def _targets(df):
    """Return {name: (y, labels)} for the deliverable taxonomic levels."""
    gen = df["sp_list"].str.split("_").str[0].values
    out = {}
    # native/exotic: the ACT register's own call, which is what the funders ask for
    reg_nat = df["native"].fillna("NA").values
    out["native_exotic"] = (np.where(reg_nat == "NATIVE", 1, 0), np.array(["EXOTIC", "NATIVE"]), reg_nat != "NA")
    hab = np.where(np.isin(gen, list(NATIVE_GENERA)), 0, np.where(np.isin(gen, list(CONIFER_GENERA)), 1, 2))
    out["leaf_habit"] = (hab, np.array(["evergreen_native", "conifer", "deciduous_exotic"]), np.ones(len(df), bool))
    g_lab, g_y = np.unique(gen, return_inverse=True)
    out["genus"] = (g_y, g_lab, np.ones(len(df), bool))
    s_lab, s_y = np.unique(df["sp_list"].values, return_inverse=True)
    out["species"] = (s_y, s_lab, np.ones(len(df), bool))
    return out


def _proba(m, X, n_cls):
    """predict_proba mapped onto the global class columns.

    A fold may not contain every class, so `model.classes_` gives the column meaning. sklearn also
    returns two columns for a single-class fit, hence the explicit width check.
    """
    cls = m.classes_.astype(int)
    P = np.zeros((len(X), n_cls), np.float32)
    pr = m.predict_proba(X)
    if pr.shape[1] == len(cls):
        P[:, cls] = pr
    else:
        P[:, cls[0]] = 1.0
    return P


def _run_cv(X, y, df, scheme, n_cls, k, iters, test_mask=None):
    """Out-of-fold metrics; test_mask restricts scoring (not training) to a subset of crowns."""
    r = []
    for tr, te in folds(scheme, df, y, k, 0):
        if test_mask is not None:
            te = te[test_mask[te]]
            if len(te) < 50:
                continue
        if len(np.unique(y[tr])) < 2:
            continue
        m = clf(0, iters).fit(X[tr], y[tr])
        P = _proba(m, X[te], n_cls)
        r.append(metrics(y[te], P.argmax(1), n_cls))
    if not r:
        return None
    return {kk: float(np.mean([x[kk] for x in r])) for kk in r[0]} | {"oa_sd": float(np.std([x["oa"] for x in r])), "n_folds": len(r)}


def p6(a):
    orders = [tuple(o.split("/")) for o in a.orders.split(",")]
    years = [int(y) for y in a.years.split(",")]
    df, feat = load(orders, years, "crown", a.min_obs, a.min_n)
    qa_path = os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv")
    if os.path.exists(qa_path):
        qa = pd.read_csv(qa_path)[["lab", "tier", "run_n", "run_linearity", "run_len", "street_purity", "knn_purity"]]
        df = df.merge(qa, on="lab", how="left")
        df["tier"] = df["tier"].fillna("B")
    else:
        log(f"WARNING no {qa_path}; all crowns treated as tier B")
        df["tier"] = "B"
    df = df.reset_index(drop=True)
    X = df[feat].values.astype(np.float32)
    # location-only control: the coordinates the delivered model must NOT use
    XY = np.c_[df["cx"].values, df["cy"].values].astype(np.float32)
    tg = _targets(df)
    schemes = a.cv.split(",")
    out = {"n": int(len(df)), "years": years, "orders": a.orders, "n_features": len(feat),
           "tier_counts": df.tier.value_counts().to_dict(), "targets": {}, "label_tiers": {}}
    log(f"{len(df)} crowns, {len(feat)} PS features; tiers {out['tier_counts']}")

    # ---- (a) location control: PS features vs xy-only, per target and CV scheme --------------
    for name in TARGETS:
        y, labs, ok = tg[name]
        n_cls = len(labs)
        if n_cls < 2:
            log(f"-- {name}: only one class present, skipped")
            continue
        sub = df[ok].reset_index(drop=True)
        Xs, XYs, ys = X[ok], XY[ok], y[ok]
        base = float(pd.Series(ys).value_counts(normalize=True).max())
        out["targets"][name] = {"n": int(ok.sum()), "n_classes": n_cls, "majority_class_oa": base, "cv": {}}
        for scheme in schemes:
            for fs, Xf in (("planetscope", Xs), ("xy_only", XYs)):
                res = _run_cv(Xf, ys, sub, scheme, n_cls, a.k, a.iters)
                out["targets"][name]["cv"][f"{scheme}|{fs}"] = res
                if res:
                    log(f"== {name:14s} {scheme:9s} {fs:12s}: OA {res['oa']:.3f} +/- {res['oa_sd']:.3f}  "
                        f"macroF1 {res['macro_f1']:.3f}  BA {res['balanced_acc']:.3f}  (majority {base:.3f})")
            save(a.out + ".partial.json", out)

    # ---- (b) label control ------------------------------------------------------------------
    # One fold family over all crowns; within each held-out block the model trained on tier-A
    # (individually credible) labels is scored separately on tier-A and tier-C crowns. If tier-C
    # labels are blanket street labels rather than field identifications, tier-C accuracy should
    # fall below tier-A in the same blocks. The reverse (tier C easier) would mean those streets
    # really are uniform plantings and the labels are fine.
    tier = df["tier"].values
    isA = tier == "A"
    for name in ("native_exotic", "leaf_habit", "genus"):
        y, labs, ok = tg[name]
        n_cls = len(labs)
        # Some classes exist almost only in plantings (Fraxinus_oxycarpa has no tier-A crowns at
        # all, Platanus_occidentalis 15), so a tier-A-trained model could never predict them and
        # macro-F1 would fall for a reason that has nothing to do with label quality. Restrict the
        # comparison to classes with enough crowns in the most restrictive arm.
        cls_ok = np.array([(isA & ok & (y == c)).sum() >= 100 for c in range(n_cls)])
        ok = ok & cls_ok[y]
        log(f"-- {name}: {cls_ok.sum()}/{n_cls} classes have >= 100 tier-A crowns; "
            f"comparison set {ok.sum()} crowns ({labs[~cls_ok].tolist()} excluded)")
        arms = {}
        for train_tier, tag in ((("A",), "train_tierA"), (("A", "B"), "train_noC"), (("A", "B", "C"), "train_all")):
            tr_ok = np.isin(tier, train_tier) & ok
            per = {t: [] for t in ("A", "B", "C")}
            n_tr = []
            for tr, te in folds("block1km", df, y, a.k, 0):
                tr = tr[tr_ok[tr]]
                if len(tr) < 500:
                    continue
                if len(np.unique(y[tr])) < 2:
                    continue
                m = clf(0, a.iters).fit(X[tr], y[tr])
                n_tr.append(len(tr))
                for t in per:
                    sel = te[(tier[te] == t) & ok[te]]
                    if len(sel) < 100:
                        continue
                    per[t].append(metrics(y[sel], _proba(m, X[sel], n_cls).argmax(1), n_cls))
            arms[tag] = {"n_train_median": int(np.median(n_tr)) if n_tr else 0,
                         "test_tier": {t: ({kk: float(np.mean([x[kk] for x in v])) for kk in v[0]} | {"n_folds": len(v)})
                                       for t, v in per.items() if v}}
            txt = "  ".join(f"{t}: OA {r['oa']:.3f} F1 {r['macro_f1']:.3f}" for t, r in arms[tag]["test_tier"].items())
            log(f"== {name:14s} {tag:11s} (n_train {arms[tag]['n_train_median']:6d}) -> {txt}")
            save(a.out + ".partial.json", out)
        out["label_tiers"][name] = arms

    save(a.out, out)



# ---------------------------------------------------------------------------------------------
# P7: is the ceiling set by spatial support? The class-mean phenology separates cleanly
# (summer-minus-winter NDVI: deciduous +0.13, evergreen -0.05, conifer -0.01 — the sign itself
# differs), yet per-crown distributions overlap heavily. At 3 m a crown spanning a handful of
# pixels is mostly background, which is the caveat the project's own domain experts raised. This
# stratifies both the model and a model-free separability measure by crown size.
# ---------------------------------------------------------------------------------------------
# The 2020 crown layer is already filtered to >= 100 m2, so every crown spans at least ~11
# PlanetScope pixels (median 18.6, 95th percentile 40.7). Bins follow the observed distribution.
SIZE_BINS = [100, 130, 170, 230, 305, 530, 1e9]      # crown area m2; /9 gives PlanetScope pixels
SIZE_NAMES = ["11-14px", "14-19px", "19-26px", "26-34px", "34-59px", ">59px"]


def _seasonal_contrast(df):
    """Per-crown summer-minus-winter NDVI: the feature the class means say should separate."""
    w = df[[f"ndvi_m{m:02d}" for m in (6, 7, 8)]].mean(axis=1).values
    su = df[[f"ndvi_m{m:02d}" for m in (12, 1, 2)]].mean(axis=1).values
    return su - w


def p7(a):
    from sklearn.metrics import roc_auc_score

    orders = [tuple(o.split("/")) for o in a.orders.split(",")]
    years = [int(y) for y in a.years.split(",")]
    df, feat = load(orders, years, "crown", a.min_obs, a.min_n)
    qa_path = os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv")
    if os.path.exists(qa_path):
        df = df.merge(pd.read_csv(qa_path)[["lab", "tier"]], on="lab", how="left")
        df["tier"] = df["tier"].fillna("B")
    else:
        df["tier"] = "B"
    df = df.reset_index(drop=True)
    gen = df["sp_list"].str.split("_").str[0]
    hab = np.where(gen.isin(NATIVE_GENERA), 0, np.where(gen.isin(CONIFER_GENERA), 1, 2))
    nat = gen.isin(NATIVE_GENERA).astype(int).values
    X = df[feat].values.astype(np.float32)
    XY = np.c_[df["cx"].values, df["cy"].values].astype(np.float32)
    contrast = _seasonal_contrast(df)
    size_bin = pd.cut(df["area_m2"], SIZE_BINS, labels=SIZE_NAMES, right=False)
    out = {"n": int(len(df)), "years": years, "orders": a.orders,
           "size_bin_counts": size_bin.value_counts().sort_index().to_dict(), "strata": {}}
    log(f"{len(df)} crowns; size bins {out['size_bin_counts']}")

    # Out-of-fold predictions once per target and scheme, then scored within each size bin, so the
    # training set is identical across bins and only the evaluation subset changes.
    for tname, y, n_cls in (("leaf_habit", hab, 3), ("native_exotic", nat, 2)):
        for scheme in a.cv.split(","):
            oof = np.full(len(df), -1, int)
            oof_xy = np.full(len(df), -1, int)
            for tr, te in folds(scheme, df, y, a.k, 0):
                if len(np.unique(y[tr])) < 2:
                    continue
                oof[te] = _proba(clf(0, a.iters).fit(X[tr], y[tr]), X[te], n_cls).argmax(1)
                oof_xy[te] = _proba(clf(0, a.iters).fit(XY[tr], y[tr]), XY[te], n_cls).argmax(1)
            for b in SIZE_NAMES:
                m = (size_bin == b).values & (oof >= 0)
                if m.sum() < 200:
                    continue
                rec = {"n": int(m.sum()),
                       "ba_planetscope": float(balanced_accuracy_score(y[m], oof[m])),
                       "ba_xy_only": float(balanced_accuracy_score(y[m], oof_xy[m])),
                       "oa_planetscope": float(accuracy_score(y[m], oof[m]))}
                # model-free: how well does the single seasonal-contrast feature separate
                # deciduous from evergreen-native crowns in this size class?
                if tname == "leaf_habit":
                    sel = m & np.isin(hab, [0, 2]) & ~np.isnan(contrast)
                    if sel.sum() > 200 and len(np.unique(hab[sel])) == 2:
                        rec["auc_seasonal_contrast"] = float(roc_auc_score((hab[sel] == 2).astype(int), contrast[sel]))
                        rec["contrast_median_deciduous"] = float(np.nanmedian(contrast[sel & (hab == 2)]))
                        rec["contrast_median_evergreen"] = float(np.nanmedian(contrast[sel & (hab == 0)]))
                out["strata"][f"{tname}|{scheme}|{b}"] = rec
                extra = f" AUC(contrast) {rec['auc_seasonal_contrast']:.3f}" if "auc_seasonal_contrast" in rec else ""
                log(f"== {tname:14s} {scheme:9s} {b:8s} n={rec['n']:6d}: BA {rec['ba_planetscope']:.3f} "
                    f"(xy {rec['ba_xy_only']:.3f}){extra}")
            save(a.out + ".partial.json", out)
    # same split by label tier, at the largest sizes only, to separate size from label quality
    big = df["area_m2"].values >= 230
    for tier in ("A", "B", "C"):
        m = big & (df["tier"] == tier).values & np.isin(hab, [0, 2]) & ~np.isnan(contrast)
        if m.sum() > 200 and len(np.unique(hab[m])) == 2:
            out["strata"][f"contrast_auc|big|tier{tier}"] = {
                "n": int(m.sum()), "auc": float(roc_auc_score((hab[m] == 2).astype(int), contrast[m]))}
            log(f"== seasonal-contrast AUC, crowns >= 26 px, tier {tier}: "
                f"{out['strata'][f'contrast_auc|big|tier{tier}']['auc']:.3f} (n={m.sum()})")
    save(a.out, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pilot", choices=["p1", "p2", "p3", "p4", "p5", "p6", "p7"])
    ap.add_argument("--orders", required=True); ap.add_argument("--years", default="2020,2021,2022")
    ap.add_argument("--min-n", type=int, default=300); ap.add_argument("--min-obs", type=int, default=20); ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--cv", default="block1km,random"); ap.add_argument("--k", type=int, default=5); ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6, "p7": p7}[a.pilot](a)


