"""Stage A3 — error budget on stable surfaces, the pre-registered gate (prompt3 §4 A3).

Apparent change is measured on surfaces that cannot have changed between 2020 and 2025 —
buildings (class 6) and ground/pavement (class 2) — inside the same tiles, using the
IDENTICAL processing chain as the crown statistics: the ground model, height normalisation
and pulse-wise density matching are imported from `lidar_chm` rather than reimplemented,
so the two measurements cannot drift apart.

TWO DIFFERENT ERRORS ARE REPORTED, AND THEY ANSWER DIFFERENT QUESTIONS.

  raw_z   — difference of absolute AHD elevations on stable cells. This is the surveys'
            vertical agreement: georeferencing, datum and sensor calibration.

  norm_h  — difference of heights ABOVE EACH EPOCH'S OWN GROUND MODEL on building cells.
            This is the error that actually propagates into a crown's dp95, because a
            crown percentile is a normalised height, so it carries the ground model's
            error as well as the sensor's. THIS IS THE QUANTITY THE GATE IS TESTED ON.

Ground cells are deliberately NOT used for a norm_h budget. Heights are normalised by a
model built from those same ground returns, so a ground cell's normalised height is ~0 in
both epochs by construction and their difference is ~0 regardless of how bad the survey
is. Quoting that as a noise floor would be circular and would make the instrument look
far better than it is. Ground appears in raw_z only, where the comparison is honest.

Stage A4 (`delta`) assembles the per-crown change table on top of that budget: it applies
the pre-registered core panel, classifies the tails, and runs the declared phenology test.
Every threshold it uses comes from the frozen pre-registration, and the classification
thresholds are rescaled to `max(value, 3 * sigma)` using sigma measured in A3, so a noisy
error budget cannot manufacture detections.

Usage:
  python -m treespec.lidar_growth errorbudget --tiles <file|csv> --out <dir>
  python -m treespec.lidar_growth delta --stats <dir> --eb <dir> --out <dir>
"""
import argparse, os, time
import numpy as np

from treespec.lidar_chm import (
    tile_path, read_tile, ground_model, normalise, thin_to_density,
    WORK, GRID, TILE, GROUND_CLASS, BUILDING_CLASS,
)

EPOCHS = (2020, 2025)
MIN_CELL_PTS = 3          # a stable cell needs this many returns in BOTH epochs
ROOF_MIN_H = 2.0          # m above ground, to exclude class-6 points at ground level


def _cell_median(x, y, v, x0, y0, mask, n=int(TILE / GRID), grid=GRID):
    """Per-cell median of `v` over points selected by `mask`; returns (flat_cell_id, value, count)."""
    if not mask.any():
        return np.array([], np.int64), np.array([], np.float32), np.array([], np.int32)
    ix = np.clip(((x[mask] - x0) / grid).astype(np.int32), 0, n - 1)
    iy = np.clip(((y[mask] - y0) / grid).astype(np.int32), 0, n - 1)
    flat = iy.astype(np.int64) * n + ix
    vv = v[mask]
    order = np.argsort(flat, kind="stable")
    flat, vv = flat[order], vv[order]
    first = np.flatnonzero(np.concatenate(([True], flat[1:] != flat[:-1])))
    bounds = np.append(first, flat.size)
    cells = flat[first]
    med = np.empty(cells.size, np.float32)
    cnt = np.diff(bounds).astype(np.int32)
    for i in range(cells.size):                      # per-cell median, not mean: a roof
        med[i] = np.median(vv[bounds[i]:bounds[i + 1]])   # edge point should not drag it
    return cells, med, cnt


def tile_surfaces(key, thin_frac_by_epoch):
    """Per-epoch per-cell medians on building and ground cells, raw and normalised."""
    out = {}
    for ep in EPOCHS:
        p = tile_path(ep, key)
        if p is None:
            return None
        x, y, z, cls, gps, rn, nr, inten = read_tile(p)
        e, n0 = (int(v) for v in key.split("_"))
        x0, y0 = float(e), float(n0)
        dtm = ground_model(x, y, z, cls, x0, y0)
        h = normalise(x, y, z, dtm, x0, y0)
        keep = thin_to_density(gps, thin_frac_by_epoch[ep])
        x, y, z, h, cls = x[keep], y[keep], z[keep], h[keep], cls[keep]

        bld = (cls == BUILDING_CLASS) & (h > ROOF_MIN_H)
        grd = cls == GROUND_CLASS
        out[ep] = {
            "bld_raw": _cell_median(x, y, z, x0, y0, bld),
            "bld_norm": _cell_median(x, y, h, x0, y0, bld),
            "grd_raw": _cell_median(x, y, z, x0, y0, grd),
        }
    return out


def _pair(a, b):
    """Inner-join two (cells, med, cnt) triples on cell id; return the 2025-2020 difference."""
    (ca, va, na), (cb, vb, nb) = a, b
    common, ia, ib = np.intersect1d(ca, cb, return_indices=True)
    ok = (na[ia] >= MIN_CELL_PTS) & (nb[ib] >= MIN_CELL_PTS)
    return common[ok], (vb[ib] - va[ia])[ok]


def robust(d):
    if d.size == 0:
        return dict(n=0, bias=np.nan, sigma=np.nan, p05=np.nan, p95=np.nan)
    med = float(np.median(d))
    return dict(n=int(d.size), bias=med,
                sigma=float(1.4826 * np.median(np.abs(d - med))),
                p05=float(np.percentile(d, 5)), p95=float(np.percentile(d, 95)))


# ----------------------------------------------------------------------------------------
# Stage A4 — per-crown change, core panel, tail classification, phenology test
# ----------------------------------------------------------------------------------------
# Pre-registration §2, Panel C. Values are frozen; they are named here rather than inlined
# so a reader can check them against the document without reading the logic.
PANEL_C = dict(area_min=150.0, knn_d_med_min=36.0, canopy_returns_min=500,
               edge_dist_min=10.0, require_single_stem=True, require_agree=True)
# Pre-registration §6, before the 3*sigma rescale.
THRESH = dict(removal_drop=-3.0, removal_h2025_max=3.0, dieback_drop=-1.5, implausible=5.0)
FLIGHT_2020_MID_DOY = 115.0     # 13 Apr - 6 May midpoint, from the tile headers
OVERLAP_MIN_AREA = 1.0          # m2 of shared area before two crowns count as overlapping


def load_delta(stats_dir):
    """Per-crown metrics for both epochs, widened to one row per crown with d_ columns."""
    import glob as _g, pandas as pd
    files = sorted(_g.glob(f"{stats_dir}/stats_*.parquet"))
    if not files:
        raise SystemExit(f"no stats parquet in {stats_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # the pre-registered point-count filter is on returns ABOVE 2 m; n_returns is every
    # return in the polygon, so the canopy count has to be reconstituted from cover
    df["n_canopy"] = df["n_returns"] * df["cover"]
    # A crown whose BOUNDING BOX crosses a tile edge is selected into both tiles by the
    # extraction, and each copy is computed from only the points on its own side of the
    # line — truncated statistics, counted twice. 122,514 rows came back for 118,375
    # crowns. Keep, for each crown, the tile where it actually has the most returns, and
    # flag it so a split crown can never be mistaken for a clean measurement. Panel C is
    # already protected by the pre-registered 10 m edge-distance filter; this protects the
    # full panel, which is reported beside it.
    tot = df.groupby(["lab", "tile"]).n_returns.sum().rename("tot").reset_index()
    ntiles = tot.groupby("lab").size().rename("n_tiles")
    best = tot.sort_values("tot").groupby("lab").tail(1)[["lab", "tile"]]
    df = df.merge(best, on=["lab", "tile"], how="inner")
    metrics = [c for c in df.columns if c not in ("lab", "epoch", "tile")]
    w = df.pivot_table(index=["lab", "tile"], columns="epoch", values=metrics)
    w.columns = [f"{m}_{int(e)}" for m, e in w.columns]
    w = w.reset_index().merge(ntiles.reset_index(), on="lab", how="left")
    w["split_across_tiles"] = w.n_tiles > 1
    for m in metrics:
        if f"{m}_2020" in w and f"{m}_2025" in w:
            w[f"d_{m}"] = w[f"{m}_2025"] - w[f"{m}_2020"]
    return w


def attach_attributes(w):
    """Join register attributes, label QA, leaf habit, and the two geometry-derived filters."""
    import pandas as pd, geopandas as gpd, numpy as _np
    from treespec import paths, habit as _habit
    from treespec.lidar_chm import load_crowns
    a = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_attrs.csv"))
    q = pd.read_csv(os.path.join(paths.CROWNS_DIR, "singles_2020_labelqa.csv"))
    m = a.merge(q[["lab", "agree", "knn_d_med", "tier", "sp_list"]], on="lab",
                how="left", suffixes=("", "_qa"))
    m["leaf_habit"] = _habit.leaf_habit(m["sp_list"].values)
    m["genus"] = m["sp_list"].astype(str).str.split("_").str[0]

    g = load_crowns()[["lab", "geometry"]]
    b = g.bounds
    # distance from the polygon to the nearest 1 km tile edge, computed from its BOUNDS
    # rather than its centroid: a crown whose centroid sits 20 m inside the tile can still
    # have a third of its canopy in the neighbouring tile, and that part is not measured.
    left = _np.minimum(b.minx % TILE, b.miny % TILE)
    right = _np.minimum(TILE - (b.maxx % TILE), TILE - (b.maxy % TILE))
    g = g.assign(edge_dist=_np.minimum(left, right).values)
    # Crowns whose polygons genuinely OVERLAP another crown: their returns cannot be
    # attributed to one tree. This must not be done with an `intersects` predicate. The
    # crown layer is segmentation-derived and therefore tessellates, so neighbouring
    # crowns share edges by construction and `intersects` is true for almost every crown
    # that has a neighbour at all — it rejected 73% of crowns and would have cut the core
    # panel to 5% for a purely geometric artefact. Overlap is defined here as a shared
    # area above OVERLAP_MIN_AREA, which a shared boundary (zero area) cannot reach.
    j = gpd.sjoin(g[["lab", "geometry"]], g[["lab", "geometry"]], predicate="intersects")
    j = j[j.lab_left != j.lab_right]
    if len(j):
        left = g.set_index("lab").geometry
        inter = left.loc[j.lab_left].reset_index(drop=True).intersection(
            left.loc[j.lab_right].reset_index(drop=True), align=False)
        real = j.assign(a=inter.area.values)
        overlapped = set(real.loc[real.a > OVERLAP_MIN_AREA, "lab_left"])
    else:
        overlapped = set()
    g["overlaps"] = g.lab.isin(overlapped)
    m = m.merge(g[["lab", "edge_dist", "overlaps"]], on="lab", how="left")
    return w.merge(m, on="lab", how="left", suffixes=("", "_attr"))


def core_panel(df):
    """Boolean mask for pre-registration Panel C. Filters are fixed; no outcome is consulted."""
    import numpy as _np
    ok = _np.ones(len(df), bool)
    ok &= df["n_sp"].eq(1).fillna(False).values
    if PANEL_C["require_single_stem"]:
        ok &= df["n_stem"].eq(1).fillna(False).values
    if PANEL_C["require_agree"]:
        ok &= df["agree"].astype(str).eq("True").values
    ok &= (df["area_m2"] >= PANEL_C["area_min"]).fillna(False).values
    ok &= (df["knn_d_med"] >= PANEL_C["knn_d_med_min"]).fillna(False).values
    ok &= (df["edge_dist"] >= PANEL_C["edge_dist_min"]).fillna(False).values
    ok &= ~df["overlaps"].fillna(True).values
    for ep in (2020, 2025):
        ok &= (df[f"n_canopy_{ep}"] >= PANEL_C["canopy_returns_min"]).fillna(False).values
    return ok


def classify(df, sigma):
    """Pre-registration §6, with every threshold rescaled to max(value, 3*sigma)."""
    import numpy as _np
    s3 = 3.0 * float(sigma)
    t_rem = min(THRESH["removal_drop"], -s3)          # more negative of the two
    t_die = min(THRESH["dieback_drop"], -s3)
    t_imp = max(THRESH["implausible"], s3)
    d, h25 = df["d_p95"].values, df["p95_2025"].values
    cls = _np.full(len(df), "stable", dtype=object)
    cls[(d <= t_die)] = "dieback"
    cls[(d <= t_rem) & (h25 < THRESH["removal_h2025_max"])] = "removal"
    cls[d >= t_imp] = "implausible"
    return cls, dict(t_removal=t_rem, t_dieback=t_die, t_implausible=t_imp, sigma=float(sigma))


def load_leafdrop(paths_glob):
    """Per-species leaf-drop DOY, pooled over every genus table that has been produced.

    Pre-registration Amendment 1: the covariate is the same NDVI half-decline measurement
    as the original oak table, applied to the other deciduous genera. Tables are read
    from a glob so that adding a genus needs no code change.
    """
    import glob as _g, pandas as pd
    # comma-separated patterns rather than a brace expression: glob does not expand braces,
    # and the oak table and the per-genus tables live in different directories
    files = sorted({f for pat in paths_glob.split(",") for f in _g.glob(pat.strip())})
    frames = []
    for f in files:
        d = pd.read_csv(f)
        spcol = next((c for c in ("sp_list", "species", "sp") if c in d.columns), None)
        doycol = next((c for c in ("doy", "leafdrop_doy", "drop_doy") if c in d.columns), None)
        if spcol and doycol and len(d):
            f = d[[spcol, doycol]].rename(columns={spcol: "sp_list", doycol: "doy"})
            f = f.dropna()
            if len(f):
                frames.append(f)
    if not frames:
        return None
    ld = pd.concat(frames, ignore_index=True)
    # median over crowns and years; a species' drop date is a population property here
    # a species' drop date is a population property: median over its crowns and years,
    # and n_drop is carried so a date resting on two crowns can be down-weighted or cut
    g = ld.groupby("sp_list").doy.agg(["median", "size"])
    return g.rename(columns={"median": "leafdrop_doy", "size": "n_drop"}).reset_index()


def _graded_percrown(d, label, min_species=3, min_crowns_per_species=5, min_drop_obs=20):
    """Per-crown mixed model: does apparent structural gain scale with leaf-drop lead?

    THE REPLICATION UNIT IS THE INDIVIDUAL CROWN, not the species mean. An earlier version
    of this function regressed precision-weighted species means, on the reasoning that
    `lead_days` varies only between species so the regression has only species-many
    independent units. That reasoning is right about the DEGREES OF FREEDOM and wrong
    about the MODEL: the species-level term gets species-many df either way, but fitting
    to individuals is what exposes the within-species spread and — the part that actually
    matters here — lets confounders that vary WITHIN a species be controlled.

    Those confounders are not hypothetical for this response. A crown's apparent dp95
    depends on how big it already is, how much of its neighbourhood intrudes, which
    district it sits in, and how hard its tile had to be thinned for density matching.
    All four vary within a species, so a species mean silently averages over them and a
    species-level regression cannot adjust for any of them.

    Fixed effects: lead_days (the pre-registered predictor) plus the crown-level nuisance
    terms. Random intercept on species, so the species-level term is not credited with
    thousands of independent observations. Random intercept on district as well, since
    planting cohorts are spatially clustered and Canberra Central holds a large share.
    """
    import numpy as _np, pandas as pd
    import statsmodels.formula.api as smf
    d = d.dropna(subset=["d_p95", "lead_days", "sp_list"]).copy()
    # A species whose leaf-drop date rests on a handful of crown-years contributes a very
    # noisy value of the predictor, and a species with one or two crowns in the panel makes
    # a singular random-effect group. Both are dropped BEFORE any outcome is inspected;
    # these are properties of the covariate and the panel, not of the result.
    if "n_drop" in d.columns:
        d = d[d.n_drop >= min_drop_obs]
    keep = d.sp_list.value_counts()
    d = d[d.sp_list.isin(keep[keep >= min_crowns_per_species].index)]
    nsp = d.sp_list.nunique()
    if nsp < min_species or len(d) < 50:
        return dict(test=label, n_crowns=int(len(d)), n_species=int(nsp),
                    verdict=f"underpowered: {nsp} species / {len(d)} crowns")

    def z(v):
        v = pd.to_numeric(v, errors="coerce")
        sd = v.std()
        return (v - v.mean()) / (sd if sd and _np.isfinite(sd) else 1.0)

    d["lead_z"] = z(d.lead_days)
    d["area_z"] = z(d.area_m2)
    d["base_z"] = z(d.p95_2020)          # baseline height: tall crowns cannot grow much
    d["knn_z"] = z(d.knn_d_med)          # neighbour intrusion
    d["thin_z"] = z(d.get("thin_2020", pd.Series(0.0, index=d.index)))
    d = d.replace([_np.inf, -_np.inf], _np.nan).dropna(
        subset=["lead_z", "area_z", "base_z", "knn_z", "d_p95"])
    # DO NOT pass method="lbfgs" here. On this data it lands on the boundary of the
    # parameter space and returns a DEGENERATE fit — coefficient exactly 0.0, standard
    # error nan, random-effect variance exactly 0 — while still reporting
    # converged=True. Checking .converged does not catch it. That fit was being reported
    # as "no detectable dose-response", i.e. a false null, when the default optimiser on
    # identical data returns a coefficient of 0.132 with s.e. 0.042.
    fit, why = None, []
    for kw in ({}, dict(method="powell"), dict(method="cg", maxiter=500)):
        try:
            cand = smf.mixedlm("d_p95 ~ lead_z + area_z + base_z + knn_z", d,
                               groups=d["sp_list"]).fit(**kw)
        except Exception as e:
            why.append(f"{kw or 'default'}: {type(e).__name__}"); continue
        se = float(cand.bse.get("lead_z", _np.nan))
        revar = float(cand.cov_re.iloc[0, 0]) if cand.cov_re.size else 0.0
        # a usable fit has a finite, positive, non-absurd standard error and has not
        # collapsed its random effect to exactly zero
        if _np.isfinite(se) and 0 < se < 1e3 and revar > 1e-10:
            fit = cand; break
        why.append(f"{kw or 'default'}: degenerate (se={se}, re_var={revar})")
    if fit is None:
        # report the failure as a failure, never as a null result
        return dict(test=label, n_crowns=int(len(d)), n_species=int(nsp),
                    verdict="DEGENERATE FIT — not a null result: " + "; ".join(why))
    m = fit
    sd_lead = float(d.lead_days.std()) or 1.0
    beta_z = float(m.params.get("lead_z", _np.nan))
    return dict(
        test=label, n_crowns=int(len(d)), n_species=int(nsp),
        # reported per DAY of lead, the pre-registered scale, by undoing the z transform
        slope_m_per_day=beta_z / sd_lead,
        se_m_per_day=float(m.bse.get("lead_z", _np.nan)) / sd_lead,
        p_value=float(m.pvalues.get("lead_z", _np.nan)),
        sd_species_intercept=float(_np.sqrt(m.cov_re.iloc[0, 0])) if m.cov_re.size else None,
        resid_sd=float(_np.sqrt(m.scale)),
        covariates={k: float(m.params[k]) for k in ("area_z", "base_z", "knn_z")
                    if k in m.params},
        verdict=("consistent with the predicted artefact"
                 if (beta_z > 0 and float(m.pvalues.get("lead_z", 1.0)) < 0.05)
                 else "no detectable dose-response"))


def _graded_speciesmeans(g, label):
    """Precision-weighted species-mean regression, kept ONLY as a cross-check.

    This is the aggregated form. It is reported beside the per-crown model so the two can
    be compared, never instead of it.
    """
    import numpy as _np
    if len(g) < 3:
        return dict(test=label, n_species=int(len(g)), verdict="underpowered: <3 species")
    w = 1.0 / _np.maximum(g.sem_d.values, 1e-6) ** 2
    x, y = g.lead_days.values, g.mean_d.values
    b, a0 = _np.polyfit(x, y, 1, w=_np.sqrt(w))
    r = float(_np.corrcoef(x, y)[0, 1])
    n = len(g)
    mdr = float(_np.sqrt(7.85 / (n - 3 + 7.85))) if n > 3 else float("nan")
    return dict(test=label, n_species=int(n), slope_m_per_day=float(b), r=r,
                min_detectable_r=mdr)


def phenology_test(df, leafdrop_glob, original_csv):
    """Pre-registration §5 as amended: two-group contrast plus two graded regressions."""
    import numpy as _np, pandas as pd
    out = {}
    dec_all = df[df.leaf_habit == "deciduous"]
    eve_all = df[df.leaf_habit == "evergreen"]
    # (1) primary: the two-group contrast, which needs no leaf-drop estimate at all
    out["two_group"] = dict(
        test="deciduous vs evergreen mean d_p95",
        n_deciduous=int(len(dec_all)), n_evergreen=int(len(eve_all)),
        mean_d_deciduous=float(dec_all.d_p95.mean()) if len(dec_all) else None,
        mean_d_evergreen=float(eve_all.d_p95.mean()) if len(eve_all) else None,
        difference=(float(dec_all.d_p95.mean() - eve_all.d_p95.mean())
                    if len(dec_all) and len(eve_all) else None))

    ld = load_leafdrop(leafdrop_glob)
    if ld is None:
        out["graded_extended"] = dict(test="graded", verdict="no leaf-drop tables found")
        return None, out
    g = (df.groupby("sp_list")
           .agg(mean_d=("d_p95", "mean"),
                sem_d=("d_p95", lambda v: v.std() / max(_np.sqrt(len(v)), 1)),
                n=("d_p95", "size"), habit=("leaf_habit", "first"))
           .reset_index().merge(ld, on="sp_list", how="left"))
    g["lead_days"] = FLIGHT_2020_MID_DOY - g["leafdrop_doy"]
    usable = g[(g.habit == "deciduous") & g.lead_days.notna() & (g.n >= 20)]

    # per-crown frame carrying the species-level predictor alongside each individual
    dpc = df.merge(ld, on="sp_list", how="left")
    dpc["lead_days"] = FLIGHT_2020_MID_DOY - dpc["leafdrop_doy"]
    dec_pc = dpc[dpc.leaf_habit == "deciduous"]

    # (2) THE AMENDED TEST, fitted to individual crowns
    out["graded_extended"] = _graded_percrown(dec_pc, "per-crown mixed model, extended species set")
    # (3) the same model on the originally pre-registered oak-only covariate, so a reader
    #     can see whether extending the table changed the answer
    orig = pd.read_csv(original_csv) if os.path.exists(original_csv) else None
    if orig is not None and "sp_list" in orig.columns:
        out["graded_asfrozen"] = _graded_percrown(
            dec_pc[dec_pc.sp_list.isin(set(orig.sp_list))],
            "per-crown mixed model, oak-only as pre-registered")
    # (4) LABEL-NOISE SENSITIVITY: the register's species labels are not fully accurate,
    #     so the same model is refitted on crowns whose register entry agrees with the
    #     crown layer. If the two disagree, the result is label-driven.
    if "agree" in dec_pc.columns:
        out["graded_agree_only"] = _graded_percrown(
            dec_pc[dec_pc.agree.astype(str) == "True"],
            "per-crown mixed model, register-agreeing crowns only")
    # (5) aggregated cross-check only, never the primary
    out["crosscheck_species_means"] = _graded_speciesmeans(usable, "species means (cross-check)")
    return g, out


def run_delta(stats_dir, eb_dir, out_dir, leafdrop_csv, leafdrop_glob):
    import pandas as pd, numpy as _np, glob as _g, json
    os.makedirs(out_dir, exist_ok=True)
    w = attach_attributes(load_delta(stats_dir))
    w["core_panel"] = core_panel(w)

    ebf = sorted(_g.glob(f"{eb_dir}/eb_*.csv"))
    if not ebf:
        raise SystemExit(f"no error budget in {eb_dir} — A3 is the gate and must run first")
    eb = pd.concat([pd.read_csv(f) for f in ebf], ignore_index=True)
    bud = eb[eb.surface == "bld_norm"]
    # The gate quantity is measured on BUILDING cells, and not every tile has buildings —
    # rural edge tiles return none. Reporting sigma without saying which tiles it was
    # measured on would let a budget from the built-up core stand in for the whole study
    # area. State the coverage in tiles AND, because that is what actually matters, in
    # CROWNS: a budget covering 99% of crowns on 89% of tiles is fine; the reverse is not.
    have_bud = set(bud.loc[bud.n > 0, "tile"])
    n_tiles_total = int(eb.tile.nunique())
    crowns_per_tile = w.groupby("tile").size()
    crowns_covered = int(crowns_per_tile.reindex(list(have_bud)).fillna(0).sum())
    coverage = dict(tiles_with_building_budget=len(have_bud), tiles_total=n_tiles_total,
                    crowns_on_covered_tiles=crowns_covered, crowns_total=int(len(w)),
                    crown_coverage_pct=round(100.0 * crowns_covered / max(len(w), 1), 2))
    sigma = float(_np.median(bud.loc[bud.n > 0, "sigma"].dropna()))
    bias = float(_np.median(bud.loc[bud.n > 0, "bias"].dropna()))
    # spatial structure: the pre-registration requires a per-tile correction if bias
    # differs between tiles by more than sigma
    # MAD-based spread, not the standard deviation. Buildings are "surfaces that cannot
    # have changed" only where nothing was built: one tile (691000_6093000) has bias
    # +4.2 m and p95 +13.6 m because buildings went UP there between 2020 and 2025.
    # A plain sd over tiles is 0.224 because of that single tile and would falsely
    # declare spatial structure in the bias; the robust spread is ~0.01.
    _bb = bud.loc[bud.n > 0, "bias"]
    bias_spread = float(1.4826 * (_bb - _bb.median()).abs().median())
    coverage_construction = int((bud.n > 0).sum() and (bud.sigma >= 0.50).sum())
    coverage["bias_spread_between_tiles"] = bias_spread
    coverage["bias_has_spatial_structure"] = bool(bias_spread > sigma)
    coverage["tiles_failing_individually"] = coverage_construction
    coverage["note_on_failing_tiles"] = (
        "Tiles whose own sigma exceeds 0.50 m are construction sites, not instrument "
        "failures: the stable-surface assumption holds only where nothing was built. "
        "The gate uses the median across tiles, which is robust to them.")
    w["cls"], thr = classify(w, sigma)
    gate = ("FAIL" if sigma >= 0.50 else
            "PASS" if (abs(bias) < 0.15 and sigma < 0.25) else "QUALIFIED")

    # both panels, always side by side, so the cost of filtering is visible (§2)
    phen = {}
    for nm, d in (("core", w[w.core_panel]), ("full", w)):
        per_sp, phen[nm] = phenology_test(d, leafdrop_glob, leafdrop_csv)
        if per_sp is not None:
            per_sp.to_csv(f"{out_dir}/phenology_by_species_{nm}.csv", index=False)
    w.to_csv(f"{out_dir}/crown_structure_2020_2025.csv", index=False)
    summary = dict(n_crowns=int(len(w)), n_core=int(w.core_panel.sum()),
                   n_split_across_tiles=int(w.split_across_tiles.sum()),
                   gate=gate, sigma_norm_h=sigma, bias_norm_h=bias, thresholds=thr,
                   gate_coverage=coverage,
                   cls_counts_full={k: int(v) for k, v in pd.Series(w.cls).value_counts().items()},
                   cls_counts_core={k: int(v) for k, v in
                                    pd.Series(w.loc[w.core_panel, "cls"]).value_counts().items()},
                   phenology=phen)
    open(f"{out_dir}/delta_summary.json", "w").write(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    eb = sub.add_parser("errorbudget")
    eb.add_argument("--tiles", required=True)
    eb.add_argument("--out", default=f"{WORK}/errorbudget")
    dl = sub.add_parser("delta")
    dl.add_argument("--stats", default=f"{WORK}/crown_stats")
    dl.add_argument("--eb", default=f"{WORK}/errorbudget")
    dl.add_argument("--out", default="output/lidar")
    dl.add_argument("--leafdrop", default="output/figures/fig06_oak_leafdrop_per_tree.csv",
                    help="the originally pre-registered oak-only table")
    dl.add_argument("--leafdrop-glob",
                    default=("output/figures/fig06_oak_leafdrop_per_tree.csv,"
                             "output/figures/leafdrop/ld_*_per_tree.csv"),
                    help="all leaf-drop tables, pre-registration Amendment 1")
    a = ap.parse_args()
    if a.cmd == "delta":
        run_delta(a.stats, a.eb, a.out, a.leafdrop, a.leafdrop_glob)
        return

    import laspy, pandas as pd
    keys = (open(a.tiles).read().split() if os.path.exists(a.tiles) else a.tiles.split(","))
    os.makedirs(a.out, exist_ok=True)
    for key in keys:
        t0 = time.time()
        dens = {}
        for ep in EPOCHS:
            p = tile_path(ep, key)
            if p:
                with laspy.open(p) as f:
                    dens[ep] = f.header.point_count / (TILE * TILE)
        if len(dens) < 2:
            continue
        tgt = min(dens.values())
        # same per-tile density matching as the crown statistics: thin whichever epoch is
        # denser, in whichever direction that happens to be for this tile
        frac = {ep: min(tgt / dens[ep], 1.0) for ep in EPOCHS}
        s = tile_surfaces(key, frac)
        if s is None:
            continue
        rows = []
        for surf in ("bld_raw", "bld_norm", "grd_raw"):
            cells, d = _pair(s[2020][surf], s[2025][surf])
            rows.append(dict(tile=key, surface=surf, **robust(d),
                             thin_2020=round(frac[2020], 4), thin_2025=round(frac[2025], 4),
                             dens_2020=round(dens[2020], 2), dens_2025=round(dens[2025], 2)))
        df = pd.DataFrame(rows)
        df.to_csv(f"{a.out}/eb_{key}.csv", index=False)
        print(f"  {key}: {time.time()-t0:.1f}s " +
              " | ".join(f"{r.surface} n={r.n} bias={r.bias:+.3f} sigma={r.sigma:.3f}"
                         for r in df.itertuples()), flush=True)


if __name__ == "__main__":
    main()
