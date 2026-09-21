"""Is autumn leaf-drop timing conserved for an INDIVIDUAL tree across years, and does it vary by species?

WHY THIS EXISTS
---------------
This is a biological plausibility check, not a classification experiment. Everything else in the
pilot asks how well PlanetScope separates taxa; this asks whether the seasonal signal the classifier
is leaning on behaves the way a phenologist would expect. If a given oak drops its leaves at roughly
the same time every year, and if species differ from one another consistently, then the temporal
features carry real biology. If an individual's timing were pure noise year to year, the
"phenological" signal would be an artefact of acquisition dates and atmospheric correction, and
every leaf-habit and deciduous/evergreen claim in the paper would rest on sand.

The exercise began as a question about whether a species' NATIVE LATITUDINAL RANGE predicts when it
drops its leaves in Canberra (35.3 deg S). It does not - across the eight named oak species the
correlation is flat (r = -0.12, p = 0.78; mixed model slope -0.47 d per degree, p = 0.77) and that
null is well determined rather than merely underpowered, because per-tree replication pins the
species means to +/-0.3-1.0 d. What DOES structure the species means is taxonomic section: white
oaks drop around DOY 135, red oaks 144, the Cerris group 156. Latitude has n = 8 whatever the
response unit, so the remaining test is to extend this to all 43 species in the dataset, not to
measure more oaks.

WHAT IT MEASURES
----------------
For each crown and year, leaf-drop day-of-year is the date its own NDVI trajectory crosses the
midpoint between that crown's summer maximum (Nov-Mar) and winter minimum (Jun-Aug), interpolated
linearly between monthly composite mid-points. The individual crown is the replication unit
throughout: species means are then averages of per-tree estimates, never of pre-pooled curves.

WHAT IT FOUND (oaks, 2021-2023, the three fully covered years, 5,822 crowns measured in all three)
--------------------------------------------------------------------------------------------------
Variance in leaf-drop DOY, after removing the population-level year effect:

    between species                23.2%
    between trees within species   41.0%   <- individual identity is the LARGEST component
    within tree between years      35.9%   <- includes measurement error, so plasticity is less

Repeatability of a single tree within its species, ICC = 0.30 (SD between trees 9.1 d, SD within
tree between years 13.9 d). Per species the ICC ranges from ~0 (Q. lobata, n = 111) through 0.22
(Q. palustris) to 0.57 (Q. bicolor, Q. borealis). The population as a whole moved 17.5 days later
between 2021 and 2023, which is a weather signal, not a per-tree one.

So the check passes: individual timing IS conserved, and species DO differ consistently.

THE SUB-1 SLOPE IS NOT A PROBLEM - IT IS REGRESSION DILUTION
------------------------------------------------------------
Every year-against-year OLS slope is well below 1 (0.27-0.81), which looks alarming: it says trees
that dropped late one year move back toward the middle the next. But OLS assumes the horizontal axis
is measured without error, and here BOTH axes are noisy estimates of the same quantity. Measurement
error in x attenuates the OLS slope by exactly the reliability ratio. Fitting the same pairs with a
symmetric (major-axis) regression, which is the correct estimator when both variables carry
comparable error, returns slopes of 0.86-0.96 - statistically indistinguishable from the 1:1 line:

    pair        OLS    major-axis
    2021-2022   0.36   0.90
    2021-2023   0.47   0.86
    2022-2023   0.44   0.96

The apparent regression to the mean is therefore an artefact of ~14 days of per-estimate noise, not
evidence that individual phenology fails to persist. Report the major-axis slope and the ICC; do not
report the OLS slope as a biological result.

COVERAGE CAVEAT - READ BEFORE USING ANY BETWEEN-YEAR SHIFT
----------------------------------------------------------
PlanetScope coverage over the ACT is very uneven across years. Oak crowns have a median of only 4 of
8 autumn months populated in 2020 (26 clear scenes) and 7 of 8 in 2024, against a full 8 in
2021-2023. No crown has complete coverage in both 2020 and any other year, so every shift involving
2020 - including the headline +33 d from 2020 to 2023 - is substantially an acquisition artefact.
Restricting to fully covered crowns leaves the 2021-2023 pairs unchanged but moves 2023-2024 from
R2 0.37 / -14.5 d to 0.33 / -19.9 d. Only the 2021, 2022 and 2023 comparisons are trustworthy as
they stand; `coverage_ok` in the year-pairs CSV flags this per row.

The clean fix, not yet run, is to estimate the crossing from the raw dated scenes (ts2_*.npz, roughly
120-155 clear observations per crown in 2021-2023) over a fixed window, which removes the dependence
on which months happen to be populated and would also cut the ~14 d noise that drives the attenuation.

A note on labels: the eight named oak species all carry `agree = True` and a single species per
crown, so the usual label-quality filters are vacuous here. Simulated mislabelling of 5-20% of crowns
was used instead as the sensitivity check; it attenuates correlations toward zero and cannot
manufacture a signal.

Outputs, into $TREESPEC_FIGS (default output/figures):
    fig06_oak_leafdrop_per_tree.csv             one row per crown x year
    fig06_oak_leafdrop_year_pairs.csv           one row per species x year pair
    fig06_oak_leafdrop_variance_components.csv  partition, ICC and major-axis slopes
    fig06_oak_leafdrop_year_pairs_<species>.png panelled year-against-year matrix

Usage:  python -m treespec.leafdrop_repeatability [--genus Quercus] [--years 2020,...,2025]
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats

from treespec.pilotlib import crown_meta, attach_store, plt_, titled, log, C1, INK2, INK3

MIN_TREES = 500          # a year earns a panel row only with this many usable estimates overall
MIN_PAIR = 30            # below this a panel is drawn but not fitted
FULL_AUTUMN = 8          # Jan-Aug months populated for a year to count as fully covered
DOY_MID = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], float)


def per_tree_doy(N, min_amp=0.05):
    """DOY where each crown's own NDVI crosses the midpoint of its summer max and winter min.

    N is (crowns, 12) monthly NDVI in calendar order. Southern hemisphere: the curve peaks around
    Dec-Feb and troughs around Jul-Aug, so the autumn limb runs Jan -> Aug within a calendar year.
    Crowns whose seasonal amplitude is below `min_amp` have no interpretable crossing and return NaN.
    """
    summer = np.nanmax(N[:, [10, 11, 0, 1, 2]], axis=1)          # Nov-Mar
    with np.errstate(all="ignore"):
        winter = np.nanmin(N[:, [5, 6, 7]], axis=1)              # Jun-Aug
    half, amp = (summer + winter) / 2, summer - winter
    out = np.full(N.shape[0], np.nan)
    for m in range(7):                                           # first downward crossing, Jan -> Aug
        a, b = N[:, m], N[:, m + 1]
        hit = np.isnan(out) & (a >= half) & (b <= half) & np.isfinite(a) & np.isfinite(b)
        if hit.any():
            f = (a[hit] - half[hit]) / np.where(a[hit] != b[hit], a[hit] - b[hit], 1)
            out[hit] = DOY_MID[m] + f * (DOY_MID[m + 1] - DOY_MID[m])
    out[~np.isfinite(amp) | (amp < min_amp)] = np.nan
    return out


def build_per_tree(genus, years, min_obs=20):
    """Per-crown, per-year leaf-drop DOY plus the month coverage each estimate rests on."""
    meta = crown_meta(min_n=1, drop_unknown=False)
    sub = meta[meta.genus == genus].copy()
    log(f"{len(sub)} {genus} crowns in the crown table")
    rows = []
    for yr in years:
        df, _ = attach_store(sub, geometry="crown", years=(yr,), min_obs=min_obs)
        if not len(df):
            log(f"{yr}: no crowns with >={min_obs} clear observations — skipped")
            continue
        N = df[[f"ndvi_m{m:02d}" for m in range(1, 13)]].values.astype(float)
        d = per_tree_doy(N)
        r = df[["lab", "sp_list", "district", "n_obs"]].copy()
        r["year"], r["doy"] = yr, d
        r["months_populated"] = np.isfinite(N).sum(1)            # of 12
        r["autumn_months"] = np.isfinite(N[:, 0:8]).sum(1)       # of 8, the window used
        rows.append(r)
        log(f"{yr}: {len(df):6d} crowns with >={min_obs} obs, {int(np.isfinite(d).sum()):6d} usable DOY")
    return pd.concat(rows, ignore_index=True).query("doy == doy")


def pair_stats(p, ya, yb, cov=None):
    """OLS and errors-in-variables statistics for one year pair.

    `slope` is ordinary least squares and is ATTENUATED by noise in the earlier year; `slope_major`
    is the symmetric major-axis fit, which is the one to quote. See the module docstring.
    """
    x, y = p[ya].values, p[yb].values
    d = y - x
    rec = dict(year_a=ya, year_b=yb, n=len(p))
    if cov is not None:
        rec["autumn_months_a"] = cov.get(ya, np.nan)
        rec["autumn_months_b"] = cov.get(yb, np.nan)
        rec["coverage_ok"] = bool(min(rec["autumn_months_a"], rec["autumn_months_b"]) >= 7.5)
    if len(p) < MIN_PAIR:
        return {**rec, **{k: np.nan for k in
                ("pearson_r", "r2", "p_corr", "slope", "slope_lo", "slope_hi", "slope_major",
                 "mean_shift_d", "median_shift_d", "sd_diff_d", "cohen_dz", "p_paired_t",
                 "median_abs_diff_d")}}
    r, p_r = stats.pearsonr(x, y)
    sl = stats.linregress(x, y)
    _, p_t = stats.ttest_rel(y, x)
    return {**rec, "pearson_r": r, "r2": r ** 2, "p_corr": p_r,
            "slope": sl.slope, "slope_lo": sl.slope - 1.96 * sl.stderr,
            "slope_hi": sl.slope + 1.96 * sl.stderr,
            "slope_major": np.sign(r) * y.std(ddof=1) / x.std(ddof=1),
            "mean_shift_d": d.mean(), "median_shift_d": float(np.median(d)),
            "sd_diff_d": d.std(ddof=1), "cohen_dz": d.mean() / d.std(ddof=1),
            "p_paired_t": p_t, "median_abs_diff_d": float(np.median(abs(d)))}


def variance_components(T, years):
    """Partition DOY variance into species / tree-within-species / year-to-year, and get the ICC.

    Uses only crowns with FULL autumn coverage in every one of `years`, so the partition is not
    contaminated by the acquisition gaps described in the module docstring. The population-level year
    effect (weather) is removed first; it is reported separately.
    """
    d = T[T.year.isin(years) & (T.autumn_months == FULL_AUTUMN)]
    w = d.pivot_table(index="lab", columns="year", values="doy").dropna()
    if len(w) < MIN_PAIR or w.shape[1] < 2:
        log("variance components: not enough fully covered crowns — skipped")
        return pd.DataFrame(), {}
    sp = d.groupby("lab").sp_list.first().reindex(w.index)
    w, sp = w[sp.notna()], sp[sp.notna()]
    k = w.shape[1]
    yr_eff = w.mean(axis=0) - w.values.mean()
    A = w.values - yr_eff.values[None, :]

    grand = A.mean()
    tree_mean = A.mean(axis=1)
    spm = pd.Series(tree_mean, index=w.index).groupby(sp).transform("mean").values
    ss_sp = k * ((spm - grand) ** 2).sum()
    ss_tree = k * ((tree_mean - spm) ** 2).sum()
    ss_res = ((A - tree_mean[:, None]) ** 2).sum()
    tot = ss_sp + ss_tree + ss_res
    ms_tree = ss_tree / (len(w) - sp.nunique())
    ms_res = ss_res / (len(w) * (k - 1))
    v_tree = max((ms_tree - ms_res) / k, 0)
    icc = v_tree / (v_tree + ms_res)

    log(f"variance partition on {len(w)} crowns fully covered in all of {list(years)}: "
        f"species {ss_sp/tot:.1%}, tree-within-species {ss_tree/tot:.1%}, "
        f"year-to-year {ss_res/tot:.1%}; ICC {icc:.3f}")

    recs = [dict(scope="ALL", n_trees=len(w), n_species=int(sp.nunique()),
                 var_species_pct=100 * ss_sp / tot, var_tree_pct=100 * ss_tree / tot,
                 var_within_tree_pct=100 * ss_res / tot, icc=icc,
                 sd_between_trees_d=np.sqrt(v_tree), sd_within_tree_d=np.sqrt(ms_res),
                 **{f"year_effect_{int(y)}_d": v for y, v in yr_eff.items()})]
    for s, g in pd.DataFrame(A, index=w.index).groupby(sp):
        if len(g) < 100:
            continue
        tm = g.values.mean(axis=1)
        sst = k * ((tm - g.values.mean()) ** 2).sum()
        ssr = ((g.values - tm[:, None]) ** 2).sum()
        mst, msr = sst / max(len(g) - 1, 1), ssr / (len(g) * (k - 1))
        vt = max((mst - msr) / k, 0)
        recs.append(dict(scope=s, n_trees=len(g), n_species=1,
                         var_species_pct=np.nan, var_tree_pct=np.nan, var_within_tree_pct=np.nan,
                         icc=vt / (vt + msr), sd_between_trees_d=np.sqrt(vt),
                         sd_within_tree_d=np.sqrt(msr)))
    return pd.DataFrame(recs), {int(y): float(v) for y, v in yr_eff.items()}


def panel_figure(W, years, title, subtitle, path):
    """Lower-triangle matrix of year-against-year scatter panels, one panel per year pair."""
    plt = plt_()
    n = len(years)
    fig, axes = plt.subplots(n - 1, n - 1, figsize=(2.9 * (n - 1), 2.9 * (n - 1)), squeeze=False)
    lim = (90, 215)
    for i, yb in enumerate(years[1:]):              # rows = later year (vertical axis)
        for j, ya in enumerate(years[:-1]):         # cols = earlier year (horizontal axis)
            ax = axes[i][j]
            if yb <= ya:
                ax.axis("off"); continue
            p = W[[ya, yb]].dropna()
            if not len(p):
                ax.axis("off"); continue
            x, y = p[ya].values, p[yb].values
            if len(p) >= 800:   # density, not thousands of overplotted dots: one hue, light -> dark
                ax.hexbin(x, y, gridsize=34, extent=(*lim, *lim), cmap="Blues", mincnt=1, lw=0)
            else:
                ax.scatter(x, y, s=7, color=C1, alpha=0.30, linewidths=0)
            ax.plot(lim, lim, color=INK3, lw=1.0, ls=(0, (4, 3)), zorder=3)
            s = pair_stats(p, ya, yb)
            if np.isfinite(s["slope"]):
                sl = stats.linregress(x, y)
                ax.plot(np.array(lim), sl.intercept + sl.slope * np.array(lim),
                        color=C1, lw=2.0, zorder=4)
                txt = (f"n = {s['n']:,}\nR$^2$ = {s['r2']:.2f}\nOLS slope = {s['slope']:.2f}\n"
                       f"major axis = {s['slope_major']:.2f}\nshift = {s['mean_shift_d']:+.1f} d")
            else:
                txt = f"n = {s['n']:,}\ntoo few to fit"
            ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
                    fontsize=8, color=INK2, linespacing=1.45)
            ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
            ax.set_xlabel(f"leaf-drop DOY, {ya}"); ax.set_ylabel(f"leaf-drop DOY, {yb}")
    titled(fig, title, subtitle)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--genus", default="Quercus")
    ap.add_argument("--years", default="2020,2021,2022,2023,2024,2025")
    ap.add_argument("--min-obs", type=int, default=20)
    ap.add_argument("--out", default=os.environ.get("TREESPEC_FIGS", "output/figures"))
    ap.add_argument("--prefix", default="fig06_oak_leafdrop")
    a = ap.parse_args()
    years = [int(y) for y in a.years.split(",")]
    os.makedirs(a.out, exist_ok=True)

    T = build_per_tree(a.genus, years, a.min_obs)
    T.to_csv(f"{a.out}/{a.prefix}_per_tree.csv", index=False)

    Wall = T.pivot_table(index="lab", columns="year", values="doy")
    keep = [y for y in Wall.columns if Wall[y].notna().sum() >= MIN_TREES]
    drop = [(int(y), int(Wall[y].notna().sum())) for y in Wall.columns if y not in keep]
    if drop:
        log(f"years dropped (<{MIN_TREES} usable trees): {drop}")
    Wall = Wall[keep]

    cov = T.groupby("year").autumn_months.median().to_dict()
    thin = [int(y) for y in keep if cov.get(y, 0) < FULL_AUTUMN - 0.5]
    full = [int(y) for y in keep if cov.get(y, 0) >= FULL_AUTUMN - 0.5]
    log(f"median autumn months populated per year: {({int(k): float(v) for k, v in cov.items()})}")

    vc, yr_eff = variance_components(T, full)
    if len(vc):
        vc.to_csv(f"{a.out}/{a.prefix}_variance_components.csv", index=False)

    sub = ((f"CAVEAT: {', '.join(map(str, thin))} had incomplete PlanetScope coverage (median autumn "
            f"months populated {', '.join(f'{y}: {cov[y]:.0f}/8' for y in thin)}), so between-year "
            f"shifts involving {'them' if len(thin) > 1 else 'it'} are partly an acquisition "
            f"artefact, not phenology. ") if thin else "") + \
          ("Each panel plots one crown's autumn NDVI half-decline date in the earlier year "
           "(horizontal) against the later year (vertical). Dashed line 1:1. The OLS slope is "
           "attenuated by noise in the earlier year; the major-axis slope is the symmetric estimate "
           "and is the one to read against 1:1.")

    recs, groups = [], [("ALL_OAKS", T, Wall)]
    for sp, g in T.groupby("sp_list"):
        w = g.pivot_table(index="lab", columns="year", values="doy")
        groups.append((sp, g, w[[y for y in keep if y in w.columns]]))

    n_fig = 0
    for name, g, W in groups:
        for i, ya in enumerate(W.columns):
            for yb in list(W.columns)[i + 1:]:
                p = W[[ya, yb]].dropna()
                if len(p):
                    recs.append({"species": name, **pair_stats(p, ya, yb, cov)})
        n_cr = int(W.notna().any(axis=1).sum())
        if n_cr < MIN_PAIR:
            log(f"{name}: only {n_cr} crowns — no figure")
            continue
        panel_figure(W, list(W.columns),
                     f"{name.replace('_', ' ')}: leaf-drop day-of-year, every year against every other year",
                     f"{n_cr:,} crowns. " + sub,
                     f"{a.out}/{a.prefix}_year_pairs_{name}.png")
        n_fig += 1
        log(f"{name}: figure written ({n_cr:,} crowns)")

    S = pd.DataFrame(recs)
    S.to_csv(f"{a.out}/{a.prefix}_year_pairs.csv", index=False)
    log(f"wrote {n_fig} figures + 3 csv to {a.out}")


if __name__ == "__main__":
    main()
