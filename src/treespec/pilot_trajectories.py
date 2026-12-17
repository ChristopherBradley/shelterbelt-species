"""Representative spectral-temporal trajectories — a required output of the pilot.

Three panels of evidence, all from the same monthly composites the models use:

  fig_traj_1  species-level mean NDVI trajectory for the major functional groups, with an
              interquartile band, so the reader can see both the separation and its overlap
  fig_traj_2  the common Eucalyptus species on one axis — the hardest contrast in the project,
              shown at the scale it actually occurs on rather than at the scale of the axis
  fig_traj_3  individual trees: for three common species, ten randomly chosen crowns each, drawn
              against their species mean, in two different years

The third panel is the honest picture of what a per-crown classifier sees, and it is the figure that
makes the stage-4 result legible: if individual trees sit consistently above or below their species
mean in BOTH years, that is the persistent phenotype, drawn rather than estimated.

Usage: python -m treespec.pilot_trajectories --out output/pilot/trajectories
"""
import argparse, os
import numpy as np, pandas as pd

from treespec import store
from treespec.pilotlib import (plt_, titled, crown_meta, attach_store, save_json, log,
                               C1, C2, C3, C4, INK2, INK3, GRID, MONTHS)

FT_COLOUR = {"evergreen native": C3, "deciduous exotic": C2, "conifer": C1}


def curve(df, index="ndvi"):
    return df[[f"{index}_m{m:02d}" for m in range(1, 13)]].values.astype(np.float32)


def fig_functional(out, df, index="ndvi"):
    plt = plt_()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    M = curve(df, index)
    for ax, ft in zip(axes, ["evergreen native", "deciduous exotic", "conifer"]):
        sub = df["functional_type"] == ft
        sp_counts = df[sub]["sp_list"].value_counts().head(5)
        for i, (sp, n) in enumerate(sp_counts.items()):
            q = (df["sp_list"] == sp).values
            with np.errstate(invalid="ignore"):
                med = np.nanmedian(M[q], 0)
                lo, hi = np.nanpercentile(M[q], [25, 75], axis=0)
            ax.plot(range(1, 13), med, lw=1.6, color=plt.get_cmap("tab10")(i),
                    label=f"{sp.replace('_',' ')} (n={n:,})")
            ax.fill_between(range(1, 13), lo, hi, color=plt.get_cmap("tab10")(i), alpha=0.10, lw=0)
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(MONTHS)
        ax.set_title(ft, fontsize=9.5, color=FT_COLOUR[ft])
        ax.legend(fontsize=6.4)
        ax.set_xlabel("month")
    axes[0].set_ylabel(f"{index.upper()} monthly median")
    titled(fig, "Example trajectories — species means by functional group",
           "line = species median across crowns, band = interquartile range across crowns. "
           "Southern-hemisphere calendar: summer is Dec–Feb, winter Jun–Aug")
    fig.tight_layout(); fig.savefig(f"{out}/fig_traj_1_functional.png"); plt.close(fig)


def fig_eucalypts(out, df, index="ndvi"):
    plt = plt_()
    euc = df[df["genus"] == "Eucalyptus"]
    sp_counts = euc["sp_list"].value_counts().head(8)
    M = curve(df, index)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for i, (sp, n) in enumerate(sp_counts.items()):
        q = (df["sp_list"] == sp).values
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(M[q], 0)
        ax[0].plot(range(1, 13), med, lw=1.6, color=plt.get_cmap("tab10")(i % 10),
                   label=f"{sp.split('_')[1]} (n={n:,})")
        ax[1].plot(range(1, 13), med - np.nanmedian(M[df["genus"].values == "Eucalyptus"], 0),
                   lw=1.6, color=plt.get_cmap("tab10")(i % 10))
    for a in ax:
        a.set_xticks(range(1, 13)); a.set_xticklabels(MONTHS); a.set_xlabel("month")
    ax[1].axhline(0, color=INK3, lw=0.8)
    ax[0].set_ylabel(f"{index.upper()} monthly median"); ax[0].legend(fontsize=6.6, ncols=2)
    ax[0].set_title("absolute", fontsize=9)
    ax[1].set_ylabel(f"{index.upper()} − genus median")
    ax[1].set_title("as a departure from the Eucalyptus median — the scale the classifier works at", fontsize=9)
    titled(fig, "Example trajectories — common Eucalyptus species",
           "the right-hand panel is the same data with the genus median removed; the species differ by "
           "a few hundredths of an index unit, against a between-genus seasonal contrast of ≈0.18")
    fig.tight_layout(); fig.savefig(f"{out}/fig_traj_2_eucalypts.png"); plt.close(fig)


def fig_individuals(out, meta, years, index="ndvi", n_show=10, seed=0):
    plt = plt_()
    rng = np.random.default_rng(seed)
    yrs = [y for y in years]
    frames = {}
    for y in yrs:
        try:
            d, cols = attach_store(meta, "crown", (y,), min_obs=10)
        except FileNotFoundError:
            continue
        frames[y] = d
    if len(frames) < 2:
        log("need two years for the individual panel"); return
    # the two best-covered years, not the first and last: 2024's per-order coverage is patchy and an
    # endpoint choice left the lower row almost empty
    ya, yb = sorted(sorted(frames, key=lambda y: -len(frames[y]))[:2])
    common = np.intersect1d(frames[ya]["lab"].values, frames[yb]["lab"].values)
    sp_pick = (meta[meta["lab"].isin(common)]["sp_list"].value_counts().head(3).index.tolist())
    fig, axes = plt.subplots(2, len(sp_pick), figsize=(3.6 * len(sp_pick), 6.0), sharey="row")
    for j, sp in enumerate(sp_pick):
        labs = meta[(meta["sp_list"] == sp) & (meta["lab"].isin(common))]["lab"].values
        pick = rng.choice(labs, size=min(n_show, len(labs)), replace=False)
        for i, y in enumerate((ya, yb)):
            d = frames[y]
            M = curve(d, index)
            q = d["sp_list"].values == sp
            with np.errstate(invalid="ignore"):
                med = np.nanmedian(M[q], 0)
            pos = {int(l): k for k, l in enumerate(d["lab"].values)}
            ax = axes[i][j]
            for l in pick:
                k = pos.get(int(l))
                if k is None:
                    continue
                ax.plot(range(1, 13), M[k], lw=0.9, alpha=0.75, color=C1)
            ax.plot(range(1, 13), med, lw=2.4, color=INK2, label="species median")
            ax.set_xticks(range(1, 13)); ax.set_xticklabels(MONTHS, fontsize=7)
            ax.set_title(f"{sp.replace('_',' ')} — {y}", fontsize=8.5)
            if i == 1:
                ax.set_xlabel("month")
            if j == 0:
                ax.set_ylabel(f"{index.upper()}")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    titled(fig, "Example trajectories — individual trees against their species median",
           f"the SAME {n_show} crowns per species are drawn in {ya} (top) and {yb} (bottom). A crown that "
           "sits above or below the median in both rows is what a persistent individual phenotype looks like")
    fig.tight_layout(); fig.savefig(f"{out}/fig_traj_3_individuals.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="output/pilot/trajectories")
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--years", default="2021,2022,2023,2024")
    p.add_argument("--min_n", type=int, default=300)
    p.add_argument("--index", default="ndvi")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = crown_meta(min_n=a.min_n)
    df, cols = attach_store(meta, "crown", (a.year,))
    log(f"{len(df)} crowns, {df.sp_list.nunique()} species")
    fig_functional(a.out, df, a.index)
    fig_eucalypts(a.out, df, a.index)
    fig_individuals(a.out, meta, [int(y) for y in a.years.split(",")], a.index)
    # the numbers behind the figures, so they can be quoted
    M = curve(df, a.index)
    rows = []
    for sp, n in df["sp_list"].value_counts().items():
        q = (df["sp_list"] == sp).values
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(M[q], 0)
            summer = np.nanmean(med[[11, 0, 1]]); winter = np.nanmean(med[[5, 6, 7]])
        rows.append(dict(species=sp, genus=sp.split("_")[0],
                         functional_type=df[q]["functional_type"].iloc[0], n=int(n),
                         summer=float(summer), winter=float(winter), contrast=float(summer - winter),
                         annual_mean=float(np.nanmean(med)),
                         **{f"m{m+1:02d}": float(med[m]) for m in range(12)}))
    pd.DataFrame(rows).to_csv(f"{a.out}/species_trajectories_{a.index}.csv", index=False)
    log("trajectory figures done")


if __name__ == "__main__":
    main()
