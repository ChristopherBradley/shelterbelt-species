"""Phenology features: seasonal contrast and annual harmonics from the monthly composites.

Motivation (step 3 of output/reports/METHODS_AND_FINDINGS.md). The pilots used max-minus-min NDVI
amplitude as the phenology statistic. That is noise-dominated on a flat series: it separates the habit
classes by only 0.039, while summer-minus-winter contrast separates them by 0.176 and even flips sign
(deciduous exotic +0.132, evergreen native -0.045, conifer -0.011). Max-minus-min asks "how much did
this crown move?"; the sign-bearing contrast asks "WHEN was it green?", which is the botanical question.

Per crown and per index this module emits, from the 12 monthly medians:
  a0            annual mean level
  a1 b1 a2 b2   first and second annual harmonic coefficients (phase-continuous, so no wrap-around)
  amp1 amp2     harmonic amplitudes
  summer winter mean of Dec-Jan-Feb and Jun-Jul-Aug (southern hemisphere)
  contrast      summer - winter, the sign-bearing statistic
  n_months      how many of the 12 months were actually observed (a data-quality covariate)

Missing months are filled with the crown's own annual mean before the harmonic fit, which is a single
matrix multiply for all crowns at once. The fill is benign here because only 2.7% of the matrix is NaN;
n_months is carried so a model can discount crowns where it is not.
"""
import numpy as np

PHENO_INDICES = ("ndvi", "ndre", "gndvi", "brightness")
SUMMER = (12, 1, 2)
WINTER = (6, 7, 8)

# design matrix for the two-harmonic annual fit, months 1..12
_T = np.arange(1, 13)
_D = np.c_[np.ones(12), np.cos(2 * np.pi * _T / 12), np.sin(2 * np.pi * _T / 12),
           np.cos(4 * np.pi * _T / 12), np.sin(4 * np.pi * _T / 12)].astype(np.float32)
_PINV = np.linalg.pinv(_D).astype(np.float32)          # (5, 12)


def _monthly_block(df, index):
    """(C, 12) matrix of one index's monthly medians."""
    return df[[f"{index}_m{m:02d}" for m in range(1, 13)]].values.astype(np.float32)


def features_for(df, index):
    """Return (names, X) of phenology features for one index."""
    M = _monthly_block(df, index)
    obs = ~np.isnan(M)
    n_months = obs.sum(1).astype(np.float32)
    with np.errstate(invalid="ignore"):
        rowmean = np.nanmean(M, axis=1)
    rowmean = np.where(np.isfinite(rowmean), rowmean, 0.0)
    F = np.where(obs, M, rowmean[:, None])              # fill gaps with the crown's own level

    C = F @ _PINV.T                                     # (C, 5) harmonic coefficients
    amp1 = np.hypot(C[:, 1], C[:, 2])
    amp2 = np.hypot(C[:, 3], C[:, 4])
    summer = np.nanmean(np.stack([M[:, m - 1] for m in SUMMER], 1), axis=1)
    winter = np.nanmean(np.stack([M[:, m - 1] for m in WINTER], 1), axis=1)
    contrast = summer - winter

    names = [f"ph_{index}_{s}" for s in
             ("a0", "a1", "b1", "a2", "b2", "amp1", "amp2", "summer", "winter", "contrast", "nmonths")]
    X = np.c_[C, amp1, amp2, summer, winter, contrast, n_months].astype(np.float32)
    # a crown with too few months gets NaN phenology rather than a fabricated cycle
    X[n_months < 6, :-1] = np.nan
    return names, X


def add_phenology(df, indices=PHENO_INDICES):
    """Append phenology columns to df; returns the list of new column names."""
    new = []
    for idx in indices:
        if f"{idx}_m01" not in df.columns:
            continue
        names, X = features_for(df, idx)
        for j, n in enumerate(names):
            df[n] = X[:, j]
        new += names
    return new
