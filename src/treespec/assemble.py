"""Assemble per-scene extraction outputs of one order into per-crown time-series arrays.

Output: <FEATURES_DIR>/ts_<SITE>_<PREFIX>.npz with
  lab (C,) int32 crown label index; stems (S,) str; dates (S,) 'YYYYMMDD'; sat (S,) str
  n_pix (C,) int32; n_clear (C,S) int16; n_int (C,S) int16
  mean_all (C,S,8) float32 (NaN where no clear pixel); mean_int (C,S,8) float32
Usage: python -m treespec.assemble SITE PREFIX
"""
import os, re, sys, time
import numpy as np
from treespec import paths


def main(site, prefix, v2=False):
    in_dir = os.path.join(paths.EXTRACT_DIR_V2 if v2 else paths.EXTRACT_DIR, f"{site}_{prefix}")
    out = os.path.join(paths.FEATURES_DIR, f"{'ts2' if v2 else 'ts'}_{site}_{prefix}.npz")
    if os.path.exists(out) and "--force" not in sys.argv:
        print(f"exists: {out}", flush=True); return
    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    if not files:
        print("no scene files", flush=True); return
    t0 = time.time()
    per = []
    for f in files:
        d = np.load(os.path.join(in_dir, f))
        per.append((str(d["stem"]), d["lab"], d["n_pix"], d["n_clear"], d["n_int"], d["mean_all"], d["mean_int"], d["cent"], d["cent_clear"],
                    d["n_ring"] if "n_ring" in d else None, d["mean_ring"] if "mean_ring" in d else None, d["n_rveg"] if "n_rveg" in d else None, d["mean_rveg"] if "mean_rveg" in d else None, d["n_ringpix"] if "n_ringpix" in d else None, d["shift"] if "shift" in d else np.zeros(2, np.int8), d["contrast"] if "contrast" in d else np.zeros(2, np.float32)))
    labs = np.unique(np.concatenate([p[1] for p in per]))
    idx = {l: i for i, l in enumerate(labs)}
    C, S = len(labs), len(per)
    n_pix = np.zeros(C, np.int32); n_clear = np.zeros((C, S), np.int16); n_int = np.zeros((C, S), np.int16)
    mean_all = np.full((C, S, 8), np.nan, np.float32); mean_int = np.full((C, S, 8), np.nan, np.float32)
    cent = np.full((C, S, 8), np.nan, np.float32); cent_clear = np.zeros((C, S), np.int8)
    n_ring = np.zeros((C, S), np.int16); mean_ring = np.full((C, S, 8), np.nan, np.float32); shifts = np.zeros((S, 2), np.int8); contrasts = np.zeros((S, 2), np.float32)
    n_rveg = np.zeros((C, S), np.int16); mean_rveg = np.full((C, S, 8), np.nan, np.float32); n_ringpix = np.zeros(C, np.int16)
    stems = []
    for s, (stem, lab, npx, ncl, nin, ma, mi, ce, cc, nr, mr, nrv, mrv, nrp, sh, co) in enumerate(per):
        shifts[s] = sh; contrasts[s] = co
        if len(lab) == 0:
            stems.append(stem); continue
        rows = np.array([idx[l] for l in lab], dtype=np.int64)
        n_pix[rows] = np.maximum(n_pix[rows], npx)
        n_clear[rows, s] = np.minimum(ncl, 32767); n_int[rows, s] = np.minimum(nin, 32767)
        mean_all[rows, s] = ma; mean_int[rows, s] = mi; cent[rows, s] = ce; cent_clear[rows, s] = cc
        if nr is not None:
            n_ring[rows, s] = np.minimum(nr, 32767); mean_ring[rows, s] = mr
        if nrv is not None:
            n_rveg[rows, s] = np.minimum(nrv, 32767); mean_rveg[rows, s] = mrv
        if nrp is not None:
            n_ringpix[rows] = np.maximum(n_ringpix[rows], np.minimum(nrp, 32767))
        stems.append(stem)
    stems = np.array(stems)
    dates = np.array([s[:8] for s in stems]); sat = np.array([re.split(r"_", s)[3] if len(s.split("_")) > 3 else "" for s in stems])
    order = np.argsort(stems)
    os.makedirs(paths.FEATURES_DIR, exist_ok=True)
    # NB: `out` is set once at the top (ts_ for v1, ts2_ for v2). Do not recompute it here — an
    # earlier version did, which silently wrote co-registered v2 series over the v1 files.
    np.savez_compressed(out + ".tmp.npz", lab=labs.astype(np.int32), stems=stems[order], dates=dates[order], sat=sat[order],
                        n_pix=n_pix, n_clear=n_clear[:, order], n_int=n_int[:, order],
                        mean_all=mean_all[:, order], mean_int=mean_int[:, order], cent=cent[:, order], cent_clear=cent_clear[:, order],
                        n_ring=n_ring[:, order], mean_ring=mean_ring[:, order], n_rveg=n_rveg[:, order], mean_rveg=mean_rveg[:, order], n_ringpix=n_ringpix, shifts=shifts[order], contrasts=contrasts[order])
    os.replace(out + ".tmp.npz", out)
    clear_frac = (n_clear > 0).mean()
    print(f"Saved: {out} crowns={C} scenes={S} clear-obs fraction={clear_frac:.2f} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], v2="--v2" in sys.argv)
