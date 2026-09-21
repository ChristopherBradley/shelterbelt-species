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

Usage:
  python -m treespec.lidar_growth errorbudget --tiles <file|csv> --out <dir>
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


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    eb = sub.add_parser("errorbudget")
    eb.add_argument("--tiles", required=True)
    eb.add_argument("--out", default=f"{WORK}/errorbudget")
    a = ap.parse_args()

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
