"""Cut a small LAZ sample around a single tree, one file per LiDAR epoch, plus a check figure.

WHY THIS EXISTS. Experimenting with per-crown point-cloud logic against the full tiles is
painful: the three epochs are 70M, 42M and 37M points for a single tile. This cuts a radius
around one tree so the same logic can be tried in seconds.

COORDINATES. The target is given in EPSG:4326 and converted to EPSG:7855 (GDA2020 / MGA 55),
which is the grid all three surveys are tiled on -- 2020 and 2025 declare it in their headers
and 2015 carries no CRS record but its tile bounds land exactly on the same grid. The 2015
header is therefore ASSUMED to be the same datum rather than known to be; if it is in fact
GDA94 the sample is offset by roughly 1.8 m, which matters at a 10 m radius and is the one
thing to check before trusting a 2015-to-2025 comparison at this scale.

HEIGHT. Z in the files is AHD elevation. The figure shows height above a local ground taken
from this sample's own class-2 returns (the 10th percentile of them, which is robust to a
misclassified low point), falling back to the 1st percentile of all Z where an epoch has no
ground returns in so small a window. That ground is local to the sample and is NOT the
pipeline's ground model -- it is for looking at, not for measuring.

Usage:
    python -m treespec.sample_laz                          # the CSIRO gate tree, r = 10 m
    python -m treespec.sample_laz --lat .. --lon .. --radius 15 --name My_tree
"""
import argparse, os
import numpy as np

from treespec.lidar_epochs import LAZ, tiles_for

OUTDIR = "data/samples"
FIGDIR = "output/figures"
EPOCHS = (2015, 2020, 2025)
NOISE = (7, 18)      # ASPRS low noise / high noise: flagged by the supplier, excluded from the
                     # FIGURE only. The LAZ files keep every point and every dimension.
ACT_CRS = "EPSG:7855"

INK, INK2, INK3, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#dcdcd8"


def to_mga(lat, lon):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", ACT_CRS, always_xy=True).transform(lon, lat)


def tile_containing(epoch, E, N):
    """The tile whose header bounds contain (E, N). Selecting on headers rather than on the
    filename matters for 2015, where three city tiles are named for the wrong corner."""
    import laspy
    cell = (int(E // 2000) * 2000, int(N // 2000) * 2000)
    cands = tiles_for(epoch, *cell)
    for p in cands:
        with laspy.open(p) as f:
            h = f.header
            if h.mins[0] <= E <= h.maxs[0] and h.mins[1] <= N <= h.maxs[1]:
                return p
    return None


CHUNK = 2_000_000


def clip(epoch, E, N, radius):
    """Every point within `radius` of (E, N), with all dimensions and the source header kept.

    Read in chunks rather than whole. A 2015 tile is 70M points, which is about 2.4 GB once
    laspy has it in memory -- enough to hit the login node's cgroup memory cap, where the
    process goes to uninterruptible sleep and simply never returns. Streaming keeps the
    resident set at one chunk (~70 MB) and discards all but the handful of points wanted.
    """
    import laspy
    from laspy.point.record import PackedPointRecord

    p = tile_containing(epoch, E, N)
    if p is None:
        return None, None
    r2, pieces, seen = radius ** 2, [], 0
    with laspy.open(p) as f:
        hdr = f.header
        for pts in f.chunk_iterator(CHUNK):
            seen += len(pts)
            m = (np.asarray(pts.x) - E) ** 2 + (np.asarray(pts.y) - N) ** 2 <= r2
            if m.any():
                pieces.append(pts[m].array.copy())
        if not pieces:
            return None, p
        rec = PackedPointRecord(np.concatenate(pieces), hdr.point_format)
        sub = laspy.LasData(hdr, points=rec)
    return sub, p


def local_ground(sub):
    """Ground level for display only: 10th percentile of class-2 returns, else 1st of all Z."""
    z = np.asarray(sub.z)[~is_noise(sub)]
    g = np.asarray(sub.z)[(np.asarray(sub.classification) == 2) & ~is_noise(sub)]
    return float(np.percentile(g, 10)) if g.size >= 10 else float(np.percentile(z, 1))


def is_noise(sub):
    """Points the supplier already flagged as noise. Plotting them stretches the height axis to
    a bird, so the figure drops them -- and says how many it dropped rather than hiding it."""
    return np.isin(np.asarray(sub.classification), NOISE)


def height_ramp():
    """Sequential, single hue, light -> dark: height is a magnitude, so it gets a ramp, not a
    rainbow. Anchored on the project's evergreen teal."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "canopy", ["#eef6f4", "#a6d8d0", "#3ba895", "#0d8a7a", "#0a5c52", "#07332e"])


def figure(samples, E, N, radius, name, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = height_ramp()
    live = [(ep, s) for ep, s in samples.items() if s is not None and len(s.x)]
    if not live:
        print("nothing to plot"); return
    hmax = max(float((np.asarray(s.z)[~is_noise(s)] - local_ground(s)).max()) for _, s in live)
    hmax = max(hmax, 1.0)

    fig, axes = plt.subplots(2, len(live), figsize=(4.5 * len(live), 8.4),
                             gridspec_kw=dict(height_ratios=[1.05, 0.85]))
    axes = np.atleast_2d(axes)
    for j, (ep, s) in enumerate(live):
        keep = ~is_noise(s)
        nnoise = int((~keep).sum())
        x, y, z = np.asarray(s.x)[keep], np.asarray(s.y)[keep], np.asarray(s.z)[keep]
        h = z - local_ground(s)
        order = np.argsort(h)                      # draw canopy over ground
        ax = axes[0, j]
        sc = ax.scatter(x[order] - E, y[order] - N, c=h[order], s=1.1, cmap=cmap,
                        vmin=0, vmax=hmax, linewidths=0, rasterized=True)
        ring = plt.Circle((0, 0), radius, fill=False, color=INK3, lw=1.0, ls=(0, (4, 3)))
        ax.add_patch(ring)
        ax.plot(0, 0, marker="+", ms=11, mew=1.8, color="#bf6516", zorder=6)
        ax.set_aspect("equal")
        ax.set_title(f"{ep}   {len(x):,} pts   {len(x)/(np.pi*radius**2):.0f} pts m⁻²",
                     fontsize=11.5, color=INK, loc="left", pad=8)
        ax.set_xlabel("east of target (m)", fontsize=9.5, color=INK2)
        if j == 0:
            ax.set_ylabel("north of target (m)", fontsize=9.5, color=INK2)

        ax2 = axes[1, j]
        ax2.scatter(x[order] - E, h[order], c=h[order], s=1.1, cmap=cmap,
                    vmin=0, vmax=hmax, linewidths=0, rasterized=True)
        ax2.axhline(0, color=INK3, lw=1.0, ls=(0, (4, 3)))
        ax2.axvline(0, color="#bf6516", lw=1.0, ls=(0, (2, 2)))
        ax2.set_xlabel("east of target (m)", fontsize=9.5, color=INK2)
        if j == 0:
            ax2.set_ylabel("height above local ground (m)", fontsize=9.5, color=INK2)
        ax2.set_ylim(min(-1, float(np.percentile(h, 0.2))), hmax * 1.06)
        top = f"side view — apex {h.max():.1f} m"
        if nnoise:
            top += f"   ({nnoise} noise pt{'s' if nnoise > 1 else ''} dropped)"
        ax2.set_title(top, fontsize=10.5, color="#bf6516" if nnoise else INK2, loc="left", pad=6)

        for a in (ax, ax2):
            a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                a.spines[sp].set_color(GRID)
            a.tick_params(colors=INK2, labelsize=9, length=3)

    cb = fig.colorbar(sc, ax=axes, fraction=0.022, pad=0.015)
    cb.set_label("height above local ground (m)", fontsize=9.5, color=INK2)
    cb.ax.tick_params(colors=INK2, labelsize=9); cb.outline.set_visible(False)

    fig.suptitle(f"{name} — LiDAR sample, r = {radius:.0f} m", fontsize=14, color=INK,
                 x=0.045, ha="left", y=0.985)
    fig.text(0.045, 0.952,
             f"Target {E:,.1f} E  {N:,.1f} N (EPSG:7855), marked +. Top: plan view. Bottom: "
             f"east–height section through the full sample.\nGround is local to each sample and "
             f"for display only. Point density is over the whole disc, so a gap lowers it.",
             fontsize=9.3, color=INK2, ha="left", va="top")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=-35.27529120)
    ap.add_argument("--lon", type=float, default=149.11510204)
    ap.add_argument("--radius", type=float, default=10.0)
    ap.add_argument("--name", default="CSIRO_gate_tree")
    ap.add_argument("--outdir", default=OUTDIR)
    a = ap.parse_args()

    import laspy
    os.makedirs(a.outdir, exist_ok=True); os.makedirs(FIGDIR, exist_ok=True)
    E, N = to_mga(a.lat, a.lon)
    print(f"target  lat {a.lat} lon {a.lon}  ->  E {E:.2f}  N {N:.2f}  ({ACT_CRS})")

    samples = {}
    for ep in EPOCHS:
        sub, src = clip(ep, E, N, a.radius)
        samples[ep] = sub
        if sub is None:
            print(f"{ep}: NO TILE covers the target"); continue
        out = os.path.join(a.outdir, f"{a.name}_{ep}.laz")
        if sub.header.parse_crs() is None:
            from pyproj import CRS
            sub.header.add_crs(CRS.from_epsg(7855))
            print(f"{ep}: source header carries NO CRS; stamping the assumed {ACT_CRS} "
                  f"(same grid as 2020/2025 by tile bounds, not by record)")
        sub.write(out)
        g = local_ground(sub)
        h = np.asarray(sub.z) - g
        print(f"{ep}: {len(sub.x):>7,} pts  {len(sub.x)/(np.pi*a.radius**2):>6.1f} pts/m²  "
              f"apex {h.max():5.1f} m  ground {g:7.2f} m AHD  "
              f"{os.path.getsize(out)/1024:6.1f} KB  <- {os.path.basename(src)}")
        print(f"        wrote {out}")

    figure(samples, E, N, a.radius, a.name.replace("_", " "),
           os.path.join(FIGDIR, f"{a.name}_lidar_check.png"))


if __name__ == "__main__":
    main()
