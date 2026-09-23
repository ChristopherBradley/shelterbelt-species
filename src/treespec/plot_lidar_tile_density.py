"""Map LiDAR point density per tile for each epoch (2015 / 2020 / 2025) across the ACT.

WHAT IS PLOTTED. Density is taken from LAS HEADERS only, never from reading points: point
count (and first-return count) divided by the header bounding-box area. The headers carry no
density field of their own. First returns per m2 is shown as a stand-in for pulse density, but
it includes strip overlap, so it runs above the pipeline's thinning basis (unique gps_time
per m2 in lidar_epochs). Use it to see where density varies, not as the thinning target.

INPUT. output/reports/lidar_tile_density.csv, one row per LAZ tile, with columns
epoch, name, nominal (ppm from the filename), xmin/xmax/ymin/ymax, n, n_first, bbox_m2,
pts_m2, first_m2. It was built by reading every header under lidar_epochs.LAZ (7,575 tiles,
about 30 s with 16 threads).

COLOUR. Each year gets its own scale (1st-99th percentile). On one shared scale 2020 and
2025 look almost uniform and the flight-strip structure disappears.

THE 2015 HOLE. The cells E 682-684 km, N 6096-6102 km have no 2015 data. The files named for
them (ACT2015_8ppm-...6826096/6826098/6826100...) are the three misnamed city tiles, whose
contents sit on the western edge. The dashed box marks that hole, and it is hard-coded.

Usage:
    python -m treespec.plot_lidar_tile_density
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Rectangle

CSV = "output/reports/lidar_tile_density.csv"
OUT = "output/figures/lidar_tile_density_by_epoch.png"
TILE = {2015: 2000, 2020: 1000, 2025: 1000}     # nominal tile edge (m)
HOLE_2015 = (682000, 6096000, 2000, 6000)       # x, y, width, height

INK, INK2, FLAG = "#0b0b0b", "#52514e", "#d9480f"
CMAP = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def rects(d):
    return [Rectangle((r.xmin, r.ymin), r.xmax - r.xmin, r.ymax - r.ymin) for r in d.itertuples()]


def main():
    df = pd.read_csv(CSV)
    df["partial"] = df.bbox_m2 < 0.9 * df.epoch.map(TILE) ** 2

    fig, axs = plt.subplots(1, 3, figsize=(15, 7.4), sharex=True, sharey=True, layout="constrained")
    for ax, (ep, d) in zip(axs, df.groupby("epoch")):
        norm = Normalize(*d.first_m2.quantile([.01, .99]).round(0))
        pc = PatchCollection(rects(d), cmap=CMAP, norm=norm, edgecolor="white", linewidth=0.15)
        pc.set_array(d.first_m2.values)
        ax.add_collection(pc)
        ax.add_collection(PatchCollection(rects(d[d.partial]), facecolor="none", edgecolor=FLAG, linewidth=0.6))
        nominal = "/".join(sorted(set(d.nominal.astype(str))))
        ax.set_title(f"{ep}  —  {len(d):,} tiles, median {d.first_m2.median():.1f} first returns/m²"
                     f"\n({d.pts_m2.median():.1f} all returns/m²; nominal {nominal} ppm)",
                     fontsize=10, color=INK, loc="left")
        ax.set_aspect("equal")
        ax.autoscale_view()

        cb = fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.8, pad=0.02, extend="both")
        cb.set_label("First returns per m² (≈ pulse density; strip overlap included)", color=INK2, fontsize=8.5)
        cb.ax.tick_params(labelsize=8, colors=INK2)

        if ep == 2015:
            x, y, w, h = HOLE_2015
            ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=FLAG, lw=1.4, ls="--"))
            ax.annotate("no 2015 data\n(files named for these\ncells hold other areas)",
                        (x, y + h * 2 / 3), (662000, 6106000), fontsize=8, color=FLAG,
                        arrowprops=dict(arrowstyle="-", color=FLAG, lw=0.8))

        for s in ax.spines.values():
            s.set_color("#dcdcd8")
        ax.tick_params(colors=INK2, labelsize=8)
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.set_xlabel("Easting (m, MGA55)", color=INK2)
    axs[0].set_ylabel("Northing (m, MGA55)", color=INK2)

    fig.suptitle("ACT LiDAR point density per tile, from LAS headers (count ÷ header bounding-box area).  "
                 "Colour scale is per year (1st–99th pct). Orange outline = partial tile, density over its own bbox.",
                 fontsize=9.5, color=INK2, x=0.01, ha="left")
    fig.savefig(OUT, dpi=170)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
