"""Example strips for the prompt9 film pilot report: 1990s film chip (area-based registration, method B) | modern NSW
aerial | 2-3 Esri Wayback captures from the Task A cache, all 150 x 150 m, north up, red + at the GPS coordinate.

    python -m treespec.p9_film_report_fig        # -> output/prompt9_film_pilot/figures/example_strips.png

Film chips are the method's own 0.5 m GeoTIFF/PNG chips (area/chips, or area/chips_failed for a tree the method
rejected). The modern NSW chip is the central 150 m of the 400 m, 0.5 m LPI_Imagery_Best export used as the pilot
reference (tree on the centre pixel corner). Wayback chips are the Task A cache
(p9_long/cache/<lat>_<lon>/wb_*.png, +-half_m around the point, point at the exact centre), cropped to +-75 m via
the ground_mpp / half_m recorded in meta.json. Wayback imagery is Esri's orthorectification, which differs from the
NSW LPI orthophoto by 0.4-12.6 m at these sites (verify_area.csv esri_vs_nsw_m), so the + on a Wayback chip can sit a
few metres off the same ground point.
"""
from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image

OUT = Path("output/prompt9_film_pilot")
REF = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film/ref")
WB = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_long/cache")
HALF = 75.0

ROWS = ["NSW0740", "NSW0129", "Gund16", "NSW0001", "NSW0347", "MON0139"]
ROW_NOTE = {
    "NSW0740": "accepted; verified ~1 m; crown identifiable",
    "NSW0129": "accepted (caution); verified ~3.5 m; crown identifiable",
    "Gund16": "accepted; ground ~1 m, but film crowns ~10 m W (lean)",
    "NSW0001": "accepted; verified ~1 m; crowns not separable at 1:50k",
    "NSW0347": "accepted; SILENT FAILURE ~6 m (dense forest)",
    "MON0139": "REJECTED by method; verified ~4.5 m (false negative)",
}


def film_chip(sid, year):
    for d in ("chips", "chips_failed"):
        p = OUT / "area" / d / f"{sid}_film_{year}_150m_0p5m.png"
        if p.exists():
            return np.asarray(Image.open(p).convert("RGB")), d == "chips_failed"
    raise FileNotFoundError(sid)


def nsw_chip(sid):
    with rasterio.open(REF / f"{sid}_nsw_400m_0p5m.tif") as r:
        a = r.read()[:3].transpose(1, 2, 0)
    n = a.shape[0]
    k = int(round(HALF / 0.5))
    c = n // 2
    return a[c - k:c + k, c - k:c + k]


def wayback(lat, lon, want=3):
    d = WB / f"{lat:.6f}_{lon:.6f}"
    if not (d / "meta.json").exists():
        return []
    meta = json.loads((d / "meta.json").read_text())
    ch = [c for c in meta["chips"] if c["source"] == "Esri Wayback" and (d / c["file"]).exists()
          and c.get("missing_tiles", 0) == 0]
    if not ch:
        return []
    ch = sorted(ch, key=lambda c: c["date"])
    # earliest, a middle one, latest (prefer z18 for the middle/latest when there is a choice)
    pick = [ch[0]]
    if len(ch) > 2:
        pick.append(ch[len(ch) // 2])
    if len(ch) > 1:
        pick.append(ch[-1])
    out = []
    for c in pick[:want]:
        im = np.asarray(Image.open(d / c["file"]).convert("RGB"))
        h, w = im.shape[:2]
        f = HALF / c["half_m"]
        kw, kh = w * f / 2, h * f / 2
        cx, cy = w / 2, h / 2
        crop = im[int(round(cy - kh)):int(round(cy + kh)), int(round(cx - kw)):int(round(cx + kw))]
        out.append((crop, c))
    return out


def main():
    man = pd.read_csv(OUT / "tables" / "pilot_manifest.csv").set_index("sample_id")
    ar = pd.read_csv(OUT / "area" / "area_results.csv").set_index("sample_id")
    va = pd.read_csv(OUT / "verify_area.csv").set_index("sample_id")
    ncol = 5
    fig, axx = plt.subplots(len(ROWS), ncol + 1, figsize=(1.9 + ncol * 2.9, len(ROWS) * 3.25),
                            gridspec_kw={"width_ratios": [0.62] + [1] * ncol})
    axes = axx[:, 1:]
    ext = [-HALF, HALF, -HALF, HALF]
    for i, sid in enumerate(ROWS):
        m = man.loc[sid]
        film, failed = film_chip(sid, int(m.year))
        sc = f"1:{int(m.scale_den):,}"
        panels = [(film, f"FILM {m.flight_date}  {sc}\n({m.gsd_height_m:.1f} m px){' - method REJECTED' if failed else ''}"),
                  (nsw_chip(sid), f"NSW aerial {m.ref_date}\n(reference, {m.ref_native_res_m:g} m)")]
        for crop, c in wayback(m.lat, m.lon, ncol - 2):
            prod = f"{c['product'].strip()}, " if str(c.get("product") or "").strip() else ""
            panels.append((crop, f"Esri Wayback {c['date']}\n({prod}z{c['zoom']})"))
        for j in range(ncol):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            if j >= len(panels):
                ax.axis("off")
                continue
            im, title = panels[j]
            ax.imshow(im, extent=ext, interpolation="nearest")
            ax.plot(0, 0, "+", color="red", ms=16, mew=1.8)
            if j == 0:
                lean, az = float(ar.loc[sid, "crown_lean_m_per_20m_tree"]), float(ar.loc[sid, "crown_lean_azimuth_deg"])
                ax.annotate("", xy=(lean * math.sin(math.radians(az)), lean * math.cos(math.radians(az))),
                            xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="cyan", lw=1.4))
                ax.plot([-HALF + 8, -HALF + 58], [-HALF + 7, -HALF + 7], color="white", lw=3)
                ax.text(-HALF + 33, -HALF + 10, "50 m", color="white", ha="center", va="bottom", fontsize=7)
            ax.set_xlim(-HALF, HALF); ax.set_ylim(-HALF, HALF)
            ax.set_title(title, fontsize=7.5, color=("#b00000" if (j == 0 and failed) else "black"))
        sp = str(m.species).replace("Eucalyptus", "E.")
        v = va.loc[sid]
        tx = axx[i, 0]
        tx.axis("off")
        note = "\n".join(textwrap.wrap(ROW_NOTE[sid], 24))
        tx.text(0.0, 0.5, f"{sid}\n{sp}\n{m.landscape}, {m.road_ctx}\n\n{note}\n\nindependent check at\nthe tree: "
                f"{v.err_est_m:g} m ({v.err_lo_m:g}-{v.err_hi_m:g})\ncrown identifiable: {v.tree_identifiable}",
                transform=tx.transAxes, ha="left", va="center", fontsize=7.6,
                color=("#b00000" if ("FAIL" in ROW_NOTE[sid] or "REJECT" in ROW_NOTE[sid]) else "black"))
    fig.suptitle("NSW film-frame pilot: 1990s film (auto-georeferenced, area method) vs modern imagery; "
                 "150 x 150 m, north up; red + = GPS; cyan arrow = predicted lean of a 20 m crown top in the film",
                 fontsize=9, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "example_strips.png", dpi=150)
    print(OUT / "figures" / "example_strips.png")


if __name__ == "__main__":
    main()
