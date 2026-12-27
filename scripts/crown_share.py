"""Tree crowns of the ACT in 2020 and 2025, and the crowns removed and new between them, as one GeoPackage to share.

Input: the per-tile output of the 2015/2020/2025 crown tracking (shelterbelts crown_tracking.py), where a tree keeps one
tree_id in every survey, and its cleaned 0.5 m canopy height models.

A tree with a crown in one survey only is checked against the other survey's canopy height model:
  removed  2020 crown of >= 5 m height and >= 20 m2, and at most --gone % of its footprint has canopy (>= 2 m) in 2025
  new      2025 crown of 3-15 m height and >= 10 m2, and at most --gone % of its footprint had canopy (>= 2 m) in 2020
  unclear  the other one-survey crowns: canopy is there in both (a merged or split crown, or heavy pruning), or the crown
           is so small that aerial imagery often showed a lamp post, sign or roof edge (crown_share_check.py)
Crown outlines follow 0.5 m pixels, so they are simplified by 0.5 m (area_m2 is the area before that).

Usage: python crown_share.py OUT.gpkg --urban URBAN.gpkg [--tiles list.txt] [--workers 28] [--limit N]
Layers: crowns_2020, crowns_2025, removed_2020_2025, new_2020_2025 (the same four in both files; URBAN = the 121 suburbs).
"""
import argparse, glob, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

S = "/scratch/xe2/cb8590"
RES, BUF, H_CANOPY = 0.5, 40, 2.0
H_MIN = 3.0            # crowns kept when the tree is at least this tall in either year (the report's canopy height)
RULE = {"removed": (5.0, 90.0, 20.0), "new": (3.0, 15.0, 10.0)}      # min height, max height (m), min crown area (m2)
LAYERS = ("crowns_2020", "crowns_2025", "removed_2020_2025", "new_2020_2025")


def areas():
    sub = gpd.read_file(f"{S}/act_lidar/act_divisions.gpkg")[["DIVISION_NAME", "geometry"]].rename(columns={"DIVISION_NAME": "suburb"})
    dis = gpd.read_file(f"{S}/act_reference/ACT_districts.gpkg")[["DISTRICT_NAME", "geometry"]].rename(columns={"DISTRICT_NAME": "district"})
    for d, c in ((sub, "suburb"), (dis, "district")):
        d[c] = d[c].str.title().str.replace("'S ", "'s ")
    return sub, dis


def chm_window(year, b):
    with rasterio.open(f"{S}/crown_tracking/chm/{year}.vrt") as src:
        n = (int(round((b[3] - b[1]) / RES)), int(round((b[2] - b[0]) / RES)))
        return src.read(1, window=from_bounds(*b, transform=src.transform), boundless=True, fill_value=-9999, out_shape=n)


def canopy_share(geoms, year, shift, b):
    """% of each crown's 0.5 m cells with canopy (>= 2 m) in the given year's height model."""
    if not len(geoms):
        return np.zeros(0)
    a = chm_window(year, (b[0] + shift[0], b[1] + shift[1], b[2] + shift[0], b[3] + shift[1]))
    ids = np.arange(1, len(geoms) + 1)
    lab = rasterize(zip(geoms, ids), out_shape=a.shape, transform=from_origin(b[0], b[3], RES, RES), fill=0, dtype="int32").ravel()
    n = np.bincount(lab, minlength=len(ids) + 1)[1:]
    k = np.bincount(lab, weights=(a.ravel() >= H_CANOPY), minlength=len(ids) + 1)[1:]
    return np.where(n > 0, 100 * k / np.maximum(n, 1), np.nan)


def tile(f, gone):
    stub = os.path.basename(f).replace("_trees.gpkg", "")
    e, n = map(int, stub.split("_"))
    cols = ["tree_id", "x", "y"] + [f"{p}_{y}" for y in (2020, 2025) for p in ("present", "nodata", "h", "area")] + ["dh_2020_2025"]
    t = pyogrio.read_dataframe(f, layer="trees", columns=cols, read_geometry=False)
    if not len(t):
        return None
    t = t[t[["h_2020", "h_2025"]].max(axis=1) >= H_MIN].set_index("tree_id")
    c = pyogrio.read_dataframe(f, layer="crowns", where="survey <> '2015'")
    c = c[c.tree_id.isin(t.index)]
    sh = pd.read_csv(f.replace("_trees.gpkg", "_shifts.csv")).set_index("survey")
    p20, p25 = t.present_2020.astype(bool), t.present_2025.astype(bool)
    nod = t.nodata_2020.astype(bool) | t.nodata_2025.astype(bool)
    t["status"] = np.select([nod, p20 & p25], ["one survey", "matched"], "unclear")
    t["canopy_pct"] = np.nan
    b = (e - BUF, n - BUF, e + 1000 + BUF, n + 1000 + BUF)
    for y, oth, lab in ((2020, 2025, "removed"), (2025, 2020, "new")):
        only = t.index[(t.status == "unclear") & (p20 if y == 2020 else p25)]
        g = c[(c.survey == str(y)) & c.tree_id.isin(only)]
        sh_o = (sh.loc[oth, "dx"], sh.loc[oth, "dy"])
        v = canopy_share(g.geometry.values, oth, sh_o, b)
        t.loc[g.tree_id.values, "canopy_pct"] = v
        h, ar, (lo, hi, amin) = t.loc[g.tree_id.values, f"h_{y}"].values, t.loc[g.tree_id.values, f"area_{y}"].values, RULE[lab]
        t.loc[g.tree_id.values[(v <= gone) & (h >= lo) & (h <= hi) & (ar >= amin)], "status"] = lab
    pts = gpd.GeoDataFrame(t[[]], geometry=gpd.points_from_xy(t.x, t.y), crs=7855)
    for d, name in ((SUB, "suburb"), (DIS, "district")):
        d = d.cx[e:e + 1000, n:n + 1000]
        j = gpd.sjoin(pts, d, predicate="within")[name] if len(d) else pd.Series(dtype=object)
        t[name] = j[~j.index.duplicated()].reindex(t.index)
    out = {}
    for y in (2020, 2025):
        g = c[c.survey == str(y)][["tree_id", "geometry"]]
        g = g.join(t, on="tree_id")
        parts, idx = shapely.get_parts(shapely.simplify(np.asarray(g.geometry.values), 0.5), return_index=True)
        geom = shapely.multipolygons(parts, indices=idx, out=np.full(len(g), shapely.MultiPolygon(), dtype=object))
        d = gpd.GeoDataFrame(dict(tree_id=g.tree_id.values, height_m=g[f"h_{y}"].round(1).values, area_m2=g[f"area_{y}"].round(1).values,
                                  status=g.status.values, height_change_m=g.dh_2020_2025.round(1).values,
                                  suburb=g.suburb.values, district=g.district.values), geometry=geom, crs=7855)
        d.loc[d.status != "matched", "height_change_m"] = np.nan
        out[f"crowns_{y}"] = d
        k = d.status == ("removed" if y == 2020 else "new")
        s = d[k][["tree_id", "height_m", "area_m2", "suburb", "district", "geometry"]].copy()
        s.insert(3, "canopy_2025_pct" if y == 2020 else "canopy_2020_pct", g.canopy_pct.values[k.values].round(0))
        out["removed_2020_2025" if y == 2020 else "new_2020_2025"] = s
    return stub, out


def init():
    global SUB, DIS
    SUB, DIS = areas()


def write(path, parts, first):
    for l in LAYERS:
        ps = [p[l] for p in parts if len(p[l])]
        if not ps:
            continue
        d = gpd.GeoDataFrame(pd.concat(ps, ignore_index=True), crs=7855)
        for col in ("suburb", "district"):
            d[col] = d[col].astype(object).where(d[col].notna(), None)
        new = l not in first
        pyogrio.write_dataframe(d, path, layer=l, driver="GPKG", geometry_type="MultiPolygon", append=not new, SPATIAL_INDEX="NO")
        first.add(l)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--urban", required=True); ap.add_argument("--tiles")
    ap.add_argument("--gone", type=float, default=25); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    files = [f"{S}/crown_tracking/trees/{l.strip().replace(',', '_')}_trees.gpkg" for l in open(a.tiles)] if a.tiles else \
        sorted(glob.glob(f"{S}/crown_tracking/trees/*_trees.gpkg"))
    files = files[:a.limit]
    for p in (a.out, a.urban):
        if os.path.exists(p):
            os.remove(p)
    done, buf, ubuf, fo, fu, rows, t0 = 0, [], [], set(), set(), [], time.time()

    def flush():
        write(a.out, buf, fo); write(a.urban, ubuf, fu); buf.clear(); ubuf.clear()

    def take(r):
        if r is None:
            return
        stub, o = r
        v = pd.concat([o["crowns_2020"].status.value_counts().add_prefix("c2020 "), o["crowns_2025"].status.value_counts().add_prefix("c2025 ")])
        rows.append(dict(tile=stub, **{l: len(o[l]) for l in LAYERS}, **v))
        buf.append(o); u = {l: d[d.suburb.notna()] for l, d in o.items()}
        if any(len(d) for d in u.values()):
            ubuf.append(u)
    if a.workers == 1:
        init()
        for f in files:
            take(tile(f, a.gone)); done += 1
        flush()
    else:
        with ProcessPoolExecutor(a.workers, initializer=init) as ex:
            fs = {ex.submit(tile, f, a.gone): f for f in files}
            for fu_ in as_completed(fs):
                try:
                    take(fu_.result())
                except Exception as err:
                    print("FAILED", fs[fu_], repr(err), flush=True)
                fs.pop(fu_); done += 1
                if len(buf) >= 60:
                    flush(); print(f"{done}/{len(files)} tiles {time.time() - t0:.0f}s", flush=True)
        flush()
    T = pd.DataFrame(rows).fillna(0).sort_values("tile")
    T.to_csv(os.path.splitext(a.out)[0] + "_tiles.csv", index=False)
    print(f"tiles {len(files)} in {time.time() - t0:.0f}s\n{T.drop(columns='tile').sum().astype(int).to_string()}")
