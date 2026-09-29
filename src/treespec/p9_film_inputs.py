"""Pilot input set for the NSW historical film-frame georeferencing test (prompt9 film pilot).

Builds, for ~20 sequenced NSW trees, the pair that the georeferencing step needs:
  (a) one raw historical film frame (latest suitable flight in 1985-2000) that should contain the tree, and
  (b) a georeferenced modern reference (NSW best aerial) centred on the tree.

Steps (python -m treespec.p9_film_inputs all  == select + fetch + manifest):

  select   Candidate pool = NSW per-tree genome samples (focus_samples_precision.csv, per_tree == True),
           E. melliodora and E. sideroxylon first plus a few other focus species. Each candidate is labelled
           with its IBRA 7 bioregion (-> tablelands / slopes / plains / coast), SRTM elevation and the OSM road
           flag from prompt9_long. A greedy picker then spreads trees across landscape class, species and road
           context, >= MIN_SEP_KM apart, and requires each tree's chosen frame to come from a different film
           (i.e. a different flight block). A tree is accepted only if the index has a downloadable frame for it
           that meets the frame rule below; otherwise it is logged as rejected and the next candidate is tried.

           Frame rule. The index (FeatureServer/0) gives frame centre point_x/point_y as decimal-degree lon/lat
           strings and a footprint polygon that is an axis-aligned square IN DEGREES centred on that point, with
           half-width 0.23 m * scale / 2 / 100 km per degree (checked on every candidate frame: see
           poly_centre_err_deg / poly_halfw_deg in the candidates table). So the polygon is only nominal: at
           35 S it is ~0.81x the true ground width E-W and ~1.11x N-S, and the frame's real heading is unknown
           (rotation is almost always blank). The rule therefore works in metres from the centre point:
             half_side_m = 0.23 * scale / 2 ;  rel_offset = geodesic(tree, centre) / half_side_m
             eligible    = downloadable scan AND scale <= 1:MAX_SCALE AND rel_offset <= MAX_REL_OFFSET
           rel_offset <= 0.75 keeps the tree inside the frame for ANY heading (a square of half-side h contains the
           disc of radius h) with >= 0.25 h margin for centre-point error (more for near-cardinal flight lines).
           (With 60 % forward overlap and ~25 % sidelap the nearest centre of a run is typically <= 0.4 h
           along-track and <= 0.8 h across-track, so a stricter cut would discard many latest flights.) Among eligible frames the LATEST flight
           (film + date) is taken and, within it, the frame whose centre is nearest the tree. Scales coarser than
           1:50,000 (1:80,000 ~ 3 m/px) are skipped because single crowns are not resolvable; when that or the
           offset rule skips a later flight, the manifest says so (latest_any_* columns).

  fetch    Downloads the chosen frames (<= 4 concurrent) to $WORK/frames and times each one; measures each scan
           (pixel size, mode, extent of the exposed 23 cm image area -> film micrometres per pixel). Downloads the
           modern reference for each tree from sixmaps/LPI_Imagery_Best (the export honours a square EPSG:3857
           bbox exactly; verified with f=json): 2.5 km x 2.5 km at 1 m/px and 400 m x 400 m at 0.5 m/px, written
           as GeoTIFF (EPSG:3857, exact bbox). The capture date is read from public/NSW_Imagery_Dates at the tree
           and for every block intersecting the 2.5 km box.

  manifest Writes output/prompt9_film_pilot/tables/pilot_manifest.csv (one row per tree).

Ground sampling. gsd_nominal_m = film_um_per_px * 1e-6 * scale, where film_um_per_px = 230 mm / measured width of
the exposed image area (Wild RC10/RC20/RC30 and Zeiss RMK are 23 x 23 cm formats). gsd_height_m uses the photo
scale at the tree instead, (ahdz - elevation) / focal length, where ahdz is the index's flying height above datum
(metres) and elevation is SRTM 90 m; the two disagree by 10-20 % on some films, so both are kept.

Outputs: $WORK/frames, $WORK/ref, $WORK/cache_inputs (JSON caches), output/prompt9_film_pilot/tables/
  pilot_candidates.csv  every candidate tried and why it was accepted / rejected
  pilot_frames_index.csv every 1985-2000 index record at each selected tree (with downloadability)
  pilot_downloads.csv    per-file download timing
  pilot_manifest.csv     the pilot input set
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from pyproj import Geod

from treespec import p9_film_route as FR
from treespec.p9_long_offsite import NSW_DATES, NSW_EXPORT, is_nodata_checker, merc, nsw_best_dates

Image.MAX_IMAGE_PIXELS = None

WORK = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film")
FRAMES = WORK / "frames"
REF = WORK / "ref"
CACHE = WORK / "cache_inputs"
OUT = Path("output/prompt9_film_pilot/tables")
SAMPLES = "output/prompt9_feasibility/tables/focus_samples_precision.csv"
ROADS = "output/prompt9_long/roads_by_coord.csv"
IBRA = ("https://gis.environment.gov.au/gispubmap/rest/services/ogc_services/IBRA7_Subregions/"
        "MapServer/0/query")
TOPO = "https://api.opentopodata.org/v1/srtm90m"

Y0, Y1 = 1985, 2000
FILM_FORMAT_M = 0.23
FILM_AREA_UM = 230_000.0
MAX_SCALE = 50_000
MAX_REL_OFFSET = 0.75
MIN_SEP_KM = 20.0
N_TREES = 20
MEL, SID = "Eucalyptus melliodora", "Eucalyptus sideroxylon"
QUOTA_SP = {MEL: 9, SID: 7, "other": 4}
QUOTA_CLASS = {"tablelands": 7, "slopes": 7, "plains": 6}
MIN_ROAD_CTX = {"off-road": 5, "near road": 4}          # the rest are road-reserve trees (75 % of the pool)
ROAD_CTX = {"ROAD RESERVE": "roadside", "NEAR ROAD": "near road", "BESIDE SERVICE WAY": "near road",
            "BESIDE TRACK": "near road", "OFF-ROAD": "off-road"}
REF_SPECS = [("2500m_1m", 1250.0, 1.0), ("400m_0p5m", 200.0, 0.5)]   # (tag, half-width m, ground m/px)
IBRA_CLASS = {"NET": "tablelands", "SEH": "tablelands", "AUA": "tablelands",       # IBRA 7.1 region codes
              "NSS": "slopes", "NAN": "slopes", "BBS": "slopes",
              "RIV": "plains", "DRP": "plains", "COP": "plains", "MDD": "plains", "MUL": "plains",
              "SYB": "coast", "NNC": "coast", "SEC": "coast"}
GEOD = Geod(ellps="WGS84")
S = FR._S                                   # shared session with the browser User-Agent


# ------------------------------------------------------------------ small helpers
def _coord(lat, lon):
    return f"{lat:.6f}_{lon:.6f}"


def _jcache(name):
    f = CACHE / name
    return json.loads(f.read_text()) if f.exists() else {}


def _jsave(name, d):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(d, indent=0, default=str))


def _num(v):
    m = re.search(r"[\d.]+", str(v or ""))
    return float(m.group(0)) if m else np.nan


def _scale_den(s):
    m = re.search(r"1\s*:\s*([\d,]+)", str(s or ""))
    return int(m.group(1).replace(",", "")) if m else np.nan


# ------------------------------------------------------------------ candidate pool
def ibra(lon, lat):
    for k in range(4):
        try:
            r = S.get(IBRA, timeout=60, params=dict(
                f="json", geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", inSR=4326,
                spatialRel="esriSpatialRelIntersects", outFields="SUB_CODE_7,SUB_NAME_7,REG_CODE_7,REG_NAME_7",
                returnGeometry="false"))
            j = r.json()
            if "error" not in j:
                f = j.get("features") or []
                return f[0]["attributes"] if f else {}
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (k + 1))
    return None


def elevations(pts):
    """SRTM 90 m elevation (m) for [(lat, lon)], via the public OpenTopoData API (100 points / request, 1 req/s)."""
    out = []
    for i in range(0, len(pts), 100):
        chunk = pts[i:i + 100]
        for k in range(4):
            try:
                r = S.get(TOPO, timeout=60, params={"locations": "|".join(f"{a},{b}" for a, b in chunk)})
                if r.status_code == 200:
                    out += [x.get("elevation") for x in r.json()["results"]]
                    break
            except (requests.RequestException, ValueError, KeyError):
                pass
            time.sleep(3 * (k + 1))
        else:
            out += [None] * len(chunk)
        time.sleep(1.1)
    return out


def candidate_pool():
    s = pd.read_csv(SAMPLES)
    s = s[(s.state == "NewSouthWales") & s.per_tree.astype(bool)].copy()
    s["coord"] = [_coord(a, b) for a, b in zip(s.lat, s.lon)]
    s["sp_group"] = np.where(s.species_binomial.isin([MEL, SID]), s.species_binomial, "other")
    r = pd.read_csv(ROADS)
    s = s.merge(r[["coord", "road_flag", "road_dist_m", "road_name", "road_class"]], on="coord", how="left")
    s["road_flag"] = s.road_flag.fillna("not assessed")
    s["roadside"] = s.road_flag.eq("ROAD RESERVE")
    s["road_ctx"] = s.road_flag.map(ROAD_CTX).fillna("not assessed")
    # thin to one candidate per ~5 km cell per species (keeps the pool small enough to annotate politely),
    # keeping the off-road tree of a cell when there is one
    s["cell"] = (s.lat / 0.05).round().astype(int).astype(str) + "_" + (s.lon / 0.05).round().astype(int).astype(str)
    s["_rk"] = s.road_ctx.map({"off-road": 0, "near road": 1, "roadside": 2}).fillna(3)
    s = s.sort_values(["_rk", "dec", "fastq_sample_name"], ascending=[True, False, True])
    s = s.drop_duplicates(["species_binomial", "cell"]).drop(columns="_rk").copy()

    cache = _jcache("ibra.json")
    todo = [c for c in s.coord if c not in cache]
    if todo:
        ll = {c: (lo, la) for c, la, lo in zip(s.coord, s.lat, s.lon)}
        with ThreadPoolExecutor(4) as ex:
            for c, a in zip(todo, ex.map(lambda c: ibra(*ll[c]), todo)):
                if a is not None:
                    cache[c] = a
        _jsave("ibra.json", cache)
    s["ibra_region"] = [cache.get(c, {}).get("REG_NAME_7") for c in s.coord]
    s["ibra_code"] = [cache.get(c, {}).get("REG_CODE_7") for c in s.coord]
    s["ibra_subregion"] = [cache.get(c, {}).get("SUB_NAME_7") for c in s.coord]
    s["landscape"] = s.ibra_code.map(IBRA_CLASS).fillna("unknown")

    ecache = _jcache("elev.json")
    todo = [c for c in s.coord if c not in ecache]
    if todo:
        ll = dict(zip(s.coord, zip(s.lat, s.lon)))
        for c, e in zip(todo, elevations([ll[c] for c in todo])):
            if e is not None:
                ecache[c] = e
        _jsave("elev.json", ecache)
    s["elev_m"] = s.coord.map(ecache)
    return s.reset_index(drop=True)


# ------------------------------------------------------------------ index frames at a tree
IDX_FIELDS = ("OBJECTID,film,run,frame,year,date,scale,fl,ahdz,camera,filmscan,point_x,point_y,point_orig,"
              "rotation,image_name,raw_image,autogenera,qa,sheetname,purpose")


def index_frames(lon, lat):
    """All 1985-2000 index records whose (nominal) footprint contains the tree, with geometry in EPSG:4326."""
    cache = CACHE / "frames" / f"{_coord(lat, lon)}.json"
    if cache.exists():
        d = json.loads(cache.read_text())
    else:
        d = FR._index({"geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": "4326",
                       "spatialRel": "esriSpatialRelIntersects", "outFields": IDX_FIELDS,
                       "returnGeometry": "true", "outSR": "4326",
                       "where": f"year >= DATE '{Y0}-01-01' AND year < DATE '{Y1 + 1}-01-01'"})
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(d))
        time.sleep(0.2)
    rows = []
    for f in d.get("features", []):
        a = dict(f["attributes"])
        ring = np.array(f["geometry"]["rings"][0]) if f.get("geometry") else None
        if ring is not None:
            a["poly_xmin"], a["poly_xmax"] = ring[:, 0].min(), ring[:, 0].max()
            a["poly_ymin"], a["poly_ymax"] = ring[:, 1].min(), ring[:, 1].max()
        rows.append(a)
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    for c in ("film", "run", "frame", "image_name", "scale", "camera", "filmscan", "rotation", "point_orig"):
        df[c] = df[c].astype(str).str.strip()
    df["cx"] = pd.to_numeric(df.point_x, errors="coerce")
    df["cy"] = pd.to_numeric(df.point_y, errors="coerce")
    df["flight_date"] = pd.to_datetime(df.date.str.split().str[0], dayfirst=True, errors="coerce")
    fb = pd.to_datetime(df.year, unit="ms") + pd.Timedelta(hours=10)
    df["flight_date"] = df.flight_date.fillna(fb.dt.normalize())
    df["yr"] = df.flight_date.dt.year
    df["scale_den"] = df.scale.map(_scale_den)
    df["fl_mm"] = df.fl.map(_num)
    df["ahdz_m"] = df.ahdz.map(_num)
    az, _, dist = GEOD.inv(df.cx.values, df.cy.values, np.full(len(df), lon), np.full(len(df), lat))
    df["dist_m"] = dist
    df["dx_east_m"] = dist * np.sin(np.radians(az))      # tree position relative to the nominal frame centre
    df["dy_north_m"] = dist * np.cos(np.radians(az))
    df["half_side_m"] = FILM_FORMAT_M * df.scale_den / 2
    df["rel_offset"] = df.dist_m / df.half_side_m
    if "poly_xmin" in df:
        df["poly_centre_err_deg"] = np.hypot((df.poly_xmin + df.poly_xmax) / 2 - df.cx,
                                             (df.poly_ymin + df.poly_ymax) / 2 - df.cy)
        df["poly_halfw_deg"] = (df.poly_xmax - df.poly_xmin) / 2
        df["poly_halfw_pred_deg"] = df.half_side_m / 100_000
    return df


def resolve_frames(df):
    urls, amb = [], []
    for rec in df.to_dict("records"):
        hits = FR.resolve_all(rec)
        if not hits:
            u = FR.frame_url(rec)
            hits = [u] if FR.head(u)[0] == 200 else []
        urls.append(hits[0] if hits else None)
        amb.append(len(hits) > 1)
    df = df.copy()
    df["url"] = urls
    df["ambiguous"] = amb
    df["folder"] = df.url.str.extract(r"/historic/([^/]+)/")[0]
    return df


def choose_frame(df):
    """(chosen row or None, reason, summary dict)."""
    ok = df[df.url.notna()]
    inside = ok[ok.rel_offset <= 1.0]
    summ = {"n_index_frames": len(df), "n_downloadable": len(ok),
            "n_index_flights": df.groupby(["film", "flight_date"]).ngroups,
            "n_downloadable_flights": inside.groupby(["film", "flight_date"]).ngroups}
    yrs = inside.groupby("yr").scale_den.apply(lambda s: "/".join(f"1:{int(v)}" for v in sorted(set(s))))
    summ["years_available"] = ";".join(f"{y}({v})" for y, v in yrs.items())
    miss = df[df.url.isna()].groupby(["film", "yr"]).size()
    summ["index_flights_not_downloadable"] = ";".join(f"{f}/{y}" for (f, y) in miss.index)
    if len(inside):
        la = inside.sort_values(["flight_date", "rel_offset"], ascending=[False, True]).iloc[0]
        summ |= {"latest_any_date": la.flight_date.date(), "latest_any_film": la.film,
                 "latest_any_scale": la.scale, "latest_any_rel_offset": round(la.rel_offset, 2)}
    el = ok[(ok.scale_den <= MAX_SCALE) & (ok.rel_offset <= MAX_REL_OFFSET)]
    if not len(el):
        why = ("no downloadable frame" if not len(ok) else
               f"no downloadable frame at <= 1:{MAX_SCALE} with the tree within {MAX_REL_OFFSET} of the half-side")
        return None, why, summ
    last = el.flight_date.max()
    pick = el[el.flight_date == last].sort_values(["ambiguous", "rel_offset"]).iloc[0]
    note = []
    if "latest_any_date" in summ and pd.Timestamp(summ["latest_any_date"]) > pick.flight_date:
        la = inside.sort_values(["flight_date", "rel_offset"], ascending=[False, True]).iloc[0]
        note.append(f"later flight {la.film} {la.flight_date.date()} {la.scale} skipped ("
                    + ("scale" if la.scale_den > MAX_SCALE else f"tree at {la.rel_offset:.2f} of half-side") + ")")
    if pick.ambiguous:
        note.append("image_name stored in >1 folder; first taken")
    return pick, "; ".join(note), summ


# ------------------------------------------------------------------ greedy selection
def select(n=N_TREES, seed=9):
    pool = candidate_pool()
    pool = pool.sample(frac=1, random_state=seed).reset_index(drop=True)      # tie-break order only
    print(f"candidate pool: {len(pool)} coordinates "
          f"({pool.sp_group.value_counts().to_dict()}); landscape {pool.landscape.value_counts().to_dict()}")
    sel, films, log, tried = [], set(), [], set()
    frames_all = []

    def util(i):
        c = pool.loc[i]
        if sel:
            d = GEOD.inv(np.full(len(sel), c.lon), np.full(len(sel), c.lat),
                         pool.loc[sel, "lon"].values, pool.loc[sel, "lat"].values)[2].min() / 1000
        else:
            d = 150.0
        if d < MIN_SEP_KM:
            return -np.inf
        u = min(d, 150) / 150
        cls_n = sum(pool.loc[j, "landscape"] == c.landscape for j in sel)
        u += 1.0 if cls_n < QUOTA_CLASS.get(c.landscape, 0) else (-0.6 if c.landscape not in QUOTA_CLASS else -0.3)
        sp_n = sum(pool.loc[j, "sp_group"] == c.sp_group for j in sel)
        u += 1.2 if sp_n < QUOTA_SP[c.sp_group] else -3.0
        if c.sp_group == "other" and any(pool.loc[j, "species_binomial"] == c.species_binomial for j in sel):
            u -= 2.0
        n_ctx = sum(pool.loc[j, "road_ctx"] == c.road_ctx for j in sel)
        if n_ctx < MIN_ROAD_CTX.get(c.road_ctx, 0):
            u += 1.0 if c.road_ctx == "off-road" else 0.6
        if c.landscape == "unknown":
            u -= 1.0
        return u

    while len(sel) < n:
        cand = [i for i in pool.index if i not in tried]
        if not cand:
            break
        us = pd.Series({i: util(i) for i in cand}).sort_values(ascending=False)
        us = us[np.isfinite(us)]
        if not len(us):
            break
        took = False
        for i in us.index[:40]:
            c = pool.loc[i]
            tried.add(i)
            fr = index_frames(c.lon, c.lat)
            if len(fr):
                fr = resolve_frames(fr)
            pick, note, summ = (None, "no index frames 1985-2000", {}) if not len(fr) else choose_frame(fr)
            row = {"fastq_sample_name": c.fastq_sample_name, "species": c.species_binomial, "lat": c.lat,
                   "lon": c.lon, "landscape": c.landscape, "ibra_region": c.ibra_region, "road_flag": c.road_flag,
                   "road_ctx": c.road_ctx,
                   "utility": round(us[i], 3)} | summ
            if pick is None:
                log.append(row | {"status": "rejected", "reason": note})
                continue
            if pick.film in films:
                log.append(row | {"status": "rejected", "reason": f"film {pick.film} already used"})
                continue
            sel.append(i)
            films.add(pick.film)
            log.append(row | {"status": "selected", "reason": note, "film": pick.film,
                              "frame_date": pick.flight_date.date(), "scale": pick.scale})
            fr = fr.assign(fastq_sample_name=c.fastq_sample_name, chosen=fr.OBJECTID == pick.OBJECTID)
            frames_all.append(fr)
            print(f"  [{len(sel):2d}] {c.fastq_sample_name:10s} {c.species_binomial:24s} {c.landscape:10s} "
                  f"{c.road_flag:18s} -> {pick.folder}/{pick.image_name} {pick.flight_date.date()} {pick.scale} "
                  f"rel {pick.rel_offset:.2f}  {note}")
            took = True
            break
        if not took and not any(i not in tried for i in pool.index):
            break
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(OUT / "pilot_candidates.csv", index=False)
    fa = pd.concat(frames_all, ignore_index=True)
    fa.drop(columns=[c for c in ("year",) if c in fa]).to_csv(OUT / "pilot_frames_index.csv", index=False)
    sp = pool.loc[sel].copy()
    sp.to_csv(CACHE / "selected_trees.csv", index=False)
    return sp, fa


# ------------------------------------------------------------------ frames: download + measure
def frame_path(folder, image_name):
    return FRAMES / f"{folder}__{image_name}.jp2.jpeg"


def download_one(job):
    url, out = job
    if out.exists() and out.stat().st_size > 0:
        return {"url": url, "path": str(out), "http": 200, "bytes": out.stat().st_size, "seconds": np.nan,
                "cached": True}
    t = time.perf_counter()
    st, nb = FR.fetch(url, out)
    return {"url": url, "path": str(out), "http": st, "bytes": nb, "seconds": round(time.perf_counter() - t, 3),
            "cached": False}


def read_frame(path, decim=1):
    """A scan as (H, W, bands) array via GDAL. Some scans are 12-bit JPEG (uint16, 0-4095), which PIL and
    OpenCV cannot decode; GDAL's JPEG driver can."""
    import warnings
    import rasterio
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path) as ds:
            shape = (ds.count, ds.height // decim, ds.width // decim)
            a = ds.read(out_shape=shape)
            meta = {"frame_w_px": ds.width, "frame_h_px": ds.height, "frame_bands": ds.count,
                    "frame_dtype": ds.dtypes[0]}
    return np.moveaxis(a, 0, 2), meta


def measure_frame(path):
    """Scan size/bands/bit depth and the extent of the exposed image area (black film border excluded)."""
    f = 8
    a, meta = read_frame(path, f)
    bits = 8 if meta["frame_dtype"] == "uint8" else (12 if a.max() <= 4095 else 16)
    a = a.astype(float).mean(axis=2) / (2 ** (bits - 8))
    H, W = a.shape
    w, h = meta["frame_w_px"], meta["frame_h_px"]
    mode = {1: "L", 3: "RGB"}.get(meta["frame_bands"], str(meta["frame_bands"]))
    band_r = a[int(0.2 * H):int(0.8 * H)]
    band_c = a[:, int(0.2 * W):int(0.8 * W)]
    col = np.median(band_r, axis=0)
    row = np.median(band_c, axis=1)

    def edges(p):
        thr = min(40.0, 0.5 * float(np.median(p)))
        idx = np.where(p > thr)[0]
        return (idx[0], idx[-1] + 1) if len(idx) else (0, len(p))

    x0, x1 = edges(col)
    y0, y1 = edges(row)
    aw, ah = (x1 - x0) * f, (y1 - y0) * f
    return {"frame_w_px": w, "frame_h_px": h, "frame_mode": mode, "frame_bits": bits,
            "image_area_w_px": aw, "image_area_h_px": ah,
            "film_um_per_px": round(FILM_AREA_UM / ((aw + ah) / 2), 2)}


# ------------------------------------------------------------------ modern reference
def nsw_blocks(bbox_ll):
    """All LowPS = 0 capture blocks of the NSW best mosaic intersecting a lon/lat box."""
    x0, y0, x1, y1 = bbox_ll
    for k in range(4):
        try:
            r = S.get(NSW_DATES, timeout=60, params=dict(
                geometry=json.dumps({"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1}),
                geometryType="esriGeometryEnvelope", inSR=4326, spatialRel="esriSpatialRelIntersects",
                returnGeometry="false", f="json", outFields="LowPS,BlockName,BlockType,BlockStartDate,Resolution_cm"))
            j = r.json()
            if "error" not in j:
                fs = [f["attributes"] for f in j.get("features") or []]
                fs = [a for a in fs if (a.get("LowPS") or 0) == 0 and a.get("BlockStartDate")]
                return ";".join(sorted({f"{pd.to_datetime(a['BlockStartDate'], unit='ms'):%Y-%m-%d}"
                                        f"({a.get('Resolution_cm')}cm {a.get('BlockName')})" for a in fs}))
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (k + 1))
    return None


def nsw_ref(lon, lat, half_m, mpp, out):
    """Export the NSW best aerial for a square of +-half_m (ground metres) around the tree; write a GeoTIFF in
    EPSG:3857 with the exact requested bbox. Returns (bbox_3857, n_px, seconds, status)."""
    import rasterio
    from rasterio.transform import from_bounds
    mx, my = merc(lon, lat)
    hw = half_m / math.cos(math.radians(lat))       # Web Mercator units per ground metre = 1 / cos(lat)
    n = int(round(2 * half_m / mpp))
    bbox = (mx - hw, my - hw, mx + hw, my + hw)
    if out.exists():
        return bbox, n, np.nan, "cached"
    t = time.perf_counter()
    arr = None
    for k in range(5):
        try:
            r = S.get(NSW_EXPORT, timeout=120, params=dict(
                bbox=",".join(f"{v:.4f}" for v in bbox), bboxSR=3857, imageSR=3857, size=f"{n},{n}",
                format="jpg", f="image"))
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                import io
                arr = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
                break
        except requests.RequestException:
            pass
        time.sleep(3 * (k + 1))
    secs = round(time.perf_counter() - t, 2)
    if arr is None:
        return bbox, n, secs, "failed"
    if arr.shape[:2] != (n, n):
        return bbox, n, secs, f"size mismatch {arr.shape}"
    status = "nodata" if is_nodata_checker(arr) else "ok"
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8", crs="EPSG:3857",
                       transform=from_bounds(*bbox, n, n), compress="deflate", predictor=2, tiled=True) as ds:
        ds.write(np.moveaxis(arr, 2, 0))
        ds.update_tags(source=NSW_EXPORT, lon=lon, lat=lat, ground_half_width_m=half_m, ground_m_per_px=mpp)
    return bbox, n, secs, status


TXT = {c: str for c in ("film", "folder", "run", "frame", "image_name", "raw_image", "scale", "rotation",
                        "filmscan", "camera", "latest_any_film", "fastq_sample_name", "sample")}


def fetch(workers=4):
    sp = pd.read_csv(CACHE / "selected_trees.csv", dtype=TXT)
    fa = pd.read_csv(OUT / "pilot_frames_index.csv", dtype=TXT)
    ch = fa[fa.chosen].copy()
    jobs = [(u, frame_path(f, n)) for u, f, n in zip(ch.url, ch.folder, ch.image_name)]
    print(f"downloading {len(jobs)} frames with {workers} workers -> {FRAMES}")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(download_one, jobs))
    wall = time.perf_counter() - t0
    dl = pd.DataFrame(res)
    prev = OUT / "pilot_downloads.csv"
    if prev.exists():          # keep the timing of the original download when a re-run finds the file cached
        p = pd.read_csv(prev)
        p = p[(p.kind == "frame") & ~p.cached.astype(bool)].set_index("path")
        for i, r in dl.iterrows():
            if r.cached and r.path in p.index:
                dl.loc[i, ["seconds", "cached"]] = [p.loc[r.path, "seconds"], False]
    dl["kind"] = "frame"
    dl["mb_per_s"] = (dl.bytes / 1e6 / dl.seconds).round(1)
    print(f"  wall {wall:.1f} s; per-frame s: {dl.seconds.describe().round(2).to_dict()}")
    meas = {}
    for p in dl.path[dl.http == 200]:
        meas[p] = measure_frame(p)
    (CACHE / "frame_measure.json").write_text(json.dumps(meas, default=str))

    refs, rrows = {}, []
    for t in sp.itertuples():
        e = {"sample": t.fastq_sample_name}
        d = nsw_best_dates(t.lon, t.lat)
        e["ref_date"], e["ref_res_m"], e["ref_block"] = d if d else (None, None, None)
        dlat = 1250 / 111_320
        dlon = dlat / math.cos(math.radians(t.lat))
        e["ref_blocks_in_2500m_box"] = nsw_blocks((t.lon - dlon, t.lat - dlat, t.lon + dlon, t.lat + dlat))
        for tag, half, mpp in REF_SPECS:
            out = REF / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', t.fastq_sample_name)}_nsw_{tag}.tif"
            bbox, n, secs, st = nsw_ref(t.lon, t.lat, half, mpp, out)
            e |= {f"ref_{tag}_path": str(out), f"ref_{tag}_bbox_3857": ",".join(f"{v:.3f}" for v in bbox),
                  f"ref_{tag}_px": n, f"ref_{tag}_ground_m_per_px": mpp, f"ref_{tag}_status": st}
            rrows.append({"url": NSW_EXPORT, "path": str(out), "http": 200 if st in ("ok", "cached", "nodata") else -1,
                          "bytes": out.stat().st_size if out.exists() else 0, "seconds": secs,
                          "cached": st == "cached", "kind": f"ref_{tag}"})
            print(f"  ref {t.fastq_sample_name:10s} {tag:9s} {st:7s} {secs} s  date {e['ref_date']}")
            time.sleep(0.3)
        refs[t.fastq_sample_name] = e
    (CACHE / "refs.json").write_text(json.dumps(refs, default=str))
    allrows = pd.concat([dl, pd.DataFrame(rrows)], ignore_index=True)
    allrows.to_csv(prev, index=False)
    return dl


# ------------------------------------------------------------------ manifest
def manifest():
    sp = pd.read_csv(CACHE / "selected_trees.csv", dtype=TXT)
    fa = pd.read_csv(OUT / "pilot_frames_index.csv", parse_dates=["flight_date"], dtype=TXT)
    cand = pd.read_csv(OUT / "pilot_candidates.csv", dtype=TXT)
    cand = cand[cand.status == "selected"].set_index("fastq_sample_name")
    dl = pd.read_csv(OUT / "pilot_downloads.csv")
    dl = dl[dl.kind == "frame"].set_index("path")
    meas = json.loads((CACHE / "frame_measure.json").read_text())
    refs = json.loads((CACHE / "refs.json").read_text())
    rows = []
    for t in sp.itertuples():
        f = fa[(fa.fastq_sample_name == t.fastq_sample_name) & fa.chosen].iloc[0]
        p = str(frame_path(f.folder, f.image_name))
        m = meas.get(p, {})
        c = cand.loc[t.fastq_sample_name]
        d = dl.loc[p] if p in dl.index else None
        um = m.get("film_um_per_px", np.nan)
        scale_h = ((f.ahdz_m - (t.elev_m if pd.notna(t.elev_m) else 0)) / (f.fl_mm / 1000)
                   if pd.notna(f.ahdz_m) and pd.notna(f.fl_mm) and f.fl_mm > 0 else np.nan)
        r = refs.get(t.fastq_sample_name, {})
        rows.append({
            "sample_id": t.fastq_sample_name, "species": t.species_binomial, "lat": t.lat, "lon": t.lon,
            "coord_decimals": t.dec, "location": t.location, "landscape": t.landscape, "ibra_region": t.ibra_region,
            "ibra_subregion": t.ibra_subregion, "elev_m_srtm": t.elev_m, "road_ctx": t.road_ctx,
            "road_flag": t.road_flag,
            "road_dist_m": round(t.road_dist_m, 1) if pd.notna(t.road_dist_m) else np.nan, "road_name": t.road_name,
            "frame_file": p if Path(p).exists() else "", "frame_url": f.url, "folder": f.folder, "film": f.film,
            "run": f.run, "frame": f.frame, "image_name": f.image_name, "flight_date": f.flight_date.date(),
            "year": int(f.yr), "scale": f.scale, "scale_den": int(f.scale_den), "rotation": f.rotation,
            "filmscan": f.filmscan, "camera": f.camera, "focal_mm": f.fl_mm, "ahdz_m": f.ahdz_m,
            "autogenerated_index": f.autogenera, "point_x": f.cx, "point_y": f.cy,
            "tree_to_centre_m": round(f.dist_m, 1), "tree_dx_east_m": round(f.dx_east_m, 1),
            "tree_dy_north_m": round(f.dy_north_m, 1), "tree_rel_offset": round(f.rel_offset, 3),
            "footprint_side_m_nominal": FILM_FORMAT_M * f.scale_den,
            "frame_w_px": m.get("frame_w_px"), "frame_h_px": m.get("frame_h_px"), "frame_mode": m.get("frame_mode"),
            "frame_bits": m.get("frame_bits"),
            "frame_mb": round(d.bytes / 1e6, 2) if d is not None else np.nan,
            "image_area_w_px": m.get("image_area_w_px"), "image_area_h_px": m.get("image_area_h_px"),
            "film_um_per_px": um,
            "gsd_nominal_m": round(um * 1e-6 * f.scale_den, 3) if pd.notna(um) else np.nan,
            "photo_scale_at_tree": round(scale_h) if pd.notna(scale_h) else np.nan,
            "gsd_height_m": round(um * 1e-6 * scale_h, 3) if pd.notna(um) and pd.notna(scale_h) else np.nan,
            "download_s": d.seconds if d is not None else np.nan, "download_http": d.http if d is not None else np.nan,
            "selection_note": c.get("reason") if isinstance(c.get("reason"), str) else "",
            "years_available_1985_2000": c.get("years_available"),
            "n_downloadable_flights_1985_2000": c.get("n_downloadable_flights"),
            "index_flights_not_downloadable": c.get("index_flights_not_downloadable"),
            "latest_any_flight": f"{c.get('latest_any_film')} {c.get('latest_any_date')} {c.get('latest_any_scale')}",
            "ref_date": r.get("ref_date"), "ref_native_res_m": r.get("ref_res_m"), "ref_block": r.get("ref_block"),
            "ref_blocks_in_2500m_box": r.get("ref_blocks_in_2500m_box"),
        } | {k: v for k, v in r.items() if k.startswith("ref_2500m") or k.startswith("ref_400m")})
    man = pd.DataFrame(rows)
    man.to_csv(OUT / "pilot_manifest.csv", index=False)
    return man


def summarise(man):
    print(f"\n{len(man)} trees; species {man.species.value_counts().to_dict()}")
    print("landscape", man.landscape.value_counts().to_dict(), "| road", man.road_flag.value_counts().to_dict())
    print("frame years", man.year.value_counts().sort_index().to_dict(), "| scales", man.scale.value_counts().to_dict())
    print("distinct films", man.film.nunique(), "| frames on disk", (man.frame_file != "").sum())
    print("film um/px", man.film_um_per_px.describe().round(2).to_dict())
    print("gsd nominal m", man.gsd_nominal_m.describe().round(2).to_dict())
    print("gsd height m", man.gsd_height_m.describe().round(2).to_dict())
    print("download s", man.download_s.describe().round(3).to_dict())
    print("ref dates", man.ref_date.value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "fetch", "manifest", "all"])
    ap.add_argument("--n", type=int, default=N_TREES)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("be polite: <= 4 concurrent downloads")
    if a.cmd in ("select", "all"):
        select(a.n)
    if a.cmd in ("fetch", "all"):
        fetch(a.workers)
    if a.cmd in ("manifest", "all"):
        summarise(manifest())


if __name__ == "__main__":
    main()
