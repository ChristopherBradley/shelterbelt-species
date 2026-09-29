"""prompt9 — "long" imagery sequences for the sequenced eucalypts OUTSIDE the ACT, one PNG per sample.

WHAT IT PRODUCES
  output/prompt9_long/chips/<Genus_species>/<sampleID>_<Genus_species>.png   one row per sample:
      [NSW Spatial Services best aerial (dated), NSW/ACT only]  +  [every distinct Esri Wayback satellite
      capture, oldest -> newest], each a 150 x 150 m window centred on the sample's GPS point (red +),
      north up, with capture date, ground metres/pixel, source resolution and automatic quality flags.
      The header gives sample ID, species, state, coordinates, GPS precision and whether it marks one tree
      or a site, replicate sequencing of the same tree, the road flag, and any capture that exists but
      could not be fetched.
  output/prompt9_long/index.csv   one row per sample: all header fields + capture list + flags + PNG path.
  $P9_WORK/cache/<lat>_<lon>/      the FETCHED chips, larger than displayed (200 m for per-tree GPS, 400 m
      for site-level coordinates) so a tree can be searched for around the point later; meta.json per
      coordinate (version 2). A coordinate is cached only when every request succeeded; anything else is
      retried on the next run.

DESIGN DECISIONS (John, 2026-09-30)
  - fetch 200 m (per-tree GPS) or 400 m (site-level), display 150 m with the GPS cross, as in the demo;
  - current NSW aerial first in each row as the high-resolution reference;
  - clouded captures flagged automatically;
  - per-sample road-reserve flag;
  - one PNG per tree ID, tree ID and species in the filename and on the plot.

DEFINITIONS
  GPS precision : from the coordinate values, not the stored decimal count: a coordinate on a whole-minute
                 grid is +-0.9 km however many decimals it is written with (see gps_precision_m()).
  per-tree GPS : precision <= 15 m AND only one tree at the coordinate. Sequencing replicates of one tree
                 (MON0359 / MON0359_1 / MON0314_) count as one tree. Otherwise "site-level".
  Wayback capture : a distinct satellite acquisition (SRC_DATE) at the point. The World Imagery Wayback tile
                 map is walked back from the newest release separately at zoom 19, 18 and 17 (each walk lists
                 the releases in which that zoom's tile at the point changed). Every release found is dated
                 from the metadata layer of EACH zoom (layer 4 = z19, 5 = z18, 6 = z17), because one release can
                 show different captures at different zooms (e.g. 2020 Metro at z19 over 2025 Vivid at z18).
                 Each (date, zoom, release) is internally consistent: the chip stitched at that zoom from that
                 release is the capture that layer describes. Captures are the distinct dates; each is stitched
                 at its finest zoom, falling back to other releases showing it and then to coarser zooms. Ground
                 m/px at 35 S: z19 0.24, z18 0.49, z17 0.98. The date applies at the GPS point; panel edges can
                 come from another capture in the mosaic (SEAM? catches the panchromatic case).
  NSW aerial   : NSW Spatial Services' "best imagery" (sixmaps/LPI_Imagery_Best), exported at the source's
                 native resolution; date, resolution and block from the public/NSW_Imagery_Dates footprint layer
                 (finest LowPS = 0 block). In rural NSW this is usually a 50 cm ADS40 capture from 2007-2015 —
                 the state's best aerial, not necessarily a recent one; the panel shows its real date. Where the
                 export returns the service's black/white no-data checkerboard, the panel is omitted and the
                 index says "not served".
  Panel flags  : CLOUD? / HAZE? / B/W / SEAM? — see panel_stats() and flag_panels(). Heuristics.
  Road flag    : distance from the GPS point to the nearest OSM public-road centreline (Geofabrik Australia
                 extract; highway in PUBLIC_ROADS, which excludes 'service' ways such as driveways), EPSG:3577
                 metres. <= 30 m "ROAD RESERVE" (rural road reserves are 20-60 m wide), 30-75 m "NEAR ROAD",
                 > 75 m "OFF-ROAD"; "BESIDE SERVICE WAY" when not in a road reserve but <= 30 m from a service
                 way, else "BESIDE TRACK" when <= 30 m from an OSM track. Not assessable when the GPS was
                 recorded to +-55 m or coarser (the flag then describes only the recorded point). Distances beyond 4 km are reported as > 4 km. OSM centrelines carry ~5-10 m error, and the
                 flag describes the GPS point, so it is only as good as the GPS precision shown beside it.

Usage (repo root, login node — needs internet):
  python -m treespec.p9_long_offsite fetch  [--workers 12] [--limit N] [--ids a,b]
  python -m treespec.p9_long_offsite roads  [--roads $P9_WORK/osm/roads.gpkg]
  python -m treespec.p9_long_offsite render [--procs 6] [--limit N] [--ids a,b] [--overwrite]
"""
import argparse, io, json, math, os, re, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from PIL import Image

from treespec import p9_offsite_probe as P

WORK = os.environ.get("P9_WORK", "/scratch/xe2/jb5097/tree-species-full-nora/p9_long")
CACHE = f"{WORK}/cache"
OUT = "output/prompt9_long"
SAMPLES = "output/prompt8_prep/tables/genomic_target_wild_samples.csv"
WB_TILE = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{r}/{z}/{y}/{x}"
# public/NSW_Imagery/MapServer/export serves the same mosaic but fails ("Error: bytes", HTTP 500) on most
# requests; sixmaps/LPI_Imagery_Best exports reliably and matched NSW_Imagery_Dates block-for-block on a check
NSW_EXPORT = "https://maps.six.nsw.gov.au/arcgis/rest/services/sixmaps/LPI_Imagery_Best/MapServer/export"
NSW_DATES = "https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery_Dates/MapServer/0/query"
FETCH_HALF = {"per-tree": 100.0, "site-level": 200.0}   # m (200 m / 400 m chips)
SHOW_HALF = 75.0                                         # m (150 m displayed)
R = 6378137.0
ZOOM_LAYER = {19: 4, 18: 5, 17: 6}                       # Wayback metadata layer describing each zoom
META_VERSION = 2
PUBLIC_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                "road", "living_street", "motorway_link", "trunk_link", "primary_link", "secondary_link",
                "tertiary_link"}
ROAD_CAP_M = 4000.0
STATE = {"NewSouthWales": "NSW", "Victoria": "VIC", "Queensland": "QLD", "SouthAustralia": "SA",
         "AustralianCapitalTerritory": "ACT", "WesternAustralia": "WA", "NorthernTerritory": "NT"}


class FetchError(Exception):
    """A request that kept failing — the coordinate must not be cached as if the data were absent."""


# ------------------------------------------------------------------ samples and coordinates
GRID = [(0.1, 5500.0, "0.1 deg"), (1 / 60, 900.0, "whole minutes"), (0.01, 550.0, "0.01 deg"),
        (1 / 120, 460.0, "half minutes"), (1 / 600, 90.0, "0.1 minute"), (0.001, 55.0, "0.001 deg"),
        (1 / 3600, 15.0, "whole seconds")]


def _ndec(v):
    s = repr(float(v))
    return len(s.split(".")[1].rstrip("0")) if "." in s and "e" not in s else 0


def gps_precision_m(lat, lon):
    """Half-width (m) of the uncertainty implied by how the coordinate was recorded."""
    for step, m, _ in GRID:                              # coarsest grid first
        if all(abs(v / step - round(v / step)) * step < 2e-6 for v in (lat, lon)):
            return m
    d = max(_ndec(lat), _ndec(lon))                      # trailing zeros are lost, so use the finer axis
    return {0: 55000.0, 1: 5500.0, 2: 550.0, 3: 55.0, 4: 5.5}.get(d, 1.0)


def load_samples():
    t = pd.read_csv(SAMPLES)
    t["st"] = t.state.map(STATE)
    t["coord"] = t.lat.map(lambda v: f"{v:.6f}") + "_" + t.lon.map(lambda v: f"{v:.6f}")
    t["sample_id"] = t.fastq_sample_name.astype(str)
    t["id_file"] = t.sample_id.str.replace(r"[^A-Za-z0-9._-]+", "_", regex=True)   # e.g. MON0634*contaminated
    t["species_file"] = t.species_binomial.str.replace(" ", "_", regex=False)
    t["n_at_coord"] = t.groupby("coord").coord.transform("size")
    # sequencing replicates of one tree: X / X_1 / X_ at the same coordinate (letter suffixes are distinct trees)
    ids_at = t.groupby("coord").sample_id.apply(set).to_dict()
    def stem(r):
        s = re.sub(r"(_\d+|_|\*contaminated)$", "", r.sample_id)
        return s if s != r.sample_id and s in ids_at[r.coord] else r.sample_id
    t["tree"] = t.apply(stem, axis=1)
    t["replicate_of"] = np.where(t.tree != t.sample_id, t.tree, "")
    t["n_trees_at_coord"] = t.groupby("coord").tree.transform("nunique")
    same = t.groupby(["coord", "tree"]).sample_id.apply(list).to_dict()
    t["also_sequenced_as"] = [";".join(x for x in same[(c, tr)] if x != sid) for c, tr, sid in zip(t.coord, t.tree, t.sample_id)]
    t["gps_precision_m"] = [gps_precision_m(a, b) for a, b in zip(t.lat, t.lon)]
    t["gps_kind"] = np.where((t.n_trees_at_coord == 1) & (t.gps_precision_m <= 15), "per-tree", "site-level")
    return t


def coords_table(t):
    return t.groupby("coord").agg(lat=("lat", "first"), lon=("lon", "first"), st=("st", "first"),
                                  kinds=("gps_kind", lambda s: "site-level" if (s == "site-level").any() else "per-tree"),
                                  n=("coord", "size")).reset_index()


# ------------------------------------------------------------------ HTTP
def jget(url, **kw):
    """GET -> parsed JSON; retries; raises FetchError if it keeps failing (incl. ArcGIS error JSON)."""
    for k in range(5):
        try:
            r = P.S.get(url, timeout=60, **kw)
            if r.status_code == 200:
                j = r.json()
                if not (isinstance(j, dict) and "error" in j):
                    return j
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (k + 1))
    raise FetchError(url)


def tile(release, z, y, x):
    """One Wayback tile as RGB array; None if the release has no tile there (404); FetchError otherwise."""
    for k in range(5):
        try:
            r = P.S.get(WB_TILE.format(r=release, z=z, y=y, x=x), timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                return Image.open(io.BytesIO(r.content)).convert("RGB")
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise FetchError(f"tile {release}/{z}/{y}/{x}")


# ------------------------------------------------------------------ geometry
def merc(lon, lat):
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def ground_mpp(z, lat):
    return 2 * math.pi * R / (256 * 2 ** z) * math.cos(math.radians(lat))


def stitch(release, z, lon, lat, half_m):
    """Tiles of one release covering +-half_m around the point, cropped so the point is at the exact centre.
    Returns (RGB array, ground m/px, n missing tiles), or (None, None, None) if the tile AT the point is absent."""
    mx, my = merc(lon, lat)
    k = math.cos(math.radians(lat))
    res = 2 * math.pi * R / (256 * 2 ** z)
    hw = half_m / k
    tx = lambda x: (x + math.pi * R) / (256 * res)
    ty = lambda y: (math.pi * R - y) / (256 * res)
    c0, c1, r0, r1 = int(tx(mx - hw)), int(tx(mx + hw)), int(ty(my + hw)), int(ty(my - hw))
    pc, pr = int(tx(mx)), int(ty(my))
    centre = tile(release, z, pr, pc)
    if centre is None:
        return None, None, None
    canvas = Image.new("RGB", ((c1 - c0 + 1) * 256, (r1 - r0 + 1) * 256))
    missing = 0
    for c in range(c0, c1 + 1):
        for r in range(r0, r1 + 1):
            im = centre if (c, r) == (pc, pr) else tile(release, z, r, c)
            if im is None:
                missing += 1
            else:
                canvas.paste(im, ((c - c0) * 256, (r - r0) * 256))
    cx, cy = (tx(mx) - c0) * 256, (ty(my) - r0) * 256
    hp = hw / res
    crop = canvas.crop((int(round(cx - hp)), int(round(cy - hp)), int(round(cx + hp)), int(round(cy + hp))))
    return np.asarray(crop), res * k, missing


# ------------------------------------------------------------------ Wayback captures
def _rels():
    cfg = jget(P.WB_CONFIG)
    return sorted(((int(k), dict(date=re.search(r"(\d{4}-\d{2}-\d{2})", v["itemTitle"]).group(1),
                                 metadataLayerUrl=v["metadataLayerUrl"])) for k, v in cfg.items()),
                  key=lambda kv: kv[1]["date"], reverse=True)


def walk(lon, lat, z, order, pos):
    """Releases in which the zoom-z tile at the point changed, newest first (stops where the zoom has no tile)."""
    x, y = P.tile_xy(lon, lat, z)
    seen, i = [], 0
    while i < len(order):
        j = jget(P.WB_TILEMAP.format(r=order[i], z=z, y=y, x=x))
        if not j.get("data") or j["data"][0] == 0:
            break
        src = j.get("select", [order[i]])[0]
        if src not in pos:
            break
        seen.append(src)
        i = pos[src] + 1
    return seen


def wayback_candidates(lon, lat, rels):
    """One row per (release, zoom) with a capture at the point: release, zoom, src_date, src_res, product."""
    order = [r for r, _ in rels]
    pos = {r: i for i, r in enumerate(order)}
    meta = dict(rels)
    found = []
    for z in (19, 18, 17):
        for r in walk(lon, lat, z, order, pos):
            if r not in found:
                found.append(r)
    mx, my = merc(lon, lat)
    rows = []
    for rel in found:
        for z, layer in ZOOM_LAYER.items():
            q = jget(f"{meta[rel]['metadataLayerUrl']}/{layer}/query", params=dict(
                geometry=f"{mx},{my}", geometryType="esriGeometryPoint", inSR=3857,
                outFields="SRC_DATE,SRC_RES,SRC_DESC,NICE_NAME", returnGeometry="false", f="json"))
            feats = q.get("features") or []
            if feats and feats[0]["attributes"].get("SRC_DATE"):
                a = feats[0]["attributes"]
                rows.append(dict(release=rel, release_date=meta[rel]["date"], zoom=z, layer=layer,
                                 src_date=int(a["SRC_DATE"]), src_res=a.get("SRC_RES"),
                                 product=a.get("NICE_NAME") or a.get("SRC_DESC"), order=pos[rel]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ NSW aerial
def nsw_best_dates(lon, lat):
    """(capture date, native m/px, block) of the finest LowPS = 0 block at the point, else None."""
    q = jget(NSW_DATES, params=dict(geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", inSR=4326,
                                    spatialRel="esriSpatialRelIntersects", returnGeometry="false", f="json",
                                    outFields="LowPS,BlockName,BlockType,BlockStartDate,Resolution_cm"))
    feats = [f["attributes"] for f in (q.get("features") or [])]
    feats = [a for a in feats if (a.get("LowPS") or 0) == 0 and a.get("BlockStartDate")]
    if not feats:
        return None
    a = sorted(feats, key=lambda a: (a.get("Resolution_cm") or 999, -a["BlockStartDate"]))[0]
    return (pd.to_datetime(a["BlockStartDate"], unit="ms").strftime("%Y-%m-%d"),
            (a.get("Resolution_cm") or 50) / 100.0, f"{a.get('BlockName')} {a.get('BlockType')}")


def is_nodata_checker(a):
    """The export's no-data placeholder: ~half pure black, ~half pure white."""
    a = a.astype(int)
    return float((a.max(2) <= 15).mean()) >= 0.15 and float((a.min(2) >= 240).mean()) >= 0.15


def nsw_aerial(lon, lat, half_m, mpp):
    mpp = max(0.1, mpp)
    mx, my = merc(lon, lat)
    hw = half_m / math.cos(math.radians(lat))
    n = min(4096, int(round(2 * half_m / mpp)))
    for k in range(5):
        try:
            r = P.S.get(NSW_EXPORT, timeout=90, params=dict(bbox=f"{mx-hw},{my-hw},{mx+hw},{my+hw}", bboxSR=3857,
                                                            imageSR=3857, size=f"{n},{n}", format="jpg", f="image"))
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")), 2 * half_m / n
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise FetchError(f"NSW export at {lat},{lon}")


# ------------------------------------------------------------------ fetch
def _reusable(path, half, mpp):
    """An existing chip file of at least the needed extent (v1 chips are reused rather than re-downloaded)."""
    if not os.path.exists(path):
        return None
    try:
        w, h = Image.open(path).size
    except Exception:
        return None
    have = w * mpp / 2
    return have if (have >= half - 2 * mpp and abs(w - h) <= 2) else None


def fetch_coord(row, rels):
    d = f"{CACHE}/{row['coord']}"
    mp = f"{d}/meta.json"
    half = FETCH_HALF[row["kinds"]]
    old, old_half = {}, 0.0
    if os.path.exists(mp):
        try:
            m0 = json.load(open(mp))
        except ValueError:
            m0 = {}
        if m0.get("version") == META_VERSION and m0.get("fetch_half_m", 0) >= half:
            return "cached"
        old, old_half = {c["file"]: c for c in m0.get("chips", [])}, float(m0.get("fetch_half_m", 0))
    os.makedirs(d, exist_ok=True)
    lon, lat = row["lon"], row["lat"]
    try:
        meta = dict(version=META_VERSION, coord=row["coord"], lat=lat, lon=lon, st=row["st"], kind=row["kinds"],
                    fetch_half_m=half, chips=[], missed=[], nsw_status="outside NSW/ACT")
        if row["st"] in ("NSW", "ACT"):
            best = nsw_best_dates(lon, lat)
            if best is None:
                meta["nsw_status"] = "no best-imagery block"
            else:
                fn = f"{d}/nsw_best.jpg"
                reuse = "nsw_best.jpg" in old and old_half >= half and os.path.exists(fn)
                if reuse:                                    # v1 chip: same service, same native m/px
                    a, cm = np.asarray(Image.open(fn).convert("RGB")), float(old["nsw_best.jpg"]["ground_mpp"])
                else:
                    a, cm = nsw_aerial(lon, lat, half, best[1])
                if is_nodata_checker(a):
                    meta["nsw_status"] = "not served (no-data placeholder)"
                elif a.std() < 2:
                    meta["nsw_status"] = "not served (blank)"
                else:
                    if not reuse:
                        Image.fromarray(a).save(fn, quality=92)
                    meta["nsw_status"] = "ok"
                    meta["chips"].append(dict(file="nsw_best.jpg", source="NSW aerial", date=best[0], block=best[2],
                                              ground_mpp=cm, half_m=cm * a.shape[1] / 2, src_res=best[1],
                                              product="NSW Spatial Services best imagery"))
        cand = wayback_candidates(lon, lat, rels)
        meta["n_candidates"] = int(len(cand))
        if len(cand):
            for sd, g in cand.sort_values(["zoom", "order"], ascending=[False, True]).groupby("src_date", sort=True):
                got = None
                # only a release whose OWN metadata at zoom z gives this date shows this capture at zoom z,
                # so fall back across releases (newest first) and then to coarser zooms within that set
                for z in sorted({int(v) for v in g.zoom}, reverse=True):
                    for c in g[g.zoom == z].itertuples():
                        fn = f"wb_{sd}_{int(c.release)}_z{z}.png"
                        mpp = ground_mpp(z, lat)
                        have = _reusable(f"{d}/{fn}", half, mpp)
                        if have is not None:
                            got = (c, z, fn, mpp, have, 0)
                            break
                        arr, mpp, miss = stitch(int(c.release), z, lon, lat, half)
                        if arr is not None:
                            Image.fromarray(arr).save(f"{d}/{fn}")
                            got = (c, z, fn, mpp, half, miss)
                            break
                    if got:
                        break
                if got is None:
                    meta["missed"].append(dict(date=pd.to_datetime(str(sd)).strftime("%Y-%m-%d"),
                                               releases=sorted({int(v) for v in g.release})))
                    continue
                c, z, fn, mpp, have, miss = got
                meta["chips"].append(dict(file=fn, source="Esri Wayback", date=pd.to_datetime(str(sd)).strftime("%Y-%m-%d"),
                                          release=int(c.release), release_date=c.release_date, zoom=z,
                                          meta_zoom=int(g.zoom.max()), ground_mpp=mpp, half_m=have,
                                          src_res=c.src_res, product=c.product, missing_tiles=int(miss)))
    except FetchError as e:
        return f"ERROR {row['coord']}: {e}"
    except Exception as e:                                # never let one coordinate end the run
        return f"ERROR {row['coord']}: {type(e).__name__}: {e}"
    tmp = f"{mp}.tmp"
    json.dump(meta, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, mp)
    return f"{len(meta['chips'])} chips" + (f", {len(meta['missed'])} missed" if meta["missed"] else "")


def cmd_fetch(a):
    t = load_samples()
    if a.ids:
        t = t[t.sample_id.isin(a.ids.split(","))]
    c = coords_table(t)
    if a.limit:
        c = c.head(a.limit)
    rels = _rels()
    print(f"{len(t)} samples, {len(c)} coordinates ({(c.kinds == 'per-tree').sum()} per-tree, "
          f"{(c.kinds == 'site-level').sum()} site-level); {len(rels)} Wayback releases", flush=True)
    t0, done, errors = time.time(), 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(lambda r: fetch_coord(r, rels), c.to_dict("records")):
            done += 1
            if res.startswith("ERROR"):
                errors.append(res)
                print(res, flush=True)
            if done % 25 == 0:
                print(f"{done}/{len(c)} coordinates, {(time.time()-t0)/60:.1f} min (last: {res})", flush=True)
    print(f"fetch done: {len(c)} coordinates in {(time.time()-t0)/60:.1f} min; {len(errors)} errors "
          f"(not cached — re-run fetch to retry)", flush=True)


# ------------------------------------------------------------------ roads
def cmd_roads(a):
    import geopandas as gpd
    t = load_samples()
    c = coords_table(t)
    pts = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c.lon, c.lat), crs=4326).to_crs(3577)
    rows = []
    # one read per 0.5-degree cell holding samples, with a 0.05-degree margin (>= 4.4 km at these latitudes),
    # so any road within ROAD_CAP_M of a point is inside the read box
    for (cx, cy), g in c.assign(cx=(c.lon // 0.5), cy=(c.lat // 0.5)).groupby(["cx", "cy"]):
        bbox = (cx * 0.5 - 0.05, cy * 0.5 - 0.05, cx * 0.5 + 0.55, cy * 0.5 + 0.55)
        rd = gpd.read_file(a.roads, bbox=bbox)
        rd = rd.to_crs(3577) if len(rd) else rd
        sets = {k: (rd[sel] if len(rd) else rd) for k, sel in
                (("road", rd.highway.isin(PUBLIC_ROADS) if len(rd) else None),
                 ("service", rd.highway.eq("service") if len(rd) else None),
                 ("track", rd.highway.eq("track") if len(rd) else None))}
        for p in pts[pts.coord.isin(g.coord)].itertuples():
            rec = dict(coord=p.coord)
            for k, sub in sets.items():
                dist, cls, name = np.nan, None, None
                if len(sub):
                    dd = sub.distance(p.geometry)
                    i = dd.idxmin()
                    if dd[i] <= ROAD_CAP_M:
                        dist, cls, name = float(dd[i]), sub.at[i, "highway"], sub.at[i, "name"]
                rec[f"{k}_dist_m"], rec[f"{k}_name"] = dist, name
                if k == "road":
                    rec["road_class"] = cls
            rows.append(rec)
    r = pd.DataFrame(rows)
    r["road_flag"] = np.select([r.road_dist_m <= 30, r.road_dist_m <= 75], ["ROAD RESERVE", "NEAR ROAD"], "OFF-ROAD")
    r.loc[(r.road_flag != "ROAD RESERVE") & (r.service_dist_m <= 30), "road_flag"] = "BESIDE SERVICE WAY"
    r.loc[~r.road_flag.isin(["ROAD RESERVE", "BESIDE SERVICE WAY"]) & (r.track_dist_m <= 30), "road_flag"] = "BESIDE TRACK"
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(f"{OUT}/roads_by_coord.csv", index=False)
    m = t.merge(r, on="coord", how="left")
    print(m.road_flag.value_counts().to_string())
    print(pd.crosstab(m.species_binomial, m.road_flag).to_string())


# ------------------------------------------------------------------ render
def show_crop(arr, mpp):
    h, w = arr.shape[:2]
    hp = SHOW_HALF / mpp
    cx, cy = w / 2, h / 2
    return arr[int(round(cy - hp)):int(round(cy + hp)), int(round(cx - hp)):int(round(cx + hp))]


def panel_stats(a):
    a = a.astype(int)
    mn, mx = a.min(axis=2), a.max(axis=2)
    grey = a.mean(axis=2)
    h, w = mn.shape
    lit = grey >= 40
    neut = ((mx - mn) <= 3) & lit
    blocks = [(slice(i * h // 4, (i + 1) * h // 4), slice(j * w // 4, (j + 1) * w // 4)) for i in range(4) for j in range(4)]
    return dict(bright=float(((mn >= 190) & ((mx - mn) <= 30)).mean()), gsd=float(grey.std()),
                dark5=float(np.percentile(mn, 5)), bw=float(neut.sum() / max(1, lit.sum())),
                blk_bw=[float(neut[b].sum() / max(1, lit[b].sum())) for b in blocks],
                blk_min=[float(np.median(mn[b])) for b in blocks], blk_sd=[float(grey[b].std()) for b in blocks])


def flag_panels(stats, sources):
    """Flags per panel (revised 2026-09-30 after a blind QA of 246 labelled panels — see output/prompt9_long/qa/).
    Relative rules compare a panel with the other COLOUR Wayback captures of the same point (same ground, so
    a veil shows as shadows and blue lifted above that point's usual level); panchromatic panels are never
    used as, or compared with, that reference (their min-RGB is their grey level, which is always 'lifted').
      CLOUD?  opaque: >= 50% bright neutral pixels, or >= 15% with a flat texture (grey SD < 30) — bright
              soil beside dark trees is bright but textured; partial: a 1/16 block whose median min-RGB is
              >= 60 above that block's median over the point's colour captures and whose contrast is < 0.7x
              the block's usual contrast;
      HAZE?   shadows lifted >= 45 above the median of the point's other colour captures (5th pct min-RGB
              >= 60); or flat (grey SD < 14) with shadows lifted >= 15 (5th pct >= 60). Flat ground alone
              (arid plains, uniform canopy) is not flagged. Needs >= 2 other colour captures; the NSW
              aerial and panchromatic captures only get the opaque-cloud test;
      B/W     >= 95% of non-shadow pixels exactly neutral (panchromatic capture);
      SEAM?   some block >= 80% neutral while another <= 10% — part of the window is another capture."""
    colour = [i for i, s in enumerate(sources) if s == "Esri Wayback" and stats[i]["bw"] < 0.95]
    site_min = np.median([stats[i]["blk_min"] for i in colour], axis=0) if len(colour) >= 3 else None
    site_sd = np.median([stats[i]["blk_sd"] for i in colour], axis=0) if len(colour) >= 3 else None
    out = []
    for i, s in enumerate(stats):
        f = []
        bw = s["bw"] >= 0.95
        rel = i in colour
        others = [stats[j]["dark5"] for j in colour if j != i]
        lift = s["dark5"] - np.median(others) if (rel and len(others) >= 2) else None
        opaque = (s["bright"] >= 0.5 and s["gsd"] < 30) if bw else (s["bright"] >= 0.5 or (s["bright"] >= 0.15 and s["gsd"] < 30))
        veil = rel and site_min is not None and any(bm - sm >= 60 and bs < 0.7 * ss for bm, sm, bs, ss in
                                                    zip(s["blk_min"], site_min, s["blk_sd"], site_sd))
        haze = lift is not None and s["dark5"] >= 60 and (lift >= 45 or (s["gsd"] < 14 and lift >= 15))
        if opaque or veil:
            f.append("CLOUD?")
        elif haze:
            f.append("HAZE?")
        if bw:
            f.append("B/W")
        elif max(s["blk_bw"]) >= 0.8 and min(s["blk_bw"]) <= 0.1:
            f.append("SEAM?")
        out.append(" ".join(f))
    return out


def _fmt_m(v):
    return f"{v/1000:.1f} km" if v >= 1000 else (f"{v:.1f} m" if v < 10 and v != int(v) else f"{v:.0f} m")


def render_one(job):
    s, meta, road, out_png, overwrite = job
    chips = [c for c in meta["chips"] if c["source"] == "NSW aerial"] + \
            sorted([c for c in meta["chips"] if c["source"] != "NSW aerial"], key=lambda c: c["date"])
    crops = []
    for c in chips:
        arr = np.asarray(Image.open(f"{CACHE}/{meta['coord']}/{c['file']}").convert("RGB"))
        crops.append(show_crop(arr, c["ground_mpp"]))
    stats = [panel_stats(cr) for cr in crops]
    flags = flag_panels(stats, [c["source"] for c in chips])
    recs = [dict(date=c["date"], source=c["source"], mpp=round(c["ground_mpp"], 2), src_res=c.get("src_res"),
                 flag=fl, **{k: round(v, 3) for k, v in st.items() if not isinstance(v, list)})
            for c, st, fl in zip(chips, stats, flags)]
    if os.path.exists(out_png) and not overwrite:
        return recs
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = max(1, len(chips))
    fig, axs = plt.subplots(1, n, figsize=(max(n * 3.3 + 0.2, 13.0), 4.6), squeeze=False)
    for j, (c, crop, flag) in enumerate(zip(chips, crops, flags)):
        ax = axs[0, j]
        ax.imshow(crop, extent=(-SHOW_HALF, SHOW_HALF, -SHOW_HALF, SHOW_HALF), interpolation="bilinear")
        ax.plot(0, 0, "+", color="red", ms=13, mew=2)
        if j == 0:                                               # 50 m scale bar
            ax.plot([-SHOW_HALF + 8, -SHOW_HALF + 58], [-SHOW_HALF + 8] * 2, color="white", lw=3, solid_capstyle="butt")
            ax.text(-SHOW_HALF + 33, -SHOW_HALF + 11, "50 m", color="white", ha="center", va="bottom", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        head = c["date"] or "date n/a"
        if c["source"] == "NSW aerial":
            head = f"NSW aerial {head}"
        sub = f"{c['ground_mpp']:.2f} m/px" + (f" · src {c['src_res']:.2f} m" if c.get("src_res") else "")
        ax.set_title(f"{head}\n{sub}" + (f"\n{flag}" if flag else ""), fontsize=9, color="#a33a1f" if flag else "black")
        if flag:
            for sp in ax.spines.values():
                sp.set_edgecolor("#a33a1f"); sp.set_linewidth(2)
    if not chips:
        axs[0, 0].axis("off"); axs[0, 0].text(0.5, 0.5, "no imagery at the recorded point", ha="center")
    no_wb = not [c for c in chips if c["source"] == "Esri Wayback"]
    suspect = no_wb and (road is None or np.isnan(road.get("road_dist_m", np.nan)))
    if road is None:
        rd = "road: n/a"
    elif np.isnan(road["road_dist_m"]):
        rd = f"road: {road['road_flag']} (no public road within {_fmt_m(ROAD_CAP_M)})"
    else:
        near = (f"{_fmt_m(road['road_dist_m'])} to {road['road_class']}"
                + (f" '{road['road_name']}'" if isinstance(road.get("road_name"), str) else ""))
        if s["gps_precision_m"] >= 55:
            rd = f"road: not assessable at this GPS precision (recorded point is {near})"
        else:
            rd = f"road: {road['road_flag']} ({near}"
            if road["road_flag"] == "BESIDE SERVICE WAY":
                rd += f"; {_fmt_m(road['service_dist_m'])} to a service way"
            if road["road_flag"] == "BESIDE TRACK":
                rd += f"; {_fmt_m(road['track_dist_m'])} to a track"
            rd += ")" + (f" at a site point shared by {int(s['n_trees_at_coord'])} trees" if s["n_trees_at_coord"] > 1 else "")
    prec = f"GPS recorded to ±{_fmt_m(s['gps_precision_m'])}"
    if s["gps_kind"] == "per-tree":
        gps = f"{prec}, per-tree"
    else:
        gps = f"{prec}, site-level" + (f", {int(s['n_trees_at_coord'])} trees share this coordinate" if s["n_trees_at_coord"] > 1 else "")
    if s["replicate_of"]:
        gps += f"; replicate sequencing of {s['replicate_of']}"
    elif s["also_sequenced_as"]:
        gps += f"; also sequenced as {s['also_sequenced_as'].replace(';', ', ')}"
    loc = str(s.get("location") or "")[:60]
    lines = [f"{s['sample_id']}  ·  {s['species_binomial']}  ·  {s['st']}  ·  {s['lat']:.5f}, {s['lon']:.5f}" + (f"  ·  {loc}" if loc and loc != "nan" else ""),
             ("COORDINATE SUSPECT: no imagery and no public road within 4 km of the recorded point  ·  " if suspect else "") + f"{gps}  ·  {rd}",
             "150 × 150 m, north up, red + = sample GPS; road distances from OSM centrelines (±5-10 m)"
             + (f"  ·  NSW aerial: {meta['nsw_status']}" if meta.get("nsw_status") not in ("ok", "outside NSW/ACT") else "")
             + (f"  ·  captures listed by Esri but not fetchable: {', '.join(m['date'] for m in meta['missed'])}" if meta.get("missed") else "")]
    fig.suptitle("\n".join(lines), x=0.005, ha="left", fontsize=11, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return recs


def cmd_render(a):
    from multiprocessing import Pool
    t = load_samples()
    if a.ids:
        t = t[t.sample_id.isin(a.ids.split(","))]
    ok = {}
    for c in t.coord.unique():
        mp = f"{CACHE}/{c}/meta.json"
        if os.path.exists(mp):
            m = json.load(open(mp))
            if m.get("version") == META_VERSION:
                ok[c] = m
    skipped = t[~t.coord.isin(ok)]
    t = t[t.coord.isin(ok)]
    if a.limit:
        t = t.head(a.limit)
    if len(skipped):
        print(f"WARNING: {len(skipped)} samples at {skipped.coord.nunique()} coordinates have no complete v{META_VERSION} "
              f"fetch and are NOT rendered (re-run fetch)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    roads = pd.read_csv(f"{OUT}/roads_by_coord.csv").set_index("coord") if os.path.exists(f"{OUT}/roads_by_coord.csv") else None
    jobs, rows = [], []
    for s in t.to_dict("records"):
        road = roads.loc[s["coord"]].to_dict() if roads is not None and s["coord"] in roads.index else None
        png = f"{OUT}/chips/{s['species_file']}/{s['id_file']}_{s['species_file']}.png"
        jobs.append((s, ok[s["coord"]], road, png, a.overwrite))
    print(f"rendering {len(jobs)} samples", flush=True)
    with Pool(a.procs) as p:
        res = p.map(render_one, jobs, chunksize=4)
    for (s, meta, road, png, _), recs in zip(jobs, res):
        wb = [r for r in recs if r["source"] == "Esri Wayback"]
        road = road or {}
        rows.append(dict(sample_id=s["sample_id"], species=s["species_binomial"], state=s["st"], lat=s["lat"], lon=s["lon"],
                         gps_precision_m=s["gps_precision_m"], gps_kind=s["gps_kind"], n_at_coord=s["n_at_coord"],
                         n_trees_at_coord=s["n_trees_at_coord"], replicate_of=s["replicate_of"],
                         also_sequenced_as=s["also_sequenced_as"], location=s.get("location"), collectors=s.get("collectors"),
                         road_assessable=bool(s["gps_precision_m"] < 55),
                         coord_suspect=bool(not wb and (not road or pd.isna(road.get("road_dist_m")))),
                         road_flag=road.get("road_flag"), road_dist_m=road.get("road_dist_m"), road_class=road.get("road_class"),
                         road_name=road.get("road_name"), service_dist_m=road.get("service_dist_m"),
                         track_dist_m=road.get("track_dist_m"), nsw_status=meta.get("nsw_status"),
                         nsw_aerial_date=next((r["date"] for r in recs if r["source"] == "NSW aerial"), None),
                         n_wayback=len(wb), wayback_dates=";".join(r["date"] for r in wb),
                         first_wayback=wb[0]["date"] if wb else None, last_wayback=wb[-1]["date"] if wb else None,
                         n_src_sub1m=sum((r["src_res"] or 9) < 1.0 for r in wb),
                         n_display_le_0p5m=sum(r["mpp"] <= 0.55 for r in wb),
                         n_missed=len(meta.get("missed", [])), missed_dates=";".join(m["date"] for m in meta.get("missed", [])),
                         n_cloud=sum("CLOUD?" in r["flag"] for r in recs), n_haze=sum("HAZE?" in r["flag"] for r in recs),
                         n_seam=sum("SEAM?" in r["flag"] for r in recs), n_bw=sum("B/W" in r["flag"] for r in recs),
                         n_clean_wayback=sum(not r["flag"] for r in wb),
                         flags=";".join(f"{r['date']}:{r['flag']}" for r in recs if r["flag"]), png=png))
    pd.DataFrame(rows).to_csv(f"{OUT}/index.csv", index=False)
    print(f"wrote {len(rows)} PNGs + {OUT}/index.csv", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "roads", "render"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--ids", default="", help="comma-separated sample IDs (smoke tests)")
    ap.add_argument("--roads", default=f"{WORK}/osm/roads.gpkg")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "roads": cmd_roads, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
