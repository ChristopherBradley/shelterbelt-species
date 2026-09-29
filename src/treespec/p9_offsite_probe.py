"""prompt9 feasibility — what dated high-resolution imagery and repeat LiDAR exist at the sequenced
trees OUTSIDE the ACT?

For a stratified random sample of distinct sample coordinates (by state), queries:
  1. Esri World Imagery Wayback — walks the tilemap from the newest release backwards at zoom 18
     (and reads the zoom-19/18/17 metadata layers) to list DISTINCT satellite captures with their
     acquisition date (SRC_DATE), source resolution and product. Method and endpoints as in
     skills/knowledge/ESRI_WAYBACK_IMAGERY.md.
  2. ELVIS (Geoscience Australia elevation portal) — the same `downloadables` API the web app calls,
     for a ~200 m box around the point: every point-cloud survey available, parsed to survey name and
     year-month, per source (NSW/VIC/QLD/SA/GA ...).

Inputs: output/prompt8_prep/tables/genomic_target_wild_samples.csv (target species, Kowen excluded,
state assigned from GADM 4.1 level 1).
Outputs: output/prompt9_feasibility/tables/probe_wayback.csv, probe_elvis.csv, probe_sites.csv

Usage: python -m treespec.p9_offsite_probe [--per-state NSW=45,VIC=15,QLD=8,SA=6,ACT=2] [--seed 0]
Network: login node only.
"""
import argparse, json, math, os, re, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

OUT = "output/prompt9_feasibility/tables"
WB_CONFIG = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
WB_TILEMAP = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tilemap/{r}/{z}/{y}/{x}"
ELVIS = "https://api.elevation.fsdf.org.au/elevation/downloadables"
ELVIS_HDR = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36",
             "Origin": "https://elevation.fsdf.org.au", "Referer": "https://elevation.fsdf.org.au/",
             "Accept": "application/json, text/plain, */*"}
STATE_CODE = {"NewSouthWales": "NSW", "Victoria": "VIC", "Queensland": "QLD", "SouthAustralia": "SA",
              "AustralianCapitalTerritory": "ACT", "WesternAustralia": "WA", "NorthernTerritory": "NT"}
S = requests.Session()
# Wayback returns 403 to the python-requests default user agent; any browser-like agent works
S.headers.update({"User-Agent": ELVIS_HDR["User-Agent"]})


def get(url, **kw):
    for k in range(4):
        try:
            r = S.get(url, timeout=60, **kw)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(1.5 * (k + 1))
    return None


def tile_xy(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def merc(lon, lat):
    x = lon * 20037508.34 / 180
    y = math.log(math.tan((90 + lat) * math.pi / 360)) / (math.pi / 180) * 20037508.34 / 180
    return x, y


def wayback(site, rels):
    """Distinct captures at a point: walk the zoom-18 tilemap from the newest release backwards."""
    lon, lat = site["lon"], site["lat"]
    order = [r for r, _ in rels]                       # newest first
    pos = {r: i for i, r in enumerate(order)}
    seen, i = [], 0
    # rural Australia is served at zoom 18 in recent releases but only zoom 17 in older ones, so walk
    # zoom 18 first and continue at zoom 17 from wherever the zoom-18 history runs out
    for z in (18, 17):
        x, y = tile_xy(lon, lat, z)
        while i < len(order):
            r = get(WB_TILEMAP.format(r=order[i], z=z, y=y, x=x))
            if r is None:
                break
            j = r.json()
            if not j.get("data") or j["data"][0] == 0:
                break
            src = j.get("select", [order[i]])[0]
            if src not in pos:
                break
            if src not in seen:
                seen.append(src)
            i = pos[src] + 1                             # continue from the release before the source
    mx, my = merc(lon, lat)
    rows = []
    meta = dict(rels)
    for rel in seen:
        info = meta[rel]
        rec = dict(site=site["site"], release=rel, release_date=info["date"], src_date=None, src_res=None, product=None, layer=None)
        for layer in (4, 5, 6, 7):                       # 30 cm (z19), 60 cm (z18), 1.2 m (z17), 2.4 m (z16)
            q = get(f"{info['metadataLayerUrl']}/{layer}/query", params=dict(
                geometry=f"{mx},{my}", geometryType="esriGeometryPoint", inSR=3857,
                outFields="SRC_DATE,SRC_RES,SRC_DESC,NICE_NAME", returnGeometry="false", f="json"))
            feats = (q.json().get("features") if q is not None else None) or []
            if feats:
                a = feats[0]["attributes"]
                rec.update(src_date=a.get("SRC_DATE"), src_res=a.get("SRC_RES"),
                           product=a.get("NICE_NAME") or a.get("SRC_DESC"), layer=layer)
                break
        rows.append(rec)
    return rows


def elvis(site, half=0.001):
    lon, lat = site["lon"], site["lat"]
    w = (f"POLYGON(({lon-half} {lat-half},{lon+half} {lat-half},{lon+half} {lat+half},"
         f"{lon-half} {lat+half},{lon-half} {lat-half}))")
    # the API returns 500 on "+"-encoded spaces (requests' default); send %20 instead
    r = get(ELVIS + "?polygon=" + urllib.parse.quote(w, safe=""), headers=ELVIS_HDR)
    rows = []
    if r is None:
        return [dict(site=site["site"], source="ERROR", category=None, survey=None, ym=None, n_files=0)]
    for src in r.json().get("available_data", []):
        for cat, sub in (src.get("downloadables") or {}).items():
            for res, items in sub.items():
                surveys = {}
                for it in items:
                    name = it.get("file_name", "")
                    sv = re.split(r"[-_]", name)[0]
                    surveys[sv] = surveys.get(sv, 0) + 1
                for sv, n in surveys.items():
                    m = re.search(r"((?:19|20)\d{2})(\d{2})?", sv) or re.search(r"((?:19|20)\d{2})(\d{2})?", str(res))
                    ym = (m.group(1) + ("-" + m.group(2) if m.group(2) else "")) if m else None
                    rows.append(dict(site=site["site"], source=src.get("source"), category=f"{cat} | {res}",
                                     survey=sv, ym=ym, n_files=n))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-state", default="NSW=45,VIC=15,QLD=8,SA=6,ACT=2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t = pd.read_csv("output/prompt8_prep/tables/genomic_target_wild_samples.csv")
    t["st"] = t.state.map(STATE_CODE)
    t["key"] = t.lat.round(5).astype(str) + "_" + t.lon.round(5).astype(str)
    sites = t.groupby("key").agg(lat=("lat", "first"), lon=("lon", "first"), st=("st", "first"),
                                 species=("species_binomial", lambda s: ";".join(sorted(set(s)))),
                                 n_samples=("key", "size"), dec=("dec", "max")).reset_index()
    quota = dict(kv.split("=") for kv in a.per_state.split(","))
    rng = np.random.default_rng(a.seed)
    pick = []
    for st, n in quota.items():
        pool = sites[sites.st == st]
        pick.append(pool.iloc[rng.choice(len(pool), min(int(n), len(pool)), replace=False)])
    P = pd.concat(pick).reset_index(drop=True)
    P["site"] = P.st + "_" + P.index.astype(str)
    P.to_csv(f"{OUT}/probe_sites.csv", index=False)
    cfg = get(WB_CONFIG).json()
    rels = sorted(((int(k), dict(date=re.search(r"(\d{4}-\d{2}-\d{2})", v["itemTitle"]).group(1),
                                 metadataLayerUrl=v["metadataLayerUrl"])) for k, v in cfg.items()),
                  key=lambda kv: kv[1]["date"], reverse=True)
    print(f"{len(P)} sites; {len(rels)} Wayback releases ({rels[-1][1]['date']} .. {rels[0][1]['date']})", flush=True)
    recs = P.to_dict("records")
    with ThreadPoolExecutor(a.workers) as ex:
        wb = [r for rows in ex.map(lambda s: wayback(s, rels), recs) for r in rows]
    pd.DataFrame(wb).to_csv(f"{OUT}/probe_wayback.csv", index=False)
    print(f"wayback done: {len(wb)} capture rows", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        el = [r for rows in ex.map(elvis, recs) for r in rows]
    pd.DataFrame(el).to_csv(f"{OUT}/probe_elvis.csv", index=False)
    print(f"elvis done: {len(el)} survey rows", flush=True)




# --------------------------------------------------------------------------------------------------
# NSW HAPE historical orthomosaics (Spatial Services, 1943-2013): which years cover each NSW site.
HAPE_YEARS = [1943, 1947, 1951, 1954, 1955, 1965, 1966, 1969, 1971, 1974, 1976, 1978, 1979, 1980, 1982,
              1983, 1984, 1986, 1987, 1989, 1991, 1993, 1994, 1996, 1998, 2001, 2005, 2006, 2013]
HAPE_TILE = "https://portal.spatial.nsw.gov.au/tileservices/Hosted/HistoricalImagery{yr}/MapServer/tile/{z}/{y}/{x}"


def hape(site):
    """Finest zoom (19/18/17/16) at which each HAPE year has a real tile over the site, else absent."""
    rows = []
    for yr in HAPE_YEARS:
        best = None
        for z in (19, 18, 17, 16):
            x, y = tile_xy(site["lon"], site["lat"], z)
            r = None
            for k in range(3):
                try:
                    r = S.get(HAPE_TILE.format(yr=yr, z=z, y=y, x=x), timeout=60)
                    break
                except requests.RequestException:
                    time.sleep(1.5 * (k + 1))
            if r is not None and r.status_code == 200 and len(r.content) > 1500 and r.headers.get("content-type", "").startswith("image"):
                best = z
                break
        rows.append(dict(site=site["site"], year=yr, finest_zoom=best))
    return rows


def main_hape():
    P = pd.read_csv(f"{OUT}/probe_sites.csv")
    P = P[P.st.isin(["NSW", "ACT"])]
    with ThreadPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(hape, P.to_dict("records")) for r in rs]
    pd.DataFrame(rows).to_csv(f"{OUT}/probe_hape.csv", index=False)
    print(f"hape done: {len(P)} sites x {len(HAPE_YEARS)} years", flush=True)


if __name__ == "__main__":
    import sys
    main_hape() if "--hape" in sys.argv else main()
