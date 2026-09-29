"""NSW historical aerial film frames: index query + download route (prompt9 film pilot).

Route (found 2026-09-29 by reading the popup config of the Historical Imagery Viewer's
web map, portal item 048905b3b08f4e189cb5b18e0b34d47c, layer Historical_Image_Index_view):

  full-resolution scan : https://portal.spatial.nsw.gov.au/download/historic/{film}/{image_name}.jp2.jpeg
                         (CloudFront -> S3; greyscale/RGB baseline JPEG, ~6600 x 6600 px, 600 dpi tag, 7-12 MB)
  thumbnail (~375 px)  : https://spatial-portal-historic-imagery-thumbs.s3-ap-southeast-2.amazonaws.com/{film}_thumb/{image_name}.jp2.jpeg

Frames are NOT georeferenced: the index gives only the footprint polygon and the nominal
frame centre (point_x/point_y, GDA lon/lat as strings) plus scale and a (usually blank)
rotation. Licence CC-BY (field `licence`).

Usage:
  python -m treespec.p9_film_route --check 60     # HEAD-test a random sample of 1985-2000 records
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/128.0 Safari/537.36")
INDEX_URL = ("https://portal.spatial.nsw.gov.au/agolproxy/Yb2UeNWvQYEwyYDl/arcgis/rest/services/"
             "Historical_Image_Index_view/FeatureServer/0/query")
FRAME_TMPL = "https://portal.spatial.nsw.gov.au/download/historic/{film}/{image_name}.jp2.jpeg"
THUMB_TMPL = ("https://spatial-portal-historic-imagery-thumbs.s3-ap-southeast-2.amazonaws.com/"
              "{film}_thumb/{image_name}.jp2.jpeg")
OUT_TAB = Path("output/prompt9_film_pilot/tables")

_S = requests.Session()
_S.headers["User-Agent"] = UA


def _clean(v) -> str:
    return str(v).strip() if v is not None else ""


def frame_url(rec: dict) -> str:
    return FRAME_TMPL.format(film=_clean(rec["film"]), image_name=_clean(rec["image_name"]))


def thumb_url(rec: dict) -> str:
    return THUMB_TMPL.format(film=_clean(rec["film"]), image_name=_clean(rec["image_name"]))


def _index(params: dict) -> dict:
    p = {"f": "json", "returnGeometry": "false", "outFields": "*"}
    p.update(params)
    for attempt in range(4):
        try:
            r = _S.get(INDEX_URL, params=p, timeout=60)
            r.raise_for_status()
            d = r.json()
            if "error" in d:
                raise RuntimeError(d["error"])
            return d
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return {}


def _to_df(d: dict) -> pd.DataFrame:
    df = pd.DataFrame([f["attributes"] for f in d.get("features", [])])
    if len(df) and "year" in df:
        df["year_dt"] = pd.to_datetime(df["year"], unit="ms", errors="coerce")
    return df


def frames_at(lon: float, lat: float, y0: int = 1985, y1: int = 2000) -> pd.DataFrame:
    """Index records whose footprint contains (lon, lat), flown in [y0, y1]."""
    d = _index({
        "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "where": f"year >= DATE '{y0}-01-01' AND year < DATE '{y1 + 1}-01-01'",
    })
    return _to_df(d)


def fetch(url: str, out: Path, retries: int = 3) -> tuple[int, int]:
    """Download url to out. Returns (http_status, bytes)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            r = _S.get(url, timeout=180)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                out.write_bytes(r.content)
                return 200, len(r.content)
            if r.status_code in (403, 404):
                return r.status_code, 0
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return -1, 0


THUMB_BUCKET = "https://spatial-portal-historic-imagery-thumbs.s3-ap-southeast-2.amazonaws.com/"
CACHE = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film/cache")
_FOLDERS: list[str] | None = None
_KEYS: dict[str, set[str]] = {}


def _s3_list(prefix: str = "", delimiter: str | None = None) -> tuple[list[str], list[str]]:
    """List the (publicly listable) thumbnail bucket. Returns (keys, common_prefixes)."""
    keys, prefs, tok = [], [], None
    while True:
        p = {"list-type": "2", "max-keys": "1000", "prefix": prefix}
        if delimiter:
            p["delimiter"] = delimiter
        if tok:
            p["continuation-token"] = tok
        r = _S.get(THUMB_BUCKET, params=p, timeout=60)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+)</Key>", r.text)
        prefs += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", r.text)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
        if not m:
            return keys, prefs
        tok = m.group(1)
        time.sleep(0.2)


def folders() -> list[str]:
    """Film folder names in the store (thumb folder minus '_thumb'); e.g. '3718', '4363A', '4363B'."""
    global _FOLDERS
    if _FOLDERS is None:
        f = CACHE / "folders.json"
        if f.exists():
            _FOLDERS = json.loads(f.read_text())
        else:
            _, prefs = _s3_list(delimiter="/")
            _FOLDERS = sorted(p.rstrip("/").removesuffix("_thumb") for p in prefs)
            CACHE.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_FOLDERS))
    return _FOLDERS


def stored_names(folder: str) -> set[str]:
    """image_name stems stored for one film folder (from the thumbnail bucket listing, cached)."""
    if folder not in _KEYS:
        f = CACHE / f"keys_{folder}.json"
        if f.exists():
            _KEYS[folder] = set(json.loads(f.read_text()))
        else:
            keys, _ = _s3_list(prefix=f"{folder}_thumb/")
            names = sorted({k.split("/", 1)[1].removesuffix(".jp2.jpeg") for k in keys if k.endswith(".jp2.jpeg")})
            CACHE.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(names))
            _KEYS[folder] = set(names)
    return _KEYS[folder]


def candidate_folders(film: str) -> list[str]:
    film = _clean(film)
    fs = folders()
    alt = [x for x in fs if x != film and re.fullmatch(re.escape(film) + r"_?[A-Z]", x)]
    return ([film] if film in fs else []) + alt


def resolve_all(rec: dict) -> list[str]:
    """Every stored full-resolution URL matching an index record, across the film's folders
    (e.g. 4363 -> 4363A, 4363B). >1 result means the name is ambiguous (~1% of names in suffixed films)."""
    name = _clean(rec["image_name"])
    return [FRAME_TMPL.format(film=f, image_name=name)
            for f in candidate_folders(rec["film"]) if name in stored_names(f)]


def resolve(rec: dict) -> str | None:
    """Full-resolution URL for an index record, or None when the image is not in the store
    (the index lists some frames, often autogenerated ones, that were never scanned/uploaded).
    Checks the thumbnail-bucket listing first (handles suffixed folders), then HEADs the plain
    template (catches the few frames stored without a thumbnail)."""
    hits = resolve_all(rec)
    if hits:
        return hits[0]
    u = frame_url(rec)
    return u if head(u)[0] == 200 else None


def head(url: str) -> tuple[int, int, str]:
    try:
        r = _S.head(url, timeout=60, allow_redirects=True)
        return r.status_code, int(r.headers.get("content-length", 0) or 0), r.headers.get("content-type", "")
    except requests.RequestException as e:
        return -1, 0, type(e).__name__


def check_sample(n: int, y0: int = 1985, y1: int = 2000, seed: int = 9) -> pd.DataFrame:
    """HEAD-test the frame and thumb URLs for n random index records flown y0..y1 (sequential, polite)."""
    where = f"year >= DATE '{y0}-01-01' AND year < DATE '{y1 + 1}-01-01'"
    total = _index({"where": where, "returnCountOnly": "true"})["count"]
    rng = random.Random(seed)
    rows = []
    for off in sorted(rng.sample(range(total), n)):
        d = _index({"where": where, "orderByFields": "OBJECTID", "resultOffset": off,
                    "resultRecordCount": 1})
        df = _to_df(d)
        if not len(df):
            continue
        rec = df.iloc[0].to_dict()
        fs, fb, ft = head(frame_url(rec))
        ts, tb, _ = head(thumb_url(rec))
        ru = resolve(rec)
        rs = head(ru)[0] if ru and ru != frame_url(rec) else (fs if ru else None)
        rows.append({k: rec.get(k) for k in ("OBJECTID", "film", "run", "frame", "image_name", "raw_image",
                                             "wwwname", "autogenera", "scale", "filmscan", "file_forma")}
                    | {"year": rec["year_dt"].year if pd.notna(rec.get("year_dt")) else None,
                       "frame_url": frame_url(rec), "frame_http": fs, "frame_mb": round(fb / 1e6, 2),
                       "frame_type": ft, "thumb_http": ts, "thumb_kb": round(tb / 1e3, 1),
                       "resolved_url": ru, "resolved_http": rs})
        time.sleep(0.2)
    out = pd.DataFrame(rows)
    out.attrs["total"] = total
    return out


def tree_availability(n: int, y0: int = 1985, y1: int = 2000, seed: int = 9) -> pd.DataFrame:
    """For n random NSW per-tree genome samples: 1985-2000 frames in the index vs frames resolvable to a
    downloadable scan (index + bucket listings only; no image downloads)."""
    s = pd.read_csv("output/prompt9_feasibility/tables/focus_samples_precision.csv")
    s = s[(s.state == "NewSouthWales") & s.per_tree].sample(n, random_state=seed)
    rows = []
    for _, t in s.iterrows():
        fr = frames_at(t.lon, t.lat, y0, y1)
        if len(fr):
            fr["url"] = [(resolve_all(r) or [None])[0] for r in fr.to_dict("records")]
            fr["yr"] = fr.year_dt.dt.year
            ok = fr[fr.url.notna()]
            flights = fr.groupby(["film", "date"]).size()
            ok_flights = ok.groupby(["film", "date"]).size()
            years_ok = sorted(ok.yr.unique().tolist())
            scales_ok = sorted(ok.scale.str.strip().unique().tolist())
        else:
            flights = ok_flights = pd.Series(dtype=int)
            ok = fr
            years_ok, scales_ok = [], []
        rows.append({"fastq_sample_name": t.fastq_sample_name, "species": t.species_binomial,
                     "lat": t.lat, "lon": t.lon, "n_frames_index": len(fr), "n_frames_ok": len(ok),
                     "n_flights_index": len(flights), "n_flights_ok": len(ok_flights),
                     "years_ok": ";".join(map(str, years_ok)), "scales_ok": ";".join(scales_ok)})
        time.sleep(0.2)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=60)
    ap.add_argument("--trees", type=int, default=0)
    ap.add_argument("--y0", type=int, default=1985)
    ap.add_argument("--y1", type=int, default=2000)
    a = ap.parse_args()
    if a.trees:
        tv = tree_availability(a.trees, a.y0, a.y1)
        OUT_TAB.mkdir(parents=True, exist_ok=True)
        tv.to_csv(OUT_TAB / "route_tree_availability.csv", index=False)
        print(tv.drop(columns=["fastq_sample_name"]).to_string())
        print("trees with >=1 downloadable frame:", (tv.n_frames_ok > 0).sum(), "/", len(tv),
              "| frames ok/index:", tv.n_frames_ok.sum(), "/", tv.n_frames_index.sum())
        raise SystemExit
    df = check_sample(a.check, a.y0, a.y1)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_TAB / "route_check_sample.csv", index=False)
    print(f"index records {a.y0}-{a.y1}: {df.attrs['total']}; sampled {len(df)}")
    print("frame HTTP:", df.frame_http.value_counts().to_dict())
    print("thumb HTTP:", df.thumb_http.value_counts().to_dict())
    print("resolved (with suffix-folder fallback) HTTP:", df.resolved_http.value_counts(dropna=False).to_dict())
    print("by autogenera x frame_http:\n", pd.crosstab(df.autogenera, df.frame_http))
    print("by scale x frame_http:\n", pd.crosstab(df.scale, df.frame_http))
    print("frame MB:", df.loc[df.frame_http == 200, "frame_mb"].describe().round(2).to_dict())
    print(df.loc[df.frame_http != 200, ["film", "image_name", "year", "autogenera", "frame_http"]].to_string())
