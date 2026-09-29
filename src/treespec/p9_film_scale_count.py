"""Scale-up count for the NSW film-frame baseline (prompt9 film pilot, report stage).

For every NSW genome-sample coordinate (per-tree samples, plus the distinct coordinates of site-level samples),
count the 1985-2000 historical film frames that contain it, using the SAME rule as the pilot frame selection
(p9_film_inputs.choose_frame): the tree must lie within MAX_REL_OFFSET (0.75) of the nominal half-side
(0.23 m x scale / 2) of the frame centre, so it stays inside the frame for any heading. For each coordinate it
reports flights available, latest year, finest scale, and whether the chosen frame (latest flight at <= 1:50,000,
nearest centre) and the best 1:25,000-or-finer frame are actually stored (thumbnail-bucket listing, as in
p9_film_route.resolve_all). Storage is estimated from the number of distinct frames needed.

    python -m treespec.p9_film_scale_count index     # page the whole 1985-2000 index once (~52 requests, cached)
    python -m treespec.p9_film_scale_count count     # coverage per coordinate + resolve chosen frames
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod

from treespec import p9_film_route as FR

WORK = Path("/scratch/xe2/jb5097/tree-species-full-nora/p9_film")
IDX_CACHE = WORK / "cache_scale" / "index_1985_2000.csv"
SAMPLES = "output/prompt9_feasibility/tables/focus_samples_precision.csv"
OUT = Path("output/prompt9_film_pilot/tables")
Y0, Y1 = 1985, 2000
FILM_FORMAT_M = 0.23
MAX_REL_OFFSET = 0.75
MAX_SCALE = 50_000
FIELDS = "OBJECTID,film,run,frame,year,date,scale,image_name,point_x,point_y,autogenera"
GEOD = Geod(ellps="WGS84")


def _scale_den(s):
    try:
        return float(str(s).split(":")[-1].replace(",", "").strip())
    except ValueError:
        return np.nan


def index():
    if IDX_CACHE.exists():
        return pd.read_csv(IDX_CACHE, dtype=str)
    where = f"year >= DATE '{Y0}-01-01' AND year < DATE '{Y1 + 1}-01-01'"
    total = FR._index({"where": where, "returnCountOnly": "true"})["count"]
    print("index records 1985-2000:", total, flush=True)
    rows, off = [], 0
    while off < total:
        d = FR._index({"where": where, "outFields": FIELDS, "orderByFields": "OBJECTID",
                       "resultOffset": str(off), "resultRecordCount": "2000"})
        feats = [f["attributes"] for f in d.get("features", [])]
        if not feats:
            break
        rows += feats
        off += len(feats)
        print(f"  {off}/{total}", flush=True)
        time.sleep(0.5)
    df = pd.DataFrame(rows)
    IDX_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(IDX_CACHE, index=False)
    return df.astype(str)


def coords():
    s = pd.read_csv(SAMPLES)
    s = s[s.state == "NewSouthWales"].copy()
    s["per_tree"] = s.per_tree.astype(bool)
    pt = s[s.per_tree].groupby(["lat", "lon"]).agg(n_samples=("fastq_sample_name", "size"),
                                                   species=("species_binomial", "first")).reset_index()
    pt["kind"] = "per-tree"
    st = s[~s.per_tree].copy()
    st["lat"], st["lon"] = st.lat.round(5), st.lon.round(5)
    st = st.groupby(["lat", "lon"]).agg(n_samples=("fastq_sample_name", "size"),
                                        species=("species_binomial", "first")).reset_index()
    st["kind"] = "site-level"
    return pd.concat([pt, st], ignore_index=True)


def count():
    idx = index()
    for c in ("film", "run", "frame", "image_name", "scale"):
        idx[c] = idx[c].astype(str).str.strip()
    idx["cx"] = pd.to_numeric(idx.point_x, errors="coerce")
    idx["cy"] = pd.to_numeric(idx.point_y, errors="coerce")
    idx["scale_den"] = idx.scale.map(_scale_den)
    idx["flight_date"] = pd.to_datetime(idx.year.astype(float), unit="ms") + pd.Timedelta(hours=10)
    idx["yr"] = idx.flight_date.dt.year
    idx = idx.dropna(subset=["cx", "cy", "scale_den"]).reset_index(drop=True)
    idx["half_m"] = FILM_FORMAT_M * idx.scale_den / 2
    print("usable index records:", len(idx), flush=True)
    cx, cy, half = idx.cx.values, idx.cy.values, idx.half_m.values
    C = coords()
    out, need = [], []
    for r in C.itertuples():
        # cheap prefilter in degrees, then exact geodesic distance
        m = (np.abs(cx - r.lon) < 0.35) & (np.abs(cy - r.lat) < 0.3)
        sub = idx[m]
        if len(sub):
            _, _, dist = GEOD.inv(sub.cx.values, sub.cy.values, np.full(len(sub), r.lon), np.full(len(sub), r.lat))
            sub = sub.assign(rel=dist / sub.half_m.values)
            sub = sub[sub.rel <= MAX_REL_OFFSET]
        rec = {"lat": r.lat, "lon": r.lon, "kind": r.kind, "n_samples": r.n_samples, "species": r.species,
               "n_frames": len(sub), "n_flights": sub.groupby(["film", "flight_date"]).ngroups if len(sub) else 0}
        if len(sub):
            rec["years"] = ";".join(str(y) for y in sorted(sub.yr.unique()))
            rec["latest_year"] = int(sub.yr.max())
            rec["finest_scale"] = int(sub.scale_den.min())
            rec["has_1996_2000"] = bool((sub.yr >= 1996).any())
            rec["has_le25k"] = bool((sub.scale_den <= 25_000).any())
            rec["has_le25k_1990_2000"] = bool(((sub.scale_den <= 25_000) & (sub.yr >= 1990)).any())
            el = sub[sub.scale_den <= MAX_SCALE]
            if len(el):
                last = el.flight_date.max()
                pk = el[el.flight_date == last].sort_values("rel").iloc[0]
                rec |= {"pick_film": pk.film, "pick_image": pk.image_name, "pick_year": int(pk.yr),
                        "pick_scale": int(pk.scale_den)}
                need.append(("pick", len(out), pk.film, pk.image_name))
            fine = sub[sub.scale_den <= 25_000]
            if len(fine):
                last = fine.flight_date.max()
                pk = fine[fine.flight_date == last].sort_values("rel").iloc[0]
                rec |= {"fine_film": pk.film, "fine_image": pk.image_name, "fine_year": int(pk.yr),
                        "fine_scale": int(pk.scale_den)}
                need.append(("fine", len(out), pk.film, pk.image_name))
            # every frame in every flight (for a full 1985-2000 series): one nearest frame per flight
            per_flight = sub.sort_values("rel").drop_duplicates(["film", "flight_date"])
            rec["all_flight_frames"] = ";".join(per_flight.film + "|" + per_flight.image_name)
        out.append(rec)
    df = pd.DataFrame(out)
    # resolve chosen frames against the store (thumbnail-bucket listing; cached per folder; polite, sequential)
    films = sorted({f for _, _, f, _ in need})
    print(f"resolving {len(need)} chosen frames across {len(films)} films", flush=True)
    for k, f in enumerate(films):
        for fo in FR.candidate_folders(f):
            FR.stored_names(fo)
        if k % 50 == 0:
            print(f"  folders listed for {k}/{len(films)} films", flush=True)
    for tag, i, f, name in need:
        hits = FR.resolve_all({"film": f, "image_name": name})
        df.loc[i, f"{tag}_stored"] = bool(hits)
    df.to_csv(OUT / "scale_coverage.csv", index=False)
    summarise(df)


def summarise(df):
    res = {}
    for kind, g in [("per-tree", df[df.kind == "per-tree"]), ("site-level", df[df.kind == "site-level"]),
                    ("all", df)]:
        n = len(g)
        d = {"n_coords": n, "n_samples": int(g.n_samples.sum()),
             "any_frame_1985_2000": int((g.n_frames > 0).sum()),
             "flights_median": float(g.n_flights.median()),
             "has_1996_2000": int(g.has_1996_2000.fillna(False).sum()),
             "has_le25k": int(g.has_le25k.fillna(False).sum()),
             "has_le25k_1990_2000": int(g.has_le25k_1990_2000.fillna(False).sum()),
             "pick_exists": int(g.pick_image.notna().sum()),
             "pick_stored": int(g.get("pick_stored", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
             "fine_exists": int(g.fine_image.notna().sum()),
             "fine_stored": int(g.get("fine_stored", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
             "pick_year_counts": g.pick_year.dropna().astype(int).value_counts().sort_index().to_dict(),
             "pick_scale_counts": g.pick_scale.dropna().astype(int).value_counts().sort_index().to_dict(),
             "distinct_pick_frames": int(g.dropna(subset=["pick_image"])[["pick_film", "pick_image"]]
                                         .drop_duplicates().shape[0]),
             "distinct_fine_frames": int(g.dropna(subset=["fine_image"])[["fine_film", "fine_image"]]
                                         .drop_duplicates().shape[0])}
        allf = set()
        for s in g.all_flight_frames.dropna():
            allf |= set(s.split(";"))
        d["distinct_frames_all_flights"] = len(allf)
        res[kind] = {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in d.items()}
    (OUT / "scale_coverage_summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def stored():
    """Second pass: resolve the nearest frame of EVERY 1985-2000 flight at each coordinate against the store, so a
    coordinate whose latest frame is missing can fall back to another flight (as a production run would)."""
    df = pd.read_csv(OUT / "scale_coverage.csv", dtype={"pick_film": str, "fine_film": str})
    idx = index()
    idx["image_name"] = idx.image_name.astype(str).str.strip()
    idx["film"] = idx.film.astype(str).str.strip()
    meta = idx.drop_duplicates(["film", "image_name"]).set_index(["film", "image_name"])
    meta_scale = meta.scale.map(_scale_den)
    meta_yr = (pd.to_datetime(meta.year.astype(float), unit="ms") + pd.Timedelta(hours=10)).dt.year
    pairs = sorted({tuple(p.split("|", 1)) for s in df.all_flight_frames.dropna() for p in s.split(";")})
    films = sorted({f for f, _ in pairs})
    print(f"resolving {len(pairs)} frames across {len(films)} films", flush=True)
    for k, f in enumerate(films):
        for fo in FR.candidate_folders(f):
            FR.stored_names(fo)
        if k % 100 == 0:
            print(f"  {k}/{len(films)}", flush=True)
    ok = {p: bool(FR.resolve_all({"film": p[0], "image_name": p[1]})) for p in pairs}
    cols = {"n_flights_stored": [], "latest_stored_year": [], "finest_stored_scale": [], "stored_le25k": [],
            "stored_1996_2000": [], "stored_le50k": []}
    for s in df.all_flight_frames:
        st = [tuple(p.split("|", 1)) for p in (s.split(";") if isinstance(s, str) else []) if ok.get(tuple(p.split("|", 1)))]
        sc = [meta_scale.get(p, np.nan) for p in st]
        yr = [meta_yr.get(p, np.nan) for p in st]
        cols["n_flights_stored"].append(len(st))
        cols["latest_stored_year"].append(max(yr) if yr else np.nan)
        cols["finest_stored_scale"].append(min(sc) if sc else np.nan)
        cols["stored_le25k"].append(any(v <= 25_000 for v in sc))
        cols["stored_le50k"].append(any(v <= 50_000 for v in sc))
        cols["stored_1996_2000"].append(any(v >= 1996 for v in yr))
    for k, v in cols.items():
        df[k] = v
    df.to_csv(OUT / "scale_coverage.csv", index=False)
    res = {}
    for kind in ("per-tree", "site-level"):
        g = df[df.kind == kind]
        res[kind] = {"n_coords": len(g), "any_stored": int((g.n_flights_stored > 0).sum()),
                     "stored_le50k": int(g.stored_le50k.sum()), "stored_le25k": int(g.stored_le25k.sum()),
                     "stored_1996_2000": int(g.stored_1996_2000.sum()),
                     "n_flights_stored_median": float(g.n_flights_stored.median()),
                     "frames_index_nearest_per_flight": int(sum(len(str(s).split(";")) for s in g.all_flight_frames.dropna())),
                     }
    res["frames_resolved"] = {"n": len(ok), "stored": int(sum(ok.values()))}
    summ = json.loads((OUT / "scale_coverage_summary.json").read_text())
    summ["stored_pass"] = res
    (OUT / "scale_coverage_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"index": index, "count": count, "stored": stored}[sys.argv[1]]()
