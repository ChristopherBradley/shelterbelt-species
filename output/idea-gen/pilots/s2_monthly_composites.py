#!/usr/bin/env python3
"""Monthly cloud-masked Sentinel-2 NBART median composites for a pilot box, from the NCI DEA datacube.

Runs under `module load dea/20231204` on a PBS normal-queue node (needs gdata/ka08 + gdata/v10).
Writes one multi-band COG per month: bands = 10 NBART bands (int16, x10000 reflectance) + nobs (clear obs count).
Restartable: months whose output exists are skipped.

usage: python s2_monthly_composites.py BOX YEAR OUTDIR
BOX is A or B (EPSG:3577 extents below, snapped to the 10 m grid).
"""
import sys, os, time, warnings, contextlib, io
import numpy as np, xarray as xr
import datacube
from dea_tools.datahandling import load_ard
from datacube.utils.cog import write_cog
warnings.filterwarnings("ignore")

SCALEUP_JSON = os.environ.get("S2_SUBBOX_JSON",
    "/g/data/xe2/cb8590/shelterbelt_species/data/labels/scaleup_subboxes.json")

def _scaleup_box(code):
    """Sub-box extents for the 4-tile scale-up live in scaleup_subboxes.json, not in BOXES."""
    import json
    d = json.load(open(SCALEUP_JSON))["subboxes"]
    d = dict(d) if not isinstance(d, dict) else d
    if code not in d:
        raise SystemExit(f"box {code} not in BOXES nor {SCALEUP_JSON}")
    x0, x1, y0, y1 = d[code]
    return (x0, x1, y0, y1)

BOXES = {  # EPSG:3577 (xmin, xmax, ymin, ymax), multiples of 10 m
    "A": (1470060, 1490070, -3938620, -3918610),   # Wee Jasper / Tumut softwood belt + farmland
    "B": (1536280, 1567810, -3940870, -3911430),   # Murrumbateman / Gundaroo / Yass agricultural remnants
    "C00": (1493940, 1536410, -4033870, -3994400),
    "C01": (1493940, 1536410, -3994410, -3954940),
    "C02": (1493940, 1536410, -3954940, -3915470),
    "C03": (1493940, 1536410, -3915480, -3876010),
    "C10": (1536400, 1578880, -4033870, -3994400),
    "C11": (1536400, 1578880, -3994410, -3954940),
    "C12": (1536400, 1578880, -3954940, -3915470),
    "C13": (1536400, 1578880, -3915480, -3876010),
    "C20": (1578870, 1621340, -4033870, -3994400),
    "C21": (1578870, 1621340, -3994410, -3954940),
    "C22": (1578870, 1621340, -3954940, -3915470),
    "C23": (1578870, 1621340, -3915480, -3876010),
}
BANDS = ['nbart_blue', 'nbart_green', 'nbart_red', 'nbart_red_edge_1', 'nbart_red_edge_2',
         'nbart_red_edge_3', 'nbart_nir_1', 'nbart_nir_2', 'nbart_swir_2', 'nbart_swir_3']

def usable_cloud_mask(ds):
    """Skip scenes whose s2cloudless mask file is missing/empty on disk (copied from shelterbelts/sentinel_nci.py)."""
    try:
        m = ds.measurements.get('oa_s2cloudless_mask')
        if m is None or ds.local_path is None:
            return True
        p = os.path.join(os.path.dirname(str(ds.local_path)), m.get('path', ''))
        return os.path.exists(p) and os.path.getsize(p) > 0
    except Exception:
        return True

PERIODS_SEASON = [("DJF", "{y}-01-01", "{y}-03-01"), ("MAM", "{y}-03-01", "{y}-06-01"),
                  ("JJA", "{y}-06-01", "{y}-09-01"), ("SON", "{y}-09-01", "{y}-12-01")]

def _periods(year, season):
    """Seasonal (4) or monthly (12) compositing windows as (label, start, end)."""
    if season:
        return [(lab, s.format(y=year), e.format(y=year)) for lab, s, e in PERIODS_SEASON]
    out = []
    for m in range(1, 13):
        e = f"{year}-{m+1:02d}-01" if m < 12 else f"{year+1}-01-01"
        out.append((f"{m:02d}", f"{year}-{m:02d}-01", e))
    return out

def main():
    box, year, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    season = "--season" in sys.argv
    year_query = "--year-query" in sys.argv
    mingood = 0.0 if "--mingood0" in sys.argv else 0.2
    nworkers = int(os.environ.get("S2_WORKERS", "0"))
    if nworkers > 0:
        # dask_chunks alone gives the single-threaded scheduler: 8 cpus sat at ~110% cpupercent.
        from dask.distributed import Client, LocalCluster
        cl = LocalCluster(n_workers=nworkers, threads_per_worker=2, processes=True,
                          memory_limit=os.environ.get("S2_MEMLIMIT", "3GB"), dashboard_address=None)
        Client(cl); log_c = f"dask LocalCluster {nworkers}x2"
    else:
        log_c = "no dask cluster"
    print(f"box={box} year={year} season={season} year_query={year_query} mingood={mingood} {log_c}", flush=True)
    xmin, xmax, ymin, ymax = BOXES[box] if box in BOXES else _scaleup_box(box)
    os.makedirs(outdir, exist_ok=True)
    dc = datacube.Datacube(app=f"s2_monthly_{box}_{year}")
    # --year-query: one load_ard for the whole year, then split by month.
    # Measured 2026-09-27: a single month's load_ard took 746 s and returned only 3 scenes, so the
    # cost is datacube query + cloud-mask pre-pass latency, not data volume. Paying that once per
    # year instead of once per month is ~12x less overhead for byte-identical monthly composites.
    if year_query:
        want = [(f"{m:02d}", m) for m in range(1, 13)]
        todo = [(lab, m) for lab, m in want
                if not os.path.exists(os.path.join(outdir, f"s2_box{box}_{year}-{lab}.tif"))]
        if not todo:
            print("all months present, nothing to do", flush=True); return
        t0 = time.time()
        print(f"querying whole year {year} in one call ({len(todo)} months to write)...", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            dsy = load_ard(dc=dc, products=['ga_s2am_ard_3', 'ga_s2bm_ard_3', 'ga_s2cm_ard_3'],
                           measurements=BANDS, x=(xmin, xmax), y=(ymin, ymax), crs='EPSG:3577',
                           output_crs='EPSG:3577', resolution=(-10, 10),
                           time=(f"{year}-01-01", f"{year+1}-01-01"),
                           group_by='solar_day', cloud_mask='s2cloudless', min_gooddata=mingood,
                           predicate=usable_cloud_mask, dask_chunks={'time': 1, 'x': 1024, 'y': 1024})
        tq = time.time() - t0
        ny = dsy.sizes.get('time', 0)
        print(f"year query: {ny} scenes in {tq:.0f}s", flush=True)
        if ny == 0:
            print("no scenes for the year", flush=True); return
        mon = dsy['time'].dt.month.values
        for lab, m in todo:
            out = os.path.join(outdir, f"s2_box{box}_{year}-{lab}.tif")
            idx = np.where(mon == m)[0]
            if len(idx) == 0:
                print(f"{year}-{lab}: no scenes", flush=True); continue
            tm = time.time()
            sub = dsy.isel(time=idx)
            med = sub.median('time', skipna=True)
            nobs = sub[BANDS[2]].notnull().sum('time')
            arr = med.to_array('band').astype('float32')
            arr = arr.where(np.isfinite(arr), -999).astype('int16')
            nobs = nobs.astype('int16').expand_dims(band=['nobs'])
            stack = xr.concat([arr, nobs], dim='band').compute()
            stack.attrs['nodata'] = -999
            write_cog(stack, out, overwrite=True, nodata=-999)
            print(f"{year}-{lab}: {len(idx)} scenes -> {out} [{time.time()-tm:.0f}s]", flush=True)
        print("DONE", flush=True); return

    for lab, t_start, t_end in _periods(year, season):
        out = os.path.join(outdir, f"s2_box{box}_{year}-{lab}.tif")
        if os.path.exists(out):
            print(f"skip {out}", flush=True); continue
        t0 = time.time()
        print(f"{year}-{lab}: querying...", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            ds = load_ard(dc=dc, products=['ga_s2am_ard_3', 'ga_s2bm_ard_3', 'ga_s2cm_ard_3'],
                          measurements=BANDS, x=(xmin, xmax), y=(ymin, ymax), crs='EPSG:3577',
                          output_crs='EPSG:3577', resolution=(-10, 10), time=(t_start, t_end),
                          group_by='solar_day', cloud_mask='s2cloudless', min_gooddata=mingood,
                          predicate=usable_cloud_mask, dask_chunks={'time': 1, 'x': 1024, 'y': 1024})
        t_query = time.time() - t0
        nscene = ds.sizes.get('time', 0)
        print(f"{year}-{lab}: load_ard returned {nscene} scenes in {t_query:.0f}s", flush=True)
        if nscene == 0:
            print(f"{year}-{lab}: no scenes", flush=True); continue
        med = ds.median('time', skipna=True)
        nobs = ds[BANDS[2]].notnull().sum('time')
        arr = med.to_array('band').astype('float32')
        arr = arr.where(np.isfinite(arr), -999).astype('int16')
        nobs = nobs.astype('int16').expand_dims(band=['nobs'])
        stack = xr.concat([arr, nobs], dim='band').compute()
        stack.attrs['nodata'] = -999
        write_cog(stack, out, overwrite=True, nodata=-999)
        print(f"{year}-{lab}: {nscene} scenes -> {out} [query {t_query:.0f}s, total {time.time()-t0:.0f}s]", flush=True)
    print("DONE", flush=True)

if __name__ == '__main__':
    main()
