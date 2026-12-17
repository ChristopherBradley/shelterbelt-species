#!/usr/bin/env python3
"""Monthly cloud-masked Sentinel-2 NBART median composites from the DEA STAC catalogue.

Drop-in replacement for s2_monthly_composites.py, producing identical outputs (same 10 NBART bands
+ nobs, EPSG:3577, 10 m, int16 x10000, nodata -999, same filenames) so the existing s2_m01..m12
features and the trained models still apply.

Why STAC instead of the NCI datacube: measured 2026-09-27, a datacube query for one month over a
756 km2 box took 310 s because `min_gooddata` loads the s2cloudless mask for every candidate scene,
and the subsequent read stalled for 10+ min at 7% cpu. The same STAC search returns in 0.6 s
because it filters on scene metadata server-side. Cloud masking is still applied per pixel here,
using the same `oa_s2cloudless_mask` band, so the composites remain comparable.

NOTE: needs internet, so run on a login node or copyq, NOT on a compute node.

usage: python s2_stac_composites.py BOX YEAR OUTDIR [--months 1,2,3] [--maxcloud 60]
"""
import os, sys, json, time, argparse, warnings
import numpy as np, xarray as xr, pyproj
import pystac_client, odc.stac, dask
if os.environ.get('S2_SYNC'): dask.config.set(scheduler='synchronous')
from odc.geo.xr import write_cog
warnings.filterwarnings("ignore")
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

STAC="https://explorer.dea.ga.gov.au/stac"
PRODUCTS=['ga_s2am_ard_3','ga_s2bm_ard_3','ga_s2cm_ard_3']
BANDS=['nbart_blue','nbart_green','nbart_red','nbart_red_edge_1','nbart_red_edge_2',
       'nbart_red_edge_3','nbart_nir_1','nbart_nir_2','nbart_swir_2','nbart_swir_3']
MASK='oa_s2cloudless_mask'   # DEA: 0 nodata, 1 valid, 2 cloud, 3 cloud shadow

ap=argparse.ArgumentParser(); ap.add_argument('box'); ap.add_argument('year',type=int); ap.add_argument('outdir')
ap.add_argument('--months',default=None,help='comma list, default all 12')
ap.add_argument('--maxcloud',type=float,default=60.0,help='scene-level eo:cloud_cover cap')
ap.add_argument('--json',default=os.environ.get("S2_SUBBOX_JSON",
    "/g/data/xe2/cb8590/shelterbelt_species/data/labels/scaleup_subboxes_small.json"))
a=ap.parse_args(); os.makedirs(a.outdir,exist_ok=True)

d=dict(json.load(open(a.json))['subboxes'])
if a.box not in d: raise SystemExit(f"box {a.box} not in {a.json}")
x0,x1,y0,y1=d[a.box]
tf=pyproj.Transformer.from_crs(3577,4326,always_xy=True)
lo0,la0=tf.transform(x0,y0); lo1,la1=tf.transform(x1,y1)
bbox=[min(lo0,lo1),min(la0,la1),max(lo0,lo1),max(la0,la1)]
log(f"box {a.box} {(x1-x0)/1000:.0f}x{(y1-y0)/1000:.0f} km")

cat=pystac_client.Client.open(STAC)
odc.stac.configure_rio(cloud_defaults=True, aws={'aws_unsigned':True})
months=[int(m) for m in a.months.split(',')] if a.months else list(range(1,13))

for m in months:
    out=os.path.join(a.outdir,f"s2_box{a.box}_{a.year}-{m:02d}.tif")
    if os.path.exists(out): log(f"skip {os.path.basename(out)}"); continue
    tm=time.time()
    e=f"{a.year}-{m+1:02d}-01" if m<12 else f"{a.year+1}-01-01"
    items=list(cat.search(bbox=bbox, collections=PRODUCTS, datetime=f"{a.year}-{m:02d}-01/{e}",
                          filter=f"eo:cloud_cover < {a.maxcloud}").items())
    tq=time.time()-tm
    if not items: log(f"{a.year}-{m:02d}: no scenes [query {tq:.1f}s]"); continue
    ds=odc.stac.load(items, bands=BANDS+[MASK], x=(x0,x1), y=(y0,y1), crs='EPSG:3577',
                     resolution=10, groupby='solar_day', chunks={'x':2048,'y':2048,'time':1})
    clear=ds[MASK]==1                       # same s2cloudless convention as the datacube path
    dsm=ds[BANDS].where(clear)
    med=dsm.to_array('band').median('time',skipna=True)
    nobs=clear.sum('time').astype('int16').expand_dims(band=['nobs'])
    arr=med.where(np.isfinite(med),-999).astype('int16')
    stack=xr.concat([arr,nobs],dim='band').compute()
    stack.attrs['nodata']=-999
    write_cog(stack,out,overwrite=True,nodata=-999)
    log(f"{a.year}-{m:02d}: {ds.sizes['time']} scenes -> {os.path.basename(out)} "
        f"[query {tq:.1f}s, total {time.time()-tm:.0f}s]")
log("DONE")
