"""Step 6: capture date, satellite and stated accuracy of every crown in every Wayback release used (from Esri's own metadata
polygons, one query per release). Writes labels/esri_captures.parquet. Needs the internet (light: about 16 requests)."""
import sys

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Polygon

import config as C
import grids
from s05_tiles import WB

CFG = 'https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json'


def main():
    s = requests.Session(); s.headers['User-Agent'] = C.UA; cfg = s.get(CFG, timeout=60).json()
    p = grids.load_sample(3857); pts = gpd.GeoDataFrame(p[['row']], geometry=p.geometry.centroid, crs=3857); out = []
    x0, y0, x1, y1 = pts.total_bounds
    for rel, num in WB.items():
        u = cfg[str(num)]['metadataLayerUrl'] + '/4/query'                # layer 4: 30 cm metadata, which describes zoom 19
        q = dict(geometry=f'{x0},{y0},{x1},{y1}', geometryType='esriGeometryEnvelope', inSR=102100, outSR=102100, outFields='*', returnGeometry='true', f='json')
        js = s.get(u, params=q, timeout=120).json(); f = [z for z in js['features'] if z['attributes']['MinMapLevel'] <= 19 <= z['attributes']['MaxMapLevel']]
        poly = gpd.GeoDataFrame([{k: z['attributes'][k] for k in ('SRC_DATE', 'SRC_DESC', 'SRC_RES', 'SRC_ACC', 'NICE_NAME')} for z in f],
                                geometry=[Polygon(max(z['geometry']['rings'], key=len)).buffer(0) if len(z['geometry']['rings']) == 1 else
                                          Polygon(max(z['geometry']['rings'], key=len), [r for r in z['geometry']['rings'] if r is not max(z['geometry']['rings'], key=len)]).buffer(0)
                                          for z in f], crs=3857)
        j = gpd.sjoin(pts, poly, predicate='within', how='left').sort_values('SRC_DATE', ascending=False).drop_duplicates('row').sort_values('row')
        j['release'] = rel; out.append(pd.DataFrame(j.drop(columns=['geometry', 'index_right'])))
        print(rel, num, len(f), 'polygons;', j.SRC_DATE.value_counts(dropna=False).head(6).to_dict(), flush=True)
    pd.concat(out).to_parquet(f'{C.WORK}/labels/esri_captures.parquet')


if __name__ == '__main__':
    sys.exit(main())
