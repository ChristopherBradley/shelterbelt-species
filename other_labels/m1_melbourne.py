"""Melbourne test, step 1: one outline for each council tree, from the 2018 canopy outlines.  Env shelterbelts, about a minute.
    m1_melbourne.py      -> melbourne_trees/crowns.parquet (row, name, genus, kind of the ACT model or '', x, y in EPSG:28355, area_m2, alone, wkb)
Trees planted by 2010, so that they were there in May 2018.  Where several trees share a canopy it is split between them by the nearest trunk; `alone` marks canopies with one tree."""
import geopandas as gpd, numpy as np, pandas as pd, shapely
from c2_cities import K, kind, two
W = '/scratch/xe2/cb8590/melbourne_trees'

if __name__ == '__main__':
    t = pd.read_csv(f'{W}/raw/trees.csv', encoding='utf-8-sig'); t = t[t.latitude.notna() & t.scientific_name.notna()]; t = gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t.longitude, t.latitude), crs=4326).to_crs(28355); t = t.drop_duplicates(['latitude', 'longitude']).reset_index(drop=True)
    g = gpd.read_file(f'{W}/raw/tree-canopies-2018-entire-municipal-area-urban-forest.geojson', engine='pyogrio').to_crs(28355)[['geometry']]; g = g[g.geometry.notna()].explode(index_parts=False).reset_index(drop=True); g['geometry'] = g.geometry.make_valid(); g = g[g.area >= 12]
    j = gpd.sjoin(t[['year_planted', 'geometry']], g, predicate='within'); j = j[~j.index.duplicated()]; j = j[j.year_planted <= 2015]; n = j.groupby('index_right').size(); R = []                # trees planted since are too small to own a share of the canopy
    for c, i in j.groupby('index_right').groups.items():
        p = g.geometry[c]; i = np.array(i)
        if len(i) > 1:
            q = t.geometry[i].values; v = np.array(list(shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(q), extend_to=p)))); a, b = shapely.STRtree(v).query(q, predicate='within'); part = dict(zip(a, b)); P = [shapely.intersection(p, v[part[k]]) if k in part else None for k in range(len(i))]
        else:
            P = [p]
        for k, s in zip(i, P):
            if s is None or s.is_empty:
                continue
            s = shapely.intersection(s, t.geometry[k].buffer(14)); s = [u for u in shapely.get_parts(s) if u.geom_type == 'Polygon']
            if s:
                s = max(s, key=lambda u: u.area); R.append((k, s, len(i) == 1))
    r = pd.DataFrame(R, columns=['tree', 'geometry', 'alone']).set_index('tree'); d = t.loc[r.index]; s = d.scientific_name.map(two); k = kind(s.reset_index(drop=True)).values
    o = pd.DataFrame(dict(name=s.values, genus=s.str.split().str[0].values, kind=np.where(np.isin(k, K), k, ''), planted=d.year_planted.values, dbh=d.diameter_breast_height.values, where=d.located_in.values, alone=r.alone.values, area_m2=[u.area for u in r.geometry], tx=d.geometry.x.values, ty=d.geometry.y.values)); c = shapely.centroid(r.geometry.values); o['x'], o['y'] = shapely.get_x(c), shapely.get_y(c); o['wkb'] = shapely.to_wkb(r.geometry.values)
    o = o[(o.planted <= 2010) & (o.area_m2 >= 12)]; o = o.iloc[np.lexsort((o.x, o.y // 200))].reset_index(drop=True); o.insert(0, 'row', np.arange(len(o))); o.to_parquet(f'{W}/crowns.parquet', index=False)
    print(len(t), 'trees listed;', (t.year_planted <= 2010).sum(), 'planted by 2010;', len(o), 'with an outline of 12 m2 or more, alone', int(o.alone.sum()), '| of our kinds', (o.kind != '').sum(), '| kinds with 30 or more', int((o.kind[o.kind != ''].value_counts() >= 30).sum())); print(o.kind[o.kind != ''].value_counts().head(40).to_string()); print('not ours:', o.name[o.kind == ''].value_counts().head(25).to_dict()); print(o.area_m2.describe().round(1).to_dict())
