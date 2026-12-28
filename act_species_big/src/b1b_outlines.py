"""Step 1b: the outlines of the suburb crowns in map order, as one Parquet file the GPU environment can read (it has no pyogrio).  Same rows as labels/predict.parquet (`row`).
Built from the 2025 lidar crowns, which are for ACT Government and the project team only."""
import geopandas as gpd, numpy as np, pandas as pd
W = '/scratch/xe2/cb8590/act_species_big'
g = gpd.read_file('/scratch/xe2/cb8590/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg', layer='crowns_2025', where='height_m >= 5 AND area_m2 >= 12', engine='pyogrio')[['geometry']]; p = pd.read_parquet(f'{W}/labels/predict.parquet'); assert len(g) == len(p)
c = g.geometry.centroid; assert np.abs(c.x - p.x.values).max() < .01 and np.abs(c.y - p.y.values).max() < .01
q = pd.DataFrame(dict(row=np.arange(len(p)), x=p.x.values, y=p.y.values, wkb=g.geometry.to_wkb().values)); q = q.iloc[np.lexsort((q.x, q.y // 38))]; q.to_parquet(f'{W}/labels/predict_outlines.parquet', index=False); print('DONE', len(q))
