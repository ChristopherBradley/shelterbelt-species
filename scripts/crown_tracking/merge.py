"""Merge per-tile trees layers into one GeoPackage and a summary CSV per tile."""
import sys, glob, os, pandas as pd, geopandas as gpd
trees_dir, out = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f'{trees_dir}/*_trees.gpkg'))
parts, rows = [], []
for f in files:
    t = gpd.read_file(f, layer='trees'); parts.append(t)
    rows.append(dict(tile=os.path.basename(f).replace('_trees.gpkg', ''), trees=len(t), n_present_3=int((t.n_present == 3).sum())))
gdf = pd.concat(parts, ignore_index=True)
gpd.GeoDataFrame(gdf, crs=parts[0].crs).to_file(out, layer='trees')
pd.DataFrame(rows).to_csv(out.replace('.gpkg', '_tiles.csv'), index=False)
print('merged', len(files), 'tiles,', len(gdf), 'trees ->', out)
