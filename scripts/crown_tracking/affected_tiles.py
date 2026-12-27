"""Find 1 km tiles whose buffered window overlaps any CHM made from the listed laz files; optionally delete their outputs."""
import os, sys
import pandas as pd
import rasterio

base, laz_list = sys.argv[1], sys.argv[2]
delete = '--delete' in sys.argv
pad = 60  # track buffer (30 m) + coregistration shift margin

tiles = pd.read_csv(f'{base}/lists/tiles_all.txt', header=None, names=['e', 'n'])
hit = pd.Series(False, index=tiles.index)
missing = 0
for laz in open(laz_list).read().split():
    survey = '2015' if 'ACT2015' in laz else '2020' if 'ACT2020' in laz else '2025'
    tif = f'{base}/chm/{survey}/{os.path.splitext(os.path.basename(laz))[0]}_chm.tif'
    if not os.path.exists(tif):
        missing += 1
        continue
    with rasterio.open(tif) as src:
        l, b, r, t = src.bounds
    hit |= (tiles.e - pad < r) & (tiles.e + 1000 + pad > l) & (tiles.n - pad < t) & (tiles.n + 1000 + pad > b)

sel = tiles[hit]
print(f'{len(sel)} affected tiles, {missing} CHMs still missing')
sel.to_csv(f'{base}/lists/tiles_rerun.txt', header=False, index=False)
if delete:
    n = 0
    for e, nn in sel.values:
        for suffix in ('_trees.gpkg', '_shifts.csv'):
            f = f'{base}/trees/{int(e)}_{int(nn)}{suffix}'
            if os.path.exists(f):
                os.remove(f)
                n += 1
    print(f'deleted {n} files')
