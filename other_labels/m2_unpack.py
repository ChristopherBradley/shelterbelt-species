"""Melbourne test, step 2: the May 2018 picture (10 cm JPEG 2000, one tile of 84,418 x 85,008 pixels) as tiled GeoTIFF bands that can be read anywhere.  PBS (env geospatenv).
    m2_unpack.py PART PARTS      -> melbourne_trees/p2018_<part>.tif"""
import resource, sys, time
import numpy as np, rasterio
from rasterio.windows import Window
W = '/scratch/xe2/cb8590/melbourne_trees'; k, n = map(int, sys.argv[1:3]); t = time.time()
with rasterio.open(f'{W}/raw/p2018/mga55_gda94_10cm_2018_CoM_true_ortho/mga55_gda94_10cm_2018_CoM_true_ortho.jp2') as r:
    B = np.array_split(np.arange(0, r.height, 1024), n)[k]; y0, y1 = B[0], min(B[-1] + 1024, r.height)
    with rasterio.open(f'{W}/p2018_{k}.tif', 'w', driver='GTiff', width=r.width, height=y1 - y0, count=3, dtype='uint8', crs=r.crs, transform=r.window_transform(Window(0, y0, r.width, 1)), tiled=True, blockxsize=512, blockysize=512, compress='JPEG', photometric='YCBCR', jpeg_quality=95, BIGTIFF='YES') as w:
        for i, y in enumerate(B):
            h = min(1024, r.height - y); a = r.read([1, 2, 3], window=Window(0, y, r.width, h)); w.write(a, window=Window(0, y - y0, r.width, h))
            if i < 3 or i % 5 == 0:
                print(k, f'strip {i + 1} of {len(B)}  {time.time() - t:.0f} s  {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} GB  filled {(a.max(0) > 0).mean():.2f}', flush=True)
print(k, 'DONE', f'{time.time() - t:.0f} s')
