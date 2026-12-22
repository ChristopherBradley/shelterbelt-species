"""Crown-by-pixel weights on the shared EPSG:32755 lattices (3 m and 10 m), used for every satellite source."""
import geopandas as gpd
import numpy as np
from rasterio import features
from rasterio.transform import from_origin
from scipy import sparse

import config as C


def shape(res):
    return int((C.GY1 - C.GY0) / res), int((C.GX1 - C.GX0) / res)


def weights(gdf, res, sub=1.0):
    """Sparse (crowns x pixels) matrix of the crown area (m2) in every pixel. Polygons are rasterised at `sub` m (0.5 m
    under the 3 m lattice) one window at a time, so overlapping polygons do not overwrite each other."""
    H, W = shape(res)
    k = int(round(res / sub)); assert abs(k * sub - res) < 1e-9
    I, J, V = [], [], []
    for i, geom in enumerate(gdf.geometry):
        x0, y0, x1, y1 = geom.bounds
        c0, c1 = int((x0 - C.GX0) // res), int((x1 - C.GX0) // res) + 1
        r0, r1 = int((C.GY1 - y1) // res), int((C.GY1 - y0) // res) + 1
        a = features.rasterize([(geom, 1)], out_shape=((r1 - r0) * k, (c1 - c0) * k), dtype='uint8',
                               transform=from_origin(C.GX0 + c0 * res, C.GY1 - r0 * res, sub, sub))
        a = a.reshape(r1 - r0, k, c1 - c0, k).sum((1, 3))
        r, c = np.nonzero(a)
        I.append(np.full(len(r), i)); J.append((r + r0) * W + c + c0); V.append(a[r, c] * sub * sub)
    return sparse.csr_matrix((np.concatenate(V).astype(np.float32), (np.concatenate(I), np.concatenate(J))), shape=(len(gdf), H * W))


def load_sample(crs=32755):
    return gpd.read_file(f'{C.WORK}/labels/sample.gpkg').to_crs(crs)


def crown_means(W, bands, valid):
    """Area-weighted mean of every band over the valid pixels of each crown, and the valid share of the crown area."""
    v = valid.ravel().astype(np.float32)
    w = W @ v; tot = np.asarray(W.sum(1)).ravel()
    out = np.stack([W @ (b.ravel() * v) for b in bands], 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (out / w[:, None]).astype(np.float32), (w / tot).astype(np.float32)
