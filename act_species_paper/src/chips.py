"""Reading crown chips and drawing crown polygons in the chip's own pixel frame."""
import io

import h5py
import numpy as np
from PIL import Image, ImageDraw

import config as C
from s05_tiles import RES, SPEC


def to_pixels(kind, xy7855):
    """Coordinates (n x 2, EPSG:7855) -> global pixel coordinates of the archive."""
    if kind == 'act':
        return np.c_[(xy7855[:, 0] - 657000.) / RES, (6113000. - xy7855[:, 1]) / RES]
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(7855, 4326, always_xy=True).transform(xy7855[:, 0], xy7855[:, 1])
    n = 2 ** 19 * 256; la = np.radians(lat)
    return np.c_[(np.asarray(lon) + 180) / 360 * n, (1 - np.log(np.tan(la) + 1 / np.cos(la)) / np.pi) / 2 * n]


class Chips:
    def __init__(self, kind, cap):
        self.kind, self.h = kind, h5py.File(f'{C.WORK}/chips/{kind}_{cap}.h5', 'r')
        self.x0, self.y0, self.state = self.h['x0'][:], self.h['y0'][:], self.h['state'][:]; self.size = SPEC[kind]['size']

    def image(self, i):
        return np.asarray(Image.open(io.BytesIO(self.h['jpg'][i].tobytes()))) if self.state[i] == 1 else None

    def polygon(self, i, geom7855):
        g = max(geom7855.geoms, key=lambda p: p.area) if geom7855.geom_type == 'MultiPolygon' else geom7855
        return to_pixels(self.kind, np.asarray(g.exterior.coords)[:, :2]) - [self.x0[i], self.y0[i]]


def mask(poly, size, shift=(0, 0)):
    im = Image.new('L', (size, size)); ImageDraw.Draw(im).polygon([tuple(p) for p in poly + np.asarray(shift)], fill=1)
    return np.asarray(im, dtype=bool)
