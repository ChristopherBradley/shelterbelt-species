"""Melbourne test, step 2 for the May 2020 picture: a 1.9 cm JPEG 2000 of 442,136 x 442,110 pixels in one 49 GB tile, more than OpenJPEG can open (4 GB).  Its packets run from the coarsest level to the finest and the file lists the length of each,
so this writes a valid smaller file for each strip of the picture: levels down to 7.6 cm, with the packets outside the strip replaced by empty ones, and turns that into a GeoTIFF.  PBS (env geospatenv).
    m2_reduce.py PART PARTS [--test]      -> melbourne_trees/p2020_<part>.tif      (--test: only two small windows, printed and saved as jpg)"""
import math, os, resource, struct, sys, time
import numpy as np, rasterio
from rasterio.windows import Window
W = '/scratch/xe2/cb8590/melbourne_trees'; P = f'{W}/raw/p2020.jp2'; LEV, DROP, SX, SY = 13, 2, 442136, 442110; R = LEV - DROP; w, h = math.ceil(SX / 2**DROP), math.ceil(SY / 2**DROP); EMPTY = b'\x00\xff\x92'; T0 = time.time()


def grid(r):
    """Packets across and down at resolution r (precincts of 64 pixels at the coarsest level, 128 above)."""
    s = 64 if r == 0 else 128; return math.ceil(math.ceil(SX / 2**(LEV - r)) / s), math.ceil(math.ceil(SY / 2**(LEV - r)) / s)


def index(f):
    """Start of the main header and of its end, and the place of every packet up to resolution R (plus one)."""
    n = os.path.getsize(P); pos, z = 2870, []
    while True:
        f.seek(pos); L = struct.unpack('>HHHIBB', f.read(12))[3]; q = pos + 12
        while True:
            m, l = struct.unpack('>HH', f.read(4))
            if m == 0xff93:
                break
            b = f.read(l - 2); q += 2 + l; z += [b[1:]] if m == 0xff58 else []
        if L == 0:
            break
        assert pos + L == q + 2, 'packets were expected in the last tile part only'; pos += L
    b = np.frombuffer(b''.join(z), np.uint8); e = np.flatnonzero(b < 128); k = 3 * sum(a * c for a, c in map(grid, range(R + 1))); assert len(e) == 3 * sum(a * c for a, c in map(grid, range(LEV + 1)))
    e = e[:k]; s = np.r_[0, e[:-1] + 1]; L = np.zeros(k, np.int64)
    for i in range((e - s).max() + 1):
        o = e - s >= i; L[o] = (L[o] << 7) | (b[s[o] + i] & 127)
    return q + 2 + np.r_[0, np.cumsum(L)], n


def header(f):
    f.seek(2672); L = struct.unpack('>I', f.read(4))[0]; q = 2672 + (16 if L == 1 else 8); f.seek(q); H = f.read(2870 - q); assert H[:4] == b'\xff\x4f\xff\x51'; o, i = H[:2], 2
    while i < len(H):
        m, l = struct.unpack('>HH', H[i:i + 4]); b = bytearray(H[i + 4:i + 2 + l])
        if m == 0xff51:
            b[2:10] = struct.pack('>II', w, h); b[18:26] = struct.pack('>II', w, h)
        elif m == 0xff52:
            assert b[0] == 5 and b[1] == 2 and b[5] == LEV; b[5] = R; b = b[:10 + R + 1]
        elif m == 0xff5c:
            assert b[0] & 31 == 0; b = b[:1 + 1 + 3 * R]
        o += struct.pack('>HH', m, len(b) + 2) + bytes(b); i += 2 + l
    return o


def strip(f, O, y0, y1, out):
    """Codestream with the full size of the picture, holding only the packets needed for rows y0 to y1."""
    body, at = [], 0
    for r in range(R + 1):
        a, c = grid(r); s = 2**(R - r) * (64 if r == 0 else 128); lo, hi = (0, c) if r < 5 else (max(0, y0 // s - 1), min(c, math.ceil(y1 / s) + 1)); body.append((lo * a * 3, at + lo * a * 3, at + hi * a * 3, (c - hi) * a * 3)); at += a * c * 3
    n = sum(3 * (a + d) + int(O[k] - O[j]) for a, j, k, d in body); assert n + 14 < 2**32 - 100, f'{n / 1e9:.2f} GB is too long'
    with open(out, 'wb') as g:
        g.write(header(f)); g.write(struct.pack('>HHHIBB', 0xff90, 10, 0, n + 14, 0, 1) + b'\xff\x93')
        for a, j, k, d in body:
            g.write(EMPTY * a); f.seek(int(O[j])); left = int(O[k] - O[j])
            while left:
                q = f.read(min(left, 1 << 26)); g.write(q); left -= len(q)
            g.write(EMPTY * d)
        g.write(b'\xff\xd9')
    return n / 1e9


if __name__ == '__main__':
    k, n = map(int, sys.argv[1:3]); test = '--test' in sys.argv; ys = np.array_split(np.arange(0, h, 1024), n)[k]; y0, y1 = int(ys[0]), int(min(ys[-1] + 1024, h)); tmp = f"{os.environ.get('PBS_JOBFS', W)}/p2020_{k}.j2k"; say = lambda *a: print(k, *a, f'{time.time() - T0:.0f} s  {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} GB', flush=True)
    with open(P, 'rb') as f:
        O, size = index(f); f.seek(int(O[1]) - 200); say('first packets', O[:4].tolist()); say(f'rows {y0}-{y1}, {strip(f, O, y0, y1, tmp):.2f} GB written')
    T = rasterio.transform.from_origin(314857, 5817148, .0189997964 * 2**DROP, .0189997964 * 2**DROP)                              # 1.9 cm, from the file's own GML and GeoTIFF boxes
    with rasterio.open(tmp) as r:
        assert (r.width, r.height, r.count) == (w, h, 3), (r.width, r.height, r.count)
        if test:
            import cv2
            for nm, y in (('top', y0), ('end', y1 - 1024)):
                a = r.read(window=Window(w // 2, y, 2048, 1024)); np.save(f'{W}/logs/t2020_{k}_{nm}.npy', a); cv2.imwrite(f'{W}/logs/t2020_{k}_{nm}.jpg', a.transpose(1, 2, 0)[..., ::-1]); say(nm, a.mean((1, 2)).round(1).tolist())
            a = r.read(window=Window(w // 2, y1 - 1024, 2048, 1024 + 64)); np.save(f'{W}/logs/t2020_{k}_over.npy', a); say('over the edge')
        else:
            with rasterio.open(f'{W}/p2020_{k}.tif', 'w', driver='GTiff', width=w, height=y1 - y0, count=3, dtype='uint8', crs='EPSG:7855', transform=T * T.translation(0, y0), tiled=True, blockxsize=512, blockysize=512, compress='JPEG', photometric='YCBCR', jpeg_quality=95, BIGTIFF='YES') as g:
                for y in range(y0, y1, 4096):
                    d = min(4096, y1 - y); a = r.read(window=Window(0, y, w, d)); g.write(a, window=Window(0, y - y0, w, d)); say(f'rows {y} of {y0}-{y1}', 'filled', round(float((a[:, ::16, ::16].max(0) > 0).mean()), 2)); del a
    os.remove(tmp); say('DONE')
