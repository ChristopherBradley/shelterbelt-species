"""Pictures kept as one long file of JPEGs with an index: many small pictures, few files.  <base>.bin, <base>_off.npy (n + 1 offsets; no bytes = no picture)"""
import os
import cv2, numpy as np
cv2.setNumThreads(0)


def write(base, it, n):
    off = np.zeros(n + 1, np.int64)
    with open(base + '.bin.part', 'wb') as f:
        for i, b in enumerate(it):
            f.write(b); off[i + 1] = off[i] + len(b)
        assert i == n - 1
    os.replace(base + '.bin.part', base + '.bin'); np.save(base + '_off.npy', off); return off


class Store:
    def __init__(self, base, ram=True):
        self.off = np.load(base + '_off.npy'); self.b = np.fromfile(base + '.bin', np.uint8) if ram else np.memmap(base + '.bin', np.uint8, 'r')

    def has(self, i):
        return self.off[i + 1] > self.off[i]

    def get(self, i, flag=cv2.IMREAD_COLOR):
        return cv2.imdecode(np.asarray(self.b[self.off[i]:self.off[i + 1]]), flag)[..., ::-1] if self.has(i) else None
