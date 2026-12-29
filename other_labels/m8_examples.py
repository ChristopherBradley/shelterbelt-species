"""Melbourne test: the same trees in the three pictures, with their outlines.  Env geospatenv, seconds.      m8_examples.py      -> melbourne_trees/examples.jpg
Pictures: City of Melbourne open data, CC BY."""
import sys
import cv2, matplotlib, numpy as np, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt                # noqa: E402
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src')
import store                                                          # noqa: E402
W = '/scratch/xe2/cb8590/melbourne_trees'; o = pd.read_parquet(f'{W}/crowns.parquet'); M = np.load(f'{W}/win/masks.npy', mmap_mode='r'); area = np.array([np.unpackbits(np.asarray(M[i])).sum() for i in range(len(o))]); P = (('2018-05', 'May 2018'), ('2019-02', 'February 2019'), ('2020-05', 'May 2020')); K = ('Platanus spp', 'Ulmus procera', 'Quercus palustris', 'Quercus robur', 'Eucalyptus melliodora', 'Pinus radiata', 'Cedrus deodara', 'Celtis australis')
fig, ax = plt.subplots(3, len(K), figsize=(14, 5.7), layout='constrained')
for j, k in enumerate(K):
    i = o[(o.kind == k) & o.alone & (area > 6000)].sample(1, random_state=4).index[0]; m = np.unpackbits(np.asarray(M[i]), axis=-1)
    for a, (c, t) in zip(ax[:, j], P):
        x = store.Store(f'{W}/win/{c}', ram=False).get(i).copy(); cv2.drawContours(x, cv2.findContours(m, 0, 2)[0], -1, (255, 235, 0), 1); a.imshow(x); a.set(xticks=[], yticks=[]); [s.set_visible(False) for s in a.spines.values()]
    ax[0, j].set_title(k.replace('spp', '(plane)'), fontsize=10)
[a.set_ylabel(t, fontsize=10) for a, (_, t) in zip(ax[:, 0], P)]; fig.savefig(f'{W}/examples.jpg', dpi=120, pil_kwargs=dict(quality=90)); print('saved')
