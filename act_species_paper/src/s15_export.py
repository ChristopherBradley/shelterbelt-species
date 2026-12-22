"""Step 15: one GeoPackage for QGIS with every sampled crown: register name, screening result, and the held-out prediction (2 km blocks)
and its probability from the best model of each source. `n_agree` counts the sources that predict the register name and `check_first` marks
crowns that fail the screening while all sources agree on another class, which are the most useful crowns to visit."""
import json
import os

import numpy as np
import pandas as pd

import config as C
import evalu as E
import grids

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == '__main__':
    g = grids.load_sample(7855); s = E.sample(); sp = np.array(sorted(s.species.unique())); best = json.load(open(f'{HERE}/../results/best_models.json')); assert (g.species.values == s.species.values).all()
    o = g[['cid', 'species', 'geometry']].rename(columns={'species': 'register_name'}).copy(); o['origin'], o['fold'], o['name_passes_screening'], o['ndvi_summer_minus_winter'], o['area_m2'] = s.origin.values, s.fold.values, s.checked.values, s.amp.round(3).values, s.area_m2.round(1).values
    pred = {}
    for k, n in best.items():
        P = np.load(f'{C.WORK}/preds/{n}__block.npz')['P']; P = P / P.sum(1, keepdims=True); pred[k] = sp[P.argmax(1)]; o[f'{k}_species'], o[f'{k}_prob'] = pred[k], P.max(1).round(3)
    A = np.stack(list(pred.values()), 1); name = np.array(s.species.tolist()); o['n_agree'] = (A == name[:, None]).sum(1); o['check_first'] = ~s.checked.values & (A == A[:, :1]).all(1) & (A[:, 0] != name)
    f = f'{C.WORK}/crown_predictions.gpkg'; o.to_file(f, driver='GPKG'); print(f, len(o), 'crowns,', int(o.check_first.sum()), 'to check first'); print(pd.crosstab(o.name_passes_screening, o.n_agree))
