"""Step 16: the counts and sizes quoted in the data and methods sections, read from the working files. Writes results/facts.csv."""
import json
import os

import numpy as np
import pandas as pd
import pyogrio

import config as C
import evalu as E

MPP = 40075016.686 / 2 ** 19 / 256 * np.cos(np.radians(35.3))           # metres per pixel of the Esri tiles, as in s08

if __name__ == '__main__':
    W = C.WORK; s = E.sample(); R = [('crowns_single_species', pyogrio.read_info(C.SINGLES)['features'], C.SINGLES)]
    R += [(k, v, 'labels/flow.json') for k, v in json.load(open(f'{W}/labels/flow.json')).items()]
    R += [('classes', s.species.nunique(), 'labels/sample.parquet'), ('genera', s.genus.nunique(), 'labels/sample.parquet'), ('native_classes', s[s.origin == 'native'].species.nunique(), 'labels/sample.parquet'), ('largest_class', s.species.value_counts().max(), 'labels/sample.parquet'),
          ('blocks', s.block.nunique(), 'labels/sample.parquet'), ('districts', s.dist6.nunique(), 'labels/sample.parquet'), ('median_area_m2', s.area_m2.median(), 'labels/sample.parquet'), ('median_diameter_m', 2 * np.sqrt(s.area_m2.median() / np.pi), 'labels/sample.parquet'), ('smallest_area_m2', s.area_m2.min(), 'labels/sample.parquet')]
    R += [('s2_scenes', len(np.load(f'{W}/features/s2_scenes_reg.npz')['dates']), 'features/s2_scenes_reg.npz')]
    n = 0
    for site in ('ARBO', 'BELC', 'MJRA', 'WODN'):
        z = np.load(f'{W}/features/ps_{site}.npz', allow_pickle=True); n += len(z['stems'])
    R += [('ps_scenes', n, 'features/ps_<site>.npz')]
    z = np.load(f'{W}/features/esri_offsets.npz'); m = np.median(np.hypot(*np.moveaxis(z['offset'], -1, 0)) * MPP, 0); R += [('esri_offset_min_m', m.min(), 'features/esri_offsets.npz'), ('esri_offset_max_m', m.max(), 'features/esri_offsets.npz')]
    d = pd.read_parquet(f'{W}/labels/esri_captures.parquet'); t = pd.to_datetime(d.SRC_DATE.astype(str), errors='coerce'); t = t.fillna(pd.to_datetime(d.SRC_DATE, unit='ms', errors='coerce')) if t.isna().all() else t; first = t.groupby(d.row).min(); late = t.groupby(d.row).max()
    R += [('esri_first_date', str(t.sort_values().iloc[0].date()), 'labels/esri_captures.parquet'), ('esri_second_earliest_crown', str(first.sort_values().iloc[1].date()), 'labels/esri_captures.parquet'), ('esri_last_date', str(late.max().date()), 'labels/esri_captures.parquet')]
    R += [(f'esri_resolution_{k}', v, 'labels/esri_captures.parquet') for k, v in (('min', d.SRC_RES.min()), ('max', d.SRC_RES.max()))]
    R = pd.DataFrame(R, columns=['item', 'value', 'file']); R.to_csv(f'{os.path.dirname(os.path.abspath(__file__))}/../results/facts.csv', index=False); print(R.to_string())
