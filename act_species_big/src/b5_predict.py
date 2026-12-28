"""Step 5: names for every suburb crown of 2025 (at least 5 m tall and 12 m2) from the final networks, straight from the raw tiles.
    b5_predict.py --runs new_base__block_-1_0 [...] --part 0 --parts 4 [--limit N]      -> maps/part_<p>.npz (row of labels/predict.parquet, probabilities)
    b5_predict.py --join                                                               -> maps/suburb_crown_species.parquet
Crowns are read in map order so neighbouring crowns share decoded tiles.  Built from the 2025 lidar crowns, which are for ACT Government and the project team only."""
import argparse, glob, json, os, time
import cv2, geopandas as gpd, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from b3_windows import CAPS, METRES, PX, Cutter, mask
from b4_net import DEV, Net, W, prepare


class Suburb(IterableDataset):
    def __init__(self, a, bs):
        self.a, self.bs = a, bs

    def __iter__(self):
        w = get_worker_info(); cv2.setNumThreads(0); C = [Cutter(c, 60) for c in CAPS]; n = range(0, len(self.a), self.bs); a = self.a
        for q in list(n)[w.id::w.num_workers]:
            b = a.iloc[q:q + self.bs]; X = np.zeros((len(b), len(CAPS), PX, PX, 3), np.uint8); ok = np.zeros((len(b), len(CAPS)), bool); M = np.zeros((len(b), PX, PX), np.uint8)
            for i, (x, y, g) in enumerate(zip(b.x, b.y, b.geometry)):
                M[i] = mask(g, x, y)
                for d, c in enumerate(C):
                    im, ok[i, d] = c.cut(x, y); X[i, d] = im[..., ::-1]
            yield torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(ok), torch.from_numpy(b.row.values)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', nargs='*'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--join', action='store_true'); a = ap.parse_args(); os.makedirs(f'{W}/maps', exist_ok=True)
    if a.join:
        p = pd.read_parquet(f'{W}/labels/predict.parquet'); F = sorted(glob.glob(f'{W}/maps/part_*.npz')); r = np.concatenate([np.load(f)['row'] for f in F]); P = np.concatenate([np.load(f)['P'] for f in F]).astype(np.float32); sp = np.load(F[0])['classes']; assert len(np.unique(r)) == len(r); o = np.argsort(-P, 1); q = p.iloc[r].copy(); ge = np.array([s.split('_')[0] for s in sp]); G = np.unique(ge); Q = np.stack([P[:, ge == k].sum(1) for k in G], 1)
        q['species'], q['p_species'], q['second'], q['p_second'], q['genus'], q['p_genus'] = sp[o[:, 0]], np.take_along_axis(P, o[:, :1], 1)[:, 0], sp[o[:, 1]], np.take_along_axis(P, o[:, 1:2], 1)[:, 0], G[Q.argmax(1)], Q.max(1); q.to_parquet(f'{W}/maps/suburb_crown_species.parquet'); print(len(q), 'of', len(p), 'crowns named'); print(q.species.value_counts().head(30)); raise SystemExit
    t0 = time.time(); g = gpd.read_file('/scratch/xe2/cb8590/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg', layer='crowns_2025', where='height_m >= 5 AND area_m2 >= 12', engine='pyogrio')[['geometry']]; p = pd.read_parquet(f'{W}/labels/predict.parquet'); assert len(g) == len(p); g['x'], g['y'], g['row'] = p.x.values, p.y.values, np.arange(len(g)); g = g.iloc[np.lexsort((g.x, g.y // 38))].reset_index(drop=True); g = g.iloc[np.array_split(np.arange(len(g)), a.parts)[a.part]]; g = g.iloc[:a.limit] if a.limit else g
    N, sp = [], None
    for r in a.runs:
        j = json.load(open(f'{W}/runs/{r}/done.json')); assert sp is None or sp == j['classes']; sp = j['classes']; n = Net(j['args']['model'], len(CAPS), len(sp), pretrained=False); n.load_state_dict(torch.load(f'{W}/runs/{r}/net.pt', map_location='cpu')); N.append(n.to(DEV).to(memory_format=torch.channels_last).eval())
    print(len(g), 'crowns', len(N), 'networks, ready after', round(time.time() - t0), 's', flush=True); R, P = [], []; t1 = time.time(); nw = max(int(os.environ.get('PBS_NCPUS', 12)) - 1, 1); d = torch.arange(len(CAPS), device=DEV)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for k, (x, m, ok, r) in enumerate(DataLoader(Suburb(g, 24), batch_size=None, num_workers=nw, pin_memory=True, prefetch_factor=4)):
            v = prepare(x, m, 24. / METRES, False); ok = ok.to(DEV); e = d.expand(len(ok), -1); P.append((sum(n(u, ok, e).float().softmax(1) for n in N for u in (v, v.flip(-1))) / 2 / len(N)).half().cpu().numpy()); R.append(r.numpy())
            if k % 1000 == 100:
                print(k * 24, f'{k * 24 / (time.time() - t1):.0f} crowns/s', flush=True)
    np.savez(f'{W}/maps/part_{a.part}' + ('_test' if a.limit else '') + '.npz', row=np.concatenate(R), P=np.concatenate(P), classes=np.array(sp)); print('DONE', sum(map(len, R)), f'{(time.time() - t1) / 60:.1f} min', flush=True)
