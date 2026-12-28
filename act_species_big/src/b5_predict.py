"""Step 5: names for every suburb crown of 2025 (at least 5 m tall and 12 m2) from the final networks, straight from the raw tiles.
    b5_predict.py --runs new_base__block_-1_0 [...] --part 0 --parts 4 [--limit N [--start K]] [--paper]     -> maps/part_<p>.npz (row of labels/predict.parquet, probabilities)
    b5_predict.py --join                                                               -> maps/suburb_crown_species.parquet
--paper adds the paper's five block networks, one flip each (P_paper, its 24 classes); --join then averages them half and half with ours (mix) and weights by how common each species is (common).  --join --limit 1 joins the test parts.
Crowns are read in map order so neighbouring crowns share decoded tiles.  Built from the 2025 lidar crowns, which are for ACT Government and the project team only."""
import argparse, glob, json, os, time
import cv2, numpy as np, pandas as pd, shapely, torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from b3_windows import CAPS, METRES, PX, Cutter, mask
from b4_net import DEV, Net, W, prepare


def mix(P, Q, core):
    """Half ours, half the paper's networks: within the paper's classes the mean of both, scaled to the share ours gives to those classes; the other classes keep our share."""
    P = P / P.sum(1, keepdims=True); O = P.copy(); O[:, core] = .5 * P[:, core] + .5 * Q / Q.sum(1, keepdims=True) * P[:, core].sum(1, keepdims=True); return O


def common(P, n, power=.5):
    """The networks are trained as if every species were equally common.  Weighting by the root of how many checked trees each has raises accuracy from 44 to 52 % on held-out blocks and the species score a little (b7_mix.py --power)."""
    P = P * np.maximum(n, 1).astype(np.float32) ** power; return P / P.sum(1, keepdims=True)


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
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', nargs='*'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--start', type=int, default=0); ap.add_argument('--join', action='store_true'); ap.add_argument('--paper', action='store_true'); a = ap.parse_args(); os.makedirs(f'{W}/maps', exist_ok=True)
    if a.join:
        p = pd.read_parquet(f'{W}/labels/predict.parquet'); F = sorted(glob.glob(f'{W}/maps/part_[0-9]' + ('_test' if a.limit else '') + '.npz')); r = np.concatenate([np.load(f)['row'] for f in F]); P = np.concatenate([np.load(f)['P'] for f in F]).astype(np.float32); sp = np.load(F[0])['classes']; P = mix(P, np.concatenate([np.load(f)['P_paper'] for f in F]).astype(np.float32), np.isin(sp, np.load(F[0], allow_pickle=True)['classes_paper'].astype(str))) if 'P_paper' in np.load(F[0]).files else P / P.sum(1, keepdims=True); from b4_net import table; g, cl, _ = table(); assert (cl == sp).all(); P = common(P, np.bincount(g.y[(g.y >= 0) & g.checked & ~g.suspect], minlength=len(sp))); assert len(np.unique(r)) == len(r); o = np.argsort(-P, 1); q = p.iloc[r].copy(); ge = np.array([s.split('_')[0] for s in sp]); G = np.unique(ge); Q = np.stack([P[:, ge == k].sum(1) for k in G], 1)
        q['species'], q['p_species'], q['second'], q['p_second'], q['genus'], q['p_genus'] = sp[o[:, 0]], np.take_along_axis(P, o[:, :1], 1)[:, 0], sp[o[:, 1]], np.take_along_axis(P, o[:, 1:2], 1)[:, 0], G[Q.argmax(1)], Q.max(1); q.to_parquet(f'{W}/maps/suburb_crown_species' + ('_test' if a.limit else '') + '.parquet'); print(len(q), 'of', len(p), 'crowns named'); print(q.species.value_counts().head(30)); raise SystemExit
    t0 = time.time(); g = pd.read_parquet(f'{W}/labels/predict_outlines.parquet'); g = g.iloc[np.array_split(np.arange(len(g)), a.parts)[a.part]]; g = g.iloc[a.start:a.start + a.limit] if a.limit else g; g['geometry'] = shapely.from_wkb(g.wkb.values)
    N, sp = [], None
    for r in a.runs:
        j = json.load(open(f'{W}/runs/{r}/done.json')); assert sp is None or sp == j['classes']; sp = j['classes']; n = Net(j['args']['model'], len(CAPS), len(sp), pretrained=False); n.load_state_dict(torch.load(f'{W}/runs/{r}/net.pt', map_location='cpu')); N.append(n.to(DEV).to(memory_format=torch.channels_last).eval())
    from b6_paper_nets import paper_net; V = [paper_net('block', k) for k in range(5)] if a.paper else []; FL = (lambda v: v, lambda v: v.flip(-1), lambda v: v.flip(-2), lambda v: v.transpose(-1, -2), lambda v: v.rot90(1, (-2, -1))); PV = []
    print(len(g), 'crowns', len(N), 'networks, ready after', round(time.time() - t0), 's', flush=True); R, P = [], []; t1 = time.time(); nw = max(int(os.environ.get('PBS_NCPUS', 12)) - 1, 1); d = torch.arange(len(CAPS), device=DEV)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for k, (x, m, ok, r) in enumerate(DataLoader(Suburb(g, 24), batch_size=None, num_workers=nw, pin_memory=True, prefetch_factor=4)):
            v = prepare(x, m, 24. / METRES, False); ok = ok.to(DEV); e = d.expand(len(ok), -1); P.append((sum(n(u, ok, e).float().softmax(1) for n in N for u in (v, v.flip(-1))) / 2 / len(N)).half().cpu().numpy()); R.append(r.numpy()); PV += [(sum(n(f(v), ok, e).float().softmax(1) for n, f in zip(V, FL)) / 5).half().cpu().numpy()] if V else []
            if k % 1000 == 100:
                print(k * 24, f'{k * 24 / (time.time() - t1):.0f} crowns/s', flush=True)
    np.savez(f'{W}/maps/part_{a.part}' + ('_test' if a.limit else '') + '.npz', row=np.concatenate(R), P=np.concatenate(P), classes=np.array(sp), **(dict(P_paper=np.concatenate(PV), classes_paper=pd.read_parquet('/scratch/xe2/cb8590/act_species_paper/labels/sample.parquet').species.sort_values().unique().astype(str)) if V else {})); print('DONE', sum(map(len, R)), f'{(time.time() - t1) / 60:.1f} min', flush=True)
