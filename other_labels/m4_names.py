"""Melbourne test, step 4 (GPU): the final ACT networks on Melbourne's trees from one or two pictures, and as a control the ACT networks on ACT trees of districts they never saw, from the ACT pictures of the same months.
    m4_names.py [--set may18|feb|may|both] [--limit N]      -> melbourne_trees/melb_<set>.npz (raw and matched: P, P_paper; F = features of our first network), melbourne_trees/act_<set>.npz (row, P, P_paper)
matched: the colours of each Melbourne picture shifted and stretched per band to those of the ACT picture of the same month.  Nothing in Melbourne is used for training here."""
import argparse, json, sys, time
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src')
import store                                                          # noqa: E402
from b3_windows import CAPS, METRES                                   # noqa: E402
from b4_net import DEV, Net, W as A, prepare, table                   # noqa: E402
from b6_paper_nets import paper_net                                   # noqa: E402
W = '/scratch/xe2/cb8590/melbourne_trees'; SETS = dict(may18=[('2018-05', '2025-05')], feb=[('2019-02', '2024-02')], may=[('2020-05', '2025-05')], both=[('2019-02', '2024-02'), ('2020-05', '2025-05')]); FL = (lambda v: v, lambda v: v.flip(-1), lambda v: v.flip(-2), lambda v: v.transpose(-1, -2))


class One(Dataset):
    def __init__(self, S, M, pos):
        self.S, self.M, self.pos = S, M, pos

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        p = self.pos[i]; a = [s.get(p) for s in self.S]; return np.stack([np.zeros((256, 256, 3), np.uint8) if v is None else v for v in a]), np.unpackbits(self.M[p], axis=-1), np.array([v is not None for v in a])


def ours(r):
    j = json.load(open(f'{A}/runs/{r}/done.json')); n = Net(j['args']['model'], len(CAPS), len(j['classes']), pretrained=False); n.load_state_dict(torch.load(f'{A}/runs/{r}/net.pt', map_location='cpu')); return n.to(DEV).to(memory_format=torch.channels_last).eval()


def run(nets, S, M, pos, dates, colour=None, feats=False):
    """Mean chance over the networks and four flips, for each group of networks; the features of the first network."""
    out = [[] for _ in nets]; F = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for x, m, ok in DataLoader(One(S, M, pos), 96, num_workers=11, pin_memory=True):
            if colour is not None:
                x = torch.stack([((x[:, i].float() - c[0]) * c[1] + c[2]).clamp(0, 255) for i, c in enumerate(colour)], 1)
            v = prepare(x, m, 24. / METRES, False); k = ok.to(DEV); d = torch.tensor(dates, device=DEV).expand(len(ok), -1)
            for g, N in enumerate(nets):
                out[g].append((sum(n(f(v), k, d).float().softmax(1) for n in N for f in FL) / len(N) / 4).cpu().numpy())
            if feats:
                n0 = nets[0][0]; e = n0.b(v).view(*ok.shape, -1) + n0.e[d]; w = n0.a(e)[..., 0].float().masked_fill(~k, -1e4).softmax(1); F.append((e.float() * w[..., None]).sum(1).cpu().numpy())
    return [np.concatenate(o).astype(np.float32) for o in out], (np.concatenate(F).astype(np.float16) if feats else None)


def colours(S, pos):
    a = np.stack([S.get(p) for p in pos if S.has(p)]).reshape(-1, 3); m = a.mean(0, dtype=np.float64); return m.astype(np.float32), np.sqrt(np.stack([((a[:, b] - m[b]) ** 2).mean() for b in range(3)])).astype(np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--set', default='both'); a = ap.parse_args(); st = SETS[a.set]; dates = [CAPS.index(c) for _, c in st]; t = time.time(); rng = np.random.default_rng(0); sfx = f'_{a.set}' + ('_test' if a.limit else '')
    g, sp, core = table(); meta = json.load(open(f'{A}/win/new/meta.json')); rows = np.array(meta['rows']); at = np.full(len(g), -1); at[rows] = np.arange(len(rows)); g['pos'] = at; SA = [store.Store(f'{A}/win/new/{c}') for _, c in st]; MA = np.load(f'{A}/win/new/masks.npy'); S = [store.Store(f'{W}/win/{c}') for c, _ in st]; M = np.load(f'{W}/win/masks.npy'); n = len(M); have = np.array([all(s.has(i) for s in S) for i in range(n)]); match = []
    for u, v, c in zip(SA, S, st):
        ca, cm = colours(u, rng.choice(len(rows), 1500, False)), colours(v, rng.choice(np.flatnonzero(have), 1500, False)); print(c, 'mean and spread per band: ACT', np.round(ca, 1).tolist(), 'Melbourne', np.round(cm, 1).tolist(), flush=True); match.append((torch.tensor(cm[0]), torch.tensor(ca[1] / cm[1]), torch.tensor(ca[0])))
    final = [ours(f'{r}__block_-1_{s}') for r in ('new_base', 'new_base_soft') for s in (0, 1)]; paper = [paper_net('block', k) for k in range(5)]; pos = np.flatnonzero(have)[:a.limit or None]; o = {}
    for nm, c in (('raw', None), ('matched', match)):
        (P, Q), F = run([final, paper], S, M, pos, dates, c, nm == 'matched'); o.update({f'P_{nm}': P, f'paper_{nm}': Q}); print('Melbourne', nm, len(pos), f'{(time.time() - t) / 60:.1f} min', flush=True)
    q = g[(g.pos >= 0) & g.checked & ~g.suspect & (g.y >= 0)]; q = q[[all(s.has(p) for s in SA) for p in q.pos]].sample(1000, random_state=1); (u, v), _ = run([final, paper], SA, MA, q.pos.values, dates); print('check: the same networks on 1,000 ACT trees they were trained on, right:', round(float((u.argmax(1) == q.y.values).mean()), 3), 'paper', round(float((np.flatnonzero(core)[v.argmax(1)] == q.y.values).mean()), 3), flush=True)
    np.savez(f'{W}/melb{sfx}.npz', row=pos, F=F, classes=sp, **o); del final, paper; torch.cuda.empty_cache(); R, P, Q = [], [], []
    for f in range(g.lodo.max() + 1):
        q = g[(g.lodo == f) & (g.pos >= 0) & g.checked & ~g.suspect & (g.y >= 0)]; q = q[[all(s.has(p) for s in SA) for p in q.pos]]; q = q.iloc[:a.limit or None]; (u, v), _ = run([[ours(f'new_base__lodo_{f}_0')], [paper_net('lodo', f)]], SA, MA, q.pos.values, dates); R.append(q.row.values); P.append(u); Q.append(v); print('ACT district', f, len(q), f'{(time.time() - t) / 60:.1f} min', flush=True)
    np.savez(f'{W}/act{sfx}.npz', row=np.concatenate(R), P=np.concatenate(P), P_paper=np.concatenate(Q)); print('DONE')
