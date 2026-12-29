"""Melbourne test, step 4 (GPU): the final ACT networks on Melbourne's trees from one May picture, and as a control the ACT networks on ACT trees of districts they never saw, also from one May picture.
    m4_names.py [--limit N]      -> melbourne_trees/melb.npz (raw and matched: P, P_paper; F = features of our first network), melbourne_trees/act_may.npz (row, P, P_paper)
matched: the colours of the Melbourne picture shifted and stretched per band to those of the ACT picture of May 2025.  Nothing in Melbourne is used for training here."""
import argparse, json, sys, time
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src')
import store                                                          # noqa: E402
from b3_windows import CAPS, METRES                                   # noqa: E402
from b4_net import DEV, Net, W as A, prepare, table                   # noqa: E402
from b6_paper_nets import paper_net                                   # noqa: E402
W = '/scratch/xe2/cb8590/melbourne_trees'; MAY = CAPS.index('2025-05'); FL = (lambda v: v, lambda v: v.flip(-1), lambda v: v.flip(-2), lambda v: v.transpose(-1, -2))


class One(Dataset):
    def __init__(self, S, M, pos):
        self.S, self.M, self.pos = S, M, pos

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        p = self.pos[i]; a = self.S.get(p); return (np.zeros((256, 256, 3), np.uint8) if a is None else np.ascontiguousarray(a))[None], np.unpackbits(self.M[p], axis=-1), a is not None


def ours(r):
    j = json.load(open(f'{A}/runs/{r}/done.json')); n = Net(j['args']['model'], len(CAPS), len(j['classes']), pretrained=False); n.load_state_dict(torch.load(f'{A}/runs/{r}/net.pt', map_location='cpu')); return n.to(DEV).to(memory_format=torch.channels_last).eval()


def run(nets, S, M, pos, colour=None, feats=False):
    """Mean chance over the networks and four flips, for each group of networks; the features of the first network."""
    out = [[] for _ in nets]; F = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for x, m, ok in DataLoader(One(S, M, pos), 96, num_workers=11, pin_memory=True):
            if colour is not None:
                x = ((x.float() - colour[0]) * colour[1] + colour[2]).clamp(0, 255)
            v = prepare(x, m, 24. / METRES, False); k = torch.ones(len(ok), 1, dtype=torch.bool, device=DEV); d = torch.full((len(ok), 1), MAY, device=DEV)
            for g, N in enumerate(nets):
                out[g].append((sum(n(f(v), k, d).float().softmax(1) for n in N for f in FL) / len(N) / 4).cpu().numpy())
            if feats:
                F.append(nets[0][0].b(v).float().cpu().numpy())
    return [np.concatenate(o).astype(np.float32) for o in out], (np.concatenate(F).astype(np.float16) if feats else None)


def colours(S, pos):
    a = np.stack([S.get(p) for p in pos if S.has(p)]).reshape(-1, 3); m = a.mean(0, dtype=np.float64); return m.astype(np.float32), np.sqrt(np.stack([((a[:, b] - m[b]) ** 2).mean() for b in range(3)])).astype(np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args(); t = time.time(); rng = np.random.default_rng(0); sfx = '_test' if a.limit else ''
    g, sp, core = table(); meta = json.load(open(f'{A}/win/new/meta.json')); rows = np.array(meta['rows']); at = np.full(len(g), -1); at[rows] = np.arange(len(rows)); g['pos'] = at; SA = store.Store(f'{A}/win/new/2025-05'); MA = np.load(f'{A}/win/new/masks.npy'); S = store.Store(f'{W}/win/2018-05'); M = np.load(f'{W}/win/masks.npy'); n = len(M); have = np.array([S.has(i) for i in range(n)])
    ca, cm = colours(SA, rng.choice(len(rows), 1500, False)), colours(S, rng.choice(np.flatnonzero(have), 1500, False)); print('mean and spread per band: ACT', np.round(ca, 1).tolist(), 'Melbourne', np.round(cm, 1).tolist(), flush=True); match = (torch.tensor(cm[0]), torch.tensor(ca[1] / cm[1]), torch.tensor(ca[0]))
    final = [ours(f'{r}__block_-1_{s}') for r in ('new_base', 'new_base_soft') for s in (0, 1)]; paper = [paper_net('block', k) for k in range(5)]; pos = np.flatnonzero(have)[:a.limit or None]; o = {}
    for nm, c in (('raw', None), ('matched', match)):
        (P, Q), F = run([final, paper], S, M, pos, c, nm == 'matched'); o.update({f'P_{nm}': P, f'paper_{nm}': Q}); print('Melbourne', nm, len(pos), f'{(time.time() - t) / 60:.1f} min', flush=True)
    np.savez(f'{W}/melb{sfx}.npz', row=pos, F=F, classes=sp, **o); del final, paper; torch.cuda.empty_cache(); R, P, Q = [], [], []
    for f in range(g.lodo.max() + 1):
        q = g[(g.lodo == f) & (g.pos >= 0) & g.checked & ~g.suspect & (g.y >= 0)]; q = q[[SA.has(p) for p in q.pos]]; q = q.iloc[:a.limit or None]; (u, v), _ = run([[ours(f'new_base__lodo_{f}_0')], [paper_net('lodo', f)]], SA, MA, q.pos.values); R.append(q.row.values); P.append(u); Q.append(v); print('ACT district', f, len(q), f'{(time.time() - t) / 60:.1f} min', flush=True)
    np.savez(f'{W}/act_may{sfx}.npz', row=np.concatenate(R), P=np.concatenate(P), P_paper=np.concatenate(Q)); print('DONE')
