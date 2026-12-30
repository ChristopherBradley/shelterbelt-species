"""Idea 52 (GPU): one network trained on Canberra's and Melbourne's trees together, against the same network trained on one city.
    m9_joint.py --cities both|act|melb --fold 0..5 [--start RUN] [--name NAME] [--epochs 8] [--limit SECONDS] [--steps N: speed test, nothing saved]
Settings, pictures and class weights are those of ../act_species_big/src/b4_net.py, so its new_base__lodo_<fold>_0 is the network trained on Canberra alone.  An epoch of `both` is an epoch of each city, mixed.
Held out in fold k: ACT district k and a sixth of Melbourne's 500 m squares (Melbourne trees within 30 m of those squares are used for neither).  Classes: the 49 ACT kinds and Melbourne's 60 kinds with 50 trees or more, together.
Melbourne has three pictures (2018-05, 2019-02, 2020-05), each a survey of its own.  --start: begin from the weights of a network of b4_net.py.  Restartable.
-> yearend/gpu/joint/<name>_<fold>/  act.npz and melb.npz (row, P over all classes), net.pt, done.json"""
import argparse, copy, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src')
import store                                                          # noqa: E402
from b3_windows import CAPS, METRES                                   # noqa: E402
from b4_net import DEV, Crowns, Net, W as A, prepare, table           # noqa: E402
M = '/scratch/xe2/cb8590/melbourne_trees'; OUT = os.environ.get('JOINT', '/scratch/xe2/cb8590/yearend/gpu/joint'); PICS = ('2018-05', '2019-02', '2020-05'); SQ, GAP = 500, 30


class Joint(Net):
    """As Net, but empty pictures are not sent through the network."""
    def forward(self, x, ok, date):
        B, D = ok.shape; k = ok.flatten(); v = self.b(x[k]); f = torch.zeros(B * D, v.shape[1], device=v.device, dtype=v.dtype).index_copy(0, k.nonzero()[:, 0], v).view(B, D, -1) + self.e[date]
        w = self.a(f)[..., 0].float().masked_fill(~ok, -1e4).softmax(1).to(f.dtype); return self.h((f * w[..., None]).sum(1))


class Two(Dataset):
    """Canberra's crowns, then Melbourne's.  Melbourne's pictures are dates 7 to 9; the fourth place stays empty."""
    def __init__(self, act, melb):
        self.a, self.m = act, melb

    def __len__(self):
        return len(self.a) + len(self.m)

    def __getitem__(self, i):
        if i < len(self.a):
            return *self.a[i], 0
        x, m, h, d, y = self.m[i - len(self.a)]; k = 4 - len(d); return np.pad(x, ((0, k), (0, 0), (0, 0), (0, 0))), m, np.pad(h, (0, k)), np.pad(d + len(CAPS), (0, k)), y, 1


def melbourne():
    """Trees of the 60 kinds, their class name, square and fold."""
    o = pd.read_parquet(f'{M}/crowns.parquet'); o['lab'] = np.where(o.kind != '', o.kind, o.name); v = o.lab.value_counts(); o['pos'] = np.arange(len(o)); o = o[o.lab.isin(v[(v >= 50) & ~v.index.str.contains(r'sp\.|spp\.|unknown', case=False)].index)].copy()
    cell = lambda x, y: (x // SQ).astype(int) * 100000 + (y // SQ).astype(int); o['cell'] = cell(o.x, o.y); u = np.random.default_rng(1).permutation(np.unique(o.cell)); f = dict(zip(u, np.arange(len(u)) % 6)); o['fold'] = o.cell.map(f)      # noqa: E731
    o['near'] = [{f.get(c, -1) for c in q} for q in np.stack([cell(o.x + a, o.y + b) for a in (-GAP, 0, GAP) for b in (-GAP, 0, GAP)], 1)]; return o


def classes():
    g, sp, _ = table(); sp = [s.replace('_', ' ') for s in sp]; o = melbourne(); ml = sorted(o.lab.unique()); al = sp + [k for k in ml if k not in sp]; o['y'] = o.lab.map({k: i for i, k in enumerate(al)}); return g, o, al, len(sp), np.array([al.index(k) for k in ml])


def weight(y, C):
    """As in b4_net: chance of being drawn and loss weight, each the inverse root of the number of trees."""
    n = np.bincount(y, minlength=C); w = np.where(n > 0, np.maximum(n, 1) ** -.5, 0); c = w / (w * n).sum() * n.sum(); return w[y] / w[y].sum(), torch.tensor(c / (np.sum(c * n * w) / np.sum(n * w)), dtype=torch.float32, device=DEV)


def predict(net, dl, z0):
    net.eval(); P = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for x, m, ok, d, *_ in dl:
            x = prepare(x, m, z0, False); ok, d = ok.to(DEV), d.to(DEV); P.append(sum(net(v, ok, d).float().softmax(1) for v in (x, x.flip(-1), x.flip(-2), x.transpose(-1, -2))).cpu().numpy() / 4)
    return np.concatenate(P)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); add = ap.add_argument; add('--cities', default='both'); add('--fold', type=int, default=0); add('--start', default=''); add('--name', default=''); add('--epochs', type=int, default=8); add('--bs', type=int, default=32); add('--lr', type=float, default=1e-4); add('--limit', type=int, default=0); add('--steps', type=int, default=0); a = ap.parse_args()
    t0 = time.time(); tag = f'{a.name or a.cities}_{a.fold}'; D = f'{OUT}/{tag}'; nw = max(int(os.environ.get('PBS_NCPUS', 12)) - 1, 1); z0 = 24. / METRES; TA, TM = a.cities != 'melb', a.cities != 'act'
    if os.path.exists(f'{D}/done.json'):
        print(tag, 'is done'); raise SystemExit
    g, o, al, nA, ml = classes(); C = len(al); rows = np.array(json.load(open(f'{A}/win/new/meta.json'))['rows']); pos = np.full(len(g), -1); pos[rows] = np.arange(len(rows)); g['pos'] = pos
    S = [store.Store(f'{A}/win/new/{c}') for c in CAPS] if TA else []; MA = np.load(f'{A}/win/new/masks.npy') if TA else None; T = [store.Store(f'{M}/win/{c}') for c in PICS]; MM = np.load(f'{M}/win/masks.npy')
    tr = te = g.iloc[:0]
    if TA:
        have = np.any([np.diff(s.off) > 0 for s in S], 0); use = (g.pos >= 0) & (g.y >= 0) & g.checked & ~g.suspect; use &= have[g.pos.clip(0)]; tr = g[use & (g.lodo != a.fold)]; te = g[(g.pos >= 0) & (g.y >= 0) & g.checked & (g.lodo == a.fold)]
    tm = o[[a.fold not in q for q in o.near]] if TM else o.iloc[:0]; tt = o[o.fold == a.fold]; print(tag, 'classes', C, '| training trees: ACT', len(tr), 'Melbourne', len(tm), '| held out', len(te), len(tt), '| Melbourne trees near the squares left out:', len(o) - len(tm) - len(tt), flush=True)
    WT = [weight(tr.y.values, C) if TA else None, weight(tm.y.values, C) if TM else None]; torch.manual_seed(a.fold + 7); spe = (len(tr) + len(tm)) // a.bs; total = a.epochs * spe
    net = Joint('base', len(CAPS) + len(PICS), C)
    if a.start:                                                       # the picture network and the attention over dates of a network trained on ACT trees that leaves out the same district
        z = torch.load(f'{A}/runs/{a.start}/net.pt', map_location='cpu'); e = net.e.data; e[:len(CAPS)] = z['e']; e[len(CAPS):] = z['e'].float().mean(0); net.load_state_dict({**{k: v.float() for k, v in z.items() if k[0] in 'ab'}, 'e': e}, strict=False)
    net = net.to(DEV).to(memory_format=torch.channels_last); head = [net.e, *net.a.parameters(), *net.h.parameters()]; opt = torch.optim.AdamW([dict(params=list(net.b.parameters()), k=a.lr), dict(params=head, k=1e-3)], lr=1., weight_decay=.05); ema = copy.deepcopy(net).eval(); [p.requires_grad_(False) for p in ema.parameters()]
    sc = torch.cuda.amp.GradScaler(); it = ep0 = 0; hist = []; ck = f'{D}/last.pt'
    if os.path.exists(ck) and not a.steps:
        z = torch.load(ck, map_location='cpu'); net.load_state_dict(z['net']); ema.load_state_dict(z['ema']); opt.load_state_dict(z['opt']); sc.load_state_dict(z['sc']); it, ep0, hist = z['it'], z['ep'], z['hist']
    print('steps', total, '| from epoch', ep0, '| loaded', round(time.time() - t0), 's on', torch.cuda.get_device_name(), flush=True)
    for ep in range(ep0, a.epochs):
        net.train(); rng = np.random.default_rng(ep); dr = [rng.choice(len(q), len(q), replace=True, p=w[0]) if w else np.zeros(0, int) for q, w in zip((tr, tm), WT)]; L = np.zeros(3); te0 = time.time(); np_ = 0
        ds = Two(Crowns(S, MA, tr.pos.values[dr[0]], tr.y.values[dr[0]], 256, 4), Crowns(T, MM, tm.pos.values[dr[1]], tm.y.values[dr[1]], 256))
        for i, (x, m, ok, d, y, c) in enumerate(DataLoader(ds, a.bs, shuffle=True, drop_last=True, num_workers=nw, pin_memory=True, prefetch_factor=4, worker_init_fn=lambda i: np.random.seed((torch.initial_seed() + i) % 2**32))):
            f = min(1, (it + 1) / (.1 * total)) * (.5 * (1 + math.cos(math.pi * min(1, it / total))) if it > .1 * total else 1)
            for q in opt.param_groups:
                q['lr'] = q['k'] * f
            np_ += int(ok.sum()); x = prepare(x, m, z0, True); y = y.to(DEV)
            with torch.autocast('cuda', dtype=torch.float16):
                p = net(x, ok.to(DEV), d.to(DEV))
            l = [F.cross_entropy(p[c == j].float(), y[c == j], weight=WT[j][1], label_smoothing=.1) if (c == j).any() else p.new_zeros(()).float() for j in (0, 1)]; s = (c == 1).float().mean().item(); l = l[0] * (1 - s) + l[1] * s
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); it += 1; e = min(.999, (1 + it) / (10 + it))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), [q.detach() for q in net.parameters()], 1 - e)
            L += (l.item(), 1, 0) if i % 20 == 0 else 0
            if i in (100, 300) or i % 1000 == 999:
                print(f'  epoch {ep} step {i + 1}/{spe} loss {L[0] / L[1]:.3f} {np_ / (time.time() - te0):.0f} pictures/s, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB', flush=True)
            if a.steps and it >= a.steps:
                raise SystemExit('speed test done')
        os.makedirs(D, exist_ok=True); hist.append(dict(epoch=ep, loss=round(L[0] / L[1], 4), minutes=round((time.time() - te0) / 60, 1))); print(tag, hist[-1], flush=True); torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), it=it, ep=ep + 1, hist=hist), ck + '.t'); os.replace(ck + '.t', ck)
        if a.limit and ep + 1 < a.epochs and (time.time() - t0) * (1 + 1.3 / (ep - ep0 + 1)) > a.limit:
            print('stopping here so the job ends in time; submit it again to go on'); raise SystemExit(3)
    r = dict(tag=tag, args=vars(a), hist=hist, classes=al, act_classes=nA, melb_classes=ml.tolist(), train=[len(tr), len(tm)])
    for nm, q, s, k, w in (('act', te, S, MA, 0), ('melb', tt, T, MM, 1)):
        if len(q) and (TA if nm == 'act' else True):
            e = Crowns([], None, [], [], 256); ds = Two(Crowns(s, k, q.pos.values, q.y.values, 256), e) if w == 0 else Two(e, Crowns(s, k, q.pos.values, q.y.values, 256)); P = predict(ema, DataLoader(ds, 24, num_workers=nw, pin_memory=True), z0); own = np.arange(nA) if w == 0 else ml; hit = own[P[:, own].argmax(1)] == q.y.values
            np.savez_compressed(f'{D}/{nm}.npz', row=q.row.values if w == 0 else q.pos.values, P=P.astype(np.float16)); r[nm] = dict(n=len(q), right=round(float(hit.mean()), 4), kinds_right=round(float(pd.Series(hit).groupby(q.y.values).mean().mean()), 4)); print(tag, nm, r[nm], flush=True)
    torch.save({q: u.half() if u.is_floating_point() else u for q, u in ema.state_dict().items()}, f'{D}/net.pt'); r['minutes'] = round((time.time() - t0) / 60, 1); json.dump(r, open(f'{D}/done.json', 'w'), indent=1); os.remove(ck); print(tag, 'DONE', r['minutes'], 'min', flush=True)
