"""Step 4: the bigger network.  One picture network shared by all surveys, the crown outline as a fourth channel, attention over dates (as the paper's MultiDate), but a larger network, all named crowns and more species.
    b4_net.py train --set new --model base --fold 0 [--scheme block] [--val] [--seed 0] [--epochs 8] [--limit SECONDS]
    b4_net.py collect --run NAME [--scheme block]
Classes: species with at least 80 checked crowns in at least 5 blocks.  Scores that compare with the paper: its own held-out crowns with checked names, the answer limited to its 24 classes.
--skip 1-3 leaves two folds out and predicts both; --soft RUN trains on doubted names (see soft_names), with the --skip runs of that name as the second opinion.
--val leaves the next fold out as well and scores that one, for choosing settings without touching the held-out fold.  --fold -1: every crown, for the final map.  Restartable."""
import argparse, copy, json, math, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
import store
W = '/scratch/xe2/cb8590/act_species_big'; OLD = '/scratch/xe2/cb8590/act_species_paper/models/pretrained'; DEV = 'cuda'
NETS = dict(tiny='convnext_tiny.fb_in22k_ft_in1k', small='convnext_small.fb_in22k_ft_in1k', base='convnext_base.fb_in22k_ft_in1k', large='convnext_large.fb_in22k_ft_in1k', dinol='vit_large_patch14_reg4_dinov2.lvd142m', dinob='vit_base_patch14_reg4_dinov2.lvd142m')
MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)


def weights(name):
    for d in (f'{W}/models/pretrained', OLD):
        if os.path.exists(f'{d}/{name}.safetensors'):
            return f'{d}/{name}.safetensors'
    raise SystemExit(f'no weights for {name}')


class Net(nn.Module):
    def __init__(self, model, dates, n, drop_path=.2, pretrained=True):
        import timm
        super().__init__(); name = NETS[model]; vit = name.startswith('vit'); kw = dict(img_size=224) if vit else {}
        self.b = timm.create_model(name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path, **(dict(pretrained_cfg_overlay=dict(file=weights(name))) if pretrained else {}), **kw); c = self.b.patch_embed.proj if vit else self.b.stem[0]
        k = nn.Conv2d(4, c.out_channels, c.kernel_size, c.stride)
        with torch.no_grad():
            k.weight.zero_(); k.weight[:, :3] = c.weight; k.bias.copy_(c.bias)
        if vit:
            self.b.patch_embed.proj = k
        else:
            self.b.stem[0] = k
        d = self.b.num_features; self.e = nn.Parameter(torch.zeros(dates, d)); self.a = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1)); self.h = nn.Sequential(nn.LayerNorm(d), nn.Dropout(.3), nn.Linear(d, n))

    def forward(self, x, ok, date):
        B, D = ok.shape; f = self.b(x).view(B, D, -1) + self.e[date]; w = self.a(f)[..., 0].float().masked_fill(~ok, -1e4).softmax(1).to(f.dtype); return self.h((f * w[..., None]).sum(1))


class Crowns(Dataset):
    """Pictures of `nd` random surveys (0 = all) of each crown, its mask and its class."""
    def __init__(self, S, M, pos, y, px, nd=0):
        self.S, self.M, self.pos, self.y, self.px, self.nd = S, M, pos, y, px, nd

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        p = self.pos[i]; h = np.array([s.has(p) for s in self.S]); d = np.arange(len(self.S))
        if self.nd:
            g = d[h]; g = np.random.permutation(g if len(g) else d)[:self.nd]; d = np.sort(np.r_[g, np.random.choice(g, self.nd - len(g))]) if len(g) < self.nd else np.sort(g)
        X = np.zeros((len(d), self.px, self.px, 3), np.uint8)
        for j, k in enumerate(d):
            if h[k]:
                X[j] = self.S[k].get(p)
        return X, np.unpackbits(self.M[p], axis=-1), h[d], d, self.y[i]


def grid(B, D, z0, train, dev):
    """Sampling grids: the 24 m window, with one flip, turn, zoom and shift for all dates of a crown when training."""
    r = lambda *s: torch.rand(*s, device=dev); th = torch.zeros(B, 2, 3, device=dev)      # noqa: E731
    if train:
        a = torch.randint(4, (B,), device=dev) * np.pi / 2 + (r(B) - .5) * .35; z = z0 / (.85 + .3 * r(B)); fl = (r(B) < .5).float() * 2 - 1
        th[:, 0, 0] = a.cos() * z * fl; th[:, 0, 1] = -a.sin() * z; th[:, 1, 0] = a.sin() * z * fl; th[:, 1, 1] = a.cos() * z; th[:, :, 2] = (r(B, 2) - .5) * .12
    else:
        th[:, 0, 0] = th[:, 1, 1] = z0
    return F.affine_grid(th.repeat_interleave(D, 0), (B * D, 3, 224, 224), align_corners=False)


def prepare(x, m, z0, train):
    B, D = x.shape[:2]; x = x.to(DEV, non_blocking=True).flatten(0, 1).permute(0, 3, 1, 2).float() / 255; m = m.to(DEV, non_blocking=True).float()[:, None].repeat_interleave(D, 0); g = grid(B, D, z0, train, DEV); n = B * D
    x = F.grid_sample(x, g, mode='bilinear', padding_mode='reflection', align_corners=False); m = F.grid_sample(m, g, align_corners=False)
    if train:
        r = lambda *s: torch.rand(*s, device=DEV)      # noqa: E731
        x = x * (.8 + .4 * r(n, 1, 1, 1)) * (.93 + .14 * r(n, 3, 1, 1)); mu = x.mean((1, 2, 3), keepdim=True); x = ((x - mu) * (.8 + .4 * r(n, 1, 1, 1)) + mu).clamp(0, 1)
    return torch.cat([(x - MEAN.to(DEV)) / STD.to(DEV), m], 1).to(memory_format=torch.channels_last)


def predict(net, dl, z0, tta=4):
    net.eval(); P = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for x, m, ok, d, _ in dl:
            x = prepare(x, m, z0, False); ok, d = ok.to(DEV), d.to(DEV); P.append(sum(net(v, ok, d).float().softmax(1) for v in (x, x.flip(-1), x.flip(-2), x.transpose(-1, -2))[:tta]).cpu().numpy() / tta)
    return np.concatenate(P)


def table():
    g = pd.read_parquet(f'{W}/labels/named.parquet'); c = g[g.checked].groupby('species').agg(n=('row', 'size'), b=('block', 'nunique')); sp = np.array(sorted(c[(c.n >= 80) & (c.b >= 5)].index)); core = np.isin(sp, g.cls[g.cls != ''].unique()); g['y'] = pd.Series(np.arange(len(sp)), index=sp).reindex(g.species).fillna(-1).astype(int).values
    assert core.sum() == (g.cls[g.cls != '']).nunique(); g['lodo'] = pd.factorize(g.dist6, sort=True)[0]
    g['suspect'] = (g.species == 'Pinus_radiata') & g.ux.between(692775, 694656) & g.uy.between(6094456, 6095192)      # Haig Park: 21 of 28 seen from the street, and the winter pictures, look like cedars. Not used for training
    q = pd.read_parquet('/scratch/xe2/cb8590/act_species_paper/labels/name_quality.parquet').set_index('row').checked; g['paper_checked'] = (g.paper_row >= 0) & q.reindex(g.paper_row).fillna(False).astype(bool).values; return g, sp, core


def scores(g, P, sp, core):
    """g: held-out crowns, P their probabilities.  paper: exactly the crowns the paper scored;  paper_nohaig: without the Haig Park pines;  all24: every checked crown of its 24 classes;  every: every checked crown and class."""
    m = (g.y >= 0).values; g, P = g[m], P[m]
    o = {}; y = g.y.values
    for nm, k in (('paper', g.paper_checked.values), ('paper_nohaig', (g.paper_checked & ~g.suspect).values), ('all24', (g.checked & (g.cls != '')).values)):
        q = np.where(core, P[k], -1).argmax(1); gen = lambda v: np.array([s.split('_')[0] for s in sp[v]]); o[nm] = dict(n=int(k.sum()), f1=round(f1_score(y[k], q, average='macro', labels=np.unique(y[k])), 4), acc=round(float((y[k] == q).mean()), 4), f1_genus=round(f1_score(gen(y[k]), gen(q), average='macro', labels=np.unique(gen(y[k]))), 4), acc_genus=round(float((gen(y[k]) == gen(q)).mean()), 4))      # noqa: E731
    k = g.checked.values; y, P = y[k], P[k]; q = np.argsort(-P, 1)[:, :3]; o['every'] = dict(n=len(y), f1=round(f1_score(y, q[:, 0], average='macro', labels=np.unique(y)), 4), acc=round(float((y == q[:, 0]).mean()), 4), top3=round(float((q == y[:, None]).any(1).mean()), 4)); return o


def soft_names(a, g, k, sp, tr, eps=.3):
    """Chance of every species for each training crown, from its register name and from networks that saw neither the crown nor the held-out fold.
    A register name is taken as right with chance 1 - eps, otherwise as drawn from the names of the same leaf habit (the leaf habit itself was checked).
    The networks are trained as if every species were equally common, so their chances are multiplied by how common each one is.
    eps .3: before the leaf habit check 24-26 % of the names had the wrong habit, so about as many wrong names should be left within a habit."""
    C = len(sp); P = np.full((len(g), C), np.nan, np.float32); at = pd.Series(np.arange(len(g)), index=g.row.values)
    for j in sorted(set(k[k >= 0]) - {a.fold}):
        z = np.load(f'{W}/runs/{a.soft}__{a.scheme}_' + (f'{j}' if a.fold < 0 else f'{min(j, a.fold)}-{max(j, a.fold)}') + '_0/pred.npz'); i = at[z['row']].values; m = k[i] == j; P[i[m]] = z['P'][m]
    P = P[at[tr.row.values].values]; assert np.isfinite(P).all(); y = tr.y.values; ev = np.array([tr.habit.values[y == c].mean() > .5 if (y == c).any() else False for c in range(C)]); n = np.bincount(y, minlength=C); same = ev[:, None] == ev[None]
    prior = n / np.array([n[ev == e].sum() for e in ev]); T = same * eps * prior[None] + np.eye(C) * (1 - eps); Q = (P + 1e-6) * n[None] * T[:, y].T; Q /= Q.sum(1, keepdims=True); q = Q[np.arange(len(y)), y]                 # T[true, recorded]
    print(f'names doubted: mean trust {q.mean():.3f}, under half {(q < .5).mean():.3f}; evergreen classes {ev.sum()} of {C}', flush=True); return Q.astype(np.float32)


def train(a):
    run = a.run or f'{a.set}_{a.model}' + ('_val' if a.val else ''); tag = f'{run}__{a.scheme}_{a.skip or a.fold}_{a.seed}'; D = f'{W}/runs/{tag}'; os.makedirs(D, exist_ok=True)
    if os.path.exists(f'{D}/done.json'):
        print(tag, 'is done'); return
    t0 = time.time(); g, sp, core = table(); meta = json.load(open(f'{W}/win/{a.set}/meta.json')); rows = np.array(meta['rows']); z0 = 24. / meta['metres']; pos = np.full(len(g), -1); pos[rows] = np.arange(len(rows)); g['pos'] = pos
    S = [store.Store(f'{W}/win/{a.set}/{c}') for c in meta['caps']]; M = np.load(f'{W}/win/{a.set}/masks.npy'); k = g.lodo.values if a.scheme == 'lodo' else g.fold.values; have = np.any([np.diff(s.off) > 0 for s in S], 0); use = (g.pos >= 0) & (g.y >= 0) & g.checked & ~g.suspect; use &= have[g.pos.clip(0)]
    v = (a.fold + 1) % (k.max() + 1); out = np.zeros(len(g), bool) if a.fold < 0 else (k == a.fold) | (a.val & (k == v)); tr = g[use & ~out]; te = g[(g.pos >= 0) & (k == (v if a.val else a.fold))] if a.fold >= 0 else g.iloc[:0]
    te = te[te.y >= 0] if a.val else te
    if a.skip:
        out = np.isin(k, [int(q) for q in a.skip.split('-')]); tr = g[use & ~out]; te = g[(g.pos >= 0) & out]
    soft = soft_names(a, g, k, sp, tr) if a.soft else None
    n = np.bincount(tr.y, minlength=len(sp)); w = np.where(n > 0, np.maximum(n, 1) ** -.5, 0); cw = torch.tensor(w / (w * n).sum() * n.sum(), dtype=torch.float32); cw = cw / (np.sum(cw.numpy() * n * w) / np.sum(n * w)); torch.manual_seed(a.seed * 1000 + a.fold + 7)
    steps_ep = min(len(tr), a.per_epoch or len(tr)) // a.bs; total = a.epochs * steps_ep; net = Net(a.model, len(S), len(sp), a.drop_path).to(DEV).to(memory_format=torch.channels_last)
    if a.ckpt:
        net.b.set_grad_checkpointing(True)
    head = [net.e, *net.a.parameters(), *net.h.parameters()]; ids = set(map(id, head)); opt = torch.optim.AdamW([dict(params=[p for p in net.b.parameters()], k=a.lr), dict(params=head, k=1e-3)], lr=1., weight_decay=.05); ema = copy.deepcopy(net).eval(); [p.requires_grad_(False) for p in ema.parameters()]
    sc = torch.cuda.amp.GradScaler(); it = ep0 = 0; hist = []; ck = f'{D}/last.pt'
    if os.path.exists(ck):
        z = torch.load(ck, map_location='cpu'); net.load_state_dict(z['net']); ema.load_state_dict(z['ema']); opt.load_state_dict(z['opt']); sc.load_state_dict(z['sc']); it, ep0, hist = z['it'], z['ep'], z['hist']
    print(tag, 'classes', len(sp), 'of them in the paper', core.sum(), '| training crowns', len(tr), '| scored crowns', len(te), '| steps', total, '| loaded', round(time.time() - t0), 's', flush=True); cw = cw.to(DEV); nw = max(int(os.environ.get('PBS_NCPUS', 12)) - 1, 1); y = tr.y.values
    for ep in range(ep0, a.epochs):
        net.train(); rng = np.random.default_rng(a.seed * 100 + ep); p = w[y] / w[y].sum(); b = rng.choice(len(tr), steps_ep * a.bs, replace=steps_ep * a.bs > (p > 0).sum() * .5, p=p); dl = DataLoader(Crowns(S, M, tr.pos.values[b], y[b] if soft is None else soft[b], meta['px'], a.dates), a.bs, shuffle=True, drop_last=True, num_workers=nw, pin_memory=True, prefetch_factor=4, worker_init_fn=lambda i: np.random.seed((torch.initial_seed() + i) % 2**32)); L = 0.; te0 = time.time()
        for i, (x, m, ok, d, t) in enumerate(dl):
            f = min(1, (it + 1) / (.1 * total)) * (.5 * (1 + math.cos(math.pi * min(1, it / total))) if it > .1 * total else 1)
            for q in opt.param_groups:
                q['lr'] = q['k'] * f
            x = prepare(x, m, z0, True)
            with torch.autocast('cuda', dtype=torch.float16):
                o = net(x, ok.to(DEV), d.to(DEV))
            l = F.cross_entropy(o.float(), t.to(DEV), weight=cw, label_smoothing=.1); opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); it += 1; e = min(.999, (1 + it) / (10 + it))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in net.parameters()], 1 - e)
            if i % 20 == 0:
                L += l.item()
            if i == 100 or i % 1000 == 999:
                print(f'  epoch {ep} step {i + 1}/{steps_ep} loss {L / (i // 20 + 1):.3f} {(i + 1) * a.bs * a.dates / (time.time() - te0):.0f} pictures/s, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB', flush=True)
        hist.append(dict(epoch=ep, loss=round(L / (i // 20 + 1), 4), minutes=round((time.time() - te0) / 60, 1))); print(tag, hist[-1], flush=True); torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), it=it, ep=ep + 1, hist=hist), ck + '.t'); os.replace(ck + '.t', ck)
        if a.limit and ep + 1 < a.epochs and (time.time() - t0) * (1 + 1.3 / (ep - ep0 + 1)) > a.limit:
            print('stopping here so the job ends in time; submit it again to go on'); return
    r = dict(tag=tag, args=vars(a), hist=hist, classes=sp.tolist(), core=core.tolist(), train=len(tr))
    if len(te):
        P = predict(ema, DataLoader(Crowns(S, M, te.pos.values, te.y.values, meta['px']), 24, num_workers=nw, pin_memory=True), z0, a.tta); np.savez_compressed(f'{D}/pred.npz', row=te.row.values, P=P.astype(np.float16)); r['scores'] = scores(te, P, sp, core); print(tag, json.dumps(r['scores']), flush=True)
    torch.save({q: u.half() if u.is_floating_point() else u for q, u in ema.state_dict().items()}, f'{D}/net.pt'); r['minutes'] = round((time.time() - t0) / 60, 1); json.dump(r, open(f'{D}/done.json', 'w'), indent=1); os.remove(ck); print(tag, 'DONE', r['minutes'], 'min', flush=True)


def collect(a):
    import glob
    g, sp, core = table(); k = g.lodo.values if a.scheme == 'lodo' else g.fold.values; P = np.zeros((len(g), len(sp)), np.float32); c = np.zeros(len(g), int)
    for f in sorted(glob.glob(f'{W}/runs/{a.run}__{a.scheme}_*/pred.npz')):
        z = np.load(f); P[z['row']] += z['P']; c[z['row']] += 1
    m = c > 0; s = scores(g[m], P[m] / c[m, None], sp, core); print(a.run, a.scheme, 'folds', sorted(set(k[c > 0])), json.dumps(s, indent=1)); json.dump(s, open(f'{W}/runs/{a.run}__{a.scheme}.json', 'w'), indent=1); np.savez_compressed(f'{W}/runs/{a.run}__{a.scheme}.npz', P=(P / np.maximum(c, 1)[:, None]).astype(np.float16), n=c, classes=sp)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what'); A = ap.add_argument
    A('--set', default='new'); A('--model', default='base'); A('--fold', type=int, default=0); A('--scheme', default='block'); A('--seed', type=int, default=0); A('--epochs', type=int, default=8); A('--bs', type=int, default=32); A('--dates', type=int, default=4); A('--lr', type=float, default=1e-4); A('--drop_path', type=float, default=.2)
    A('--per_epoch', type=int, default=0); A('--val', action='store_true'); A('--ckpt', action='store_true'); A('--limit', type=int, default=0); A('--run', default=''); A('--skip', default=''); A('--soft', default=''); A('--tta', type=int, default=4); a = ap.parse_args(); globals()[a.what](a)
