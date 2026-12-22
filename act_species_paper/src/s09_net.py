"""Step 9: networks.

embed  KIND                frozen DINOv2 ViT-B/14 features of every 24 m window: class token, mean of the patch tokens inside
                           the crown, mean of the patch tokens outside it (apart from the crown: the surroundings only)
probe  KIND PART           linear classifier on the frozen features of all dates (PART: cls, crown, outside)
fine   KIND SCHEME G ...   ConvNeXt-T fine-tuned end to end on all dates of a crown for held-out groups G
collect KIND               join the fine-tuned folds into one prediction file
series SRC                 temporal CNN on the monthly series of s2 / ps (all bands), three seeds averaged
Networks train on the crowns whose name passes the leaf habit check (TRAIN=checked, evalu.py) and predict every held-out crown.
Settings are fixed in advance; the held-out folds are never used to choose anything. Torch env.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
import evalu as E

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cpu':
    torch.set_num_threads(int(os.environ.get('PBS_NCPUS', 4)))
MEAN = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
W = C.WORK
VIT, CNX = 'vit_base_patch14_reg4_dinov2.lvd142m', 'convnext_tiny.fb_in22k_ft_in1k'


def backbone(name, **kw):
    import timm
    return timm.create_model(name, pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(file=f'{W}/models/pretrained/{name}.safetensors'), **kw)


def load(kind, ram=False):
    A = np.load(f'{W}/chips/{kind}_win.npy', mmap_mode=None if ram else 'r'); B = np.load(f'{W}/chips/{kind}_mask.npy', mmap_mode=None if ram else 'r')
    return A, B, np.load(f'{W}/chips/{kind}_ok.npy')


def to_gpu(a, b):
    """uint8 windows and packed masks -> normalised 224 px images and masks."""
    x = torch.from_numpy(np.ascontiguousarray(a)).to(DEV, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    m = torch.from_numpy(np.unpackbits(np.ascontiguousarray(b), axis=-1)).to(DEV).float()[:, None]
    if x.shape[-1] != 224:
        x = F.interpolate(x, size=224, mode='bicubic', align_corners=False).clamp(0, 1); m = F.interpolate(m, size=224, mode='nearest')
    return x, m


def class_weights(y, n):
    c = np.bincount(y, minlength=n); return torch.tensor(c.sum() / n / np.maximum(c, 1), dtype=torch.float32, device=DEV)


# ---------------------------------------------------------------- frozen features
def embed(kind):
    A, B, ok = load(kind); n, D = ok.shape; m = backbone(VIT, img_size=224).to(DEV).eval(); mean, std = MEAN.to(DEV), STD.to(DEV)
    out = np.zeros((n, D, 3, 768), np.float16); bs = 128; t0 = time.time()
    with torch.no_grad():
        for d in range(D):
            for i in range(0, n, bs):
                x, k = to_gpu(A[i:i + bs, d], B[i:i + bs, d])
                with torch.autocast(DEV, dtype=torch.float16 if DEV == 'cuda' else torch.bfloat16):
                    f = m.forward_features((x - mean) / std).float()
                w = F.adaptive_avg_pool2d(k, 16).flatten(1); t = f[:, 5:]           # 1 class token and 4 registers come first
                inside = (w >= .5).float(); inside = torch.where(inside.sum(1, keepdim=True) > 0, inside, w); o = (w < .05).float()
                c = (t * inside[..., None]).sum(1) / inside.sum(1, keepdim=True).clamp(1e-6); q = (t * o[..., None]).sum(1) / o.sum(1, keepdim=True).clamp(1)
                out[i:i + bs, d] = torch.stack([f[:, 0], c, q], 1).cpu().numpy()
            print(kind, 'date', d, f'{(time.time() - t0) / 60:.1f} min', flush=True)
    np.savez(f'{W}/features/{kind}_dinov2.npz', X=out, ok=ok)


def linear(Xtr, ytr, wtr, Xte, n, wd, epochs=30, bs=512, seed=0):
    torch.manual_seed(seed); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3; Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    m = nn.Linear(Xtr.shape[1], n).to(DEV); nn.init.zeros_(m.weight); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        for b in torch.randperm(len(ytr), device=DEV).split(bs):
            opt.zero_grad(); F.cross_entropy(m(F.dropout(Xtr[b], .5)), ytr[b], weight=wtr, label_smoothing=.1).backward(); opt.step()
        sch.step()
    with torch.no_grad():
        return m(Xte).softmax(1).cpu().numpy()


DATE_ORDER = {'act': [4, 0, 5, 1, 2, 3, 6], 'esri': [2, 7, 0, 1, 5, 4, 6, 3]}      # the same order as in s07: seasons spread first


def probe(kind, part, schemes=('block', 'lodo'), dates=0):
    s = E.sample(); z = np.load(f'{W}/features/{kind}_dinov2.npz'); ok = z['ok']; j = {'cls': 0, 'crown': 1, 'outside': 2}[part]
    X = z['X'][:, :, j].astype(np.float32); X = np.where(ok[..., None], X, np.nan); X = np.where(np.isnan(X), np.nanmean(X, 0)[None], X)
    X = X[:, sorted(DATE_ORDER[kind][:dates])] if dates else X; name = f'{kind}_dino_{part}' + (f'_{dates}' if dates else '')
    X = torch.tensor(X.reshape(len(X), -1), device=DEV); sp = np.array(sorted(s.species.unique())); y = np.searchsorted(sp, s.species); yt = torch.tensor(y, device=DEV)
    R = {}
    for sch in schemes:
        g = E.groups(s, sch); P = np.zeros((len(s), len(sp)), np.float32)
        for k in np.unique(g):
            tr, te = np.nonzero((g != k) & E.train_mask(s))[0], np.nonzero(g == k)[0]; rng = np.random.default_rng(k); blk = s.block.values[tr]; u = np.unique(blk)
            v = np.isin(blk, rng.choice(u, len(u) // 5, replace=False)); best = None       # weight decay chosen on inner blocks of the training folds
            for wd in (.1, 1., 10.):
                p = linear(X[tr[~v]], yt[tr[~v]], class_weights(y[tr[~v]], len(sp)), X[tr[v]], len(sp), wd)
                f = E.macro_f1_counts(y[tr[v]], p.argmax(1), len(sp)); best = max(best or (0, 0), (f, wd))
            P[te] = linear(X[tr], yt[tr], class_weights(y[tr], len(sp)), X[te], len(sp), best[1])
        R[f'{name}__{sch}'] = E.save(name, P, s, sch)
    f = f'{W}/preds/scores_probe{dates or str()}_{kind}.json'; Q = json.load(open(f)) if os.path.exists(f) else {}; Q.update(R); json.dump(Q, open(f, 'w'), indent=1)


# ---------------------------------------------------------------- fine-tuning
class MultiDate(nn.Module):
    """ConvNeXt-T shared by all dates, with the crown mask as a fourth input channel; date embeddings and attention over dates."""
    def __init__(self, dates, n):
        super().__init__(); self.b = backbone(CNX, drop_path_rate=.1); c = self.b.stem[0]; k = nn.Conv2d(4, c.out_channels, c.kernel_size, c.stride)
        with torch.no_grad():
            k.weight.zero_(); k.weight[:, :3] = c.weight; k.bias.copy_(c.bias)
        self.b.stem[0] = k; self.e = nn.Parameter(torch.zeros(dates, 768)); self.a = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.h = nn.Sequential(nn.LayerNorm(768), nn.Dropout(.3), nn.Linear(768, n))

    def forward(self, x, ok):
        B, D = ok.shape; f = self.b(x).view(B, D, -1) + self.e; w = self.a(f)[..., 0].masked_fill(~ok, -1e4).softmax(1)
        return self.h((f * w[..., None]).sum(1))


def augment(x, m, B, D):
    """The same flip, quarter turn, zoom and shift for all dates of a crown; colour changes drawn per image."""
    n = B * D; r = lambda *s: torch.rand(*s, device=x.device)
    a = (torch.randint(4, (B,), device=x.device) * np.pi / 2 + (r(B) - .5) * .35); z = 1 / (.85 + .3 * r(B)); fl = (r(B) < .5).float() * 2 - 1
    th = torch.zeros(B, 2, 3, device=x.device); th[:, 0, 0] = a.cos() * z * fl; th[:, 0, 1] = -a.sin() * z; th[:, 1, 0] = a.sin() * z * fl; th[:, 1, 1] = a.cos() * z; th[:, :, 2] = (r(B, 2) - .5) * .12
    g = F.affine_grid(th.repeat_interleave(D, 0), (n, 3, 224, 224), align_corners=False)
    x = F.grid_sample(x, g, padding_mode='reflection', align_corners=False); m = F.grid_sample(m, g, align_corners=False)
    x = x * (.8 + .4 * r(n, 1, 1, 1)) * (.93 + .14 * r(n, 3, 1, 1)); mu = x.mean((1, 2, 3), keepdim=True); x = (x - mu) * (.8 + .4 * r(n, 1, 1, 1)) + mu
    return x.clamp(0, 1), m


def fine(kind, scheme, held, epochs=8, B=20):
    s = E.sample(); A, M, ok = load(kind, ram=True); D = ok.shape[1]; sp = np.array(sorted(s.species.unique())); y = np.searchsorted(sp, s.species); g = E.groups(s, scheme)
    mean, std = MEAN.to(DEV), STD.to(DEV)
    for k in held:
        out = f'{W}/preds/parts/{kind}_ft__{scheme}_{k}.npz'
        if os.path.exists(out):
            continue
        torch.manual_seed(100 + k); rng = np.random.default_rng(100 + k); tr, te = np.nonzero((g != k) & E.train_mask(s))[0], np.nonzero(g == k)[0]
        net = MultiDate(D, len(sp)).to(DEV); w = class_weights(y[tr], len(sp)); steps = epochs * (len(tr) // B)
        opt = torch.optim.AdamW([dict(params=net.b.parameters(), lr=1e-4), dict(params=[net.e, *net.a.parameters(), *net.h.parameters()], lr=1e-3)], weight_decay=.05)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 1e-3], total_steps=steps, pct_start=.1); sc = torch.cuda.amp.GradScaler(enabled=DEV == 'cuda'); t0 = time.time()
        for ep in range(epochs):
            net.train(); P = rng.permutation(tr); L = 0
            for i in range(len(tr) // B):
                b = P[i * B:(i + 1) * B]; x, m = to_gpu(A[b].reshape(-1, *A.shape[2:]), M[b].reshape(-1, *M.shape[2:])); x, m = augment(x, m, B, D)
                o = torch.tensor(ok[b], device=DEV); drop = torch.rand(o.shape, device=DEV) < .2; o2 = o & ~drop; o = torch.where(o2.any(1, keepdim=True), o2, o)
                with torch.autocast(DEV, dtype=torch.float16 if DEV == 'cuda' else torch.bfloat16):
                    l = F.cross_entropy(net(torch.cat([(x - mean) / std, m], 1), o).float(), torch.tensor(y[b], device=DEV), weight=w, label_smoothing=.1)
                opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); sch.step(); L += l.item()
            print(kind, scheme, k, 'epoch', ep, 'loss', round(L / (len(tr) // B), 3), f'{(time.time() - t0) / 60:.1f} min', flush=True)
        net.eval(); Q = np.zeros((len(te), len(sp)), np.float32)
        with torch.no_grad():
            for i in range(0, len(te), 2 * B):
                b = te[i:i + 2 * B]; x, m = to_gpu(A[b].reshape(-1, *A.shape[2:]), M[b].reshape(-1, *M.shape[2:])); x = torch.cat([(x - mean) / std, m], 1); o = torch.tensor(ok[b], device=DEV)
                with torch.autocast(DEV, dtype=torch.float16 if DEV == 'cuda' else torch.bfloat16):
                    Q[i:i + 2 * B] = sum(net(v, o).float().softmax(1) for v in (x, x.flip(-1), x.flip(-2), x.transpose(-1, -2))).cpu().numpy() / 4
        os.makedirs(os.path.dirname(out), exist_ok=True); np.savez(out, P=Q, te=te); torch.save({a: v.half() for a, v in net.state_dict().items()}, f'{W}/models/{kind}_ft__{scheme}_{k}.pt')
        print(kind, scheme, k, 'held-out species macro F1', round(E.macro_f1_counts(y[te], Q.argmax(1), len(sp)), 4), f'{(time.time() - t0) / 60:.1f} min', flush=True)


def collect(kind):
    s = E.sample(); f = f'{W}/preds/scores_fine.json'; R = json.load(open(f)) if os.path.exists(f) else {}
    for sch in ('block', 'lodo'):
        g = E.groups(s, sch); P = np.zeros((len(s), s.species.nunique()), np.float32); parts = [f'{W}/preds/parts/{kind}_ft__{sch}_{k}.npz' for k in np.unique(g)]
        if all(os.path.exists(p) for p in parts):
            for p in parts:
                z = np.load(p); P[z['te']] = z['P']
            R[f'{kind}_ft__{sch}'] = E.save(f'{kind}_ft', P, s, sch)
        else:
            print(kind, sch, 'folds present', sum(os.path.exists(p) for p in parts), 'of', len(parts))
    json.dump(R, open(f, 'w'), indent=1)


# ---------------------------------------------------------------- monthly series
class TempCNN(nn.Module):
    def __init__(self, c, n, T=24, w=128):
        super().__init__(); L = []
        for i in range(3):
            L += [nn.Conv1d(c if i == 0 else w, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(.3)]
        self.f = nn.Sequential(*L); self.h = nn.Sequential(nn.Flatten(), nn.Linear(w * T, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.5), nn.Linear(256, n))

    def forward(self, x):
        return self.h(self.f(x))


def series(src, epochs=40, bs=128, seeds=3, ctx=False):
    import pandas as pd
    from s07_tabular import indices
    s = E.sample(); X, b = (np.load(f'{W}/features/s2_monthly_reg.npz')['X'], C.S2_BANDS) if src == 's2' else (np.load(f'{W}/features/ps_monthly.npz')['X3'], C.PS_BANDS)
    X = np.concatenate([X, indices(X, b)], -1)
    if ctx:                                                            # the same bands and indices for the pixels around the crown (s04b)
        q = np.load(f'{W}/features/{src}_monthly_ctx.npz')['X']; X = np.concatenate([X, q, indices(q, b)], -1)
    n, T, c = X.shape; miss = np.isnan(X[..., :1]); t = np.arange(T)
    Z = pd.DataFrame(X.transpose(1, 0, 2).reshape(T, -1)).interpolate(limit_direction='both').values.reshape(T, n, c).transpose(1, 0, 2); Z = np.where(np.isnan(Z), np.nanmean(Z, 0)[None], Z)
    sp = np.array(sorted(s.species.unique())); y = np.searchsorted(sp, s.species); yt = torch.tensor(y, device=DEV); f = f'{W}/preds/scores_series{"_ctx_" + src if ctx else str()}.json'; R = json.load(open(f)) if os.path.exists(f) else {}
    for sch in ('block', 'lodo'):
        g = E.groups(s, sch); P = np.zeros((len(s), len(sp)), np.float32)
        for k in np.unique(g):
            tr, te = np.nonzero((g != k) & E.train_mask(s))[0], np.nonzero(g == k)[0]; mu, sd = Z[tr].mean((0, 1)), Z[tr].std((0, 1)) + 1e-6
            V = torch.tensor(np.concatenate([(Z - mu) / sd, miss], -1).transpose(0, 2, 1), dtype=torch.float32, device=DEV); w = class_weights(y[tr], len(sp)); trt = torch.tensor(tr, device=DEV)
            for q in range(seeds):
                torch.manual_seed(q); m = TempCNN(c + 1, len(sp), T).to(DEV); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); st = epochs * (len(tr) // bs); sc = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=st)
                for _ in range(epochs):
                    m.train(); pr = trt[torch.randperm(len(trt), device=DEV)]
                    for i in range(len(tr) // bs):
                        j = pr[i * bs:(i + 1) * bs]; x = V[j] + .05 * torch.randn_like(V[j]); opt.zero_grad(); F.cross_entropy(m(x), yt[j], weight=w, label_smoothing=.1).backward(); opt.step(); sc.step()
                m.eval()
                with torch.no_grad():
                    P[te] += m(V[torch.tensor(te, device=DEV)]).softmax(1).cpu().numpy() / seeds
            print(src, sch, k, 'done', flush=True)
        R[f'{src}_tcnn{"_ctx" * ctx}__{sch}'] = E.save(f'{src}_tcnn{"_ctx" * ctx}', P, s, sch); json.dump(R, open(f, 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'fine':
        fine(a[1], a[2], [int(v) for v in a[3:]])
    elif a[0] == 'series_ctx':
        series(a[1], ctx=True)
    elif a[0] == 'probe':
        for part in a[2:]:
            probe(a[1], part)
    elif a[0] == 'probe_dates':                                        # crown features with 1, 2 and 4 dates
        for n in (1, 2, 4):
            probe(a[1], 'crown', ('block',), n)
    else:
        globals()[a[0]](a[1])
