"""Plant photos, step 2: a network that names about 950 plants of Canberra.
    p2_net.py --model base [--epochs 10] [--limit SECONDS]       ConvNeXt-Base: the most accurate, for naming trees in the 360 photos
    p2_net.py --model mnv3 --teacher base                        MobileNetV3-Large: small enough for the web page, taught by the labels and the big network
    p2_net.py --model base --shards 3 --epochs 2                 a short test on the first files; saved apart in models/base_s3 (--teacher base_s3 to test the small one)
Split by photographer as for the 100 plant version: photographers with fold < 25 are only for the test (their ACT photos), 25 to 29 for watching the training, the rest for training.  Restartable."""
import argparse, copy, glob, hashlib, json, math, os, time
import cv2, numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import store
W = '/scratch/xe2/cb8590/plant_photos'; PRE = '/scratch/xe2/cb8590/act_species_big/models/pretrained'; N = 4000; DEV = 'cuda'; cv2.setNumThreads(0)
NETS = dict(base='convnext_base.fb_in22k_ft_in1k', mnv3='mobilenetv3_large_100.miil_in21k_ft_in1k', effb0='efficientnet_b0.ra_in1k')
fold = lambda w: int(hashlib.md5(w.encode()).hexdigest(), 16) % 100      # noqa: E731


class Photos(Dataset):
    def __init__(self, S, idx, y, train, px=224):
        self.S, self.i, self.y, self.t, self.px = S, idx, y, train, px

    def __len__(self):
        return len(self.i)

    def __getitem__(self, j):
        i = self.i[j]; a = self.S[i // N].get(i % N); h, w = a.shape[:2]; p = self.px
        if self.t:
            for _ in range(10):
                s = h * w * np.random.uniform(.3, 1); r = np.exp(np.random.uniform(np.log(.75), np.log(1.333))); cw, ch = int(round((s * r) ** .5)), int(round((s / r) ** .5))
                if cw <= w and ch <= h:
                    break
            else:
                cw = ch = min(h, w)
            x, y = np.random.randint(w - cw + 1), np.random.randint(h - ch + 1); a = cv2.resize(a[y:y + ch, x:x + cw], (p, p), interpolation=cv2.INTER_AREA if cw > p else cv2.INTER_LINEAR)
            a = a[:, ::-1] if np.random.rand() < .5 else a
        else:
            c = int(min(h, w) * .9); y, x = (h - c) // 2, (w - c) // 2; a = cv2.resize(a[y:y + c, x:x + c], (p, p), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(a), self.y[i]


def norm(x, mean, std, train):
    x = x.to(DEV, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    if train:
        n = len(x); r = lambda *s: torch.rand(*s, device=DEV)      # noqa: E731
        x = x * (.7 + .6 * r(n, 1, 1, 1)) * (.92 + .16 * r(n, 3, 1, 1)); g = x.mean(1, keepdim=True); x = g + (x - g) * (.7 + .6 * r(n, 1, 1, 1)); m = x.mean((1, 2, 3), keepdim=True); x = ((x - m) * (.7 + .6 * r(n, 1, 1, 1)) + m).clamp(0, 1)
    return ((x - mean) / std).to(memory_format=torch.channels_last)


def settle(net, S, idx, y, mean, std, nw, n=20000):
    """Batch norm statistics of the averaged network itself, from training photos cut as for scoring.  (With those of the network it is averaged from, the small one fell from 82 to 55 %.)"""
    B = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    if not B:
        return
    for m in B:
        m.reset_running_stats(); m.momentum = None
        m.train()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for x, _ in DataLoader(Photos(S, np.random.default_rng(0).choice(idx, min(n, len(idx)), replace=False), y, False), 256, num_workers=nw):
            net(norm(x, mean, std, False))
    net.eval()


def score(net, dl, mean, std, keep=False):
    net.eval(); a = b = n = 0; O = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for x, y in dl:
            x = norm(x, mean, std, False); o = (net(x).float().softmax(1) + net(x.flip(-1)).float().softmax(1)) / 2; t = o.topk(3, 1)[1].cpu(); a += (t[:, 0] == y).sum().item(); b += (t == y[:, None]).any(1).sum().item(); n += len(y); O += [o.half().cpu().numpy()] if keep else []
    return dict(n=n, top1=round(a / max(n, 1), 4), top3=round(b / max(n, 1), 4)), (np.concatenate(O) if keep else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('--model', default='base'); A('--epochs', type=int, default=10); A('--bs', type=int, default=128); A('--lr', type=float, default=0); A('--teacher', default=''); A('--limit', type=int, default=0); A('--shards', type=int, default=0); a = ap.parse_args(); t0 = time.time(); torch.manual_seed(0); D = f'{W}/models/{a.model}' + (f'_s{a.shards}' if a.shards else ''); os.makedirs(D, exist_ok=True)
    R = json.load(open(f'{W}/photos/rows.json')); S = []
    for k in range(math.ceil(len(R) / N))[:a.shards or None]:
        S.append(store.Store(f'{W}/photos/s{k:04d}'))
    ok = np.concatenate([np.diff(s.off) > 0 for s in S]); R = R[:len(ok)]; f = np.array([fold(r[3]) for r in R]); act = np.array([r[2] for r in R]) == 1; keys = np.array([r[0] for r in R]); u, c = np.unique(keys[ok & (f >= 30)], return_counts=True); u = u[c >= (5 if a.shards else 30)]; ix = {q: i for i, q in enumerate(u)}; y = np.array([ix.get(q, -1) for q in keys]); ok &= y >= 0
    tr, va, te = np.flatnonzero(ok & (f >= 30)), np.flatnonzero(ok & (f >= 25) & (f < 30)), np.flatnonzero(ok & (f < 25) & act); n = np.bincount(y[tr], minlength=len(u)); nw = max(int(os.environ.get('PBS_NCPUS', 12)) - 1, 1); print(a.model, 'plants', len(u), '| train', len(tr), 'watch', len(va), 'test', len(te), 'from', len({R[i][3] for i in te}), 'photographers | loaded', round(time.time() - t0), 's', flush=True); json.dump(u.tolist(), open(f'{D}/keys.json', 'w'))
    net = timm.create_model(NETS[a.model], pretrained=True, pretrained_cfg_overlay=dict(file=f'{PRE}/{NETS[a.model]}.safetensors'), num_classes=len(u), drop_rate=.2, **(dict(drop_path_rate=.2) if a.model == 'base' else {})).to(DEV).to(memory_format=torch.channels_last); cfg = timm.data.resolve_model_data_config(net); mean, std = (torch.tensor(cfg[k], device=DEV).view(1, 3, 1, 1) for k in ('mean', 'std')); T = None
    if a.teacher:
        assert json.load(open(f'{W}/models/{a.teacher}/keys.json')) == u.tolist(); T = timm.create_model(NETS[a.teacher.split('_')[0]], num_classes=len(u)).to(DEV).to(memory_format=torch.channels_last).eval(); T.load_state_dict(torch.load(f'{W}/models/{a.teacher}/net.pt', map_location='cpu')); q = timm.data.resolve_model_data_config(T); tm, ts = (torch.tensor(q[k], device=DEV).view(1, 3, 1, 1) for k in ('mean', 'std'))
    lr = a.lr or (1e-4 if a.model == 'base' else 6e-4) ; h = set(map(id, net.get_classifier().parameters())); opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in h], k=lr), dict(params=[p for p in net.parameters() if id(p) in h], k=lr * 8)], lr=1., weight_decay=.05); sc = torch.cuda.amp.GradScaler(); ema = copy.deepcopy(net).eval(); it = ep0 = 0; hist = []; spe = len(tr) // a.bs; tot = a.epochs * spe; ck = f'{D}/last.pt'; pr = torch.tensor((n[y[tr]] ** -.5), dtype=torch.double)
    if os.path.exists(ck):
        z = torch.load(ck, map_location='cpu'); net.load_state_dict(z['net']); ema.load_state_dict(z['ema']); opt.load_state_dict(z['opt']); sc.load_state_dict(z['sc']); it, ep0, hist = z['it'], z['ep'], z['hist']
    ev = lambda i: DataLoader(Photos(S, i, y, False), 256, num_workers=nw, pin_memory=True)      # noqa: E731
    for ep in range(ep0, a.epochs):
        net.train(); torch.manual_seed(ep + 1); b = tr[torch.multinomial(pr, spe * a.bs, True).numpy()]; L = 0.; t1 = time.time()
        for i, (x, t) in enumerate(DataLoader(Photos(S, b, y, True), a.bs, num_workers=nw, pin_memory=True, drop_last=True, prefetch_factor=4, worker_init_fn=lambda i: np.random.seed((torch.initial_seed() + i) % 2**32))):
            fr = min(1, (it + 1) / 1000) * .5 * (1 + math.cos(math.pi * min(1, it / tot)))
            for q in opt.param_groups:
                q['lr'] = q['k'] * fr
            t = t.to(DEV); v = norm(x, mean, std, True)
            with torch.autocast('cuda', dtype=torch.float16):
                o = net(v)
                if T is not None:
                    with torch.no_grad():
                        z = T(((v * std + mean) - tm) / ts).float()
            l = F.cross_entropy(o.float(), t, label_smoothing=.1); l = l if T is None else .4 * l + .6 * 4 * F.kl_div((o.float() / 2).log_softmax(1), (z / 2).softmax(1), reduction='batchmean')
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.); sc.step(opt); sc.update(); it += 1; e = min(.9995, (1 + it) / (10 + it))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in net.parameters()], 1 - e); [p.copy_(q) for p, q in zip(ema.buffers(), net.buffers())]
            L += l.item() if i % 20 == 0 else 0
            if i == 100 or i % 1000 == 999:
                print(f'  epoch {ep} step {i + 1}/{spe} loss {L / (i // 20 + 1):.3f} {(i + 1) * a.bs / (time.time() - t1):.0f} photos/s', flush=True)
        settle(ema, S, tr, y, mean, std, nw); s, _ = score(ema, ev(va), mean, std); hist.append(dict(epoch=ep, loss=round(L / (i // 20 + 1), 3), **s, minutes=round((time.time() - t1) / 60, 1))); print(hist[-1], flush=True); torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), it=it, ep=ep + 1, hist=hist), ck + '.t'); os.replace(ck + '.t', ck)
        if a.limit and ep + 1 < a.epochs and (time.time() - t0) * (1 + 1.3 / (ep - ep0 + 1)) > a.limit:
            print('stopping here so the job ends in time; submit it again to go on'); raise SystemExit
    settle(ema, S, tr, y, mean, std, nw); w, _ = score(ema, ev(va), mean, std); print('WATCH', w, flush=True); s, O = score(ema, ev(te), mean, std, True); old = f'{W}/old100.json'; r = dict(hist=hist, watch=w, test=s, plants=len(u), train=len(tr))
    if os.path.exists(old):                                      # the same question as the 100 plant version: its plants only, and the answer limited to them
        k = np.isin(u, json.load(open(old))); m = k[y[te]]; q = np.argsort(-np.where(k, O[m], -1), 1)[:, :3]; r['test_old100'] = dict(plants=int(k.sum()), n=int(m.sum()), top1=round(float((q[:, 0] == y[te][m]).mean()), 4), top3=round(float((q == y[te][m][:, None]).any(1).mean()), 4))
    np.savez_compressed(f'{D}/test.npz', i=te, y=y[te], P=O); torch.save(ema.state_dict(), f'{D}/net.pt'); json.dump(r, open(f'{D}/result.json', 'w'), indent=1); print('TEST', s, r.get('test_old100'), '\nDONE', round((time.time() - t0) / 60), 'min', flush=True)
