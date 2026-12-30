"""More photos per plant, step 3: the networks of p2_net.py trained on the old and the new photos, for the same 879 plants and tested on the same photos.  GPU, one or several:
    torchrun --standalone --nproc_per_node=4 p5_more.py --model base --epochs 10 --views 1.4e6 [--limit SECONDS]
    torchrun ... p5_more.py --model mnv3 --teacher base                    the small one for the web page, taught by the new big one
    --steps N: speed test.   --tag NAME: another folder than yearend/gpu/models_more/<model>
Training photos: those of the old networks, the photos on disk by other photographers outside the ACT that no network used, and photos_more.  No photographer of a test or watch photo is in them.
An epoch is --views photos; each plant is drawn in proportion to the root of its number of photos, as before, counted up to 1,000 (so the most and the least common differ about as much as before).  Files are copied to the node's own disk first.  Restartable."""
import argparse, copy, json, math, os, shutil, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, timm, torch, torch.distributed as dist, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import store
from p2_net import N, NETS, PRE, W, Photos, fold, norm, score, settle
MORE = '/scratch/xe2/cb8590/yearend/gpu/photos_more'; OUT = '/scratch/xe2/cb8590/yearend/gpu/models_more'; TAB = '/scratch/xe2/cb8590/yearend/gpu/inat/old.parquet'


def data(keys, new=True):
    """Rows of both sets in one list (the new ones start at a whole file), class of each, and which are for training, watching and testing."""
    R = json.load(open(f'{W}/photos/rows.json')); n0 = len(R); gap = -n0 % N; Q = json.load(open(f'{MORE}/rows.json')) if new else []; files = [f'{W}/photos/s{k:04d}' for k in range((n0 + gap) // N)]; more = [f'{MORE}/s{k:04d}' for k in range(math.ceil(len(Q) / N))]; more = [f if os.path.exists(f + '_off.npy') else None for f in more]
    ix = {k: i for i, k in enumerate(keys)}; y = np.array([ix.get(r[0], -1) for r in R] + [-1] * gap + [ix.get(r[0], -1) for r in Q]); f = np.array([fold(r[3]) for r in R]); act = np.array([r[2] for r in R]) == 1
    has = np.concatenate([np.r_[np.diff(np.load(p + '_off.npy')) > 0, np.zeros(N, bool)][:N] if p else np.zeros(N, bool) for p in files + more])[:len(y)]; ok = has & (y >= 0); z = np.zeros(len(y), bool); a = np.arange(n0)
    te, va = (f < 25) & act, (f >= 25) & (f < 30); who = pd.read_parquet(TAB, columns=['i', 'observer_id']).set_index('i').observer_id.reindex(a); k = ok[:n0]; ban = set(who[(te | va) & k].dropna()) ; other = (f < 25) & ~act & ~who.isin(ban).values & who.notna().values; tr = z.copy(); tr[:n0] = (f >= 30) | (other & new); tr[n0:] = True; f = f'{MORE}/keep.npy'
    if new and os.path.exists(f):                                     # doubted names, see p4_doubt.py
        tr[n0 + gap:] &= np.load(f)
    t, v = z.copy(), z.copy(); t[:n0], v[:n0] = te, va
    return files + more, y, np.flatnonzero(ok & tr), np.flatnonzero(ok & v), np.flatnonzero(ok & t)


def here(files, rank):
    """The packed photos on the node's own disk."""
    d = f"{os.environ['PBS_JOBFS']}/p"
    if rank == 0:
        os.makedirs(d, exist_ok=True); c = [(s + e, f'{d}/{i:04d}{e}') for i, s in enumerate(files) if s for e in ('.bin', '_off.npy')]; list(ThreadPoolExecutor(12).map(lambda q: os.path.exists(q[1]) and os.path.getsize(q[0]) == os.path.getsize(q[1]) or shutil.copyfile(*q), c))
    dist.barrier(); return [store.Store(f'{d}/{i:04d}', ram=False) if s else None for i, s in enumerate(files)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('--model', default='base'); A('--epochs', type=int, default=10); A('--views', type=float, default=1.4e6); A('--bs', type=int, default=128); A('--lr', type=float, default=0); A('--teacher', default=''); A('--limit', type=int, default=0); A('--steps', type=int, default=0); A('--tag', default=''); A('--old', action='store_true'); a = ap.parse_args(); t0 = time.time()
    if a.old and a.limit:                                             # the control's job was queued with a shorter limit, and PBS cannot change a queued command
        a.limit = max(a.limit, 12600)
    import datetime
    if os.path.exists(f'{OUT}/{a.tag or a.model}/result.json') and not a.steps:
        print('is done'); raise SystemExit
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=60)); rank, wd = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ['LOCAL_RANK'])); DEV = 'cuda'; say = lambda *s: print(*s, flush=True) if rank == 0 else None; torch.manual_seed(0); D = f'{OUT}/{a.tag or a.model}'; os.makedirs(D, exist_ok=True)      # noqa: E731
    keys = json.load(open(f'{W}/models/base/keys.json')); files, y, tr, va, te = data(keys, not a.old); n = np.bincount(y[tr], minlength=len(keys)); z = np.load(f'{W}/models/base/test.npz'); assert (z['i'] == te).all() and (z['y'] == y[te]).all(); S = here(files, rank); nw = max(int(os.environ.get('PBS_NCPUS', 12)) // wd - 1, 1)
    say(a.model, 'plants', len(keys), '| train', len(tr), 'watch', len(va), 'test', len(te), '| files', len(files), 'missing', sum(f is None for f in files), '| loaded', round(time.time() - t0), 's on', wd, torch.cuda.get_device_name())
    if rank == 0:
        json.dump(keys, open(f'{D}/keys.json', 'w'))
    net = timm.create_model(NETS[a.model], pretrained=True, pretrained_cfg_overlay=dict(file=f'{PRE}/{NETS[a.model]}.safetensors'), num_classes=len(keys), drop_rate=.2, **(dict(drop_path_rate=.2) if a.model == 'base' else {})).to(DEV).to(memory_format=torch.channels_last); cfg = timm.data.resolve_model_data_config(net); mean, std = (torch.tensor(cfg[k], device=DEV).view(1, 3, 1, 1) for k in ('mean', 'std')); T = None
    if a.teacher:
        T = timm.create_model(NETS[a.teacher.split('_')[0]], num_classes=len(keys)).to(DEV).to(memory_format=torch.channels_last).eval(); T.load_state_dict(torch.load(f'{OUT}/{a.teacher}/net.pt', map_location='cpu')); q = timm.data.resolve_model_data_config(T); tm, ts = (torch.tensor(q[k], device=DEV).view(1, 3, 1, 1) for k in ('mean', 'std'))
    big = a.bs * wd; lr = a.lr or (1e-4 if a.model == 'base' else 6e-4) * (big / 128) ** .5; h = set(map(id, net.get_classifier().parameters())); opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in h], k=lr), dict(params=[p for p in net.parameters() if id(p) in h], k=lr * 8)], lr=1., weight_decay=.05); sc = torch.cuda.amp.GradScaler(); ema = copy.deepcopy(net).eval(); it = ep0 = 0; hist = []; spe = int(a.views) // big; tot = a.epochs * spe; ck = f'{D}/last.pt'; pr = torch.tensor((np.minimum(n, 1000) ** .5 / np.maximum(n, 1))[y[tr]], dtype=torch.double)
    if os.path.exists(ck) and not a.steps:
        z = torch.load(ck, map_location='cpu'); net.load_state_dict(z['net']); ema.load_state_dict(z['ema']); opt.load_state_dict(z['opt']); sc.load_state_dict(z['sc']); it, ep0, hist = z['it'], z['ep'], z['hist']
    ddp = nn.parallel.DistributedDataParallel(net, device_ids=[torch.cuda.current_device()], gradient_as_bucket_view=True); ev = lambda i: DataLoader(Photos(S, i, y, False), 256, num_workers=nw, pin_memory=True)      # noqa: E731
    for ep in range(ep0, a.epochs):
        net.train(); torch.manual_seed(ep + 1); b = tr[torch.multinomial(pr, spe * big, True).numpy()][rank::wd]; torch.manual_seed(ep * 100 + rank); L = 0.; t1 = time.time()
        for i, (x, t) in enumerate(DataLoader(Photos(S, b, y, True), a.bs, num_workers=nw, pin_memory=True, drop_last=True, prefetch_factor=4, worker_init_fn=lambda i: np.random.seed((torch.initial_seed() + i) % 2**32))):
            fr = min(1, (it + 1) / 1000) * .5 * (1 + math.cos(math.pi * min(1, it / tot)))
            for q in opt.param_groups:
                q['lr'] = q['k'] * fr
            t = t.to(DEV); v = norm(x, mean, std, True)
            with torch.autocast('cuda', dtype=torch.float16):
                o = ddp(v)
                if T is not None:
                    with torch.no_grad():
                        z = T(((v * std + mean) - tm) / ts).float()
            l = F.cross_entropy(o.float(), t, label_smoothing=.1); l = l if T is None else .4 * l + .6 * 4 * F.kl_div((o.float() / 2).log_softmax(1), (z / 2).softmax(1), reduction='batchmean')
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5.); sc.step(opt); sc.update(); it += 1; e = min(.9995, (1 + it) / (10 + it))
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in net.parameters()], 1 - e); [p.copy_(q) for p, q in zip(ema.buffers(), net.buffers())]
            L += l.item() if i % 20 == 0 else 0
            if i in (100, 300) or i % 1000 == 999:
                say(f'  epoch {ep} step {i + 1}/{spe} loss {L / (i // 20 + 1):.3f} {(i + 1) * big / (time.time() - t1):.0f} photos/s, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB')
            if a.steps and it >= a.steps:
                raise SystemExit
        stop = torch.zeros(1, device=DEV)
        if rank == 0:
            settle(ema, S, tr, y, mean, std, nw); s, _ = score(ema, ev(va), mean, std); hist.append(dict(epoch=ep, loss=round(L / (i // 20 + 1), 3), **s, minutes=round((time.time() - t1) / 60, 1))); say(hist[-1]); torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), it=it, ep=ep + 1, hist=hist), ck + '.t'); os.replace(ck + '.t', ck); stop[0] = float(bool(a.limit) and ep + 1 < a.epochs and (time.time() - t0) * (1 + 1.3 / (ep - ep0 + 1)) > a.limit)
        dist.broadcast(stop, 0)
        if stop.item():
            say('stopping here so the job ends in time; submit it again to go on'); raise SystemExit(3)
    if rank == 0:
        settle(ema, S, tr, y, mean, std, nw); w, _ = score(ema, ev(va), mean, std); say('WATCH', w); s, O = score(ema, ev(te), mean, std, True); k = np.isin(keys, json.load(open(f'{W}/old100.json'))); m = k[y[te]]; q = np.argsort(-np.where(k, O[m], -1), 1)[:, :3]
        r = dict(hist=hist, watch=w, test=s, plants=len(keys), train=len(tr), views=tot * big, per_plant=n.tolist(), test_old100=dict(plants=int(k.sum()), n=int(m.sum()), top1=round(float((q[:, 0] == y[te][m]).mean()), 4), top3=round(float((q == y[te][m][:, None]).any(1).mean()), 4)))
        np.savez_compressed(f'{D}/test.npz', i=te, y=y[te], P=O); torch.save(ema.state_dict(), f'{D}/net.pt'); json.dump(r, open(f'{D}/result.json', 'w'), indent=1); say('TEST', s, r['test_old100'], '\nDONE', round((time.time() - t0) / 60), 'min')
    dist.destroy_process_group()
