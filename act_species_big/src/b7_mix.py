"""Scores the average of our network and the paper's (b5_predict.mix) on every named crown outside the training area.
    b7_mix.py [--run new_base] [--scheme block|lodo] [--power .5]      24: checked crowns of the paper's 24 classes, answer limited to them;  49: checked crowns of all classes"""
import argparse, glob, warnings
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from b4_net import W, table
from b5_predict import common, mix
warnings.filterwarnings('ignore'); ap = argparse.ArgumentParser(); ap.add_argument('--run', default='new_base'); ap.add_argument('--scheme', default='block'); ap.add_argument('--power', type=float, default=0); a = ap.parse_args(); g, sp, core = table(); f1 = lambda t, p: f1_score(t, p, average='macro', labels=np.unique(t))      # noqa: E731


def load(run):
    P = None
    for f in sorted(glob.glob(f'{W}/runs/{run}__{a.scheme}_[0-9]_0/pred.npz')):
        z = np.load(f); P = np.full((len(g), z['P'].shape[1]), np.nan, np.float32) if P is None else P; P[z['row']] = z['P']
    return P


at = np.arange(len(g)); assert (g.row.values == at).all(); A, B = load(a.run), load('paper_act_ft'); ok = np.isfinite(A).all(1) & np.isfinite(B).all(1) & g.checked.values & ~g.suspect.values & (g.y >= 0).values; A, B, q = A[ok], B[ok], g[ok]; M = mix(A, B, core); y = q.y.values; blk = q.block.values; fo = (q.lodo if a.scheme == 'lodo' else q.fold).values
if a.power:                                                            # how common each species is, counted in the training folds only
    for v in np.unique(fo):
        i = fo == v; n = np.bincount(y[~i], minlength=len(sp)); A[i], M[i] = common(A[i], n, a.power), common(M[i], n, a.power); B[i] = common(B[i], n[core], a.power)
k = core[y]; ci = np.flatnonzero(core); S24 = dict(paper=ci[B[k].argmax(1)], ours=ci[A[k][:, core].argmax(1)], mix=ci[M[k][:, core].argmax(1)]); S49 = dict(ours=A.argmax(1), mix=M.argmax(1)); rng = np.random.default_rng(0)
for nm, t, S, b in (('24', y[k], S24, blk[k]), ('49', y, S49, blk)):
    u = np.unique(b); G = {v: np.flatnonzero(b == v) for v in u}; D = {s: [] for s in S}
    for _ in range(200):
        i = np.concatenate([G[v] for v in rng.choice(u, len(u))]); [D[s].append(f1(t[i], S[s][i])) for s in S]
    for s in S:
        d = np.array(D['mix']) - np.array(D[s]); print(f'{a.scheme} {nm} classes, {len(t)} crowns  {s:6s} F1 {f1(t, S[s]):.3f}  accuracy {(t == S[s]).mean():.3f}' + ('' if s == 'mix' else f'   mix better by {f1(t, S["mix"]) - f1(t, S[s]):+.3f} [{np.percentile(d, 5):+.3f}, {np.percentile(d, 95):+.3f}]'))
ge = np.array([s.split('_')[0] for s in sp]); G = np.unique(ge); GP = lambda P: G[np.stack([P[:, ge == v].sum(1) for v in G], 1).argmax(1)]; t3 = (np.argsort(-M, 1)[:, :3] == y[:, None]).any(1).mean(); print(f'mix, all classes: top three {t3:.3f}; genus right: ours {(GP(A) == ge[y]).mean():.3f}, mix {(GP(M) == ge[y]).mean():.3f}'); m = M.max(1); r = M.argmax(1) == y
for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
    j = (m >= lo) & (m < hi); print(f'chance given {lo:.1f}-{min(hi, 1):.1f}: {j.mean():.3f} of crowns, right {r[j].mean():.3f}')
