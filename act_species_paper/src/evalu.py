"""Scores shared by every model: predictions are always the pooled held-out predictions of one split scheme."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

import config as C

LEVELS = ['species', 'genus', 'origin']
TRAIN = os.environ.get('TRAIN', 'checked')                             # crowns used for training: checked (names that pass the leaf habit check, s02b), all, strict
SUFFIX = '' if TRAIN == 'checked' else f'_tr{TRAIN}'


def sample():
    s = pd.read_parquet(f'{C.WORK}/labels/sample.parquet'); f = f'{C.WORK}/labels/name_quality.parquet'
    s = s.merge(pd.read_parquet(f), on='row') if os.path.exists(f) else s; f = f'{C.WORK}/labels/area_reliability.parquet'
    return s.merge(pd.read_parquet(f)[['row', 'near']], on='row') if os.path.exists(f) else s


def classes(s):
    sp = np.array(sorted(s.species.unique()))
    gen = np.array([x.split('_')[0] for x in sp]); org = s.drop_duplicates('species').set_index('species').origin.reindex(sp).values
    return sp, gen, org


def to_levels(P, s):
    """Species probabilities -> predicted label at each level (genus and origin by summing species probabilities)."""
    sp, gen, org = classes(s); out = {'species': sp[P.argmax(1)]}
    for k, v in (('genus', gen), ('origin', org)):
        u = np.unique(v); out[k] = u[np.stack([P[:, v == x].sum(1) for x in u], 1).argmax(1)]
    return out


def train_mask(s):
    return np.ones(len(s), bool) if TRAIN == 'all' else s[TRAIN].values


def groups(s, scheme):
    if scheme == 'random':                                           # only to show what a non-spatial split would have reported
        return np.random.default_rng(C.SEED).permutation(np.arange(len(s)) % 5)
    return s.fold.values if scheme == 'block' else pd.factorize(s.dist6, sort=True)[0]


def save(name, P, s, scheme):
    """Predictions are kept for all crowns; the printed scores are for the checked crowns."""
    name += SUFFIX
    os.makedirs(f'{C.WORK}/preds', exist_ok=True)
    np.savez_compressed(f'{C.WORK}/preds/{name}__{scheme}.npz', P=P.astype(np.float32))
    m = s.checked.values; pred = {k: v[m] for k, v in to_levels(P, s).items()}; s = s[m]; r = {f'macroF1_{k}': round(float(f1_score(s[k], pred[k], average='macro')), 4) for k in LEVELS}
    r.update({f'acc_{k}': round(float((s[k].values == pred[k]).mean()), 4) for k in LEVELS})
    print(name, scheme, json.dumps(r), flush=True)
    return r


def macro_f1_counts(y, p, nclass, w=None):
    """Macro F1 from integer labels with optional sample weights (used by the block bootstrap)."""
    tp = np.bincount(y[y == p], None if w is None else w[y == p], nclass); a = np.bincount(y, w, nclass); b = np.bincount(p, w, nclass)
    ok = a > 0
    return float(np.mean(2 * tp[ok] / np.maximum(a[ok] + b[ok], 1e-9)))


def bootstrap(preds, s, level, n=1000, seed=C.SEED):
    """Resample 2 km blocks with replacement; the same draws are used for every model so differences are paired.
    preds: {name: predicted labels}. Returns {name: array of n macro F1}."""
    u, y = np.unique(s[level], return_inverse=True); b, bi = np.unique(s.block, return_inverse=True)
    rng = np.random.default_rng(seed); W = np.stack([np.bincount(rng.integers(len(b), size=len(b)), minlength=len(b)) for _ in range(n)])
    out = {}; nb, nc = len(b), len(u); count = lambda i, c: np.bincount(bi[i] * nc + c, minlength=nb * nc).reshape(nb, nc).astype(float)
    A = W @ count(slice(None), y)                                     # crowns per class in every draw
    for k, p in preds.items():
        pi = np.searchsorted(u, p); T, Q = W @ count(y == pi, y[y == pi]), W @ count(slice(None), pi); f = 2 * T / np.maximum(A + Q, 1e-9)
        out[k] = np.where(A > 0, f, 0).sum(1) / (A > 0).sum(1)
    return out


def per_class(y, p):
    lab = np.unique(y); pr, rc, f, n = precision_recall_fscore_support(y, p, labels=lab, zero_division=0)
    return pd.DataFrame(dict(label=lab, precision=pr, recall=rc, f1=f, n=n))
