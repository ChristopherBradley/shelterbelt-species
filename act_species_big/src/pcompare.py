"""The paper's aerial picture network and ours on the same held-out crowns, fold by fold, with a paired bootstrap over 2 km blocks (90 %).
    pcompare.py RUN [--scheme block|lodo]        RUN as in runs/<RUN>__<scheme>_<fold>_0"""
import argparse, glob, warnings
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from b4_net import W, table
warnings.filterwarnings('ignore'); ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--scheme', default='block'); a = ap.parse_args()
g, sp, core = table(); z = np.load(f'/scratch/xe2/cb8590/act_species_paper/preds/act_ft__{a.scheme}.npz', allow_pickle=True); print({k: z[k].shape for k in z.files}) if a.run == '?' else None
if a.run == '?':
    raise SystemExit
q = pd.read_parquet('/scratch/xe2/cb8590/act_species_paper/labels/sample.parquet'); names = np.array(sorted(q.species.unique())); PP = z['P'] if 'P' in z.files else z[z.files[0]]; k = 'lodo' if a.scheme == 'lodo' else 'fold'; R, A = [], []
f1 = lambda t, p: f1_score(t, p, average='macro', labels=np.unique(t))      # noqa: E731
for f in sorted(glob.glob(f'{W}/runs/{a.run}__{a.scheme}_*/pred.npz')):
    y = np.load(f); h = g.set_index('row').loc[y['row']]; m = h.paper_checked.values; h = h[m]; P = np.where(core, y['P'][m], -1); ours, paper = sp[P.argmax(1)], names[PP[h.paper_row.values].argmax(1)]; t = h.species.values; ok = ~h.suspect.values
    R.append(dict(fold=int(h[k].iloc[0]), n=len(t), paper=f1(t, paper), ours=f1(t, ours), paper_acc=(t == paper).mean(), ours_acc=(t == ours).mean(), ours_nohaig=f1(t[ok], ours[ok]))); A.append(pd.DataFrame(dict(t=t, p=paper, o=ours, b=h.block.values, s=~ok)))
A = pd.concat(A); print(pd.DataFrame(R).round(4).to_string(index=False)); u = A.b.unique(); G = {b: d for b, d in A.groupby('b')}; rng = np.random.default_rng(0); B = []
for _ in range(400):
    s = pd.concat([G[b] for b in rng.choice(u, len(u))]); B.append((f1(s.t, s.p), f1(s.t, s.o)))
B = np.array(B); d = B[:, 1] - B[:, 0]; print(f'all folds: paper {f1(A.t, A.p):.3f}  ours {f1(A.t, A.o):.3f}  difference {f1(A.t, A.o) - f1(A.t, A.p):+.3f} [{np.percentile(d, 5):+.3f}, {np.percentile(d, 95):+.3f}]  accuracy {(A.t == A.p).mean():.3f} -> {(A.t == A.o).mean():.3f}  without Haig Park pines {f1(A.t[~A.s], A.p[~A.s]):.3f} -> {f1(A.t[~A.s], A.o[~A.s]):.3f}')
