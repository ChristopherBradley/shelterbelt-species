"""Melbourne test, step 7: how many local trees with names does the last layer need, and does the Canberra training help?  Features of our network and of the same network before Canberra, a new last layer learned from N Melbourne trees and tested on 500 m squares left out (five folds).
Env geospatenv, login node (a minute or two, 1 GB).      m7_curve.py [set] [--plot: only draw curve.csv again]      -> melbourne_trees/curve.csv, curve.png"""
import os, sys, time
import matplotlib, numpy as np, pandas as pd, torch
matplotlib.use('Agg'); import matplotlib.pyplot as plt                # noqa: E402
W = '/scratch/xe2/cb8590/melbourne_trees'; st = next((v for v in sys.argv[1:] if v[0] != '-'), 'both'); torch.set_num_threads(4); T0 = time.time()
z = np.load(f'{W}/melb_{st}.npz'); o = pd.read_parquet(f'{W}/crowns.parquet').loc[z['row']].reset_index(drop=True); X = {'Trained on Canberra trees first': z['F']}
if os.path.exists(f'{W}/generic.npz'):
    q = np.load(f'{W}/generic.npz'); assert (q['row'] == z['row']).all(); X.update({'Off-the-shelf network (whole window)': q['full'], 'Off-the-shelf network (crown only)': q['crown']})
lab = np.where(o.kind != '', o.kind, o.name); v = pd.Series(lab).value_counts(); cl = np.array(sorted(v[(v >= 50) & ~v.index.str.contains(r'sp\.|spp\.|unknown', case=False)].index)); y = pd.Series(np.arange(len(cl)), index=cl).reindex(lab).fillna(-1).astype(int).values; cell = (o.x // 500).astype(int) * 100000 + (o.y // 500).astype(int); u = np.random.default_rng(1).permutation(cell.unique()); fold = cell.map(dict(zip(u, np.arange(len(u)) % 5))).values; gen = np.array([c.split()[0] for c in cl]); R = []


def fit(F, tr, te, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); L = torch.nn.Linear(F.shape[1], len(cl)); opt = torch.optim.AdamW(L.parameters(), 1e-3, weight_decay=.1); n = np.bincount(y[tr], minlength=len(cl)).clip(1) ** -.5; w = torch.tensor(n / n[y[tr]].mean(), dtype=torch.float32); bs = min(256, max(32, len(tr) // 10)); steps = max(400, 15 * len(tr) // bs); i = np.concatenate([rng.permutation(tr) for _ in range(steps * bs // len(tr) + 1)])
    for s in range(steps):
        b = i[s * bs:(s + 1) * bs]; opt.zero_grad(); torch.nn.functional.cross_entropy(L(F[b]), torch.tensor(y[b]), weight=w).backward(); opt.step()
    with torch.no_grad():
        return L(F[te]).argmax(1).numpy()


for nm, F in ({} if '--plot' in sys.argv else X).items():
    F = torch.tensor(F.astype(np.float32)); F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    for N in (250, 500, 1000, 2000, 5000, 10000, 10**6):
        P = np.full(len(o), -1); rng = np.random.default_rng(N)
        for f in range(5):
            tr, te = np.flatnonzero((fold != f) & (y >= 0)), np.flatnonzero((fold == f) & (y >= 0)); n = min(N, len(tr)); P[te] = fit(F, rng.choice(tr, n, False), te, f)
        k = y >= 0; h = P[k] == y[k]; R.append(dict(features=nm, trees=n, right=h.mean(), kinds_right=np.mean([h[y[k] == c].mean() for c in range(len(cl))]), genus_right=(gen[P[k]] == gen[y[k]]).mean())); print({a: (round(float(b), 3) if a != 'features' else b) for a, b in R[-1].items()}, f'{time.time() - T0:.0f} s', flush=True)
k = y >= 0; R = pd.DataFrame(R) if R else pd.read_csv(f'{W}/curve.csv'); R.to_csv(f'{W}/curve.csv', index=False); print(k.sum(), 'trees of', len(cl), 'kinds; most common', cl[np.bincount(y[k]).argmax()], round(np.bincount(y[k]).max() / k.sum(), 3))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained', sharey=True); C = dict(zip(X, ('#1baf7a', '#898781', '#c3c2b7')))
for a, (c, t) in zip(ax, (('right', 'All trees'), ('kinds_right', f'Average over the {len(cl)} kinds'))):
    for nm in sorted(X, key=lambda n: -R[R.features == n][c].iloc[-1]):
        q = R[R.features == nm]; a.plot(q.trees, q[c] * 100, 'o-', c=C[nm], lw=2, ms=6, label=nm); a.annotate(f'{q[c].iloc[-1]:.0%}'.replace('%', ''), (q.trees.iloc[-1], q[c].iloc[-1] * 100), (8, 4 if nm.startswith('Trained') else -4), textcoords='offset points', va='center', fontsize=9)
    a.set(xlabel='Melbourne trees used to teach the last layer', title=t, ylim=(0, 100), xlim=(0, 22500)); a.spines[['top', 'right']].set_visible(False); a.grid(axis='y', c='.92'); a.set_axisbelow(True); a.set_xticks(range(0, 20001, 5000)); a.xaxis.set_major_formatter('{x:,.0f}')
ax[0].set_ylabel('Right kind (%)'); ax[0].legend(frameon=False, loc='upper left', fontsize=9); fig.savefig(f'{W}/curve.png', dpi=130); print('figure saved')
