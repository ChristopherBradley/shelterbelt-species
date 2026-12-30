"""Idea 52, scores: the network trained on both cities against each city alone, on the same held-out trees.  Env geospatenv, PBS or login node (a minute, 2 GB).
    m10_joint_scores.py      -> yearend/gpu/joint/scores.csv, diffs.csv, species.csv, folds.csv (each fold on its own), yearend/results/52_joint.png
Each city's trees are named from that city's own list of kinds.  Species scores: share of the trees of a kind that get its name, averaged over kinds with 30 or more held-out trees.
Ranges (95 %): bootstrap over 500 m squares in Melbourne and 2 km blocks in the ACT, the same draw for every network."""
import glob, os
import matplotlib, numpy as np, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt                # noqa: E402
from m9_joint import A, OUT, M, classes                               # noqa: E402
RES = os.environ.get('RES', '/scratch/xe2/cb8590/yearend/results'); B = 1000; ARM = dict(both='Trained on both cities', alone='Trained on this city alone', a2m='Canberra first, then Melbourne', head='Canberra, only the last layer retrained', act='Canberra network, unchanged')


def head(o, F, folds, C):
    """The earlier test on these folds: a new last layer on the features of the final Canberra network."""
    import torch
    torch.set_num_threads(2); F = torch.tensor(F.astype(np.float32)); F = (F - F.mean(0)) / F.std(0); P = np.zeros((len(o), C), np.float32); rng = np.random.default_rng(0); y = o.y.values
    for f in folds:
        torch.manual_seed(f); tr, te = np.flatnonzero([f not in q for q in o.near]), np.flatnonzero(o.fold == f); L = torch.nn.Linear(F.shape[1], C); opt = torch.optim.AdamW(L.parameters(), 1e-3, weight_decay=.1); n = np.bincount(y[tr], minlength=C).clip(1) ** -.5; w = torch.tensor(n / n[y[tr]].mean(), dtype=torch.float32)
        for e in range(15):
            for b in np.array_split(rng.permutation(tr), len(tr) // 256):
                opt.zero_grad(); torch.nn.functional.cross_entropy(L(F[b]), torch.tensor(y[b]), weight=w).backward(); opt.step()
        with torch.no_grad():
            P[te] = L(F[te]).softmax(1).numpy()
    return P


def measures(H, y, use, sub, gh, i):
    c = np.bincount(y[i], minlength=len(use)); r = np.stack([np.bincount(y[i], weights=h[i], minlength=len(use)) for h in H]) / np.maximum(c, 1); k, s = use & (c > 0), sub & (c > 0); return np.stack([r[:, s].mean(1), r[:, k].mean(1), H[:, i].mean(1), gh[:, i].mean(1)], 1)


if __name__ == '__main__':
    g, o, al, nA, ml = classes(); al = np.array(al); gen = np.array([a.split()[0] for a in al]); folds = [k for k in range(6) if os.path.exists(f'{OUT}/both_{k}/done.json') and os.path.exists(f'{OUT}/melb_{k}/done.json')]; print('folds', folds); shared = np.intersect1d(np.arange(nA), ml); T, DF, SP, FO = [], [], [], []
    for city, own in (('Melbourne', ml), ('Canberra', np.arange(nA))):
        if city == 'Melbourne':
            q = o[o.fold.isin(folds)].copy(); q['id'], q['cl'] = q.pos, q.cell; src = dict(both='{0}/both_{1}/melb.npz', a2m='{0}/a2m_{1}/melb.npz', alone='{0}/melb_{1}/melb.npz')
        else:
            q = g[g.lodo.isin(folds) & (g.y >= 0) & g.checked & ~g.suspect].copy(); q['id'], q['cl'] = q.row, q.block; src = dict(both='{0}/both_{1}/act.npz', alone=A + '/runs/new_base__lodo_{1}_0/pred.npz')
        P = {}
        for a, s in src.items():
            fs = [s.format(OUT, k) for k in folds]
            if all(os.path.exists(f) for f in fs):
                z = [np.load(f) for f in fs]; p = pd.DataFrame(np.concatenate([v['P'] for v in z]), index=np.concatenate([v['row'] for v in z])); p = p[~p.index.duplicated()]; P[a] = p
        idx = q.id[q.id.isin(set.intersection(*[set(p.index) for p in P.values()]))]; q = q.loc[idx.index]; P = {a: p.reindex(q.id).values for a, p in P.items()}
        if city == 'Melbourne':
            z = np.load(f'{M}/melb_both.npz'); at = pd.Series(np.arange(len(z['row'])), index=z['row']); oo = o[o.pos.isin(z['row'])]; h = pd.DataFrame(head(oo, z['F'][at[oo.pos].values], folds, len(al)), index=oo.pos); P['head'] = h.reindex(q.id).values; raw = np.zeros((len(q), len(al)), np.float32); raw[:, :nA] = z['P_matched'][at.reindex(q.id).values]; P['act'] = raw
        y = q.y.values; own = np.asarray(own); arms = list(P); C = len(al); hit = np.stack([own[np.nan_to_num(p[:, own]).argmax(1)] if a != 'act' else np.nan_to_num(p).argmax(1) for a, p in P.items()]); H = (hit == y).astype(float); GH = (gen[hit] == gen[y]).astype(float); n = np.bincount(y, minlength=C); use = n >= 30; sub = use & np.isin(np.arange(C), shared)
        v = measures(H, y, use, sub, GH, np.arange(len(y))); u, cl = np.unique(q.cl, return_inverse=True); at = [np.flatnonzero(cl == j) for j in range(len(u))]; rng = np.random.default_rng(0); bs = np.stack([measures(H, y, use, sub, GH, np.concatenate([at[j] for j in rng.choice(len(u), len(u))])) for _ in range(B)])
        for j, m in enumerate(('shared species', 'all species', 'all trees', 'genus, all trees')):
            for i, a in enumerate(arms):
                T.append(dict(city=city, measure=m, arm=a, trees=len(y), kinds=int((sub if j == 0 else use).sum()), blocks=len(u), right=v[i, j], lo=np.percentile(bs[:, i, j], 2.5), hi=np.percentile(bs[:, i, j], 97.5)))
            for a, b in [('both', a) for a in arms if a != 'both'] + [('a2m', 'alone')] * ('a2m' in arms):
                i, k = arms.index(a), arms.index(b); d = bs[:, i, j] - bs[:, k, j]; DF.append(dict(city=city, measure=m, network=a, against=b, change=v[i, j] - v[k, j], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
        for c in np.flatnonzero(use):
            SP.append(dict(city=city, kind=al[c], shared=c in shared, trees=int(n[c]), train_other=int((o.y == c).sum() if city == 'Canberra' else ((g.y == c) & g.checked).sum()), **{a: H[i][y == c].mean() for i, a in enumerate(arms)}))
        for k in folds:
            w = (q.fold if city == 'Melbourne' else q.lodo).values == k; print(city, 'fold', k, int(w.sum()), 'trees; all trees right', {a: round(float(H[i][w].mean()), 3) for i, a in enumerate(arms)})
            FO += [dict(city=city, fold=k, trees=int(w.sum()), arm=a, **dict(zip(('shared species', 'all species', 'all trees', 'genus, all trees'), r))) for a, r in zip(arms, measures(H, y, use, sub, GH, np.flatnonzero(w)))]
    T, DF, SP = pd.DataFrame(T), pd.DataFrame(DF), pd.DataFrame(SP); T.to_csv(f'{OUT}/scores.csv', index=False); DF.to_csv(f'{OUT}/diffs.csv', index=False); SP.to_csv(f'{OUT}/species.csv', index=False); FO = pd.DataFrame(FO); FO.to_csv(f'{OUT}/folds.csv', index=False); print(FO.round(3).to_string()); print((T.set_index(['city', 'measure', 'arm']) * 1).round(3).to_string()); print(DF.round(3).to_string()); print(SP[SP.shared].round(2).to_string())
    # figure: each city, the same trees named by every network
    COL = dict(act='#c3c2b7', head='#898781', alone='#b7d3f6', a2m='#5598e7', both='#184f95'); fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), layout='constrained', width_ratios=(1.7, 1), sharey=True); ME = ['shared species', 'all species', 'all trees']; hd = {}
    for a, city in zip(ax, ('Melbourne', 'Canberra')):
        t = T[T.city == city].set_index(['measure', 'arm']); arms = [k for k in COL if (ME[0], k) in t.index]; w = .8 / len(arms)
        for j, k in enumerate(arms):
            r = t.loc[[(m, k) for m in ME]]; x = np.arange(3) + (j - (len(arms) - 1) / 2) * w; hd[k] = a.bar(x, r.right * 100, w * .92, color=COL[k]); a.vlines(x, r.lo * 100, r.hi * 100, color='.25', lw=1); [a.text(p, 1.5, f'{v * 100:.0f}', ha='center', fontsize=8.5, color='w' if k in ('both', 'head', 'a2m') else '.2') for p, v in zip(x, r.right)]
        k = t.kinds; a.set_xticks(range(3), [f'Species in both cities\n(average over {k[ME[0]].iloc[0]})', f'All species\n(average over {k[ME[1]].iloc[0]})', f'All trees\n({t.trees.iloc[0]:,})'], fontsize=9); a.set(ylim=(0, 100), title=f'{city}, places left out of the training'); a.spines[['top', 'right']].set_visible(False); a.title.set_fontsize(10.5)
    ax[0].set_ylabel('Right species (%)'); O = [k for k in COL if k in hd]; fig.legend([hd[k] for k in O], [ARM[k] for k in O], loc='outside upper center', ncols=3, frameon=False, fontsize=9.5); fig.savefig(f'{RES}/52_joint.png', dpi=150)
