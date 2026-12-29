"""Melbourne test, step 5: how often the ACT names are right in Melbourne, next to ACT districts the networks never saw (one May picture, and all seven surveys).  Env geospatenv, a minute or two.
    m5_scores.py      -> melbourne_trees/scores.csv, kinds.csv, melbourne_test.png
Species are compared one by one (share of the trees of a species that get its name) and averaged, because Melbourne's trees are mostly planes and elms.  90 % ranges: bootstrap over 500 m squares.
new head: the pictures' features of the ACT network with a new last layer learned from Melbourne's own trees, tested on 500 m squares left out (five folds)."""
import glob, sys
import matplotlib, numpy as np, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt                # noqa: E402
sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src')
from b4_net import W as A, table                                      # noqa: E402
from b5_predict import common, mix                                    # noqa: E402
from b8_names import level                                            # noqa: E402
W = '/scratch/xe2/cb8590/melbourne_trees'; GUM = {'Corymbia', 'Angophora', 'Eucalyptus'}; rng = np.random.default_rng(0)
g, sp, core = table(); ge = np.array([s.split('_')[0] for s in sp]); G = np.unique(ge); idx = {s.replace('_', ' '): i for i, s in enumerate(sp)}; train = (g.y >= 0) & g.checked & ~g.suspect; N = np.bincount(g.y[train], minlength=len(sp)); genus = lambda P: np.stack([P[:, ge == k].sum(1) for k in G], 1)


def names(P, Q, n=N):
    """As for the suburb names: half ours, half the paper's, weighted by how common each kind is in the ACT."""
    return common(mix(P, Q, core), n)


def act(P, Q, q):
    M = np.empty_like(P)
    for f in np.unique(q.lodo):
        i = (q.lodo == f).values; M[i] = names(P[i], Q[i], np.bincount(g.y[train & (g.lodo != f)], minlength=len(sp)))
    return M


def lodo(run):
    P = None
    for f in glob.glob(f'{A}/runs/{run}__lodo_[0-9]_0/pred.npz'):
        z = np.load(f); P = np.full((len(g), z['P'].shape[1]), np.nan, np.float32) if P is None else P; P[z['row']] = z['P']
    return P


def score(nm, P, y, cell, use):
    """Mean over the species in `use` of the share of trees named rightly; accuracy over all trees given."""
    hit = P.argmax(1) == y; top = (np.argsort(-P, 1)[:, :3] == y[:, None]).any(1); gh = G[genus(P).argmax(1)] == ge[y]; w = np.isin(y, use); f = lambda h, i: np.mean([h[i][y[i] == u].mean() for u in use if (y[i] == u).any()])      # noqa: E731
    u = np.unique(cell); at = {v: np.flatnonzero(cell == v) for v in u}; B = [f(hit, np.concatenate([at[v] for v in rng.choice(u, len(u))])) for _ in range(200)]; a = np.arange(len(y)); lv = level(P.max(1), genus(P).max(1))
    return dict(test=nm, trees=int(w.sum()), species=len(use), species_right=f(hit, a), lo=np.percentile(B, 5), hi=np.percentile(B, 95), top3=f(top, a), genus_right=f(gh, a), all_trees_right=hit[w].mean(), all_trees_genus=gh[w].mean(), given_species=(lv[w] == 'species').mean(), right_when_species=hit[w & (lv == 'species')].mean(), given_genus=(lv[w] == 'genus').mean(), right_when_genus=gh[w & (lv == 'genus')].mean(), given_unsure=(lv[w] == 'unsure').mean())


if __name__ == '__main__':
    o = pd.read_parquet(f'{W}/crowns.parquet'); z = np.load(f'{W}/melb.npz'); o = o.iloc[z['row']].reset_index(drop=True); y = o.kind.map(idx).fillna(-1).astype(int).values; cell = (o.x // 500).astype(int).values * 100000 + (o.y // 500).astype(int).values; M = {k: names(z[f'P_{k}'], z[f'paper_{k}']) for k in ('raw', 'matched')}
    c = np.load(f'{W}/act_may.npz'); q = g.iloc[c['row']]; one = act(c['P'], c['P_paper'], q); a7, p7 = lodo('new_base')[q.index], lodo('paper_act_ft')[q.index]; seven = act(a7, p7, q); ya = q.y.values
    k = y >= 0; use = np.array([u for u in range(len(sp)) if (y == u).sum() >= 30 and (ya == u).sum() >= 30]); T = [score('ACT, unseen districts, seven surveys', seven, ya, q.block.values, use), score('ACT, unseen districts, one May picture', one, ya, q.block.values, use)] + [score(f'Melbourne, one May picture, {v}', M[v][k], y[k], cell[k], use) for v in M] + [score('Melbourne, matched, tree alone in its canopy', M['matched'][k & o.alone.values], y[k & o.alone.values], cell[k & o.alone.values], use)]
    K = pd.DataFrame(dict(kind=sp[use], melbourne_trees=[(y == u).sum() for u in use], act_trees=[(ya == u).sum() for u in use], act_seven=[(seven[ya == u].argmax(1) == u).mean() for u in use], act_may=[(one[ya == u].argmax(1) == u).mean() for u in use], melbourne=[(M['matched'][y == u].argmax(1) == u).mean() for u in use], melbourne_genus=[(G[genus(M['matched'][y == u]).argmax(1)] == ge[u]).mean() for u in use], called=[', '.join(f'{sp[i]} {n / (y == u).sum():.0%}' for i, n in pd.Series(M['matched'][y == u].argmax(1)).value_counts().head(3).items()) for u in use]))
    # species the ACT networks don't know
    P = M['matched']; lv = level(P.max(1), genus(P).max(1)); first = sp[P.argmax(1)]; fg = G[genus(P).argmax(1)]; un = ~k; gen = o.genus.values; known = np.isin(gen, G); grp = np.where(k, 'known kind', np.where(np.isin(gen, list(GUM)), 'other gum (Eucalyptus, Corymbia, Angophora)', np.where(known, 'other species of a known genus', 'genus it does not know'))); ok = np.where(np.isin(gen, list(GUM)), fg == 'Eucalyptus', fg == gen)
    U = pd.DataFrame(dict(group=grp, level=lv, genus_ok=ok)).groupby('group').agg(trees=('level', 'size'), species_given=('level', lambda s: (s == 'species').mean()), genus_given=('level', lambda s: (s == 'genus').mean()), unsure=('level', lambda s: (s == 'unsure').mean()), genus_right=('genus_ok', 'mean')); U.to_csv(f'{W}/groups.csv'); print(U.round(3).to_string())
    print(pd.DataFrame(dict(n=o.name[un], as_=first[un])).groupby('n').as_.agg([('trees', 'size'), ('called', lambda s: ', '.join(f'{a} {b:.0%}' for a, b in s.value_counts(normalize=True).head(3).items()))]).sort_values('trees', ascending=False).head(16).to_string())
    # a new last layer from Melbourne's own trees
    import torch; F = torch.tensor(z['F'].astype(np.float32)); F = (F - F.mean(0)) / F.std(0); lab = np.where(o.kind != '', o.kind, o.name); v = pd.Series(lab).value_counts(); cl = np.array(sorted(v[(v >= 50) & ~v.index.str.contains(r'sp\.|spp\.|unknown', case=False)].index)); yy = pd.Series(np.arange(len(cl)), index=cl).reindex(lab).fillna(-1).astype(int).values; fold = pd.factorize(cell)[0] % 5; H = np.full((len(o), len(cl)), np.nan, np.float32); torch.manual_seed(0); torch.set_num_threads(4)
    for f in range(5):
        tr, te = np.flatnonzero((fold != f) & (yy >= 0)), np.flatnonzero(fold == f); L = torch.nn.Linear(F.shape[1], len(cl)); opt = torch.optim.AdamW(L.parameters(), 1e-3, weight_decay=.1); n = np.bincount(yy[tr], minlength=len(cl)); w = torch.tensor((n.clip(1) ** -.5) / (n.clip(1) ** -.5)[yy[tr]].mean(), dtype=torch.float32)
        for e in range(15):
            for b in np.array_split(rng.permutation(tr), len(tr) // 256):
                opt.zero_grad(); torch.nn.functional.cross_entropy(L(F[b]), torch.tensor(yy[b]), weight=w).backward(); opt.step()
        with torch.no_grad():
            H[te] = L(F[te]).softmax(1).numpy()
    un1 = [i for i, s in enumerate(cl) if s in idx]; mm = np.array([idx[cl[i]] for i in un1]); u2 = np.array([u for u in use if u in mm]); R = np.zeros((len(o), len(sp)), np.float32); R[:, mm] = H[:, un1]; T += [score('Melbourne, new head, same species, limited to ACT kinds', R[k], y[k], cell[k], u2), score('Melbourne, ACT head, those species, limited to the same kinds', np.where(np.isin(np.arange(len(sp)), mm), M['matched'][k], 0), y[k], cell[k], u2)]
    j = yy >= 0; h = H[j].argmax(1) == yy[j]; gg = np.array([s.split()[0] for s in cl]); print(f'new head over all {len(cl)} Melbourne kinds with 50 or more trees: {j.sum()} trees, right {h.mean():.3f}, mean over kinds {np.mean([h[yy[j] == u].mean() for u in range(len(cl))]):.3f}, genus right {(gg[H[j].argmax(1)] == gg[yy[j]]).mean():.3f}; most common kind alone {v.max() / j.sum():.3f}')
    T = pd.DataFrame(T); T.to_csv(f'{W}/scores.csv', index=False); K.to_csv(f'{W}/kinds.csv', index=False); print(T.round(3).T.to_string()); print(K.round(2).to_string())
    K = K.sort_values('act_may').reset_index(drop=True); fig, ax = plt.subplots(1, 2, figsize=(12, 6.2), width_ratios=(1.5, 1), layout='constrained'); i = np.arange(len(K)); C = dict(act_seven=('#1baf7a', 'ACT, districts never seen, seven surveys'), act_may=('#2a78d6', 'ACT, districts never seen, one May picture'), melbourne=('#eb6834', 'Melbourne, one May picture'))
    for a, r in K.iterrows():
        ax[0].plot([r[list(C)].min() * 100, r[list(C)].max() * 100], [a, a], c='.85', lw=2, zorder=1)
    [ax[0].scatter(K[c] * 100, i, s=46, c=h, edgecolors='w', linewidths=.8, label=l, zorder=2) for c, (h, l) in C.items()]; ax[0].set_yticks(i, [f'{s.replace("_", " ")} ({n:,})' for s, n in zip(K.kind, K.melbourne_trees)], fontsize=9); ax[0].set(xlim=(0, 100), xlabel='Trees of the species that get its name (%)', title='Species by species (number of Melbourne trees)'); ax[0].legend(loc='lower right', fontsize=8.5, frameon=False)
    t = T.set_index('test'); L = [('ACT, seven surveys', 'ACT, unseen districts, seven surveys', '#1baf7a'), ('ACT, one May picture', 'ACT, unseen districts, one May picture', '#2a78d6'), ('Melbourne, one May picture', 'Melbourne, one May picture, matched', '#eb6834')]
    for a, (col, tt) in enumerate((('species_right', 'right species'), ('genus_right', 'right genus'))):
        for b, (l, r, c) in enumerate(L):
            x = t.loc[r, col] * 100; yb = a * 4 + b; ax[1].barh(yb, x, .85, color=c); ax[1].text(x + 1, yb, f'{x:.0f}', va='center', fontsize=9)
            if col == 'species_right':
                ax[1].plot([t.loc[r, 'lo'] * 100, t.loc[r, 'hi'] * 100], [yb, yb], c='.15', lw=1.2)
    ax[1].set_yticks([b + 4 * a for a in range(2) for b in range(3)], [l for _ in range(2) for l, _, _ in L], fontsize=9); ax[1].invert_yaxis(); ax[1].set(xlim=(0, 100), xlabel=f'Average over {len(K)} species (%)', title='Average: right species (top), right genus (bottom)'); [x.spines[['top', 'right']].set_visible(False) for x in ax]; [x.title.set_fontsize(10.5) for x in ax]; fig.savefig(f'{W}/melbourne_test.png', dpi=130); print('figure saved')
