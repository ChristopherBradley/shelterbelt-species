"""Melbourne test, step 5: how often the ACT names are right in Melbourne, next to ACT districts the networks never saw, from pictures of the same months.  Env geospatenv, a minute per set of pictures.
    m5_scores.py [--test]      -> melbourne_trees/scores.csv, kinds_<set>.csv, groups_<set>.csv, melbourne_test.png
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


SETS = dict(may18='May 2018', feb='February 2019', may='May 2020', both='February 2019 and May 2020'); ACT = dict(may18='May 2025', feb='February 2024', may='May 2025', both='February 2024 and May 2025')


def newhead(F, o, cell):
    """A new last layer on the pictures' features, learned from Melbourne's own trees and tested on 500 m squares left out."""
    import torch
    F = torch.tensor(F.astype(np.float32)); F = (F - F.mean(0)) / F.std(0); lab = np.where(o.kind != '', o.kind, o.name); v = pd.Series(lab).value_counts(); cl = np.array(sorted(v[(v >= 50) & ~v.index.str.contains(r'sp\.|spp\.|unknown', case=False)].index)); yy = pd.Series(np.arange(len(cl)), index=cl).reindex(lab).fillna(-1).astype(int).values; fold = pd.factorize(cell)[0] % 5; H = np.full((len(o), len(cl)), np.nan, np.float32); torch.manual_seed(0); torch.set_num_threads(4)
    for f in range(5):
        tr, te = np.flatnonzero((fold != f) & (yy >= 0)), np.flatnonzero(fold == f); L = torch.nn.Linear(F.shape[1], len(cl)); opt = torch.optim.AdamW(L.parameters(), 1e-3, weight_decay=.1); n = np.bincount(yy[tr], minlength=len(cl)); w = torch.tensor((n.clip(1) ** -.5) / (n.clip(1) ** -.5)[yy[tr]].mean(), dtype=torch.float32)
        for e in range(15):
            for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
                opt.zero_grad(); torch.nn.functional.cross_entropy(L(F[b]), torch.tensor(yy[b]), weight=w).backward(); opt.step()
        with torch.no_grad():
            H[te] = L(F[te]).softmax(1).numpy()
    return H, cl, yy


if __name__ == '__main__':
    sfx = '_test' if '--test' in sys.argv else ''; crowns = pd.read_parquet(f'{W}/crowns.parquet'); T, KK = [], {}; a7 = seven = None
    sets = [s for s in SETS if glob.glob(f'{W}/melb_{s}{sfx}.npz') and glob.glob(f'{W}/act_{s}{sfx}.npz')]; print('sets', sets); Z = {s: np.load(f'{W}/melb_{s}{sfx}.npz') for s in sets}; C = {s: np.load(f'{W}/act_{s}{sfx}.npz') for s in sets}
    rm = sorted(set.intersection(*[set(Z[s]['row']) for s in sets])); ra = sorted(set.intersection(*[set(C[s]['row']) for s in sets])); o = crowns.loc[rm].reset_index(drop=True); q = g.iloc[ra]; y = o.kind.map(idx).fillna(-1).astype(int).values; ya = q.y.values; k = y >= 0; cell = (o.x // 500).astype(int).values * 100000 + (o.y // 500).astype(int).values; use = np.array([u for u in range(len(sp)) if (y == u).sum() >= 30 and (ya == u).sum() >= 30]); print(len(o), 'Melbourne trees with every picture,', k.sum(), 'of the kinds the networks know;', len(q), 'ACT trees;', len(use), 'species compared')
    a7, p7 = lodo('new_base')[q.index], lodo('paper_act_ft')[q.index]; seven = act(a7, p7, q); T.append(score('ACT, all seven surveys', seven, ya, q.block.values, use)); un = ~k; gen = o.genus.values; grp = np.where(k, 'known kind', np.where(np.isin(gen, list(GUM)), 'other gum (Eucalyptus, Corymbia, Angophora)', np.where(np.isin(gen, G), 'other species of a known genus', 'genus it does not know')))
    for s in sets:
        im = pd.Series(np.arange(len(Z[s]['row'])), index=Z[s]['row']).loc[rm].values; ia = pd.Series(np.arange(len(C[s]['row'])), index=C[s]['row']).loc[ra].values; one = act(C[s]['P'][ia], C[s]['P_paper'][ia], q); M = {v: names(Z[s][f'P_{v}'][im], Z[s][f'paper_{v}'][im]) for v in ('raw', 'matched')}; flat = names(Z[s]['P_matched'][im], Z[s]['paper_matched'][im], np.ones(len(sp))); l = SETS[s]; al = o.alone.values & k
        T += [score(f'ACT, {ACT[s]} (for {l})', one, ya, q.block.values, use)] + [score(f'Melbourne, {l}, {v}', M[v][k], y[k], cell[k], use) for v in M] + [score(f'Melbourne, {l}, matched, kinds equally likely', flat[k], y[k], cell[k], use), score(f'Melbourne, {l}, matched, tree alone in its canopy', M['matched'][al], y[al], cell[al], use)]
        P = M['matched']; K = pd.DataFrame(dict(kind=sp[use], melbourne_trees=[(y == u).sum() for u in use], act_trees=[(ya == u).sum() for u in use], act_seven=[(seven[ya == u].argmax(1) == u).mean() for u in use], act=[(one[ya == u].argmax(1) == u).mean() for u in use], melbourne=[(P[y == u].argmax(1) == u).mean() for u in use], melbourne_flat=[(flat[y == u].argmax(1) == u).mean() for u in use], melbourne_genus=[(G[genus(P[y == u]).argmax(1)] == ge[u]).mean() for u in use], called=[', '.join(f'{sp[i]} {n / (y == u).sum():.0%}' for i, n in pd.Series(P[y == u].argmax(1)).value_counts().head(3).items()) for u in use]))
        lv = level(P.max(1), genus(P).max(1)); fg = G[genus(P).argmax(1)]; ok = np.where(np.isin(gen, list(GUM)), fg == 'Eucalyptus', fg == gen); U = pd.DataFrame(dict(group=grp, level=lv, genus_ok=ok)).groupby('group').agg(trees=('level', 'size'), species_given=('level', lambda v: (v == 'species').mean()), genus_given=('level', lambda v: (v == 'genus').mean()), unsure=('level', lambda v: (v == 'unsure').mean()), genus_right=('genus_ok', 'mean')); U.to_csv(f'{W}/groups_{s}{sfx}.csv'); print('==', l); print(U.round(3).to_string())
        H, cl, yy = newhead(Z[s]['F'][im], o, cell); un1 = [i for i, c in enumerate(cl) if c in idx]; mm = np.array([idx[cl[i]] for i in un1]); u2 = np.array([u for u in use if u in mm]); R = np.zeros((len(o), len(sp)), np.float32); R[:, mm] = H[:, un1]; T.append(score(f'Melbourne, {l}, last layer learned in Melbourne', R[k], y[k], cell[k], u2)); T += [score(f'ACT, {ACT[s]} (for {l}), same {len(u2)} species', one, ya, q.block.values, u2), score(f'Melbourne, {l}, matched, same {len(u2)} species', M['matched'][k], y[k], cell[k], u2)]; n2 = len(u2); hm = [(R[y == u].argmax(1) == u).mean() if u in mm else np.nan for u in use]; K['new_head'] = hm; K.to_csv(f'{W}/kinds_{s}{sfx}.csv', index=False); KK[s] = K
        j = yy >= 0; h = H[j].argmax(1) == yy[j]; gg = np.array([c.split()[0] for c in cl]); print(f'last layer learned in Melbourne, all {len(cl)} kinds with 50 or more trees: {j.sum()} trees, right {h.mean():.3f}, mean over kinds {np.mean([h[yy[j] == u].mean() for u in range(len(cl))]):.3f}, genus right {(gg[H[j].argmax(1)] == gg[yy[j]]).mean():.3f}; most common kind {np.bincount(yy[j]).max() / j.sum():.3f}')
    T = pd.DataFrame(T); T.to_csv(f'{W}/scores{sfx}.csv', index=False); print(T.round(3).to_string()); print(KK[sets[-1]].round(2).to_string())
    # figure: species by species for the last set, and the averages of every set
    K = KK[sets[-1]].sort_values('act').reset_index(drop=True); l = SETS[sets[-1]]; fig, ax = plt.subplots(1, 2, figsize=(13, 6.8), width_ratios=(1.35, 1), layout='constrained'); i = np.arange(len(K)); D = dict(new_head=('#1baf7a', 'Melbourne, last layer retrained on Melbourne trees'), act=('#2a78d6', 'Canberra, districts the model never saw'), melbourne=('#eb6834', 'Melbourne, model unchanged'))
    for a, r in K.iterrows():
        v = r[list(D)].astype(float); ax[0].plot([v.min() * 100, v.max() * 100], [a, a], c='.87', lw=2, zorder=1)
    H = [ax[0].scatter(K[c] * 100, i, s=46, c=h, edgecolors='w', linewidths=.8, label=n, zorder=2) for c, (h, n) in D.items()]; ax[0].set_yticks(i, [f'{n.replace("_", " ")} ({m:,})' for n, m in zip(K.kind, K.melbourne_trees)], fontsize=8.5); ax[0].set(xlim=(-1, 100), xlabel='Trees of the species that get its name (%)', title=f'Each species, {l} (number of Melbourne trees)'); fig.legend(handles=H, loc='outside upper center', ncols=3, fontsize=9.5, frameon=False)
    t = T.set_index('test'); yb, lab, w = 0, [], .8
    for s in sets:
        for r, (c, n) in ((f'Melbourne, {SETS[s]}, last layer learned in Melbourne', D['new_head']), (f'ACT, {ACT[s]} (for {SETS[s]}), same {n2} species', D['act']), (f'Melbourne, {SETS[s]}, matched, same {n2} species', D['melbourne'])):
            x = t.loc[r, 'species_right'] * 100; ax[1].barh(yb, x, w, color=c); ax[1].plot([t.loc[r, 'lo'] * 100, t.loc[r, 'hi'] * 100], [yb, yb], c='.15', lw=1.1); ax[1].text(max(x, t.loc[r, 'hi'] * 100) + 1.2, yb, f'{x:.0f}', va='center', fontsize=9); yb += 1
        lab.append((yb - 2, SETS[s].replace(' and ', '\nand '))); yb += .8
    ax[1].set_yticks(*zip(*lab), fontsize=9); ax[1].invert_yaxis(); ax[1].set(xlim=(0, 100), xlabel=f'Right species, average over {n2} species (%)', title='Average, by Melbourne picture'); [x.spines[['top', 'right']].set_visible(False) for x in ax]; [x.title.set_fontsize(10.5) for x in ax]; fig.savefig(f'{W}/melbourne_test{sfx}.png', dpi=130); print('figure saved')
