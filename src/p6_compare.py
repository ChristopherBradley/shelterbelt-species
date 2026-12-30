"""More photos per plant, step 4: old and new networks on the same 6,141 ACT photos by 366 photographers who are in no training photo.  PBS or login node, a minute, 1 GB.
    p6_compare.py      -> yearend/results/100_more_photos.png, yearend/gpu/models_more/compare.csv, plants.csv
Two pairs of keys are one plant and are joined first.  models_more/base_old is the control: the old photos with as many training steps as the new network, to tell more photos from more steps.  Ranges (95 %): bootstrap over photographers, the same draw for old and new."""
import json, os
import matplotlib, numpy as np, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt                # noqa: E402
from p3_tables import D
W = '/scratch/xe2/cb8590/plant_photos'; NEW = '/scratch/xe2/cb8590/yearend/gpu/models_more'; PAIR = {'3602227': '2888439', '7760661': '3189135'}; BIN, LAB = [0, 100, 200, 300, 1000], ['30 - 99', '100 - 199', '200 - 299', '300 and more']; B = 2000

if __name__ == '__main__':
    keys = json.load(open(f'{W}/models/base/keys.json')); to = np.array([keys.index(PAIR.get(k, k)) for k in keys]); old = pd.read_parquet(f'{D}/old.parquet', columns=['i', 'who']).set_index('i').who; c = pd.read_csv('/scratch/xe2/cb8590/yearend/gpu/photos_more/list.csv', index_col=0, dtype={0: str}); c.index = c.index.astype(str); had = np.bincount(to, weights=c.had.reindex(keys).values, minlength=len(keys)); T, H = [], {}
    for m, n in (('base', 'Big network'), ('mnv3', 'Small network')):
        for v, d in (('old', f'{W}/models/{m}'), ('steps', f'{NEW}/{m}_old'), ('new', f'{NEW}/{m}')):
            if not os.path.exists(f'{d}/test.npz'):
                continue
            z = np.load(f'{d}/test.npz'); P = np.zeros_like(z['P'], np.float32); np.add.at(P.T, to, z['P'].T.astype(np.float32)); y = to[z['y']]; o = np.argsort(-P, 1)[:, :3]; H[n, v] = o[:, 0] == y, (o == y[:, None]).any(1); i = z['i']; r = json.load(open(f'{d}/result.json')); print(n, v, 'training photos', r['train'], 'views', r.get('views'), 'test', r['test'], r['test_old100'], 'watch', r.get('watch'))
            if 'per_plant' in r:
                print('   plants to train on with fewer than 100 photos:', sum(k < 100 for k in r['per_plant']), 'fewer than 200:', sum(k < 200 for k in r['per_plant']))
    who = pd.factorize(old.reindex(i))[0]; at = [np.flatnonzero(who == j) for j in range(who.max() + 1)]; rng = np.random.default_rng(0); draw = [np.concatenate([at[j] for j in rng.choice(len(at), len(at))]) for _ in range(B)]; g = np.digitize(had[y], BIN[1:-1]); print(len(y), 'photos', len(np.unique(y)), 'plants', len(at), 'photographers')
    def macro(h, q):
        n = np.bincount(y[q], minlength=len(keys)); s = np.bincount(y[q], weights=h[q], minlength=len(keys)); return (s[n > 0] / n[n > 0]).mean()
    for n in sorted({k[0] for k in H if (k[0], 'new') in H}):
        V = [v for v in ('old', 'steps', 'new') if (n, v) in H]
        for nm, f in [('all photos, first name', lambda v, q: H[n, v][0][q].mean()), ('all photos, top three', lambda v, q: H[n, v][1][q].mean()), ('average over plants, first name', lambda v, q: macro(H[n, v][0], q))] + [(f'plants with {l} photos before', lambda v, q, k=k: H[n, v][0][q][g[q] == k].mean()) for k, l in enumerate(LAB)]:
            a = np.arange(len(y)); d = {v: np.array([f(v, q) for q in draw]) for v in V}; r = dict(network=n, measure=nm, photos=int((g == LAB.index(nm[12:-14])).sum()) if nm[:11] == 'plants with' else len(y))
            for v in V:
                r.update({v: f(v, a), v + '_lo': np.percentile(d[v], 2.5), v + '_hi': np.percentile(d[v], 97.5)})
            for u, v, l in (('old', 'new', 'all'), ('old', 'steps', 'by_steps'), ('steps', 'new', 'by_photos')):
                if u in V and v in V:
                    r.update({l: f(v, a) - f(u, a), l + '_lo': np.percentile(d[v] - d[u], 2.5), l + '_hi': np.percentile(d[v] - d[u], 97.5)})
            T.append(r)
    T = pd.DataFrame(T); T.to_csv(f'{NEW}/compare.csv', index=False); print((T.set_index(['network', 'measure']) * 1).round(4).T.to_string())
    n = 'Big network' if ('Big network', 'new') in H else 'Small network'; Q = pd.DataFrame(dict(y=y, old=H[n, 'old'][0], new=H[n, 'new'][0])).groupby('y').agg(photos=('old', 'size'), old=('old', 'mean'), new=('new', 'mean')); Q['name'] = c.name.reindex([keys[j] for j in Q.index]).values; Q['had'] = had[Q.index]; Q['new_photos'] = c.new.reindex([keys[j] for j in Q.index]).values; Q.to_csv(f'{NEW}/plants.csv'); Q['d'] = (Q.new - Q.old) * Q.photos; print(Q.sort_values('d').head(12).round(2).to_string()); print(Q.sort_values('d').tail(12).round(2).to_string())
    N = [k for k in ('Big network', 'Small network') if (k, 'new') in H]; hd = {}; fig, ax = plt.subplots(1, len(N), figsize=(5.8 * len(N), 4.4), layout='constrained', sharey=True, squeeze=False)
    for a, n in zip(ax[0], N):
        t = T[(T.network == n)].set_index('measure'); R = ['all photos, first name'] + [f'plants with {l} photos before' for l in LAB]; x = np.arange(len(R))
        L = [q for q in (('old', '#b7d3f6', 'Old photos'), ('steps', '#5598e7', 'Old photos, as many training steps as the new network'), ('new', '#184f95', 'Old and new photos')) if (n, q[0]) in H]; w = .8 / len(L)
        for j, (v, col, l) in enumerate(L):
            s = t.loc[R]; X = x + (j - (len(L) - 1) / 2) * w; hd[l] = a.bar(X, s[v] * 100, w * .94, color=col); a.vlines(X, s[v + '_lo'] * 100, s[v + '_hi'] * 100, color='.25', lw=1.1); [a.text(p, 2, f'{h * 100:.0f}', ha='center', fontsize=9, color='.2' if v == 'old' else 'w') for p, h in zip(X, s[v])]
        a.set_xticks(x, [f'All\n({t.photos.iloc[0]:,})'] + [f'{l}\n({int(t.photos[r]):,})' for l, r in zip(LAB, R[1:])], fontsize=9); a.set(ylim=(0, 100), title=n, xlabel='Training photos of the plant before (number of test photos)'); a.spines[['top', 'right']].set_visible(False); a.title.set_fontsize(10.5)
    ax[0, 0].set_ylabel('Right first time (%)'); O = [l for l in ('Old photos', 'Old photos, as many training steps as the new network', 'Old and new photos') if l in hd]; fig.legend([hd[l] for l in O], O, loc='outside upper center', ncols=3, frameon=False); fig.savefig('/scratch/xe2/cb8590/yearend/results/100_more_photos.png', dpi=150)
