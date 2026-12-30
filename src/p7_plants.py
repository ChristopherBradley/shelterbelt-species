"""More photos per plant, step 5: which plants gain and lose most, big network.  Env geospatenv, login node (seconds).
    p7_plants.py      -> models_more/by_plant.csv, yearend/results/100_plants.png
Three networks on the same test photos: earlier, control (earlier photos, the new recipe) and new.  Only plants with 10 test photos or more are drawn."""
import json
import matplotlib, numpy as np, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt                # noqa: E402
W = '/scratch/xe2/cb8590/plant_photos'; Y = '/scratch/xe2/cb8590/yearend/gpu'; NEW = f'{Y}/models_more'; PAIR = {'3602227': '2888439', '7760661': '3189135'}      # as in p6_compare.py

if __name__ == '__main__':
    keys = json.load(open(f'{W}/models/base/keys.json')); to = np.array([keys.index(PAIR.get(k, k)) for k in keys]); c = pd.read_csv(f'{Y}/photos_more/list.csv', index_col=0, dtype={0: str}); c.index = c.index.astype(str); now = json.load(open(f'{NEW}/base/result.json'))['per_plant']; who = pd.read_parquet(f'{Y}/inat/old.parquet', columns=['i', 'who']).set_index('i').who; T = None
    for v, d in (('old', f'{W}/models/base'), ('control', f'{NEW}/base_old'), ('new', f'{NEW}/base')):
        z = np.load(f'{d}/test.npz'); P = np.zeros_like(z['P'], np.float32); np.add.at(P.T, to, z['P'].T.astype(np.float32)); y = to[z['y']]; T = pd.DataFrame(dict(y=y, who=who.reindex(z['i']).values)) if T is None else T; T[v] = P.argmax(1) == y; T[v + '_as'] = P.argmax(1)
    g = T.groupby('y').agg(test_photos=('old', 'size'), photographers=('who', 'nunique'), old=('old', 'sum'), control=('control', 'sum'), new=('new', 'sum')); k = np.array(keys); g.insert(0, 'name', c.name.reindex(k[g.index]).values); g['photos_before'] = np.bincount(to, weights=c.had.reindex(keys), minlength=len(keys))[g.index].astype(int); g['photos_now'] = np.bincount(to, weights=now, minlength=len(keys))[g.index].astype(int)
    m = T[~T.new].groupby('y').new_as.agg(lambda s: s.value_counts().index[0]); g['new_mostly_wrong_as'] = c.name.reindex(k[m.reindex(g.index).fillna(0).astype(int)]).where(m.reindex(g.index).notna().values).values; g['gain'] = (g.new - g.old) / g.test_photos; g.to_csv(f'{NEW}/by_plant.csv', index=False)
    q = g[g.test_photos >= 10].sort_values(['gain', 'test_photos']); print(len(g), 'plants tested;', len(q), 'with 10 or more test photos, of these better', (q.gain > 0).sum(), 'the same', (q.gain == 0).sum(), 'worse', (q.gain < 0).sum()); print('all plants: better', (g.gain > 0).sum(), 'the same', (g.gain == 0).sum(), 'worse', (g.gain < 0).sum(), '| against the control: better', (g.new > g.control).sum(), 'worse', (g.new < g.control).sum())
    top, low = q[q.gain > 0].tail(12)[::-1], q[q.gain < 0].head(12); print(top.round(2).to_string()); print(low.round(2).to_string()); fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout='constrained', sharex=True)
    for a, s, t in zip(ax, (top, low), ('Largest gains', 'Largest losses')):
        x = np.arange(len(s)); n = s.test_photos.values; a.hlines(x, s.old / n * 100, s.new / n * 100, color='#c3c2b7', lw=2, zorder=1)
        for v, col, l, e, z in (('old', '#b7d3f6', 'Old photos', 70, 2), ('control', '#5598e7', 'Old photos, as many training steps as the new network (control)', 26, 4), ('new', '#184f95', 'Old and new photos', 70, 3)):
            a.scatter(s[v] / n * 100, x, s=e, color=col, label=l, zorder=z, edgecolor='w', lw=.6)
        a.set_yticks(x, [f'{r.name_} ({r.test_photos}; {r.photos_before:,} to {r.photos_now:,})' for r in s.rename(columns=dict(name='name_')).itertuples()], fontsize=9); a.invert_yaxis(); a.set(xlim=(0, 102), title=t, xlabel='Right first time (%)'); a.title.set_fontsize(11); a.spines[['top', 'right']].set_visible(False); a.grid(axis='x', c='.92'); a.set_axisbelow(True)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='outside upper center', ncols=3, frameon=False); fig.supylabel('Plant (test photos; training photos before to now)', fontsize=9.5); fig.savefig('/scratch/xe2/cb8590/yearend/results/100_plants.png', dpi=150)
