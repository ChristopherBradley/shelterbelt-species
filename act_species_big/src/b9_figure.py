"""One figure to look at the names of the suburb trees, and two checks on them.  Shelterbelts env, PBS (reads every outline).  ACT Government and the project team only.
    b9_figure.py [test]      -> maps/act_suburb_tree_names[_test].png, maps/names_look[_test].csv"""
import sys
import geopandas as gpd, matplotlib, numpy as np, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch, Rectangle

W = '/scratch/xe2/cb8590/act_species_big'; t = '_test' if 'test' in sys.argv[1:] else ''
KIND = {'eucalypt': '#008a17', 'she-oak': '#f47230', 'planted, introduced': '#257de0', 'unsure': '#b9b9b9'}; INK, SOFT = '#191919', '#666666'
d = gpd.read_file(f'{W}/maps/act_suburb_tree_names{t}.gpkg', engine='pyogrio'); d['kind'] = np.select([d.name_level.eq('unsure'), d.genus.eq('Eucalyptus'), d.genus.eq('Casuarina')], ['unsure', 'eucalypt', 'she-oak'], 'planted, introduced')
c = d.geometry.representative_point(); x, y = c.x.values, c.y.values; print(len(d)); print(d.name_level.value_counts(normalize=True).round(3).to_string()); print(d.kind.value_counts(normalize=True).round(3).to_string())

# check 1: crowns whose register name is a species the model has no answer for (never trained on): what are they called?
r = d[d.register_name.fillna('').ne('')].copy(); w = r.register_name.str.replace(' x ', ' ').str.split(); r['reg'] = w.str[:2].str.join(' '); r['reg_genus'] = w.str[0]; import json; known = {v.replace('_', ' ') for v in json.load(open(f'{W}/runs/new_base__block_-1_0/done.json'))['classes']}
r['register'] = np.select([r.reg.isin(known) | (r.reg_genus + ' spp').isin(known), w.str[1].isin(['sp.', 'spp.', 'spp']) | (w.str.len() < 2), r.reg_genus.isin({v.split()[0] for v in known})], ['species the model knows', 'genus only', 'other species of a genus it knows'], 'genus it does not know')
r['same_species'] = (r.reg == r.species) | ((r.reg_genus + ' spp') == r.species); r['same_genus'] = r.reg_genus == r.genus
T = r.groupby(['register', 'name_level']).agg(trees=('same_species', 'size'), same_species=('same_species', 'mean'), same_genus=('same_genus', 'mean')).reset_index(); T['share'] = T.trees / T.groupby('register').trees.transform('sum'); T.to_csv(f'{W}/maps/names_look{t}.csv', index=False); print(T.round(3).to_string())
for v in ('Eucalyptus rossii', 'Eucalyptus macrorhyncha', 'Quercus coccinea', 'Pinus canariensis'):
    q = r[r.reg.eq(v)]; print(v, len(q), dict(q.name.value_counts().head(6)))
# check 2: by suburb
s = d.groupby('suburb').agg(n=('name', 'size'), species=('name_level', lambda v: (v == 'species').mean()), unsure=('name_level', lambda v: (v == 'unsure').mean()), eucalypt=('kind', lambda v: (v == 'eucalypt').mean())).sort_values('n', ascending=False); print(s.head(40).round(2).to_string())

plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': INK, 'axes.edgecolor': '#d0d0d0'}); f = plt.figure(figsize=(16, 9), dpi=130)
a = f.add_axes([.012, .05, .33, .85]); o = np.random.default_rng(0).permutation(len(d)); a.scatter(x[o], y[o], s=.25 if len(d) > 2e4 else 3, c=d.kind.map(KIND).values[o], lw=0, rasterized=True); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.set_title(f'All {len(d):,} trees', loc='left')
cx, cy = (693500, 6094950) if not t else (np.median(x), np.median(y)); h = 420; b = f.add_axes([.355, .05, .30, .85]); i = (abs(x - cx) < h) & (abs(y - cy) < h * 1.6); q = d[i]                       # Haig Park, Braddon and Turner
for k, col in KIND.items():
    P = [np.asarray(p.exterior.coords)[:, :2] for m in q.geometry[q.kind.eq(k)] for p in getattr(m, 'geoms', [m])]; b.add_collection(PolyCollection(P, facecolor=col, edgecolor='white', lw=.4))
b.set_xlim(cx - h, cx + h); b.set_ylim(cy - h * 1.6, cy + h * 1.6); b.set_aspect('equal'); b.set_xticks([]); b.set_yticks([]); b.plot([cx - h + 30, cx - h + 230], [cy - h * 1.6 + 30] * 2, c=INK, lw=2); b.text(cx - h + 130, cy - h * 1.6 + 42, '200 m', ha='center'); b.set_title('Close-up: Haig Park, Braddon and Turner' if not t else 'Close-up', loc='left'); a.add_patch(Rectangle((cx - h, cy - h * 1.6), 2 * h, 3.2 * h, fill=False, ec=INK, lw=1))
e = f.add_axes([.785, .40, .20, .50]); n = d.name.value_counts(); n = (n / len(d) * 100).head(18)[::-1]; k = d.drop_duplicates('name').set_index('name').kind; e.barh(range(len(n)), n.values, color=[KIND[k[v]] for v in n.index], height=.72); e.set_yticks(range(len(n)), [v if v == 'unsure' else v + ' (genus only)' if ' ' not in v else v for v in n.index], fontsize=9); e.tick_params(axis='y', length=0); [e.text(v + .4, j, f'{v:.1f}', va='center', color=SOFT, fontsize=8.5) for j, v in enumerate(n.values)]; e.set_xlim(0, n.max() * 1.13); e.set_title('Most common names (% of trees)', loc='left')
z = pd.read_csv(f'{W}/maps/names_check.csv'); u = f.add_axes([.785, .07, .20, .24]); lab = ['Species given', 'Only the genus given']; v = [[z[(z.scheme == s_) & (z.answer == q_)].iloc[0][w] * 100 for q_, w in (('species', 'species_right'), ('genus', 'genus_right'))] for s_ in ('block', 'lodo')]
for j, (val, col, nm) in enumerate(zip(v, ('#191919', '#9c9c9c'), ('near trees it learned from', 'districts it never saw'))):
    u.barh(np.arange(2) + (.19 if j == 0 else -.19), val, .34, color=col, label=nm); [u.text(w + 1, i_ + (.19 if j == 0 else -.19), f'{w:.0f}', va='center', color=SOFT) for i_, w in enumerate(val)]
u.set_yticks(range(2), lab); u.tick_params(axis='y', length=0); u.set_ylim(1.6, -1.0); u.invert_yaxis(); u.set_ylim(-.6, 2.1); u.set_xlim(0, 100); u.set_title('How often the name is right (%)', loc='left'); u.legend(frameon=False, loc='upper left', ncol=1, fontsize=8.5, borderaxespad=0)
for q_ in (e, u):
    [q_.spines[w].set_visible(False) for w in ('top', 'right', 'left')]
f.legend(handles=[Patch(color=v, label=k) for k, v in KIND.items()], loc='upper left', bbox_to_anchor=(.015, .985), ncol=4, frameon=False, fontsize=11); f.text(.985, .965, 'For ACT Government and the project team only', ha='right', color=SOFT); f.savefig(f'{W}/maps/act_suburb_tree_names{t}.png'); print('figure saved')
