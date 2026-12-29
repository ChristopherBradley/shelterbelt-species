"""Council tree lists of other cities against the 49 kinds the ACT model knows.
    c2_cities.py      -> tree_labels/cities.csv (trees, named to species, of the ACT model's kinds, kinds with 50 or more trees)"""
import glob, json
import pandas as pd
O = '/scratch/xe2/cb8590/tree_labels'; two = lambda s: ' '.join(str(s).replace('_', ' ').replace(' x ', ' ').replace(' X ', ' ').replace('×', '').split()[:2]).capitalize()
K = [two(c) for c in json.load(open(sorted(glob.glob('/scratch/xe2/cb8590/act_species_big/runs/new_base__*/done.json'))[0]))['classes']]; F = dict(Melbourne=('melbourne.csv', 'scientific_name'), Sydney=('sydney.csv', 'SpeciesName'), Burnside=('burnside.csv', 'BotanicalN'), Perth=('perth.csv', 'BOTANICAL_NAME'), Adelaide=('adelaide.csv', 'Species Name (Inspection)')); R = []; allsp = {}
SYN = {'Quercus rubra': 'Quercus borealis', 'Fraxinus oxycarpa': 'Fraxinus angustifolia', 'Sophora japonica': 'Styphnolobium japonicum', 'Ulmus x': 'Ulmus hollandica'}


def kind(s):                                                                                    # the model's kinds hold all planes together, and all cypresses
    return s.replace(SYN).where(~s.str.startswith(('Platanus ', 'Cupressus ')), s.str.split().str[0] + ' spp')


if __name__ == '__main__':
    for c, (f, col) in F.items():
        s = pd.read_csv(f'{O}/{f}', encoding_errors='replace', low_memory=False)[col].dropna().map(two); s = s[s.str.split().str.len() == 2]; s = s[~s.str.contains(r'\bsp\b|sp\.|spp|species|unknown|vacant|not ', case=False)]; v = kind(s).value_counts(); m = v[v.index.isin(K)]; allsp[c] = v
        R.append(dict(city=c, trees=len(pd.read_csv(f'{O}/{f}', encoding_errors='replace', low_memory=False)), named=len(s), species=len(v), ours=int(m.sum()), our_kinds_50=int((m >= 50).sum()), top=', '.join(f'{k} {n}' for k, n in v.head(6).items())))
    r = pd.DataFrame(R); r['share'] = (r.ours / r.named * 100).round(); r.to_csv(f'{O}/cities.csv', index=False); print(r.drop(columns='top').to_string()); [print(a, '|', b) for a, b in zip(r.city, r.top)]; t = pd.DataFrame(allsp).fillna(0).astype(int); t['all'] = t.sum(axis=1); n = t[~t.index.isin(K)].sort_values('all', ascending=False)
    print(len(K), 'kinds known:', ', '.join(K)); print('common elsewhere, unknown to ours'); print(n.head(25).to_string()); print('new kinds with 300 or more trees:', int((n['all'] >= 300).sum()))
