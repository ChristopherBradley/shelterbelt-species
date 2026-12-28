"""The names given to the suburb trees: species where its chance is 50 % or more, else the genus where that is, else unsure.
    b8_names.py check      how often each kind of answer is right on held-out checked trees  -> maps/names_check.csv
    b8_names.py deliver    maps/suburb_crown_species.parquet + outlines -> maps/act_suburb_tree_names.gpkg  (ACT Government and the project team only; needs pyogrio: the shelterbelts env)"""
import glob, sys
import numpy as np, pandas as pd

W = '/scratch/xe2/cb8590/act_species_big'; CUT = .5


def level(ps, pg):
    return np.where(ps >= CUT, 'species', np.where(pg >= CUT, 'genus', 'unsure'))


def check():
    from b4_net import table
    from b5_predict import common, mix
    g, sp, core = table(); ge = np.array([s.split('_')[0] for s in sp]); G = np.unique(ge); T = []

    def load(run, scheme):
        P = None
        for f in glob.glob(f'{W}/runs/{run}__{scheme}_[0-9]_0/pred.npz'):
            z = np.load(f); P = np.full((len(g), z['P'].shape[1]), np.nan, np.float32) if P is None else P; P[z['row']] = z['P'] / z['P'].sum(1, keepdims=True)
        return P
    for scheme, runs, fold in (('block', ['new_base', 'new_base_soft'], 'fold'), ('lodo', ['new_base'], 'lodo')):                  # doubted names were not run by district
        A = np.mean([load(r, scheme) for r in runs], 0); B = load('paper_act_ft', scheme); ok = np.isfinite(A).all(1) & np.isfinite(B).all(1) & g.checked.values & ~g.suspect.values & (g.y >= 0).values; q = g[ok]; y = q.y.values; P = mix(A[ok], B[ok], core)
        for v in np.unique(q[fold]):
            i = q[fold].values == v; P[i] = common(P[i], np.bincount(y[~i], minlength=len(sp)))
        Q = np.stack([P[:, ge == k].sum(1) for k in G], 1); lv = level(P.max(1), Q.max(1)); rs, rg = P.argmax(1) == y, G[Q.argmax(1)] == ge[y]
        for k in ('species', 'genus', 'unsure'):
            i = lv == k; T.append(dict(scheme=scheme, answer=k, share=i.mean(), species_right=rs[i].mean(), genus_right=rg[i].mean(), trees=int(i.sum())))
        # the named trees are mostly street trees of a few species, so every species counts the same here
        w = 1 / np.bincount(y, minlength=len(sp))[y]
        for k in ('species', 'genus', 'unsure'):
            i = lv == k; T.append(dict(scheme=scheme + ', species weighted equally', answer=k, share=np.average(i, weights=w), species_right=np.average(rs[i], weights=w[i]), genus_right=np.average(rg[i], weights=w[i]), trees=int(i.sum())))
    t = pd.DataFrame(T); t.to_csv(f'{W}/maps/names_check.csv', index=False); print(t.round(3).to_string())


def deliver(test=''):
    import geopandas as gpd, shapely
    q = pd.read_parquet(f'{W}/maps/suburb_crown_species{test}.parquet'); o = pd.read_parquet(f'{W}/labels/predict_outlines.parquet').set_index('row'); lv = level(q.p_species.values, q.p_genus.values); q['name_level'] = lv; q['name'] = np.where(lv == 'species', q.species.str.replace('_', ' '), np.where(lv == 'genus', q.genus, 'unsure'))
    c = ['tree_id', 'name', 'name_level', 'species', 'p_species', 'second', 'p_second', 'genus', 'p_genus', 'register_name', 'height_m', 'area_m2', 'suburb', 'district', 'status']; k = q.index.values; assert (np.abs(o.loc[k, 'x'].values - q.x.values) < .01).all()
    d = gpd.GeoDataFrame(q[c].assign(species=q.species.str.replace('_', ' '), second=q.second.str.replace('_', ' '), **{v: q[v].round(2) for v in ('p_species', 'p_second', 'p_genus')}), geometry=shapely.from_wkb(o.loc[k, 'wkb'].values), crs=7855); f = f'{W}/maps/act_suburb_tree_names{test}.gpkg'; d.to_file(f, layer='trees', driver='GPKG', engine='pyogrio')
    print(f, len(d)); print(d.name_level.value_counts(normalize=True).round(3).to_string()); print(d.name.value_counts().head(25).to_string())


if __name__ == '__main__':
    check() if sys.argv[1] == 'check' else deliver('_test' if 'test' in sys.argv[2:] else '')
