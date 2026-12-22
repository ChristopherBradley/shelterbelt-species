"""Figures for paper/draft.md (300 dpi PNG in paper/figures). Every number drawn comes from results/*.csv or the feature files.
Usage: s13_figures.py [map] [example] [main] [ablation] [dates] [purity] [species] [confusion] [fusion] [phenology] [labels] [testsets] [highres]"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

HERE = os.path.dirname(os.path.abspath(__file__)); RES = f'{HERE}/../results'; FIG = f'{HERE}/../paper/figures'; os.makedirs(FIG, exist_ok=True)
INK, MUTE, GRID = '#191919', '#666666', '#e3e3e3'
COL = {'s2': '#257de0', 'ps': '#f47230', 'act': '#008a17', 'esri': '#6a4ce2', 'ctl': '#8a8a8a'}
MARK = {'s2': 'o', 'ps': 's', 'act': '^', 'esri': 'D', 'ctl': 'x'}
NAME = {'s2': 'Sentinel-2', 'ps': 'PlanetScope', 'act': 'ACT aerial', 'esri': 'Esri satellite'}
LEV = {'origin': 'Native or exotic (2)', 'genus': 'Genus (15)', 'species': 'Species (24)'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTE, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTE, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.frameon': False, 'axes.unicode_minus': False, 'savefig.dpi': 300})


def full(n):
    return n.replace('_', ' ').replace(' spp', ' spp.')


def pretty(s):
    g, *r = s.split('_'); return f'{g} spp.' if r == ['spp'] else f'{g[0]}. {r[0]}' if r else g


def save(f, n):
    f.savefig(f'{FIG}/{n}.png', bbox_inches='tight', facecolor='white'); plt.close(f); print('Saved', n, flush=True)


def scores(test='checked'):
    d = pd.read_csv(f'{RES}/scores.csv'); return d[d.test == test].set_index(['model', 'split', 'level'])


def fig_map():
    import geopandas as gpd
    s = gpd.read_file(f'{C.WORK}/labels/sample.gpkg'); d = gpd.read_file('/scratch/xe2/cb8590/act_reference/ACT_districts.gpkg').to_crs(s.crs)
    f, ax = plt.subplots(1, 2, figsize=(7.2, 5.4), gridspec_kw=dict(wspace=.05, width_ratios=[1, 1.0])); b = s.total_bounds; p = s.copy(); p['geometry'] = s.geometry.centroid
    for a in ax:
        d.boundary.plot(ax=a, color='#9a9a9a', lw=.7); a.set_xlim(b[0] - 900, b[2] + 900); a.set_ylim(b[1] - 900, b[3] + 900); a.set_xticks([]); a.set_yticks([]); a.set_aspect('equal')
        for v in a.spines.values():
            v.set_visible(True); v.set_color(GRID)
    r = np.random.default_rng(0).permutation(len(p)); q = p.iloc[r]
    ax[0].scatter(q.geometry.x, q.geometry.y, s=1.2, lw=0, c=np.where(q.origin == 'native', COL['act'], COL['ps']))
    for n, c in (('Native', COL['act']), ('Exotic', COL['ps'])):
        ax[0].scatter([], [], s=18, c=c, label=f'{n} ({(p.origin == n.lower()).sum():,} crowns)')
    ax[0].legend(loc='lower left', fontsize=7, handletextpad=.2, borderpad=.2); ax[0].set_title('(a) Sampled crowns and districts', loc='left', fontsize=8)
    fc = ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2']
    ax[1].scatter(q.geometry.x, q.geometry.y, s=1.2, lw=0, c=[fc[k] for k in q.fold])
    for k in range(5):
        ax[1].scatter([], [], s=18, c=fc[k], label=f'Fold {k + 1}')
    ax[1].legend(loc='lower left', fontsize=7, handletextpad=.2, borderpad=.2); ax[1].set_title('(b) Five folds of 2 km blocks', loc='left', fontsize=8)
    pd6 = p.dissolve('dist6').geometry.centroid
    dx = {'Weston Creek': (-2300, 1900), 'Woden Valley': (1200, 0), 'Canberra Central': (300, 900)}
    for n, g in pd6.items():
        ax[0].annotate(n, (g.x + dx.get(n, (0, 0))[0], g.y + dx.get(n, (0, 0))[1]), ha='center', fontsize=7, weight='bold', bbox=dict(fc='white', ec='none', alpha=.75, pad=1))
    x, y = b[2] - 4600, b[1] - 300; ax[0].plot([x, x + 5000], [y, y], color=INK, lw=2); ax[0].text(x + 2500, y + 350, '5 km', ha='center', fontsize=7)
    save(f, 'fig1_study_area')


def fig_example(row=None):
    """One street of crowns in the four sources."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import from_bounds
    import chips
    import s03_sentinel2 as S2
    import s04_planet as P
    from s05_tiles import WB
    g = gpd.read_file(f'{C.WORK}/labels/sample.gpkg'); row = row if row is not None else int(json.load(open(f'{RES}/example_row.json'))['row']); geom = g.geometry[row]; cx, cy = geom.centroid.x, geom.centroid.y; h = 16.5
    act = ['2024-02', '2024-09', '2025-03', '2025-05', '2025-08']; esr = ['2020-03-23', '2020-10-14', '2022-03-16', '2024-05-09', '2026-04-30']; mon = ['2024-02', '2024-09', '2025-03', '2025-05', '2025-08']
    cap = pd.read_parquet(f'{C.WORK}/labels/esri_captures.parquet'); cap = cap[cap.row == row].set_index('release').SRC_DATE
    off = np.load(f'{C.WORK}/features/esri_offsets.npz'); f, ax = plt.subplots(4, 5, figsize=(7.2, 6.1), gridspec_kw=dict(wspace=.04, hspace=.22))
    def draw(a, im, ext, title, poly=None):
        a.imshow(im, extent=ext, interpolation='nearest'); xy = np.asarray(geom.exterior.coords if geom.geom_type == 'Polygon' else max(geom.geoms, key=lambda q: q.area).exterior.coords)[:, :2] if poly is None else poly
        a.plot(*xy.T, color='#ffe600', lw=1); a.set_title(title, fontsize=7, pad=2); a.set_xticks([]); a.set_yticks([])
    def crop(path, bands, scale):
        with rasterio.open(path) as r:
            w = from_bounds(cx - h, cy - h, cx + h, cy + h, r.transform); c0, r0 = int(np.floor(w.col_off)), int(np.floor(w.row_off)); n = int(np.ceil(2 * h / r.res[0])) + 5; c0 -= 2; r0 -= 2
            a = r.read(bands, window=((r0, r0 + n), (c0, c0 + n))).astype(float); t = r.transform
        return np.clip(a.transpose(1, 2, 0) / scale, 0, 1) ** .8, (t.c + c0 * t.a, t.c + (c0 + n) * t.a, t.f + (r0 + n) * t.e, t.f + r0 * t.e)
    S = {}; [S.setdefault(k[0][:7], []).append((k, v)) for k, v in S2.scenes()]
    site, Z, j = max(((k, z, int(np.nonzero(z['rows'] == row)[0][0])) for k in C.PS_SITE_BOX for z in [np.load(f'{C.WORK}/features/ps_{k}.npz')] if (z['rows'] == row).any()), key=lambda q: np.isfinite(q[1]['X3'][:, q[2], 0]).sum()); dirs = dict(P.list_scenes(site))
    X = np.load(f'{C.WORK}/features/s2_scenes_reg.npz'); red = {d: v for d, v in zip(X['dates'], X['X'][:, row, 2]) if np.isfinite(v)}; near = lambda q: sorted(q, key=lambda x: abs(x[1] - np.median([y[1] for y in q])))[0][0]
    for k, m in enumerate(mon):
        date = near([(x[0][0], red[x[0][0]]) for x in S[m] if x[0][0] in red]); v = [y for x in S[m] if x[0][0] == date for y in x[1]]; import glob
        d = max((x[1] for x in v), key=lambda x: crop(glob.glob(x + '/*nbart*_band04.tif')[0], [1], 1e4)[0].min())      # the granule that covers the window
        ims = [crop(glob.glob(d + f'/*nbart*_{b}.tif')[0], [1], 2400)[0][..., 0] for b in ('band04', 'band03', 'band02')]; ext = crop(glob.glob(d + '/*nbart*_band04.tif')[0], [1], 1700)[1]
        draw(ax[0, k], np.dstack(ims), ext, date)
        q = near([(i, Z['X3'][i, j, 5]) for i, st in enumerate(Z['stems']) if st.startswith(m.replace('-', '')) and np.isfinite(Z['X3'][i, j, 0])]); st = str(Z['stems'][q]); dx, dy = (3 * int(v) for v in Z['shift'][q])
        im, e = crop(f'{dirs[st]}/{st}{P.SUF}', [6, 4, 2], 2400); ext = (e[0] - dx, e[1] - dx, e[2] + dy, e[3] + dy); draw(ax[1, k], im, ext, f'{st[:4]}-{st[4:6]}-{st[6:8]}')
    for r, (kind, caps) in enumerate((('esri', esr), ('act', act))):
        for k, c in enumerate(caps):
            z = chips.Chips(kind, c); im = z.image(row); p = z.polygon(row, geom); mpp = .24370 if kind == 'esri' else .0746455; o = off['offset'][row, list(WB).index(c)] if kind == 'esri' else (0, 0)
            n = int(h / mpp); cen = np.array([z.size / 2, z.size / 2]) + o; lo = np.maximum(np.round(cen - n).astype(int), 0); hi = np.minimum(lo + 2 * n, z.size); sub = im[lo[1]:hi[1], lo[0]:hi[0]]
            v = str(int(cap[c])) if kind == 'esri' else ''; t = f'{v[:4]}-{v[4:6]}-{v[6:]}' if kind == 'esri' else c
            draw(ax[2 + r, k], sub, (0, sub.shape[1], sub.shape[0], 0), t, p + o - lo); ax[2 + r, k].set_xlim(0, sub.shape[1]); ax[2 + r, k].set_ylim(sub.shape[0], 0)
    for r in (0, 1):
        for a in ax[r]:
            a.set_xlim(cx - h, cx + h); a.set_ylim(cy - h, cy + h)
    for r, t in enumerate(('Sentinel-2\n10 m', 'PlanetScope\n3 m', 'Esri satellite\n0.31 - 0.5 m', 'ACT aerial\n0.075 m')):
        ax[r, 0].set_ylabel(t, fontsize=8)
    save(f, 'fig2_example_crown'); print(g.species[row])


COMMON = {'s2': 's2_all', 'ps': 'ps_all', 'act': 'act_mean', 'esri': 'esri_mean'}


def fig_main():
    d = scores(); best = json.load(open(f'{RES}/best_models.json')); f, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey=True, gridspec_kw=dict(wspace=.08, hspace=.38)); order = ['act', 'ps', 'esri', 's2']
    ctl = [('ctl_xy', 'Coordinates only'), ('ctl_majority', 'Majority class')]
    for r, sch in enumerate(('block', 'lodo')):
        for c, lev in enumerate(('origin', 'genus', 'species')):
            a = ax[r, c]; a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True)
            for i, k in enumerate(order):
                for m, fill, dy in ((COMMON[k], False, .17), (best[k], True, -.17)):
                    if (m, sch, lev) in d.index:
                        v = d.loc[(m, sch, lev)]; a.plot([v.lo, v.hi], [i + dy] * 2, color=COL[k], lw=1.6, solid_capstyle='round'); a.plot(v.macro_f1, i + dy, MARK[k], ms=6, mfc=COL[k] if fill else 'white', mec=COL[k], mew=1.3)
                        a.annotate(f'{v.macro_f1:.2f}', (v.hi, i + dy), xytext=(4, 0), textcoords='offset points', va='center', fontsize=6.5, color=INK)
            for i, (m, _) in enumerate(ctl):
                v = d.loc[(m, sch, lev)]; a.plot([v.lo, v.hi], [4 + i] * 2, color=COL['ctl'], lw=1.6); a.plot(v.macro_f1, 4 + i, 'o', ms=4, color=COL['ctl']); a.annotate(f'{v.macro_f1:.2f}', (v.hi, 4 + i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=6.5)
            a.set_ylim(5.6, -.6); a.set_yticks(range(6)); a.set_yticklabels([NAME[k] for k in order] + [t for _, t in ctl]); a.set_xlim(0, 1.13); a.set_xticks([0, .2, .4, .6, .8, 1]); a.tick_params(length=0)
            if r == 0:
                a.set_title(LEV[lev], fontsize=8)
            if r == 1:
                a.set_xlabel('Macro F1')
    ax[0, 0].text(0, 1.17, '(a) Held-out 2 km blocks', transform=ax[0, 0].transAxes, weight='bold'); ax[1, 0].text(0, 1.06, '(b) Held-out districts', transform=ax[1, 0].transAxes, weight='bold')
    h = [plt.Line2D([], [], marker='o', ls='', mfc='white', mec=INK, ms=6, label='Common classifier on crown means'), plt.Line2D([], [], marker='o', ls='', color=INK, ms=6, label='Best model for the source')]
    f.legend(handles=h, loc='lower center', ncol=2, bbox_to_anchor=(.5, -.05)); save(f, 'fig4_main_scores')


def rows_plot(a, d, items, sch, lev):
    a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True)
    for i, (m, lab, k) in enumerate(items):
        if m is None:
            continue
        v = d.loc[(m, sch, lev)]; a.plot([v.lo, v.hi], [i, i], color=COL[k], lw=1.6); a.plot(v.macro_f1, i, MARK[k], ms=6, color=COL[k]); a.annotate(f'{v.macro_f1:.2f}', (v.hi, i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=6.5)
    a.set_ylim(len(items) - .4, -.6); a.set_yticks([i for i, x in enumerate(items) if x[0]]); a.set_yticklabels([x[1] for x in items if x[0]]); a.tick_params(length=0)


def fig_ablation():
    d = scores(); f, ax = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True, gridspec_kw=dict(wspace=.06))
    items = [('act_mean', 'ACT aerial, pixels of 0.075 m', 'act'), ('act_mean_3m', 'ACT aerial averaged to 3 m', 'act'), ('act_mean_10m', 'ACT aerial averaged to 10 m', 'act'), (None, '', ''),
             ('ps_rgb_actdates', 'PlanetScope, 3 m', 'ps'), ('ps10_rgb_actdates', 'PlanetScope averaged to 10 m', 'ps'), ('s2_rgb_actdates', 'Sentinel-2, 10 m', 's2'), (None, '', ''),
             ('ps_ms_actdates', 'PlanetScope, 3 m, 8 bands', 'ps'), ('ps10_ms_actdates', 'PlanetScope averaged to 10 m, 8 bands', 'ps'), ('s2_ms_actdates', 'Sentinel-2, 10 m, 10 bands', 's2'), (None, '', ''),
             ('ps_all', 'PlanetScope, 3 m, 8 bands', 'ps'), ('ps10_all', 'PlanetScope averaged to 10 m, 8 bands', 'ps'), ('s2_all', 'Sentinel-2, 10 m, 10 bands', 's2')]
    for a, lev in zip(ax, ('genus', 'species')):
        rows_plot(a, d, items, 'block', lev); a.set_title(LEV[lev], fontsize=8); a.set_xlabel('Macro F1'); a.set_xlim(0, .75)
    for y, t in ((-.75, 'Same 7 months, red-green-blue only'), (7.1, 'Same 7 months, all bands'), (11.1, 'All 24 months, all bands')):
        ax[0].text(-.02, y, t, transform=ax[0].get_yaxis_transform(), ha='right', va='center', weight='bold', fontsize=7.5)
    save(f, 'fig5_ablation')


def fig_dates():
    d = scores(); f, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.22)); N = {'ps': ('p3', (1, 2, 4, 6, 12)), 's2': ('s2', (1, 2, 4, 6, 12)), 'act': ('act', (1, 2, 4, 7)), 'esri': ('esri', (1, 2, 4, 8))}
    for a, lev in zip(ax, ('genus', 'species')):
        end = {}
        for k, (q, ns) in N.items():
            v = [d.loc[(f'dates_{q}_{n}', 'block', lev)] for n in ns]; a.fill_between(ns, [x.lo for x in v], [x.hi for x in v], color=COL[k], alpha=.10, lw=0); a.plot(ns, [x.macro_f1 for x in v], color=COL[k], marker=MARK[k], ms=5, lw=2, label=NAME[k]); end[k] = v[-1].macro_f1
        for k in ('act', 'esri'):                                       # frozen image network inside the crown
            q = [(n, f'{k}_dino_crown_{n}') for n in (1, 2, 4)] + [(N[k][1][-1], f'{k}_dino_crown')]
            if all((m, 'block', lev) in d.index for _, m in q):
                v = [d.loc[(m, 'block', lev)].macro_f1 for _, m in q]; a.plot([n for n, _ in q], v, '--', color=COL[k], marker=MARK[k], mfc='white', ms=5, lw=1.6, label=NAME[k] + ', frozen network'); end[k + '_net'] = v[-1]
        a.grid(axis='y', color=GRID, lw=.6); a.set_xticks([1, 2, 4, 6, 7, 8, 12]); a.set_xlabel('Number of dates'); a.set_ylabel('Macro F1'); a.set_title(LEV[lev], fontsize=8); a.set_ylim(0, None)
        h, l = a.get_legend_handles_labels(); o = np.argsort([-v for v in end.values()])
        if lev == 'genus':
            H, La = [h[i] for i in o], [l[i] for i in o]
    f.legend(H, La, ncol=3, loc='lower center', bbox_to_anchor=(.5, -.17), fontsize=7); save(f, 'fig6_number_of_dates')


def fig_purity():
    d = pd.read_csv(f'{RES}/purity_bins.csv'); f, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=.08))
    M = [('act_mean', 'act', '-'), ('ps_all', 'ps', '-'), ('ps10_all', 'ps', '--'), ('s2_all', 's2', '-'), ('esri_mean', 'esri', '-')]
    for a, (v, t) in zip(ax, (('area_m2', 'Crown area (m²)'), ('own10', "Crown's share of its 10 m pixels"), ('neighbour_same', 'Share of those pixels under\nneighbours of the same class'))):
        ends = {}
        for m, k, ls in M:
            q = d[(d.variable == v) & (d.model == m) & (d.level == 'species')].sort_values('bin')
            if len(q):
                a.fill_between(q.bin_median, q.lo, q.hi, color=COL[k], alpha=.10, lw=0); a.plot(q.bin_median, q.balanced_accuracy, ls, color=COL[k], marker=MARK[k], ms=4.5, lw=1.8, mfc=COL[k] if ls == '-' else 'white', label=NAME[k] + (' averaged to 10 m' if ls == '--' else '')); ends[m] = q.balanced_accuracy.mean()
        a.grid(axis='y', color=GRID, lw=.6); a.set_xlabel(t); a.set_ylim(0, .62)
    ax[0].set_ylabel('Balanced accuracy, species (24)'); h, l = ax[0].get_legend_handles_labels(); o = np.argsort([-v for v in ends.values()]); h, l = [h[i] for i in o], [l[i] for i in o]; f.legend(h, l, ncol=5, loc='lower center', bbox_to_anchor=(.5, -.14), fontsize=7, columnspacing=1.2, handletextpad=.4); save(f, 'fig7_crown_size_and_mixing')


def fig_species():
    d = pd.read_csv(f'{RES}/per_class.csv'); d = d[(d.split == 'block') & (d.level == 'species') & d.source.isin(list(COL))]; p = d.pivot(index='label', columns='source', values='f1'); s = pd.read_parquet(f'{C.WORK}/labels/sample.parquet').drop_duplicates('species').set_index('species').origin
    f, ax = plt.subplots(figsize=(5.2, 5.6)); y = 0; yt, yl = [], []
    for o in ('native', 'exotic'):
        q = p[s.reindex(p.index) == o]; q = q.loc[q.max(axis=1).sort_values(ascending=False).index]; ax.text(-.02, y - .9, f'{o.capitalize()}', transform=ax.get_yaxis_transform(), ha='right', weight='bold')
        for n, r in q.iterrows():
            ax.plot([r.min(), r.max()], [y, y], color='#cfcfcf', lw=1.2, zorder=1)
            for k in ('s2', 'esri', 'ps', 'act'):
                if k in r:
                    ax.plot(r[k], y, MARK[k], color=COL[k], ms=5.5, mec='white', mew=.5, zorder=2)
            yt.append(y); yl.append(full(n)); y += 1
        y += 1.4
    ax.set_yticks(yt); ax.set_yticklabels(yl, style='italic'); ax.set_ylim(y - 1.6, -1.5); ax.set_xlim(0, 1); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xlabel('F1, best model of each source, held-out 2 km blocks'); ax.tick_params(length=0)
    ax.legend(handles=[plt.Line2D([], [], marker=MARK[k], ls='', color=COL[k], ms=5.5, label=NAME[k]) for k in ('act', 'ps', 'esri', 's2') if k in p], loc='lower right', fontsize=7); save(f, 'fig9_per_species')


def fig_confusion():
    f, ax = plt.subplots(1, 2, figsize=(7.2, 4.1), gridspec_kw=dict(wspace=.06)); s = pd.read_parquet(f'{C.WORK}/labels/sample.parquet').drop_duplicates('species').set_index('species')
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cfe2fa', '#257de0', '#0c2f5e'])
    for a, k in zip(ax, ('act', 's2')):
        m = pd.read_csv(f'{RES}/confusion_{k}_block_species.csv', index_col=0); o = sorted(m.index, key=lambda x: (s.origin[x] == 'exotic', x)); m = m.loc[o, o]; v = m.values / m.values.sum(1, keepdims=True); im = a.imshow(v, cmap=cm, vmin=0, vmax=.8); n = (s.origin[o] == 'native').sum()
        a.axhline(n - .5, color=MUTE, lw=.7); a.axvline(n - .5, color=MUTE, lw=.7); a.set_xticks(range(len(o))); a.set_xticklabels([full(x) for x in o], rotation=90, fontsize=5.5, style='italic'); a.set_yticks(range(len(o))); a.set_yticklabels([full(x) for x in o] if k == 'act' else [], fontsize=5.5, style='italic'); a.tick_params(length=0); a.set_title(NAME[k], fontsize=8); a.set_xlabel('Predicted')
        for x in a.spines.values():
            x.set_visible(True); x.set_color(GRID)
    ax[0].set_ylabel('Register name'); c = f.colorbar(im, ax=ax, shrink=.7, pad=.015); c.set_label('Share of the register class'); c.outline.set_visible(False); save(f, 'fig10_confusion')


def fig_fusion():
    d = scores(); it = [m for m in {i[0] for i in d.index} if m.startswith('fuse_')]; best = json.load(open(f'{RES}/best_models.json')); L = {'s2': 'Sentinel-2', 'ps': 'PlanetScope', 'act': 'ACT aerial', 'esri': 'Esri satellite'}
    row = [(best[k], L[k], k) for k in best] + [(m, ' + '.join(L[x] for x in m[5:].split('+')), 'ctl') for m in it]; row.sort(key=lambda r: -d.loc[(r[0], 'block', 'species')].macro_f1); MARK['ctl'] = 'o'
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True, gridspec_kw=dict(wspace=.06))
    for a, sch, t in zip(ax, ('block', 'lodo'), ('Held-out 2 km blocks', 'Held-out districts')):
        rows_plot(a, d, row, sch, 'species'); a.set_title(t, fontsize=8); a.set_xlabel('Macro F1, species (24)'); a.set_xlim(0, .85)
    save(f, 'fig11_fusion')


def fig_phenology():
    import evalu as E
    s = E.sample(); z = np.load(f'{C.WORK}/features/ps_monthly.npz')['X3']; y = np.load(f'{C.WORK}/features/s2_monthly_reg.npz')['X']; f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=.06))
    G = [('Eucalyptus', '#008a17'), ('Casuarina', '#00b894'), ('Pinus', '#257de0'), ('Quercus', '#f47230'), ('Fraxinus', '#f2a600'), ('Platanus', '#6a4ce2')]
    for a, x, r, n, t in ((ax[0], y, 2, 6, 'Sentinel-2'), (ax[1], z, 5, 7, 'PlanetScope')):
        v = (x[..., n] - x[..., r]) / (x[..., n] + x[..., r]); last = []
        for g, c in G:
            m = np.nanmedian(v[((s.genus == g) & s.checked).values], 0); a.plot(range(24), m, color=c, lw=1.8, label=g); last.append(m[6] + m[18])
        a.set_title(t, fontsize=8); a.grid(axis='y', color=GRID, lw=.6); a.set_xticks(range(0, 24, 3)); a.set_xticklabels([C.MONTHS[i] for i in range(0, 24, 3)], rotation=45, ha='right'); o = np.argsort(last)[::-1]
    ax[0].set_ylabel('NDVI, median crown'); h, l = ax[1].get_legend_handles_labels(); ax[1].legend([h[i] for i in o], [l[i] for i in o], loc='center left', bbox_to_anchor=(1, .5), prop=dict(size=7, style='italic')); save(f, 'figA1_phenology')


def fig_testsets():
    """The common classifier and the best models on every set of test crowns."""
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw=dict(wspace=.06)); best = json.load(open(f'{RES}/best_models.json')); L = pd.read_csv(f'{RES}/scores.csv')
    T = [('checked', 'PlanetScope screening (main)'), ('checked_s2', 'Sentinel-2 screening'), ('checked_act', 'ACT aerial screening'), ('checked_area', 'PlanetScope screening, areas where\n90% of the neighbours pass'), ('all', 'No screening')]; T = [x for x in T if x[0] in set(L.test)]
    for a, (M, t) in zip(ax, ((COMMON, 'Common classifier'), (best, 'Best model'))):
        a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True)
        for i, (k, _) in enumerate(T):
            d = scores(k)
            for j, q in enumerate(('act', 'ps', 'esri', 's2')):
                if (M[q], 'block', 'species') in d.index:
                    v = d.loc[(M[q], 'block', 'species')]; y = i + (j - 1.5) * .17; a.plot([v.lo, v.hi], [y, y], color=COL[q], lw=1.4); a.plot(v.macro_f1, y, MARK[q], ms=4.5, color=COL[q], label=NAME[q] if i == 0 else None)
        a.set_yticks(range(len(T))); a.set_yticklabels([x[1] for x in T]); a.set_ylim(len(T) - .4, -.6); a.set_xlim(0, .85); a.set_title(t, fontsize=8); a.set_xlabel('Macro F1, species (24)'); a.tick_params(length=0)
    h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=4, loc='lower center', bbox_to_anchor=(.5, -.1), fontsize=7); save(f, 'figA2_test_sets')


def fig_highres():
    """What the high-resolution models use: colours, texture, crown pattern and surroundings."""
    d = scores(); f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw=dict(wspace=.06))
    M = [('mean', 'Crown mean colour'), ('tex', 'Crown colour and texture statistics'), ('dino_crown', 'Frozen network, inside the crown'), ('dino_outside', 'Frozen network, surroundings only'), ('dino_cls', 'Frozen network, whole window'), ('ft', 'Fine-tuned network, whole window')]
    for a, sch, t in zip(ax, ('block', 'lodo'), ('Held-out 2 km blocks', 'Held-out districts')):
        a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True)
        for i, (m, _) in enumerate(M):
            for k, dy in (('act', -.14), ('esri', .14)):
                if (f'{k}_{m}', sch, 'species') in d.index:
                    v = d.loc[(f'{k}_{m}', sch, 'species')]; a.plot([v.lo, v.hi], [i + dy] * 2, color=COL[k], lw=1.6); a.plot(v.macro_f1, i + dy, MARK[k], ms=5.5, color=COL[k], label=NAME[k] if i == 0 else None); a.annotate(f'{v.macro_f1:.2f}', (v.hi, i + dy), xytext=(4, 0), textcoords='offset points', va='center', fontsize=6.5)
        a.set_yticks(range(len(M))); a.set_yticklabels([x[1] for x in M]); a.set_ylim(len(M) - .4, -.6); a.set_xlim(0, .85); a.set_title(t, fontsize=8); a.set_xlabel('Macro F1, species (24)'); a.tick_params(length=0)
    h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=2, loc='lower center', bbox_to_anchor=(.5, -.1), fontsize=7); save(f, 'fig8_high_resolution')


def fig_labels():
    """Register names against the blind leaf habit calls: examples, and the seasonal NDVI change that screens the names."""
    import geopandas as gpd
    import chips
    g = gpd.read_file(f'{C.WORK}/labels/sample.gpkg'); q = pd.read_parquet(f'{C.WORK}/labels/name_quality.parquet'); c = pd.read_csv(f'{RES}/label_check.csv'); c['amp'] = q.amp.values[c.row]
    thr = pd.read_csv(f'{RES}/name_check_rule.csv').query("rule == 'amp'").threshold.iloc[0]; c = c[c.call != 'X']; H = [chips.Chips('act', k) for k in ('2024-11', '2025-08')]
    ex = [c[c.row == k].iloc[0] for k in json.load(open(f'{RES}/label_example_rows.json'))]
    f = plt.figure(figsize=(7.2, 2.9)); gs = f.add_gridspec(1, 2, width_ratios=[2, 1], wspace=.22); gl = gs[0].subgridspec(2, 4, wspace=.05, hspace=.05); gr = gs[1].subgridspec(2, 1, hspace=.6)
    for j, e in enumerate(ex):
        for i, h in enumerate(H):
            a = f.add_subplot(gl[i, j]); a.imshow(h.image(e.row)[50:398, 50:398]); p = h.polygon(e.row, g.geometry[e.row]) - 50; a.plot(*np.r_[p, p[:1]].T, color='#ffe600', lw=.9); a.set_xlim(0, 348); a.set_ylim(348, 0); a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(f'{pretty(e.species)}', fontsize=6.5, style='italic', pad=2)
            if j == 0:
                a.set_ylabel(('November 2024', 'August 2025')[i], fontsize=7)
    f.text(.125, 1.0, '(a) Register name and image', weight='bold', fontsize=8)
    for x, w in ((.235, 'Name agrees'), (.47, 'Name contradicted')):
        f.text(x, .95, w, ha='center', fontsize=7)
    b = np.linspace(-.2, .4, 41)
    for k, (col, lab, t) in enumerate((('call', {'E': 'Evergreen', 'D': 'Deciduous'}, '(b) By the blind visual call'), ('habit', {'E': 'Evergreen', 'D': 'Deciduous'}, '(c) By the register name'))):
        a = f.add_subplot(gr[k]); a.axvline(thr, color=MUTE, lw=.8, ls=':')
        for v, cc in (('E', COL['act']), ('D', COL['ps'])):
            a.hist(c.amp[c[col] == v], b, color=cc, alpha=.55, label=lab[v])
        a.set_title(t, loc='left', weight='bold', fontsize=8); a.set_ylabel('Crowns'); a.set_xlabel('Summer minus winter NDVI' if k else ''); a.legend(fontsize=7, loc='upper right')
    save(f, 'fig3_name_check')


if __name__ == '__main__':
    for a in sys.argv[1:]:
        globals()['fig_' + a]()
