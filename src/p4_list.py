"""More photos per plant, step 2: which new iNaturalist photos to fetch.  PBS, 14 CPUs, after p3_tables.py.
    p4_list.py count                      -> inat/cand.parquet, inat/count.csv: new photos available for each plant, by grade
    p4_list.py list --cap 3000            -> photos_more/rows.json (as photos/rows.json, plus grade and place), photos_more/list.csv
Left out: every photographer with a photo in the test or in the set that watches the training; every sighting we already have; every photo of the same plant taken within 300 m and a day of a test photo;
licences that forbid changes.  Sightings that are not research grade are used only for plants that stay under --low photos without them.
Order within a plant: the ACT and 300 km around it, Australia, the rest; in each of these one photo per photographer first, then a second one, and so on, and the first photo of a sighting before its others.
Order in the list: plants with few photos first, then every plant's next 500, and so on, so that a download that stops early is still even."""
import argparse, json, os, time
import numpy as np, pandas as pd
from p2_net import W, fold
from p3_tables import D, con
OUT = '/scratch/xe2/cb8590/yearend/gpu/photos_more'; LIC = {'CC0': 'publicdomain/zero/1.0', 'PD': 'publicdomain/mark/1.0', 'CC-BY': 'licenses/by/4.0', 'CC-BY-NC': 'licenses/by-nc/4.0', 'CC-BY-SA': 'licenses/by-sa/4.0', 'CC-BY-NC-SA': 'licenses/by-nc-sa/4.0'}


def names(keys):
    """taxon_id -> key.  A key has the species that make up at least 10 % of its present photos, with their subspecies.  Two pairs of keys are one species: their new photos are shared out as the old ones are (`pair`)."""
    n = pd.read_csv(f'{D}/key_names.csv', dtype={'key': str}); n = n[(n.share >= .1) & (n['rank'] == 'species') & n.key.isin(keys)].sort_values('n', ascending=False).astype({'sp': int}); return n[['key', 'sp']].drop_duplicates('sp'), [(q.key.values, q.n.values / q.n.sum()) for _, q in n.groupby('sp') if len(q) > 1]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what'); ap.add_argument('--cap', type=int, default=3000); ap.add_argument('--low', type=int, default=400); a = ap.parse_args(); t = time.time(); keys = json.load(open(f'{W}/models/base/keys.json'))
    old = pd.read_parquet(f'{D}/old.parquet'); old['f'] = [fold(w) for w in old.who]; test = old[(old.f < 25) & (old.act == 1) & old.key.isin(keys)]; seen = old[((old.f >= 25) & (old.f < 30)) | old.index.isin(test.index)]; no = seen.observer_id.dropna().astype(int).unique()
    if a.what == 'count':
        c = con(); n, pair = names(keys); print(len(n), 'species for', n.key.nunique(), 'plants; pairs', [k.tolist() for k, _ in pair], '| photographers left out', len(no), '| test photos', len(test), 'in the tables', round(test.obs.notna().mean(), 4)); no = pd.DataFrame(dict(observer_id=no)); have = old[['obs']].dropna()
        c.execute(f"CREATE TABLE tx AS SELECT t.taxon_id, n.key FROM read_csv('{D}/taxa.csv.gz', delim='\t', header=true, quote='') t JOIN n ON t.taxon_id = n.sp OR (t.rank_level < 10 AND list_contains(string_split(t.ancestry, '/'), n.sp::VARCHAR))"); print(c.sql('SELECT count(*) FROM tx').fetchone(), 'names with subspecies')
        c.execute(f"CREATE TABLE ob AS SELECT o.*, tx.key FROM '{D}/observations.parquet' o JOIN tx USING (taxon_id) WHERE observer_id NOT IN (SELECT observer_id FROM no) AND obs::VARCHAR NOT IN (SELECT obs::VARCHAR FROM have)"); print(c.sql('SELECT count(*) FROM ob').fetchone(), 'sightings', f'{time.time() - t:.0f} s', flush=True)
        q = c.execute(f"SELECT p.photo_id, p.obs::VARCHAR AS obs, p.ext, p.license, p.position, ob.observer_id, ob.key, ob.grade, ob.day, ob.lat, ob.lon FROM '{D}/photos.parquet' p JOIN ob USING (obs) WHERE p.license IN ({','.join(repr(k) for k in LIC)})").df().drop_duplicates('photo_id'); q = q[~q.photo_id.isin(old.photo_id)]
        for k, w in pair:
            m = (q.key == k[0]).values; u = q.observer_id[m].unique(); q.loc[m, 'key'] = q.observer_id[m].map(dict(zip(u, np.random.default_rng(0).choice(k, len(u), p=w)))).values
        T = test[test.lat.notna() & test.day.notna()][['key', 'day', 'lat', 'lon']].copy(); T['day'] = pd.to_datetime(T.day); z = q[q.lat.between(-37, -34) & q.lon.between(147.5, 150.5)][['photo_id', 'key', 'day', 'lat', 'lon']].copy(); z['day'] = pd.to_datetime(z.day); z = z.merge(T, on='key', suffixes=('', '_t')); z = z[((z.day - z.day_t).abs() <= pd.Timedelta(days=1)) & (np.hypot((z.lat - z.lat_t) * 111, (z.lon - z.lon_t) * 91) < .3)]
        q = q[~q.photo_id.isin(z.photo_id)]; print('photos', len(q), '| left out beside a test photo', z.photo_id.nunique(), f'{time.time() - t:.0f} s'); q['zone'] = np.select([np.hypot((q.lat + 35.35) * 111, (q.lon - 149.05) * 91) < 300, q.lat.between(-44, -10) & q.lon.between(112, 154)], [0, 1], 2); q.to_parquet(f'{D}/cand.parquet')
        o = old[~old.index.isin(seen.index) & old.key.isin(keys)]; r = pd.DataFrame(index=keys); r['had'] = o[o.f >= 30].key.value_counts(); r['unused'] = o[o.f < 25].key.value_counts()
        for g in ('research', 'needs_id', 'casual'):
            s = q[q.grade == g]; r[g] = s[s.position == 0].key.value_counts(); r[g + '_all'] = s.key.value_counts()
        r = r.fillna(0).astype(int); r['aus'] = q[(q.grade == 'research') & (q.zone < 2)].key.value_counts(); r['test'] = test.key.value_counts(); r = r.fillna(0).astype(int); r['name'] = pd.Series({str(s['key']): s['name'] for s in json.load(open(f'{W}/species.json'))}); r.to_csv(f'{D}/count.csv'); print(r.describe(percentiles=[.05, .1, .25, .5, .75, .9]).round(0).to_string()); print(r.sort_values('had').head(70).to_string())
        for cap in (1000, 2000, 3000, 5000):
            print(cap, 'research photos, first of each sighting:', int(np.minimum(r.research, cap).sum()), '| all:', int(np.minimum(r.research_all, cap).sum()), '| plants reaching it', int((r.research_all >= cap).sum()))
        raise SystemExit
    q = pd.read_parquet(f'{D}/cand.parquet'); r = pd.read_csv(f'{D}/count.csv', index_col=0, dtype={0: str}); r.index = r.index.astype(str); q['no'] = q.grade.map({'research': 0, 'casual': 1, 'needs_id': 1}); q = q[q.position < 6]
    q = q.sample(frac=1, random_state=1); q['round'] = q.sort_values(['no', 'position'], kind='stable').groupby(['key', 'zone', 'observer_id']).cumcount(); q['late'] = (q.position > 1).astype(int); q = q.sort_values(['key', 'no', 'late', 'zone', 'round'], kind='stable'); q['k'] = q.groupby('key').cumcount(); base = q.key.map(r.had + r.unused); good = q.key.map(q[q.no == 0].key.value_counts()).fillna(0)
    m = np.where(q.no == 0, q.k < a.cap, (base + good < a.low) & (base + q.k < a.low)); q = q[m]; o = pd.read_csv(f'{D}/observers.csv.gz', sep='\t', quoting=3, index_col=0); w = o.name.where(o.name.notna() & (o.name.astype(str).str.strip() != ''), o.login).astype(str); w = w.reindex(q.observer_id).fillna('').values; known = old.dropna(subset=['observer_id']).drop_duplicates('observer_id').set_index('observer_id').who; w = np.where(q.observer_id.isin(known.index), known.reindex(q.observer_id).values, w); m = ~pd.Series(w).isin(set(seen.who)).values; print('left out by the photographer\'s name:', int((~m).sum())); q, w = q[m], w[m]
    R = [[k, u, int(z == 0), str(p), f'{i}/original.{e}', f'http://creativecommons.org/{LIC[l]}/', int(str(d)[:4]) if str(d)[:4].isdigit() else 0, g, int(z)] for k, u, z, p, i, e, l, d, g, z in zip(q.key, q.obs, q.zone, w, q.photo_id, q.ext, q.license, q.day, q.grade, q.zone)]
    os.makedirs(OUT, exist_ok=True); assert not os.path.exists(f'{OUT}/rows.json'); j = np.lexsort((np.random.default_rng(1).random(len(q)), np.where(base[q.index] < a.low, 0, 1 + q.k // 500))); R = [R[i] for i in j]; json.dump(R, open(f'{OUT}/rows.json', 'w')); n = q.key.value_counts(); r['new'] = n; r['new'] = r.new.fillna(0).astype(int); r['new_unsure'] = q[q.no == 1].key.value_counts(); r.to_csv(f'{OUT}/list.csv')
    tot = r.had + r.unused + r.new; print(len(R), 'photos of', q.key.nunique(), 'plants by', q.observer_id.nunique(), 'photographers;', int((q.no == 1).sum()), 'not research grade;', q.zone.value_counts().to_dict()); print('training photos per plant, before:', r.had.describe().round().to_dict(), 'after:', tot.describe().round().to_dict(), 'under 100:', int((r.had < 100).sum()), '->', int((tot < 100).sum()), 'under 200:', int((r.had < 200).sum()), '->', int((tot < 200).sum())); print(f'{time.time() - t:.0f} s')
