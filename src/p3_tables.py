"""More photos per plant, step 1: iNaturalist's open data tables (yearend/gpu/inat/*.csv.gz, 27 Dec 2026) as Parquet, and which of its names each of our plants has.  PBS, 14 CPUs.
    p3_tables.py photos|observations      one table to Parquet
    p3_tables.py names                    inat/old.parquet: sighting, photographer and name of every photo we have; inat/names.parquet: key, taxon_id (subspecies and hybrids of a species included), species, share"""
import json, os, sys, time
import duckdb, pandas as pd
D = '/scratch/xe2/cb8590/yearend/gpu/inat'; W = '/scratch/xe2/cb8590/plant_photos'
KEEP = dict(photos='photo_id, observation_uuid::UUID AS obs, observer_id, extension AS ext, license, position', observations='observation_uuid::UUID AS obs, observer_id, latitude AS lat, longitude AS lon, taxon_id, quality_grade AS grade, observed_on AS day')
TYPE = dict(photos="{'photo_uuid':'VARCHAR','photo_id':'BIGINT','observation_uuid':'VARCHAR','observer_id':'INTEGER','extension':'VARCHAR','license':'VARCHAR','width':'VARCHAR','height':'VARCHAR','position':'INTEGER'}", observations="{'observation_uuid':'VARCHAR','observer_id':'INTEGER','latitude':'DOUBLE','longitude':'DOUBLE','positional_accuracy':'VARCHAR','taxon_id':'INTEGER','quality_grade':'VARCHAR','observed_on':'DATE','anomaly_score':'VARCHAR'}")


def con():
    c = duckdb.connect(); c.execute(f"SET threads={os.environ.get('PBS_NCPUS', 2)}; SET memory_limit='{os.environ.get('MEM', '40GB')}'; SET preserve_insertion_order=false; SET temp_directory='{os.environ.get('PBS_JOBFS', D)}'"); return c


if __name__ == '__main__':
    w = sys.argv[1]; t = time.time(); c = con()
    if w in KEEP:
        c.execute(f"COPY (SELECT {KEEP[w]} FROM read_csv('{D}/{w}.csv.gz', delim='\t', header=true, quote='', columns={TYPE[w]}, nullstr='')) TO '{D}/{w}.parquet.part' (FORMAT parquet, COMPRESSION zstd)"); os.replace(f'{D}/{w}.parquet.part', f'{D}/{w}.parquet'); print(w, c.sql(f"SELECT count(*) FROM '{D}/{w}.parquet'").fetchone(), f'{time.time() - t:.0f} s'); raise SystemExit
    R = pd.DataFrame(json.load(open(f'{W}/photos/rows.json')), columns=['key', 'gbif', 'act', 'who', 'file', 'licence', 'year']); R['i'] = range(len(R)); R['photo_id'] = R.file.str.split('/').str[0].astype(int)
    old = c.execute(f"SELECT R.i, R.key, R.act, R.who, R.photo_id, p.obs::VARCHAR AS obs, p.observer_id, o.taxon_id, o.day, o.lat, o.lon, o.grade FROM R LEFT JOIN (SELECT * FROM '{D}/photos.parquet' SEMI JOIN R USING (photo_id)) p USING (photo_id) LEFT JOIN '{D}/observations.parquet' o ON o.obs = p.obs ORDER BY i").df(); old = old.drop_duplicates('i'); old.to_parquet(f'{D}/old.parquet')
    T = c.execute(f"SELECT taxon_id, ancestry, rank_level, rank, name FROM read_csv('{D}/taxa.csv.gz', delim='\t', header=true, quote='')").df(); T = T.set_index('taxon_id'); anc = T.ancestry.fillna('').str.split('/'); lv = T.rank_level
    def species(t):                                                  # the species a name belongs to
        if t not in T.index or lv[t] == 10:
            return t
        return next((int(q) for q in reversed(anc[t]) if q and int(q) in T.index and lv[int(q)] == 10), t)
    u = {t: species(int(t)) for t in old.taxon_id.dropna().unique()}; old['sp'] = old.taxon_id.map(u); n = old.groupby(['key', 'sp']).size().rename('n').reset_index(); n['share'] = n.n / n.groupby('key').n.transform('sum'); n['name'] = n.sp.map(T.name); n['rank'] = n.sp.map(T['rank']); n.to_csv(f'{D}/key_names.csv', index=False)
    print(len(old), 'photos; found in the tables', round(old.obs.notna().mean(), 4), '| grade', old.grade.value_counts(normalize=True).round(3).to_dict()); b = n.sort_values('share', ascending=False).drop_duplicates('key'); print('keys', len(b), 'main name under 90 %:', (b.share < .9).sum()); print(b[b.share < .9].to_string()); print('names under more than one key'); print(n[(n.share > .1) & n.sp.isin(n[n.share > .1].sp.value_counts().loc[lambda v: v > 1].index)].sort_values('sp').to_string()); print(f'{time.time() - t:.0f} s')
