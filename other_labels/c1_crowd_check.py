"""How often do iNaturalist and NatureMapr (Canberra Nature Map) tree records agree with the ACT tree register at the same spot?
Records from the Atlas of Living Australia (no login).  Compares the species of each record with register trees within R metres, and with the same records moved 200 m as a measure of chance.
    c1_crowd_check.py      -> /scratch/xe2/cb8590/tree_labels/crowd_act.parquet, crowd_check.csv"""
import json, os, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pyogrio, pyproj, shapely
O = '/scratch/xe2/cb8590/tree_labels'; URL = 'https://biocache-ws.ala.org.au/ws/occurrences/search'; REG = '/g/data/xe2/John/Data/ACTtrees/ACTGOV_Tree_Assets.gpkg'; FL = 'scientificName,genus,species,decimalLatitude,decimalLongitude,coordinateUncertaintyInMeters,eventDate,identificationVerificationStatus,occurrenceID,dataResourceName'
two = lambda s: ' '.join(str(s).replace('_', ' ').replace(' x ', ' ').split()[:2])


def fetch(a):
    src, gen, start = a; q = [('q', 'genus:(' + ' OR '.join(gen) + ')'), ('fq', f'dataResourceName:"{src}"'), ('fq', 'decimalLongitude:[148.95 TO 149.25] AND decimalLatitude:[-35.50 TO -35.13]'), ('pageSize', 100), ('start', start), ('fl', FL), ('facet', 'false'), ('sort', 'id')]
    f = f'{O}/ala/{src[:4]}_{gen[0]}_{start}.json'
    if os.path.exists(f):
        j = json.load(open(f)); return j['occurrences'], j['totalRecords']
    for n in range(8):                                                                          # one request every second and a half, and a pause when the Atlas asks for one
        time.sleep(1.5)
        try:
            j = json.loads(urllib.request.urlopen(URL + '?' + urllib.parse.urlencode(q), timeout=60).read()); json.dump(j, open(f, 'w')); return j['occurrences'], j['totalRecords']
        except Exception as e:
            print('waiting', src, start, e, flush=True); time.sleep(20 * (n + 1))
    raise SystemExit('the Atlas is not answering')


if __name__ == '__main__':
    os.makedirs(f'{O}/ala', exist_ok=True); t = time.time(); r = pyogrio.read_dataframe(REG, columns=['BOTANICAL_NAME'], use_arrow=False).to_crs(7855); r = r[~r.geometry.is_empty & r.geometry.notna()]; r['sp'] = r.BOTANICAL_NAME.map(two); r['gen'] = r.sp.str.split().str[0]; r = r[r.sp.str.split().str.len() == 2]; r = r[~r.sp.str.contains(r'sp\.|spp|hybrid|unknown|cultivar', case=False)]
    G = [g for g in r.gen.value_counts().head(80).index if g.isalpha()]; print(len(r), 'register trees named to species,', r.sp.nunique(), 'species', f'{time.time() - t:.0f} s', flush=True)
    if not os.path.exists(f'{O}/crowd_act.parquet'):
        S = [(s, G[i:i + 8]) for s in ('iNaturalist Australia', 'NatureMapr') for i in range(0, 80, 8)]
        with ThreadPoolExecutor(1) as ex:
            F = list(ex.map(fetch, [(s, g, 0) for s, g in S])); M = list(ex.map(fetch, [(s, g, k) for (s, g), (_, n) in zip(S, F) for k in range(100, min(n, 4900), 100)]))
        pd.DataFrame([x for f, _ in F + M for x in f]).drop_duplicates('occurrenceID').to_parquet(f'{O}/crowd_act.parquet')
    c = pd.read_parquet(f'{O}/crowd_act.parquet'); c['sp'] = c.species.fillna(c.scientificName).map(two); c = c[c.sp.str.split().str.len() == 2]; c['unc'] = pd.to_numeric(c.coordinateUncertaintyInMeters, errors='coerce'); c['status'] = c.identificationVerificationStatus.fillna('')
    x, y = pyproj.Transformer.from_crs(4326, 7855, always_xy=True).transform(c.decimalLongitude.values, c.decimalLatitude.values); xy = shapely.get_coordinates(r.geometry.centroid.values); T = shapely.STRtree(shapely.points(xy)); rs, rg = r.sp.values, r.gen.values; cs = c.sp.values; cg = c.sp.str.split().str[0].values; known = np.isin(cs, r.sp.unique()); an = np.random.default_rng(1).uniform(0, 2 * np.pi, len(c))
    print(f'{len(c)} records with a species, fetched and read {time.time() - t:.0f} s', flush=True); Z = []
    K = {'iNaturalist, research grade, within 10 m': (c.dataResourceName.str.startswith('iNat') & c.status.eq('research') & (c.unc <= 10)).values, 'iNaturalist, research grade, all': (c.dataResourceName.str.startswith('iNat') & c.status.eq('research')).values, 'iNaturalist, not yet confirmed': (c.dataResourceName.str.startswith('iNat') & c.status.ne('research')).values, 'NatureMapr': c.dataResourceName.eq('NatureMapr').values}
    for R in (5, 10, 20):
        for where, (px, py) in dict(real=(x, y), moved=(x + 200 * np.cos(an), y + 200 * np.sin(an))).items():
            i, j = T.query(shapely.points(px, py), predicate='dwithin', distance=R); near = np.zeros(len(c), bool); near[i] = True; same = near & False; same[i[cs[i] == rs[j]]] = True; gen = near & False; gen[i[cg[i] == rg[j]]] = True
            for k, m in K.items():
                n = m & known & near; Z.append(dict(source=k, metres=R, where=where, records=int((m & known).sum()), near_a_register_tree=int(n.sum()), same_species=(same & n).sum() / max(n.sum(), 1), same_genus=(gen & n).sum() / max(n.sum(), 1), genus_there=int((gen & n).sum()), species_given_genus=(same & n).sum() / max((gen & n).sum(), 1)))
    z = pd.DataFrame(Z).round(3); z.to_csv(f'{O}/crowd_check.csv', index=False); print(z.to_string()); print(f'{time.time() - t:.0f} s')
