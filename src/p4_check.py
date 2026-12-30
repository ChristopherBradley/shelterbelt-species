"""Independent check of photos_more/rows.json against the test and watch photos: same photo, same sighting, same photographer (number and name).  PBS, 1 CPU, 16 GB."""
import json
import pandas as pd
from p2_net import W, fold
from p3_tables import D
R = pd.DataFrame(json.load(open('/scratch/xe2/cb8590/yearend/gpu/photos_more/rows.json')), columns=['key', 'obs', 'act', 'who', 'file', 'licence', 'year', 'grade', 'zone']); R['photo_id'] = R.file.str.split('/').str[0].astype(int); R = R.merge(pd.read_parquet(f'{D}/cand.parquet', columns=['photo_id', 'observer_id', 'day']), on='photo_id', how='left')
o = pd.read_parquet(f'{D}/old.parquet'); o = o[o.key.isin(json.load(open(f'{W}/models/base/keys.json')))]; o['f'] = [fold(w) for w in o.who]; t = o[(o.f < 25) & (o.act == 1)]; v = o[(o.f >= 25) & (o.f < 30)]; print(len(R), 'new photos, twice in the list', int(R.photo_id.duplicated().sum()), '| already had', int(R.photo_id.isin(o.photo_id).sum()), '| sighting already had', int(R.obs.isin(o.obs.dropna()).sum()))
for n, s in (('test', t), ('watch', v)):
    print(n, len(s), 'photos; new photos by the same photographer number', int(R.observer_id.isin(s.observer_id.dropna()).sum()), 'or name', int(R.who.isin(s.who).sum()))
print('new photos of a test plant in the ACT region on the same day as a test photo of it, other photographers:', len(R[R.zone == 0].assign(day=lambda q: pd.to_datetime(q.day)).merge(t.assign(day=pd.to_datetime(t.day))[['key', 'day']].drop_duplicates(), on=['key', 'day'])))
print(R.licence.value_counts().to_dict(), R.grade.value_counts().to_dict(), 'photos per sighting', R.groupby('obs').size().describe().round(2).to_dict())
