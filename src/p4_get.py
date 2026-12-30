"""More photos per plant, step 2b: fetch and pack the photos of photos_more/rows.json, as p1_photos.py does.  copyq, up to 6 jobs at a time (each 1 CPU, 24 connections, about 77 photos/s).  Restartable.
    p4_get.py PART PARTS [--stop 2026-12-31T11:00]"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import store
from p1_photos import N, get
OUT = '/scratch/xe2/cb8590/yearend/gpu/photos_more'

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('part', type=int); ap.add_argument('parts', type=int); ap.add_argument('--stop', default='2026-12-31T11:00'); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args(); R = json.load(open(f'{OUT}/rows.json')); K = range(a.part, -(-len(R) // N), a.parts); t0 = time.time(); done = bad = 0; print(len(R), 'photos,', len(K), 'files for this job', flush=True)
    with ThreadPoolExecutor(24) as ex:
        for k in K:
            b = f'{OUT}/s{k:04d}'
            if os.path.exists(b + '_off.npy'):
                continue
            if datetime.now().isoformat() > a.stop or (a.limit and done >= a.limit):
                print('time to stop'); break
            o = list(ex.map(get, R[k * N:(k + 1) * N])); n = sum(v is None for v in o); bad += n
            if n > .2 * len(o):
                raise SystemExit(f'{n} of {len(o)} failed: stopping')
            store.write(b, [v or b'' for v in o], len(o)); done += 1; print(k, f'missing {sum(not v for v in o)}  {done * N / (time.time() - t0):.0f} photos/s', flush=True)
    print('DONE', done, 'files,', bad, 'photos not fetched', flush=True)
