"""Plant photos, step 1: the openly licensed iNaturalist photos in lists/*.json, made smaller (short side 288 px) and packed 4,000 to a file.  copyq (internet).
    p1_photos.py [--limit N shards]     lists/<GBIF key>.json rows: [sighting, ACT 0/1, photographer, "<photo>/<file>", licence, year]      restartable
photos/s0000.bin, s0000_off.npy, and photos/rows.json (same order over all shards)"""
import argparse, glob, json, os, random, threading, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, requests
import store
W = '/scratch/xe2/cb8590/plant_photos'; U = 'https://inaturalist-open-data.s3.amazonaws.com/photos/'; N, SIDE = 4000, 288; L = threading.local()


def get(r):
    if not hasattr(L, 's'):
        L.s = requests.Session(); L.s.headers['User-Agent'] = 'plant-photo-list/1.0'
    p, f = r[4].split('/'); u = f'{U}{p}/medium.{f.rsplit(".", 1)[-1]}'
    for k in range(5):
        try:
            q = L.s.get(u, timeout=60)
            if q.status_code == 200:
                a = cv2.imdecode(np.frombuffer(q.content, np.uint8), cv2.IMREAD_COLOR)
                if a is None:
                    return b''
                f = SIDE / min(a.shape[:2]); a = cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else a; return cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            if q.status_code in (403, 404):
                return b''
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args(); D = f'{W}/photos'; os.makedirs(D, exist_ok=True); f = f'{D}/rows.json'
    if not os.path.exists(f):
        R = [[os.path.basename(p)[:-5], *r] for p in sorted(glob.glob(f'{W}/lists/*.json')) for r in json.load(open(p))]; random.Random(1).shuffle(R); json.dump(R, open(f, 'w'))
    R = json.load(open(f)); S = range(0, len(R), N); t0 = time.time(); done = bad = 0; print(len(R), 'photos in', len(S), 'files', flush=True)
    with ThreadPoolExecutor(24) as ex:
        for k, i in enumerate(S):
            b = f'{D}/s{k:04d}'
            if os.path.exists(b + '_off.npy'):
                continue
            o = list(ex.map(get, R[i:i + N])); n = sum(v is None for v in o); bad += n
            if n > .2 * len(o):
                raise SystemExit(f'{n} of {len(o)} failed: stopping')
            store.write(b, [v or b'' for v in o], len(o)); done += 1; print(k, f'missing {sum(not v for v in o)}  {done * N / (time.time() - t0):.0f} photos/s', flush=True)
            if a.limit and done >= a.limit:
                break
    print('DONE', done, 'files,', bad, 'photos not fetched', flush=True)
