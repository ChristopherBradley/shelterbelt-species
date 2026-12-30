"""More photos per plant, step 2c (GPU, minutes): photos of sightings that are not research grade are kept only if the present big network has their plant among its first five.
    p4_doubt.py      -> photos_more/keep.npy (one per row of rows.json; True for research grade), doubt.csv (kept and not, per plant)"""
import json, os
import numpy as np, pandas as pd, timm, torch
from torch.utils.data import DataLoader
import store
from p2_net import DEV, N, NETS, W, Photos, norm
MORE = '/scratch/xe2/cb8590/yearend/gpu/photos_more'

if __name__ == '__main__':
    R = json.load(open(f'{MORE}/rows.json')); keys = json.load(open(f'{W}/models/base/keys.json')); ix = {k: i for i, k in enumerate(keys)}; y = np.array([ix[r[0]] for r in R]); q = np.array([r[7] != 'research' for r in R]); S = {}
    for k in np.unique(np.flatnonzero(q) // N):
        f = f'{MORE}/s{k:04d}'; S[k] = store.Store(f, ram=False) if os.path.exists(f + '_off.npy') else None
    i = np.array([j for j in np.flatnonzero(q) if S[j // N] is not None and S[j // N].has(j % N)]); net = timm.create_model(NETS['base'], num_classes=len(keys)).to(DEV).to(memory_format=torch.channels_last).eval(); net.load_state_dict(torch.load(f'{W}/models/base/net.pt', map_location='cpu')); cfg = timm.data.resolve_model_data_config(net); mean, std = (torch.tensor(cfg[k], device=DEV).view(1, 3, 1, 1) for k in ('mean', 'std')); H = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for x, t in DataLoader(Photos(S, i, y, False), 256, num_workers=11, pin_memory=True):
            x = norm(x, mean, std, False); p = net(x).float().softmax(1) + net(x.flip(-1)).float().softmax(1); H.append((p.topk(5, 1)[1].cpu() == t[:, None]).numpy())
    H = np.concatenate(H); keep = ~q; keep[i] = H.any(1); np.save(f'{MORE}/keep.npy', keep); d = pd.DataFrame(dict(key=np.array(keys)[y[i]], kept=H.any(1), first=H[:, 0])).groupby('key').agg(photos=('kept', 'size'), kept=('kept', 'sum'), first=('first', 'mean')); d.to_csv(f'{MORE}/doubt.csv'); print(len(i), 'photos that are not research grade; plant is the first name for', round(H[:, 0].mean(), 3), 'and in the first five for', round(H.any(1).mean(), 3)); print(d.describe().round(2).to_string())
    c = pd.read_csv(f'{MORE}/list.csv', index_col=0, dtype={0: str}); c.index = c.index.astype(str); n = c.had + c.unused + pd.Series(np.array(keys)[y[keep]]).value_counts().reindex(c.index).fillna(0); print('plants to train on with fewer than 100 photos:', int((c.had < 100).sum()), 'before,', int((n < 100).sum()), 'now; fewer than 200:', int((c.had < 200).sum()), 'before,', int((n < 200).sum()), 'now')
