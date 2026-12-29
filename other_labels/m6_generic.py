"""Melbourne test, step 6 (GPU): the same pictures through the network as it was before it saw any Canberra tree (weights from general photographs), to see what the Canberra training adds.
    m6_generic.py      -> melbourne_trees/generic.npz (row; full: the whole window, crown: everything outside the outline set to grey; mean of the February 2019 and May 2020 pictures)"""
import json, time
import numpy as np, torch
from torch.utils.data import DataLoader
import sys
sys.path.insert(0, "/home/147/cb8590/Projects/shelterbelt-species/act_species_big/src")
import store                                                          # noqa: E402
from m4_names import A, DEV, METRES, One, W, Net, prepare                # noqa: E402
from b3_windows import CAPS                                          # noqa: E402

if __name__ == '__main__':
    t = time.time(); model = json.load(open(f'{A}/runs/new_base__block_-1_0/done.json'))['args']['model']; n = Net(model, len(CAPS), 2, pretrained=True).to(DEV).to(memory_format=torch.channels_last).eval(); S = [store.Store(f'{W}/win/{c}') for c in ('2019-02', '2020-05')]; M = np.load(f'{W}/win/masks.npy'); pos = np.flatnonzero([all(s.has(i) for s in S) for i in range(len(M))]); F = {k: [] for k in ('full', 'crown')}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for x, m, ok in DataLoader(One(S, M, pos), 96, num_workers=11, pin_memory=True):
            v = prepare(x, m, 24. / METRES, False); c = v.clone(); c[:, :3] *= (v[:, 3:] > .5)
            for k, u in (('full', v), ('crown', c)):
                F[k].append(n.b(u).view(*ok.shape, -1).float().mean(1).cpu().numpy())
    np.savez(f'{W}/generic.npz', row=pos, **{k: np.concatenate(v).astype(np.float16) for k, v in F.items()}); print(len(pos), 'trees', F['full'][0].shape, f'{(time.time() - t) / 60:.1f} min DONE')
