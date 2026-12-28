"""The paper's five (block) or six (district) fine-tuned aerial networks on every named crown they were not trained near, for scoring the average of the paper's networks and ours.
    b6_paper_nets.py [block lodo]      -> runs/paper_act_ft__<scheme>_<fold>_0/pred.npz : row, P of the paper's 24 classes (four flips, as in the paper)
Same seven surveys and picture scale as win/new; the networks are only read.  Prints how closely the paper's own answers are reproduced."""
import json, os, sys, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
import store
from b4_net import DEV, Crowns, Net, W, predict, table
PAPER = '/scratch/xe2/cb8590/act_species_paper'


def paper_net(scheme, k):
    n = Net('tiny', 7, 24, pretrained=False); n.load_state_dict({a: v.float() for a, v in torch.load(f'{PAPER}/models/act_ft__{scheme}_{k}.pt', map_location='cpu').items()}); return n.to(DEV).to(memory_format=torch.channels_last).eval()


if __name__ == '__main__':
    g, sp, core = table(); meta = json.load(open(f'{W}/win/new/meta.json')); rows = np.array(meta['rows']); pos = np.full(len(g), -1); pos[rows] = np.arange(len(rows)); g['pos'] = pos; S = [store.Store(f'{W}/win/new/{c}') for c in meta['caps']]; M = np.load(f'{W}/win/new/masks.npy')
    sys.path.insert(0, '/home/147/cb8590/Projects/shelterbelt-species/act_species_paper/src'); import config as C; assert list(C.ACT_DATES) == meta['caps'], (C.ACT_DATES, meta['caps'])
    names = np.array(sorted(pd.read_parquet(f'{PAPER}/labels/sample.parquet').species.unique())); assert (names == sp[core]).all(); nw = int(os.environ.get('PBS_NCPUS', 12)) - 1; t0 = time.time()
    for sch in sys.argv[1:] or ['block', 'lodo']:
        k = g.lodo.values if sch == 'lodo' else g.fold.values; Z = np.load(f'{PAPER}/preds/act_ft__{sch}.npz', allow_pickle=True); PP = Z['P'] if 'P' in Z.files else Z[Z.files[0]]
        for f in range(k.max() + 1):
            te = g[(g.pos >= 0) & (k == f)]; P = predict(paper_net(sch, f), DataLoader(Crowns(S, M, te.pos.values, te.y.values, meta['px']), 48, num_workers=nw, pin_memory=True), 24. / meta['metres']); D = f'{W}/runs/paper_act_ft__{sch}_{f}_0'; os.makedirs(D, exist_ok=True); np.savez_compressed(f'{D}/pred.npz', row=te.row.values, P=P.astype(np.float16), classes=names)
            m = te.paper_row.values >= 0; A = PP[te.paper_row.values[m]]; print(sch, f, len(te), 'crowns,', m.sum(), 'of them in the paper: same first answer', round((A.argmax(1) == P[m].argmax(1)).mean(), 4), 'correlation', round(np.corrcoef(A.ravel(), P[m].ravel())[0, 1], 4), f'{(time.time() - t0) / 60:.1f} min', flush=True)
    print('DONE')
