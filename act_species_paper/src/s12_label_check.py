"""Step 12: a blind look at label quality in two rounds of 240 crowns, first over all crowns and then over the crowns with a
reliable register name (`strict`, s02b). Draws 20 crowns per sheet (balanced over classes) with the crown outline on the aerial
captures of 2024-11 (late spring, in leaf) and 2025-08 (winter). The sheets carry a code only; the key with the
register name is written to a separate file that is joined after the interpretations are finished.
Round 3 looks for wrong names that the leaf habit check cannot find: 48 crowns named Pinus radiata and 48 named as a eucalypt, all
passing the leaf habit check, larger images, to be called pine or eucalypt."""
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import chips
import config as C
import evalu as E
import grids

CAPS, N, PER = ['2024-11', '2025-08'], 240, 20


def main(rnd=1):
    g = grids.load_sample(7855); c = [chips.Chips('act', k) for k in CAPS]; ok = np.all([x.state == 1 for x in c], 0)
    if rnd == 2:
        ok &= E.sample().strict.values; ok[pd.read_csv(f'{C.WORK}/labels/check_key.csv').row] = False
    rng = np.random.default_rng(C.SEED + rnd - 1); pick = np.concatenate([rng.choice(np.nonzero(ok & (g.species == sp).values)[0], N // 24, replace=False) for sp in sorted(g.species.unique())])
    rng.shuffle(pick); pd.DataFrame(dict(code=[f'{k:03d}' for k in range(len(pick))], row=pick, species=g.species.values[pick])).to_csv(f'{C.WORK}/labels/check_key{"2" if rnd == 2 else ""}.csv', index=False)
    w = 200
    for s in range(0, len(pick), PER):
        S = Image.new('RGB', (10 * w + 9 * 8, 2 * (len(c) * w + 26)), 'white'); d0 = ImageDraw.Draw(S)
        for j, i in enumerate(pick[s:s + PER]):
            x, y = (j % 10) * (w + 8), (j // 10) * (len(c) * w + 26); d0.text((x + 4, y + 4), f'{s + j:03d}', fill='black')
            for r, h in enumerate(c):
                im = Image.fromarray(h.image(i)); p = h.polygon(i, g.geometry[i]); d = ImageDraw.Draw(im); d.line([tuple(q) for q in p] + [tuple(p[0])], fill=(255, 255, 0), width=2)
                S.paste(im.crop((30, 30, 418, 418)).resize((w, w), Image.LANCZOS), (x, y + 18 + r * w))
        S.save(f'{C.WORK}/cache/check{"B" if rnd == 2 else ""}_{s // PER:02d}.png')


def pines():
    g = grids.load_sample(7855); c = [chips.Chips('act', k) for k in CAPS]; ok = np.all([x.state == 1 for x in c], 0) & E.sample().checked.values
    ok[np.r_[pd.read_csv(f'{C.WORK}/labels/check_key.csv').row, pd.read_csv(f'{C.WORK}/labels/check_key2.csv').row]] = False
    rng = np.random.default_rng(C.SEED + 2); sp = g.species.values; eu = [k for k in sorted(set(sp)) if k.startswith('Eucalyptus')]
    pick = np.concatenate([rng.choice(np.nonzero(ok & (sp == 'Pinus_radiata'))[0], 48, replace=False)] + [rng.choice(np.nonzero(ok & (sp == k))[0], 48 // len(eu), replace=False) for k in eu]); rng.shuffle(pick)
    pd.DataFrame(dict(code=[f'{k:03d}' for k in range(len(pick))], row=pick, species=sp[pick])).to_csv(f'{C.WORK}/labels/check_key3.csv', index=False); w = 256
    for s in range(0, len(pick), 12):
        S = Image.new('RGB', (6 * w + 5 * 6, 2 * (2 * w + 18)), 'white'); d0 = ImageDraw.Draw(S)
        for j, i in enumerate(pick[s:s + 12]):
            x, y = (j % 6) * (w + 6), (j // 6) * (2 * w + 18); d0.text((x + 4, y + 3), f'{s + j:03d}', fill='black')
            for r, h in enumerate(c):
                im = Image.fromarray(h.image(i)); p = h.polygon(i, g.geometry[i]); d = ImageDraw.Draw(im); d.line([tuple(q) for q in p] + [tuple(p[0])], fill=(255, 255, 0), width=1)
                S.paste(im.crop((74, 74, 374, 374)).resize((w, w), Image.LANCZOS), (x, y + 15 + r * w))
        S.save(f'{C.WORK}/cache/checkC_{s // 12:02d}.png')


if __name__ == '__main__':
    pines() if sys.argv[1:] == ['3'] else main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
