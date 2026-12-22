"""Step 12: a blind look at label quality in two rounds of 240 crowns, first over all crowns and then over the crowns with a
reliable register name (`strict`, s02b). Draws 20 crowns per sheet (balanced over classes) with the crown outline on the aerial
captures of 2024-11 (late spring, in leaf) and 2025-08 (winter). The sheets carry a code only; the key with the
register name is written to a separate file that is joined after the interpretations are finished."""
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


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
