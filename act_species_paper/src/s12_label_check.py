"""Step 12: a blind look at label quality. Draws SHEETS x 20 crowns (balanced over classes) with the crown outline on the aerial
captures of 2024-02 (summer), 2025-05 (late autumn) and 2025-08 (winter). The sheets carry a code only; the key with the
register name is written to a separate file that is joined after the interpretations are finished."""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import chips
import config as C
import grids

CAPS, N, PER = ['2024-02', '2025-05', '2025-08'], 240, 20


def main():
    g = grids.load_sample(7855); c = [chips.Chips('act', k) for k in CAPS]; ok = np.all([x.state == 1 for x in c], 0)
    rng = np.random.default_rng(C.SEED); pick = np.concatenate([rng.choice(np.nonzero(ok & (g.species == sp).values)[0], N // 24, replace=False) for sp in sorted(g.species.unique())])
    rng.shuffle(pick); pd.DataFrame(dict(code=[f'{k:03d}' for k in range(len(pick))], row=pick, species=g.species.values[pick])).to_csv(f'{C.WORK}/labels/check_key.csv', index=False)
    w = 200
    for s in range(0, len(pick), PER):
        S = Image.new('RGB', (10 * w + 9 * 8, 2 * (3 * w + 26)), 'white'); d0 = ImageDraw.Draw(S)
        for j, i in enumerate(pick[s:s + PER]):
            x, y = (j % 10) * (w + 8), (j // 10) * (3 * w + 26); d0.text((x + 4, y + 4), f'{s + j:03d}', fill='black')
            for r, h in enumerate(c):
                im = Image.fromarray(h.image(i)); p = h.polygon(i, g.geometry[i]); d = ImageDraw.Draw(im); d.line([tuple(q) for q in p] + [tuple(p[0])], fill=(255, 255, 0), width=2)
                S.paste(im.crop((30, 30, 418, 418)).resize((w, w), Image.LANCZOS), (x, y + 18 + r * w))
        S.save(f'{C.WORK}/cache/check_{s // PER:02d}.png')


if __name__ == '__main__':
    main()
