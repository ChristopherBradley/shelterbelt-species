"""A blind look at the native or exotic labels: random crowns of the 121 suburbs on ACT Government aerial photos of spring and winter.

draw   80 random crowns in each of three size classes (20-50, 50-100, over 100 m2), 20 to a sheet: November 2024 (in leaf) and August 2025 (winter)
       with the crown outline. The sheets carry a number only. sample.csv keeps the tree_id; the labels are joined after the calls are written down.
score  calls.csv (n, call) against the labels. Calls: N native looking evergreen, D deciduous, C exotic conifer, E evergreen but not clear which, X no tree or unclear
Usage: python crown_species_check.py draw|score        (draw: copyq, about 3 minutes)
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
S = "/scratch/xe2/cb8590"; OUT = f"{S}/act_lidar/crown_species/check"; SP = f"{S}/act_lidar/crown_species"
GPKG = f"{S}/act_tree_crowns_share/act_urban_tree_crowns_2020_2025.gpkg"
SIZES = [(20, 50), (50, 100), (100, 5000)]


def draw():
    import pyogrio, shapely
    from PIL import Image, ImageDraw
    sys.path.insert(0, os.path.expanduser("~/Projects/tree-mortality/src"))
    import config, imagery as I
    config.ACT_FULL["2025-08"] = ("ACT_Aerial_Imagery_202508", "tile"); os.makedirs(OUT, exist_ok=True)
    t = pd.read_parquet(f"{SP}/crowns.parquet", columns=["layer", "tree_id", "area_m2", "height_m", "suburb"]); t = t[t.layer == 2025]
    q = pd.concat([t[(t.area_m2 >= a) & (t.area_m2 < b)].sample(80, random_state=20261228 + a).assign(size=f"{a}-{b}") for a, b in SIZES]).sample(frac=1, random_state=5).reset_index(drop=True)
    q["n"] = np.arange(1, len(q) + 1); q.to_csv(f"{OUT}/sample.csv", index=False)
    g = pyogrio.read_dataframe(GPKG, layer="crowns_2025", where="tree_id IN (%s)" % ",".join(f"'{i}'" for i in q.tree_id)).set_index("tree_id").geometry.reindex(q.tree_id).values

    def chip(k):
        c = g[k].centroid; w = max(18, 2.2 * np.sqrt(q.area_m2[k])); b = (c.x - w / 2, c.y - w / 2, c.x + w / 2, c.y + w / 2); out = []
        for cap in ("2024-11", "2025-08"):
            a = I.act_window(cap, *b, w / 230, threads=2); im = Image.fromarray(a if a is not None else np.zeros((230, 230, 3), "uint8")).resize((230, 230)); d = ImageDraw.Draw(im)
            for p in shapely.get_parts(g[k]):
                d.line([((x - b[0]) / w * 230, (b[3] - y) / w * 230) for x, y in p.exterior.coords], fill=(255, 220, 0), width=2)
            out.append(im)
        return out
    with ThreadPoolExecutor(4) as ex:
        ims = list(ex.map(chip, range(len(q))))
    for s in range(0, len(q), 20):
        sh = Image.new("RGB", (5 * 474, 4 * 252), "white"); d = ImageDraw.Draw(sh)
        for j, k in enumerate(range(s, min(s + 20, len(q)))):
            x, y = j % 5 * 474, j // 5 * 252; sh.paste(ims[k][0], (x, y + 18)); sh.paste(ims[k][1], (x + 234, y + 18)); d.text((x + 4, y + 2), f"{q.n[k]}", fill="black", font_size=16)
        sh.save(f"{OUT}/sheet_{s // 20:02d}.png")
    print("Saved", OUT, len(q))


def score():
    q = pd.read_csv(f"{OUT}/sample.csv").merge(pd.read_csv(f"{OUT}/calls.csv"), on="n").merge(pd.read_parquet(f"{SP}/pred_2025.parquet"), on="tree_id"); q["exotic"] = q.p_exotic > .5
    pop = pd.read_parquet(f"{SP}/crowns.parquet", columns=["layer", "area_m2"]); pop = pop[pop.layer == 2025]; w = {f"{a}-{b}": pop.area_m2.between(a, b, inclusive="left").sum() for a, b in SIZES}
    print(pd.crosstab([q["size"], q.call], q.exotic)); c = q[q.call.isin(list("NDC")) & q.p_exotic.notna()].copy(); c["right"] = c.exotic == (c.call != "N"); r = c.groupby("size").right.agg(["mean", "size"]); print(r)
    W = pd.Series(w).reindex(r.index); print("weighted by the number of crowns: right %.3f" % ((r["mean"] * W).sum() / W.sum())); print("by certainty:", c.groupby(pd.cut((c.p_exotic - .5).abs() * 2, [0, .6, 1])).right.agg(["mean", "size"]))
    rng = np.random.default_rng(1); B = [sum(rng.choice(x.right.values, len(x)).mean() * w[k] for k, x in c.groupby("size")) / W.sum() for _ in range(2000)]; print("95 % interval", np.percentile(B, [2.5, 97.5]).round(3)); q.to_csv(f"{OUT}/scored.csv", index=False)


globals()[sys.argv[1]]()
