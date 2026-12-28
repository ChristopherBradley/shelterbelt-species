"""A blind look at the native or exotic labels: random crowns of the 121 suburbs on ACT Government aerial photos of spring and winter.

draw   80 random crowns in each of three size classes (20-50, 50-100, over 100 m2), 20 to a sheet: November 2024 (in leaf) and August 2025 (winter)
       with the crown outline. The sheets carry a number only. sample.csv keeps the tree_id; the labels are joined after the calls are written down.
score  calls.csv (n, call) against the labels. Calls: N native looking evergreen, D deciduous, C exotic conifer, E evergreen but not clear which, X no tree or unclear
photos one image per judged crown, cut from the sheets, with the call, the shared label and the result on the picture and in the file name, plus a table.
       Here the label is the shared one: unclear for probabilities of 0.2 to 0.8, and the register name where it fits.
Usage: python crown_species_check.py draw|score|photos        (draw: copyq, about 3 minutes)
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


def photos():
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
    F = lambda n: ImageFont.truetype(f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans.ttf", n)
    D = f"{S}/act_lidar/native_exotic_judged_photos"; os.makedirs(D, exist_ok=True); q = pd.read_csv(f"{OUT}/scored.csv"); l = pd.read_parquet(f"{SP}/labels.parquet"); l = l[l.layer == 2025].drop_duplicates("tree_id")
    q = q.merge(l[["tree_id", "origin", "origin_from", "register_name"]], on="tree_id", how="left").sort_values("n"); W = dict(N="native", D="exotic (bare in winter)", C="exotic (conifer)", E="could not tell (evergreen)", X="could not tell (no clear tree)")
    q["judged"] = q.call.map(W); g = q.judged.str.split(" ").str[0]; q["result"] = np.select([~g.isin(["native", "exotic"]), ~q.origin.isin(["native", "exotic"]), g == q.origin], ["not_judged", "label_unclear", "right"], "wrong"); files = []
    for r in q.itertuples():
        sh = Image.open(f"{OUT}/sheet_{(r.n - 1) // 20:02d}.png"); j = (r.n - 1) % 20; x, y = j % 5 * 474, j // 5 * 252 + 18; im = Image.new("RGB", (936, 548), "white"); d = ImageDraw.Draw(im)
        for i in (0, 1): im.paste(sh.crop((x + 234 * i, y, x + 234 * i + 230, y + 230)).resize((460, 460), Image.LANCZOS), (476 * i, 86))
        d.text((4, 4), f"{r.n}  {r.suburb}, {r.area_m2:.0f} m², {r.height_m:.0f} m tall", fill="black", font=F(17)); d.text((4, 30), f"Judged: {r.judged}.  Label: {r.origin}", fill="black", font=F(17))
        d.text((932, 4), r.result.replace("_", " "), fill=dict(right="#008a18", wrong="#d62728").get(r.result, "#666666"), font=F(24), anchor="ra"); d.text((4, 60), "November 2024", fill="#555555", font=F(15)); d.text((480, 60), "August 2025", fill="#555555", font=F(15))
        f = f"{r.result}_{r.n:03d}_judged-{r.judged.split(' (')[0].replace(' ', '-')}_label-{r.origin}_{r.suburb.replace(' ', '-').replace(chr(39), '')}.jpg"; im.save(f"{D}/{f}", quality=92); files.append(f)
    q["file"] = files; q[["n", "result", "judged", "origin", "p_exotic", "origin_from", "register_name", "species_pred", "species_prob", "suburb", "area_m2", "height_m", "size", "tree_id", "file"]].rename(columns=dict(origin="label", species_pred="species_guess", size="size_class_m2")).round(3).to_csv(f"{D}/judged_photos.csv", index=False)
    c = pd.crosstab(q["size"], q.result).reindex([f"{a}-{b}" for a, b in SIZES]); print(c, c.sum()); b = c[["right", "label_unclear", "wrong"]]; b.index = ["20 - 50 m²", "50 - 100 m²", "over 100 m²"]; b.loc["all sizes"] = b.sum(); b.iloc[[3, 0, 1, 2]].rename_axis("label").to_csv(f"{OUT}/bars_shared.csv"); print("Saved", D, len(files))


globals()[sys.argv[1]]()
