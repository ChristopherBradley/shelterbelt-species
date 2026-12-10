"""Does the same-resolution 2020->2025 gain depend on the change in point density? Per-tile check.
Usage: python density_check.py <chm dir> <logs dir> <out csv>"""
import glob, re, sys
import numpy as np, pandas as pd, rasterio
chm, logs, out = sys.argv[1:4]
jobs = {l.split()[0].split('.')[0]: l.split()[1].split('/')[-1][:4] for l in open(f"{logs}/jobids.txt")}
pts = {}
for f in glob.glob(f"{logs}/actlidar.o*"):
    y = jobs.get(f.split('.o')[-1])
    if y:
        for t, m in re.findall(r"Saved: (\d+_\d+) ([\d.]+) Mpts", open(f).read()): pts[(t, y)] = float(m)
rows = []
for f in sorted(glob.glob(f"{chm}/2020/r100/*.tif")):
    t = f.split('/')[-1][:-4]; rec = {"tile": t}
    for y in ("2020", "2025"):
        for r in ("r050", "r100"):
            a = rasterio.open(f"{chm}/{y}/{r}/{t}.tif").read(1)
            rec[f"cov{y}_{r}"] = 100 * ((a >= 300) & (a != 65535)).mean()
        rec[f"mpts{y}"] = pts.get((t, y), np.nan)
    rows.append(rec)
d = pd.DataFrame(rows); d["ratio"] = d.mpts2025 / d.mpts2020
d.to_csv(out, index=False)
d = d[d.cov2020_r100 > 2]
for r in ("r050", "r100"):
    d[f"ch_{r}"] = d[f"cov2025_{r}"] - d[f"cov2020_{r}"]
d["bin"] = pd.cut(d.ratio, [0, 0.8, 0.9, 1.1, 1.3, 9])
print(d.groupby("bin", observed=True).agg(n=("tile", "size"), ch_1m=("ch_r100", "median"), ch_05m=("ch_r050", "median")).round(2))
print("corr(ratio, change 1 m)", round(d.ratio.corr(d.ch_r100), 2), " corr(ratio, change 0.5 m)", round(d.ratio.corr(d.ch_r050), 2))
