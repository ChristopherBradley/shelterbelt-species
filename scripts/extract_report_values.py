"""Pull the suburb canopy figures out of the ACT Government's 2025 Urban Tree Canopy report.

2025 suburb values come from Table 4 (text, pages 19-24 of the report). 2020 suburb values are only drawn, in
Figure 4 (page 16): one stacked bar per suburb of "2025 canopy % (excluding gains)" (light green) topped by
either "canopy % gained" (dark green, 29 suburbs) or "canopy % lost" (pink, 92 suburbs). So
2020 = light green + pink and 2025 = light green + dark green. Bar heights are decoded from the PDF vector paths
using the chart's gridlines (0, 5, ..., 50 %).

Plain Python + PyMuPDF only (runs on the base miniconda python, which has fitz in ~/.local).
Usage: python extract_report_values.py report2025.pdf out.csv
"""
import csv
import re
import sys

import fitz

pdf, out = sys.argv[1], sys.argv[2]
doc = fitz.open(pdf)
NUM = re.compile(r"^\d+\.\d\d$")

# ---- Table 4: district, suburb, 2025 canopy %, hot & vulnerable % ----
recs = []
for pn in range(19, 25):
    lines = [l.strip() for l in doc[pn].get_text().split("\n") if l.strip()]
    hdr = [i for i, l in enumerate(lines) if l.startswith("(% land area)")]
    if not hdr:
        continue
    buf = []
    for l in lines[max(hdr) + 1:]:
        if l.startswith("4.0 Protect"):
            break
        buf.append(l)
        if len(buf) >= 4 and NUM.match(buf[-1]) and NUM.match(buf[-2]):
            names = buf[:-2]
            recs.append({"district": names[0], "suburb": " ".join(names[1:]),
                         "canopy2025_table4": float(buf[-2]), "hot_vulnerable_pct": float(buf[-1])})
            buf = []
# Table rows whose district is two words ("Canberra Central") come out as separate lines
districts = ["Belconnen", "Canberra Central", "Coree", "Gungahlin", "Hall", "Jerrabomberra", "Majura",
             "Molonglo Valley", "Paddys River", "Tuggeranong", "Weston Creek", "Woden Valley"]
for r in recs:
    full = f"{r['district']} {r['suburb']}"
    for d in districts:
        if full.startswith(d + " "):
            r["district"], r["suburb"] = d, full[len(d) + 1:]
    r["key"] = r["suburb"].upper().replace("’", "'")
keys = {r["key"]: r for r in recs}
assert len(keys) == 121, len(keys)

# ---- Figure 4 bars ----
p = doc[16]
draws = p.get_drawings()
y0 = next(g["items"][0][1].y for g in draws
          if g.get("fill") is None and len(g["items"]) == 1 and g["items"][0][0] == "l"
          and g["items"][0][2].x - g["items"][0][1].x > 700 and g["items"][0][1].y > 470)  # 0 % baseline
grid = sorted((it[1].y for g in draws if g.get("fill") is None and len(g["items"]) == 10 for it in g["items"]),
              reverse=True)  # 5 %, 10 %, ... 50 %
pts_per_pct = (y0 - grid[-1]) / 50.0


def val(y):
    return (y0 - y) / pts_per_pct


def bars(rgb):
    for g in draws:
        f = g.get("fill")
        if f and tuple(round(c, 2) for c in f) == rgb and len(g["items"]) > 5:
            return [it[1] for it in g["items"]]


light = sorted(bars((0.57, 0.82, 0.31)), key=lambda r: r.x0)
dark = bars((0.1, 0.42, 0.14))
pink = bars((0.85, 0.43, 0.8))

labels = [l.strip() for l in p.get_text().split("\n")
          if l.strip() and l.strip().upper() == l.strip() and not re.match(r"^\d+$", l.strip())]
names, i = [], 0
while i < len(labels):
    if labels[i] in keys:
        names.append(labels[i]); i += 1
    elif i + 1 < len(labels) and f"{labels[i]} {labels[i + 1]}" in keys:
        names.append(f"{labels[i]} {labels[i + 1]}"); i += 2
    else:
        i += 1
assert len(names) == len(light) == 121, (len(names), len(light))

for name, r in zip(names, light):
    cx = (r.x0 + r.x1) / 2
    g = [d for d in dark if abs((d.x0 + d.x1) / 2 - cx) < 1]
    lo = [d for d in pink if abs((d.x0 + d.x1) / 2 - cx) < 1]
    base = val(r.y0)
    gain = val(g[0].y0) - val(g[0].y1) if g else 0.0
    loss = val(lo[0].y0) - val(lo[0].y1) if lo else 0.0
    keys[name].update(fig4_base=base, fig4_gain=gain, fig4_loss=loss,
                      canopy2025_fig4=base + gain, canopy2020_fig4=base + loss,
                      change_fig4=gain - loss)

cols = ["district", "suburb", "canopy2025_table4", "canopy2020_fig4", "canopy2025_fig4", "change_fig4",
        "fig4_base", "fig4_gain", "fig4_loss", "hot_vulnerable_pct"]
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in recs:
        w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

diff = [abs(r["canopy2025_table4"] - r["canopy2025_fig4"]) for r in recs]
print(f"{len(recs)} suburbs; |Table 4 - Figure 4| 2025: max {max(diff):.3f}, mean {sum(diff) / len(diff):.3f}")
print("declined:", sum(r["change_fig4"] < 0 for r in recs), " increased:", sum(r["change_fig4"] > 0 for r in recs))
for s in ["ISAACS", "O'CONNOR", "REID", "RED HILL", "WEETANGERA", "DENMAN PROSPECT", "FISHER", "OAKS ESTATE", "DUFFY"]:
    r = keys[s]
    print(f"{s:16s} 2020 {r['canopy2020_fig4']:6.2f}  2025 {r['canopy2025_table4']:6.2f}  change {r['change_fig4']:+.2f}")
