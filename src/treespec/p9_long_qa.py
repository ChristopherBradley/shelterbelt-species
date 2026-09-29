"""prompt9 Task A — blind QA of the automatic panel flags and the road flag.

prep : after `p9_long_offsite render`, draws
   (1) a panel set: every Wayback/NSW panel is a candidate; a random sample stratified by automatic flag
       (all flag types oversampled, unflagged sampled at random) is written as individual 150 m PNGs with
       neutral names (panels/pNNNN.png) — the labeller never sees the automatic flag;
   (2) a road set: coordinates stratified by road_flag; for each, the NSW aerial (or the newest unflagged
       Wayback capture outside NSW) as a 150 m PNG with the GPS cross and a 30 m radius circle, again
       without the OSM verdict (roads/rNNNN.png).
   Keys with the hidden answers go to key_panels.csv / key_roads.csv.
score : merges labels_panels.csv / labels_roads.csv (written by the labellers) with the keys and reports
   precision and miss rate per flag, weighted back to the full population for the unflagged stratum.

Usage: python -m treespec.p9_long_qa prep [--n-unflagged 180] [--n-per-flag 30] [--n-roads 60]
       python -m treespec.p9_long_qa score
"""
import argparse, json, os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

from treespec import p9_long_offsite as L

QA = f"{L.OUT}/qa"          # overridden by --qa-dir (a fresh validation round gets its own directory)


def _panel_table():
    idx = pd.read_csv(f"{L.OUT}/index.csv")
    rows = []
    for coord, g in idx.assign(coord=idx.lat.map(lambda v: f"{v:.6f}") + "_" + idx.lon.map(lambda v: f"{v:.6f}")).groupby("coord"):
        m = json.load(open(f"{L.CACHE}/{coord}/meta.json"))
        flags = dict(f.split(":", 1) for f in (g["flags"].iloc[0].split(";") if isinstance(g["flags"].iloc[0], str) else []))
        for c in m["chips"]:
            rows.append(dict(coord=coord, file=c["file"], source=c["source"], date=c["date"], mpp=c["ground_mpp"],
                             auto_flag=flags.get(c["date"], "") if c["source"] == "Esri Wayback" or c["source"] == "NSW aerial" else ""))
    return pd.DataFrame(rows), idx


def _crop(coord, file, mpp, px=420):
    a = np.asarray(Image.open(f"{L.CACHE}/{coord}/{file}").convert("RGB"))
    return Image.fromarray(L.show_crop(a, mpp)).resize((px, px), Image.BILINEAR)


def prep(a):
    global QA
    QA = a.qa_dir or QA
    rng = np.random.default_rng(a.seed)
    os.makedirs(f"{QA}/panels", exist_ok=True); os.makedirs(f"{QA}/roads", exist_ok=True)
    pan, idx = _panel_table()
    # dates can repeat within a coordinate only across sources (NSW vs Wayback); flags are keyed by date
    pan["flag_type"] = pan.auto_flag.str.split(" ").str[0].replace("", "none")
    if a.exclude:                                        # panels labelled in an earlier round (e.g. the tuning set)
        ex = pd.read_csv(a.exclude)
        pan = pan[~(pan.coord + "|" + pan.file).isin(ex.coord + "|" + ex.file)]
    pick = []
    for ft, g in pan.groupby("flag_type"):
        n = a.n_unflagged if ft == "none" else a.n_per_flag
        pick.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
    s = pd.concat(pick).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    s["qa_id"] = [f"p{i:04d}" for i in range(len(s))]
    for r in s.itertuples():
        _crop(r.coord, r.file, r.mpp).save(f"{QA}/panels/{r.qa_id}.png")
    strata = pan.flag_type.value_counts().rename("population").to_frame()
    s.to_csv(f"{QA}/key_panels.csv", index=False)
    strata.to_csv(f"{QA}/panel_strata.csv")
    if a.n_roads == 0:
        print(f"panels: {len(s)} ({s.flag_type.value_counts().to_dict()}); no road set")
        print(strata.to_string())
        return
    # road set
    rd = idx.drop_duplicates(["lat", "lon"]).copy()
    rd["coord"] = rd.lat.map(lambda v: f"{v:.6f}") + "_" + rd.lon.map(lambda v: f"{v:.6f}")
    rp = []
    for fl, g in rd.groupby("road_flag"):
        rp.append(g.iloc[rng.choice(len(g), min(a.n_roads // 3, len(g)), replace=False)])
    rs = pd.concat(rp).sample(frac=1, random_state=a.seed + 1).reset_index(drop=True)
    keep = []
    for i, r in enumerate(rs.itertuples()):
        m = json.load(open(f"{L.CACHE}/{r.coord}/meta.json"))
        fl = dict(f.split(":", 1) for f in (r.flags.split(";") if isinstance(r.flags, str) else []))
        ch = [c for c in m["chips"] if c["source"] == "NSW aerial"] or \
             sorted([c for c in m["chips"] if c["source"] == "Esri Wayback" and not fl.get(c["date"])], key=lambda c: c["date"])[-1:]
        if not ch:
            continue
        c = ch[0]
        im = _crop(r.coord, c["file"], c["ground_mpp"], px=600)
        d = ImageDraw.Draw(im)
        k = 600 / (2 * L.SHOW_HALF)
        cx = cy = 300
        d.line([(cx - 12, cy), (cx + 12, cy)], fill=(255, 0, 0), width=3)
        d.line([(cx, cy - 12), (cx, cy + 12)], fill=(255, 0, 0), width=3)
        rr = 30 * k
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(255, 255, 0), width=2)
        qid = f"r{i:04d}"
        im.save(f"{QA}/roads/{qid}.png")
        keep.append(dict(qa_id=qid, coord=r.coord, sample_id=r.sample_id, state=r.state, gps_precision_m=r.gps_precision_m,
                         image=c["file"], image_date=c["date"], road_flag=r.road_flag, road_dist_m=r.road_dist_m,
                         road_class=r.road_class, service_dist_m=r.service_dist_m, track_dist_m=r.track_dist_m))
    pd.DataFrame(keep).to_csv(f"{QA}/key_roads.csv", index=False)
    print(f"panels: {len(s)} ({s.flag_type.value_counts().to_dict()}); roads: {len(keep)}")
    print(strata.to_string())


def score(a):
    global QA
    QA = a.qa_dir or QA
    k = pd.read_csv(f"{QA}/key_panels.csv")
    lab = pd.read_csv(f"{QA}/labels_panels.csv")
    m = k.merge(lab, on="qa_id", how="inner")
    print(f"panels where the two blind labellers disagreed (excluded as uncertain): {(m.label == 'uncertain').sum()}")
    print(pd.crosstab(m[m.label == "uncertain"].flag_type, m[m.label == "uncertain"].label1.astype(str) + "/" + m[m.label == "uncertain"].label2.astype(str)).to_string())
    m = m[m.label != "uncertain"]
    strata = pd.read_csv(f"{QA}/panel_strata.csv", index_col=0).population
    print(f"panels labelled: {len(m)} of {len(k)}")
    m["true_obscured"] = m.label.isin(["cloud", "haze"])
    m["auto_obscured"] = m.flag_type.isin(["CLOUD?", "HAZE?"])
    print("\nlabel x automatic flag (sample counts):")
    print(pd.crosstab(m.label, m.flag_type, margins=True).to_string())
    # precision of each flag type; miss rate from the unflagged stratum, weighted to the population
    for ft in ["CLOUD?", "HAZE?", "SEAM?", "B/W"]:
        g = m[m.flag_type == ft]
        if len(g):
            want = {"CLOUD?": ["cloud", "haze"], "HAZE?": ["cloud", "haze"], "SEAM?": ["seam"], "B/W": ["bw"]}[ft]
            print(f"{ft:7s} precision {g.label.isin(want).mean():.2f} (n={len(g)}; population flagged {int(strata.get(ft, 0))})")
    u = m[m.flag_type == "none"]
    if len(u):
        miss = u.label.isin(["cloud", "haze"]).mean()
        print(f"unflagged panels that are actually cloud/haze: {miss:.3f} (n={len(u)}) -> ~{miss*strata.get('none',0):.0f} "
              f"of {int(strata.get('none',0))} unflagged panels in the full set")
        print(f"unflagged panels labelled unusable for crown condition: {(u.usable == 'no').mean():.3f}")
    if os.path.exists(f"{QA}/labels_roads.csv"):
        kr = pd.read_csv(f"{QA}/key_roads.csv").merge(pd.read_csv(f"{QA}/labels_roads.csv"), on="qa_id")
        kr["auto_reserve"] = kr.road_flag.eq("ROAD RESERVE")
        kr["seen_reserve"] = kr.road_within_30m.eq("yes")
        print(f"\nroads labelled: {len(kr)}")
        print(pd.crosstab(kr.road_flag, kr.road_within_30m, margins=True).to_string())
        ok = kr[kr.road_within_30m.isin(["yes", "no"])]
        print(f"agreement (ROAD RESERVE vs visible road within 30 m): {(ok.auto_reserve == ok.seen_reserve).mean():.2f} (n={len(ok)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "score"])
    ap.add_argument("--n-unflagged", type=int, default=180)
    ap.add_argument("--n-per-flag", type=int, default=30)
    ap.add_argument("--n-roads", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--qa-dir", default="")
    ap.add_argument("--exclude", default="", help="key_panels.csv of an earlier round whose panels must not be resampled")
    a = ap.parse_args()
    {"prep": prep, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
