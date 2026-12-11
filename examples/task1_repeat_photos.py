#!/usr/bin/env python
"""Task 1: pictures that share a source, used as a check on the annotations and on the view.

Two kinds of related pictures can be read from the picture names:

  day series       the same name on different days (..._7DAI, ..._10DAI, ..._14DAI).
                   If the annotated spikelet numbers agree, these are the same ears
                   photographed again, and the numbers show how repeatable the annotation is.
  photo and crop   a picture named like the photo (100.JPG) and a picture named as an ear
                   cut from it (100_ear_001.JPG). In this dataset the two nearly always
                   show opposite views, so they give a matched comparison of how many
                   spikelets are annotated in a side view and in a frontal view.

Needs out_task1/view_score_all_photos.csv (made by examples/task1_view_score.py).
No photos and no API key are used.

Run from the repo folder:
    python examples/task1_repeat_photos.py
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NEEDED = ["dataset_index", "image_id", "view_tag", "view_score", "zone", "spikelets_bigger_row", "spikelets_smaller_row", "source_photo", "source_series"]
ENDING = re.compile(r"\.(jpe?g|png|tiff?|bmp|webp)$", re.I)


def stop(msg):
    print("\nSTOPPED: " + msg)
    sys.exit(1)


def unrelated(total, group, draws=20000, seed=0):
    """Difference in spikelet numbers between random pairs of pictures from different groups."""
    total, group = np.asarray(total, float), np.asarray(group)
    if len(total) < 2 or len(set(group)) < 2:
        return np.array([])
    i = np.random.default_rng(seed).integers(0, len(total), (draws, 2))
    keep = group[i[:, 0]] != group[i[:, 1]]
    return np.abs(total[i[keep, 0]] - total[i[keep, 1]])


def shares(d):
    d = np.abs(np.asarray(d, float))
    return {"same": round(float((d == 0).mean()), 4), "within_1": round(float((d <= 1).mean()), 4), "within_2": round(float((d <= 2).mean()), 4)} if len(d) else {}


def day_series(t):
    stem = t["image_id"].map(lambda s: ENDING.sub("", re.sub(r"_ear_\d+$", "", ENDING.sub("", str(s)))))
    d = t[stem.str.contains(r"_\d+DAI$")].copy()
    d["day"] = stem[d.index].str.extract(r"_(\d+)DAI$")[0].astype(int)
    rows = []
    for series, g in d.groupby("source_series"):
        g = g.sort_values("day")
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            rows.append({"kind": "day series", "source": series, "picture_a": a.image_id, "picture_b": b.image_id,
                         "dataset_index_a": int(a.dataset_index), "dataset_index_b": int(b.dataset_index),
                         "spikelets_a": a.total, "spikelets_b": b.total, "view_score_a": a.view_score, "view_score_b": b.view_score,
                         "zone_a": a.zone, "zone_b": b.zone, "view_tag_a": a.view_tag, "view_tag_b": b.view_tag})
    P = pd.DataFrame(rows)
    S = {"pictures": int(len(d)), "series": int(d["source_series"].nunique()), "series_with_2_or_more": int((d.groupby("source_series").size() > 1).sum()), "pairs": int(len(P))}
    if len(P):
        diff = P["spikelets_a"] - P["spikelets_b"]
        S["spikelet_number_same_series"] = shares(diff)
        S["spikelet_number_unrelated_pairs"] = shares(unrelated(d["total"], d["source_series"]))
        tagged = lambda c: P[c].isin(["side_view", "frontal_view"])
        both = tagged("view_tag_a") & tagged("view_tag_b")
        same_zone = P["zone_a"] == P["zone_b"]
        S["both_tagged"] = int(both.sum())
        S["both_tagged_same_tag"] = int((both & (P["view_tag_a"] == P["view_tag_b"])).sum())
        S["same_zone_pairs"] = int(same_zone.sum())
        S["same_zone_one_tagged_one_not"] = int((same_zone & (tagged("view_tag_a") ^ tagged("view_tag_b"))).sum())
        S["same_zone_both_tagged_differently"] = int((same_zone & both & (P["view_tag_a"] != P["view_tag_b"])).sum())
    return P, S


def photo_and_crop(t):
    is_crop = t["image_id"].str.contains(r"_ear_\d+(?:\.\w+)?$")
    rows = []
    for source, g in t.groupby("source_photo"):
        whole, crops = g[~is_crop[g.index]], g[is_crop[g.index]]
        if len(whole) != 1 or crops.empty:
            continue
        a = whole.iloc[0]
        for _, b in crops.iterrows():
            rows.append({"kind": "photo and crop", "source": source, "picture_a": a.image_id, "picture_b": b.image_id,
                         "dataset_index_a": int(a.dataset_index), "dataset_index_b": int(b.dataset_index),
                         "spikelets_a": a.total, "spikelets_b": b.total, "view_score_a": a.view_score, "view_score_b": b.view_score,
                         "zone_a": a.zone, "zone_b": b.zone, "view_tag_a": a.view_tag, "view_tag_b": b.view_tag})
    P = pd.DataFrame(rows)
    S = {"pairs": int(len(P))}
    if not len(P):
        return P, S
    S["sources"] = int(P["source"].nunique())
    zc = P.groupby(["zone_a", "zone_b"]).size()
    S["zone_of_photo_and_zone_of_crop"] = {f"{a} / {b}": int(n) for (a, b), n in zc.items()}
    S["same_zone_pairs"] = int((P["zone_a"] == P["zone_b"]).sum())
    both_tagged = P["view_tag_a"].isin(["side_view", "frontal_view"]) & P["view_tag_b"].isin(["side_view", "frontal_view"])
    S["both_tagged"], S["both_tagged_same_tag"] = int(both_tagged.sum()), int((both_tagged & (P["view_tag_a"] == P["view_tag_b"])).sum())
    used = t[t["image_id"].isin(set(P["picture_a"]) | set(P["picture_b"]))]
    S["spikelet_number_same_source"] = shares(P["spikelets_a"] - P["spikelets_b"])
    S["spikelet_number_unrelated_pairs"] = shares(unrelated(used["total"], used["source_photo"]))
    S["spikelet_number_correlation"] = round(float(np.corrcoef(P["spikelets_a"], P["spikelets_b"])[0, 1]), 3) if len(P) > 2 else None
    opp = P[((P["zone_a"] == "side") & (P["zone_b"] == "frontal")) | ((P["zone_a"] == "frontal") & (P["zone_b"] == "side"))]
    S["opposite_view_pairs"] = int(len(opp))
    if len(opp) >= 5:
        from scipy import stats
        side = np.where(opp["zone_a"] == "side", opp["spikelets_a"], opp["spikelets_b"]).astype(float)
        front = np.where(opp["zone_a"] == "side", opp["spikelets_b"], opp["spikelets_a"]).astype(float)
        d = side - front
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if d.std() > 0 else (d.mean(), d.mean())
        S["side_minus_frontal"] = {"mean": round(float(d.mean()), 2), "low": round(float(lo), 2), "high": round(float(hi), 2), "median": float(np.median(d)),
                                   "side_view_mean": round(float(side.mean()), 2), "frontal_view_mean": round(float(front.mean()), 2),
                                   "frontal_fewer_percent": round(float(100 * (1 - front.mean() / side.mean())), 1),
                                   "side_has_more": round(float((d > 0).mean()), 4), "equal": round(float((d == 0).mean()), 4), "frontal_has_more": round(float((d < 0).mean()), 4),
                                   "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
    return P, S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="out_task1/view_score_all_photos.csv", help="table from task1_view_score.py")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args()
    p = Path(a.scores)
    if not p.exists():
        stop(f"{p} not found. Make it with:\n    python examples/task1_view_score.py")
    t = pd.read_csv(p)
    missing = [c for c in NEEDED if c not in t.columns]
    if missing:
        stop(f"{p} has no column {missing}. Make it again with examples/task1_view_score.py.")
    t = t[t["zone"] != "no score"].copy()
    t["total"] = t["spikelets_bigger_row"] + t["spikelets_smaller_row"]
    for c in ("image_id", "source_photo", "source_series", "zone", "view_tag"):
        t[c] = t[c].astype(str)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Pictures with a view score: {len(t):,}. Spikelets = annotated spikelets in the two rows of an ear.")

    A, SA = day_series(t)
    print(f"\n1. Day series (same name, different day): {SA['pictures']:,} pictures in {SA['series']:,} series; "
          f"{SA['series_with_2_or_more']:,} series have 2 or more pictures, giving {SA['pairs']:,} pairs.")
    if SA["pairs"]:
        s, u = SA["spikelet_number_same_series"], SA["spikelet_number_unrelated_pairs"]
        print(f"   Same spikelet number in both pictures: {s['same']:.0%} of the pairs; within one: {s['within_1']:.0%}.")
        if u:
            print(f"   Pictures from different series, for comparison: same {u['same']:.0%}, within one {u['within_1']:.0%}.")
        print(f"   View tags: both pictures tagged in {SA['both_tagged']:,} pairs, same tag in {SA['both_tagged_same_tag']:,} of them.")
        print(f"   Pairs in the same zone of the view score: {SA['same_zone_pairs']:,}; in {SA['same_zone_one_tagged_one_not']:,} of them one picture has a "
              f"view tag and the other has none; both tagged but differently: {SA['same_zone_both_tagged_differently']:,}.")

    B, SB = photo_and_crop(t)
    print(f"\n2. Photo and crop (100.JPG and 100_ear_001.JPG): {SB['pairs']:,} pairs" + (f" from {SB['sources']:,} photos." if SB["pairs"] else "."))
    if SB["pairs"]:
        print("   Zone of the photo / zone of the crop: " + "; ".join(f"{k}: {v:,}" for k, v in sorted(SB["zone_of_photo_and_zone_of_crop"].items(), key=lambda kv: -kv[1])) + ".")
        print(f"   Both in the same zone: {SB['same_zone_pairs']:,} of {SB['pairs']:,}. Both tagged: {SB['both_tagged']:,}, with the same tag: {SB['both_tagged_same_tag']:,}.")
        s, u = SB["spikelet_number_same_source"], SB["spikelet_number_unrelated_pairs"]
        print(f"   Spikelet numbers of the two pictures: within one in {s['within_1']:.0%} of the pairs, within two in {s['within_2']:.0%}"
              + (f" (pictures from different photos: {u['within_1']:.0%} and {u['within_2']:.0%})." if u else "."))
        if "side_minus_frontal" in SB:
            m = SB["side_minus_frontal"]
            print(f"   Pairs with one picture in the side zone and the other in the frontal zone: {SB['opposite_view_pairs']:,}.")
            print(f"   Annotated spikelets, side-view picture minus frontal-view picture: mean {m['mean']:+.2f} "
                  f"(95% interval {m['low']:+.2f} to {m['high']:+.2f}), median {m['median']:+.0f}.")
            print(f"   Means: side view {m['side_view_mean']:.2f}, frontal view {m['frontal_view_mean']:.2f}, so the frontal view shows {m['frontal_fewer_percent']:.1f}% fewer.")
            print(f"   The side-view picture has more in {m['side_has_more']:.0%} of the pairs, the same in {m['equal']:.0%}, fewer in {m['frontal_has_more']:.0%} "
                  f"(Wilcoxon signed-rank test p = {m['wilcoxon_p']:.1g}).")
        print("   The names do not say whether the two pictures show the same ear or two ears from one photo.")
        print("   Either way the two pictures come from one photo, so this is a matched comparison of the two views.")

    pairs = pd.concat([A, B], ignore_index=True) if len(A) or len(B) else pd.DataFrame()
    pairs.to_csv(out / "repeat_photo_pairs.csv", index=False)
    json.dump({"day_series": SA, "photo_and_crop": SB}, open(out / "repeat_photos_summary.json", "w"), indent=1)
    print(f"\nWrote in {out}/: repeat_photo_pairs.csv ({len(pairs):,} pairs) and repeat_photos_summary.json (picture names and numbers only).")


if __name__ == "__main__":
    main()
