#!/usr/bin/env python
"""Task 1: proposed view tags for the photos that have none (pre-annotation for a person to confirm).

Two opinions per photo:
  classifier   held-out answer of the view classifier, from
               task1_view_classifier.py --split cv-grouped (side if p(side) > 0.5).
               The version used here was trained on the human view tags only, never on the area ratio.
  area ratio   side if the area ratio of neighbouring spikelets is above the cut (task1_flip_check.py).
               'position' (where side 1 sits relative to side 2) is a second reading of the same annotations.

Proposal: the shared answer where classifier and area ratio agree, otherwise 'check'.
How far agreement can be trusted is measured on the tagged photos, where the human tag is known.

Run from the repo folder:
    python examples/task1_view_tag_proposals.py
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

GROUPS = ["classifier, area ratio and position agree", "classifier and area ratio agree", "classifier and area ratio disagree"]


def stop(msg):
    print("\nSTOPPED: " + msg)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", help="per-photo file from task1_view_classifier.py --split cv-grouped "
                                   "(default: out_task1/view_classifier_test_predictions_*_cv-grouped.csv)")
    ap.add_argument("--flip", default="out_task1/flip_swap_per_image.csv", help="table from task1_flip_check.py")
    ap.add_argument("--cut", type=float, help="area-ratio cut (default: read from flip_check_summary.json)")
    ap.add_argument("--version", default="3 classes (as now)", help="which classifier column to use")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args()

    pred_path = a.pred
    if pred_path is None:
        found = sorted(glob.glob("out_task1/view_classifier_test_predictions_*_cv-grouped.csv"))
        if not found:
            stop("no per-photo file found. Make it first with:\n"
                 "    python examples/task1_view_classifier.py --split cv-grouped")
        pred_path = found[0]
    flip_path = Path(a.flip)
    cut = a.cut
    if cut is None:
        summary = flip_path.with_name("flip_check_summary.json")
        if not summary.exists():
            stop(f"{summary} not found. Add  --cut 0.6112  to the command (the value from the flip check).")
        cut = json.load(open(summary))["ratio_cut"]
    pred = pd.read_csv(pred_path)
    col = "p_side: " + a.version
    if col not in pred.columns:
        stop(f"column '{col}' not in {pred_path}. Columns: {[c for c in pred.columns if c.startswith('p_side')]}")
    flip = pd.read_csv(flip_path)[["image_id", "ratio", "position"]]
    d = pred[["dataset_index", "image_id", "env", "class3", col]].rename(columns={col: "p_side"}).merge(flip, on="image_id", how="left")
    d = d[d["ratio"].notna()].copy()
    d["classifier_view"] = d["p_side"].gt(0.5).map({True: "side", False: "frontal"})
    d["ratio_view"] = d["ratio"].gt(cut).map({True: "side", False: "frontal"})
    d["position_view"] = d["position"].map({"right": "side", "middle": "frontal"}).fillna("left")
    agree = d["classifier_view"] == d["ratio_view"]
    d["group"] = GROUPS[2]
    d.loc[agree, "group"] = GROUPS[1]
    d.loc[agree & (d["position_view"] == d["ratio_view"]), "group"] = GROUPS[0]
    d["proposed_view"] = d["classifier_view"].where(agree, "check")

    print(f"Photos with an area ratio: {len(d):,}. Classifier column: '{a.version}' from {Path(pred_path).name}. Cut {cut:.3f}.")

    # 1. how far can agreement be trusted? tagged photos, human tag = truth
    tg = d[d["class3"] != "others"].copy()
    tg["truth"] = tg["class3"].str.replace("_view", "")
    rows = []
    print(f"\nTagged photos ({len(tg):,}): how often is the answer the same as the human tag?")
    print(f"  {'group':<45}{'photos':>8}{'share':>8}   {'proposal right':>15}   {'classifier right':>17}   {'area ratio right':>17}")
    for g in GROUPS:
        s = tg[tg["group"] == g]
        c_ok, r_ok = (s["classifier_view"] == s["truth"]).sum(), (s["ratio_view"] == s["truth"]).sum()
        p_txt = f"{c_ok:,} of {len(s):,}" if g != GROUPS[2] else "-"
        print(f"  {g:<45}{len(s):>8,}{len(s) / len(tg):>8.1%}   {p_txt:>15}   {c_ok / max(len(s), 1):>17.3f}   {r_ok / max(len(s), 1):>17.3f}")
        rows.append({"photos": "tagged", "group": g, "n": int(len(s)), "share": round(len(s) / len(tg), 4),
                     "classifier_right": int(c_ok), "area_ratio_right": int(r_ok)})
    print(f"  all tagged photos: classifier right {(tg['classifier_view'] == tg['truth']).mean():.3f}, "
          f"area ratio right {(tg['ratio_view'] == tg['truth']).mean():.3f}")

    # 2. the photos without a view tag
    ut = d[d["class3"] == "others"].copy()
    print(f"\nPhotos with no view tag ({len(ut):,}): proposals")
    print(f"  {'group':<45}{'photos':>8}{'share':>8}   {'side':>6}{'frontal':>9}   {'Field':>6}{'Lab':>6}")
    for g in GROUPS:
        s = ut[ut["group"] == g]
        side, front = (s["proposed_view"] == "side").sum(), (s["proposed_view"] == "frontal").sum()
        st = (f"{side:>6,}{front:>9,}" if g != GROUPS[2] else f"{'-':>6}{'-':>9}")
        print(f"  {g:<45}{len(s):>8,}{len(s) / len(ut):>8.1%}   {st}   {(s['env'] == 'Field').sum():>6,}{(s['env'] == 'Lab').sum():>6,}")
        rows.append({"photos": "no view tag", "group": g, "n": int(len(s)), "share": round(len(s) / len(ut), 4),
                     "proposed_side": int(side), "proposed_frontal": int(front),
                     "field": int((s["env"] == "Field").sum()), "lab": int((s["env"] == "Lab").sum())})
    print("\nHow to read this")
    print("  The first table is the check: on tagged photos the human tag is known, so it shows how often each group is right.")
    print("  The second table has no human answer. 'check' photos are the ones a person should look at first.")
    print("  Tagged photos are the clearer views, so the untagged proposals are probably less reliable than the first table")
    print("  suggests. A small sample checked by eye would tell.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ut = ut.assign(ratio=ut["ratio"].round(3), p_side=ut["p_side"].round(3))
    order = {g: i for i, g in enumerate(GROUPS[::-1])}
    ut = ut.assign(_o=ut["group"].map(order), _c=(ut["p_side"] - 0.5).abs()).sort_values(["_o", "_c"]).drop(columns=["_o", "_c"])
    ut[["image_id", "dataset_index", "env", "proposed_view", "group", "p_side", "classifier_view", "ratio", "ratio_view", "position"]] \
        .to_csv(out / "view_tag_proposals.csv", index=False)
    json.dump({"classifier_version": a.version, "predictions_file": Path(pred_path).name, "ratio_cut": cut, "rows": rows},
              open(out / "view_tag_proposals_summary.json", "w"), indent=2)
    print(f"\nWrote {out}/view_tag_proposals.csv ({len(ut):,} photos, 'check' first) and view_tag_proposals_summary.json")


if __name__ == "__main__":
    main()
