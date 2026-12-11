"""Task 1 follow-up: when a training image is mirrored left-right, should side-1 / side-2 labels be swapped?

Background. The Mask2Former structure config swaps the side-1 and side-2 labels whenever an image is
flipped horizontally, because in a side view side 1 is defined by its left / right position. In a
frontal view side 1 is the front row, whichever way the image is mirrored, so there the swap gives
wrong labels. This script looks at every annotated spike and reports where side 1 actually sits.

What is measured, per spike (annotations only, no masks decoded)
  position   where the side-1 spikelets sit relative to the side-2 spikelets, across the spike:
               offset = (median position of side 1) - (median position of side 2),
               in units of one spikelet width (square root of the median side-1 area).
             "right"  : side 1 clearly to the right of side 2   -> swapping on a flip is consistent
             "middle" : no left / right separation (frontal-like) -> labels should stay on a flip
             "left"   : side 1 clearly to the LEFT of side 2     -> breaks the left / right rule: check
             Left / right are taken in the spike's own frame (looking from the peduncle towards the tip),
             which is image left / right for an upright spike. The threshold between "middle" and
             "right" is fitted on the spikes tagged frontal_view / side_view.
  side 2 on both sides   are there side-2 spikelets on both sides of the side-1 row? This is a
             spike-level reading of the proposed rule "leave the labels when side 1 is in the middle
             of side-2 segments". Uses bounding boxes, so it is approximate.
  ratio      median area of side-2 / side-1 spikelets (the Task 1 measure): about 1 in a side view.

Outputs (in --out)
  flip_swap_per_image.csv   one row per spike: view tag, ratio, offset, position, side-2 counts on each
                            side, and suggested_on_flip = swap / keep / check
  flip_conflicts.csv        the spikes where tag and position disagree, or side 1 is on the left
  flip_check_summary.json   the tables printed on screen

  python examples/task1_flip_check.py --coco api_cache/gwhs.coco.json --out out_task1
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from gwhs_eval import norm_cat, view_label, SIDE1, SIDE2, TERM
from task1_view_report import fit_cut, score

SIDE_T = 0.2      # a side-2 spikelet counts as left / right of the side-1 row if it is more than this many spikelet widths away


def centre(b): return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def corners(b): return np.array([[b[0], b[1]], [b[0] + b[2], b[1]], [b[0], b[1] + b[3]], [b[0] + b[2], b[1] + b[3]]], float)


def position(objs):
    """objs: list of (cat, area, bbox[x,y,w,h]) for one spike. Returns the measures, or None if it cannot be scored."""
    s1 = [o for o in objs if o[0] in SIDE1 and o[1] > 0]; s2 = [o for o in objs if o[0] in SIDE2 and o[1] > 0]
    if len(s1) < 2 or len(s2) < 2: return None
    spk = s1 + s2 + [o for o in objs if o[0] in TERM]
    c = np.array([centre(o[2]) for o in spk]); mean = c.mean(0)
    _, _, vt = np.linalg.svd(c - mean, full_matrices=False); a = vt[0]            # spike axis
    ped = [centre(o[2]) for o in objs if o[0] == "peduncle"]; term = [centre(o[2]) for o in objs if o[0] in TERM]
    if ped: flip = (mean - np.mean(ped, 0)) @ a < 0                                # axis points from peduncle to tip
    elif term: flip = (np.mean(term, 0) - mean) @ a < 0
    else: flip = a[1] > 0                                                          # no landmark: assume the tip is up
    if flip: a = -a
    n = np.array([-a[1], a[0]])                                                    # the spike's own right-hand side
    size = float(np.sqrt(np.median([o[1] for o in s1])))                           # one spikelet width
    o1 = np.array([(centre(o[2]) - mean) @ n for o in s1]); o2 = np.array([(centre(o[2]) - mean) @ n for o in s2])
    m1 = float(np.median(o1)); offset = (m1 - float(np.median(o2))) / size
    left = right = 0
    for o, d in zip(s2, o2):
        p = (corners(o[2]) - mean) @ n; lo, hi = p.min() - m1, p.max() - m1
        if lo < -SIDE_T * size and hi > SIDE_T * size and abs(d - m1) <= SIDE_T * size: left += 1; right += 1   # box spans the side-1 row
        elif d - m1 > SIDE_T * size: right += 1
        elif d - m1 < -SIDE_T * size: left += 1
    share = min(left, right) / (left + right) if left + right else 0.0
    return {"ratio": float(np.median([o[1] for o in s2]) / np.median([o[1] for o in s1])), "offset": float(offset),
            "side2_left": left, "side2_right": right, "side2_minor_share": round(share, 3),
            "upright": bool(a[1] < -0.7071), "n_side1": len(s1), "n_side2": len(s2)}


def load(coco_path):
    d = json.load(open(coco_path)); cat = {c["id"]: norm_cat(c["name"]) for c in d["categories"]}
    by = {}
    for an in d["annotations"]:
        by.setdefault(an["image_id"], []).append((cat[an["category_id"]], float(an.get("area") or 0), an["bbox"]))
    rows = []
    for im in d["images"]:
        tags = [str(t) for t in im.get("tags", [])]; m = position(by.get(im["id"], []))
        rows.append({"image_id": im["file_name"], "api_row": im.get("row", im["id"]), "view_tag": view_label(tags),
                     "env": "Field" if "Field" in tags else ("Lab" if "Labo" in tags else ""),
                     "visibility": next((t for t in ("Entirely_visible", "Partially_hidden") if t in tags), ""), **(m or {})})
    return pd.DataFrame(rows)


def fit_threshold(x, is_side):
    """Threshold on x (side if x > threshold) with the best balanced accuracy; midpoint between neighbours."""
    x = np.asarray(x, float); y = np.asarray(is_side, bool)
    order = np.argsort(x); xs, ys = x[order], y[order]
    side_below = np.concatenate([[0], np.cumsum(ys)]); front_below = np.concatenate([[0], np.cumsum(~ys)])
    ba = ((ys.sum() - side_below) / max(ys.sum(), 1) + front_below / max((~ys).sum(), 1)) / 2
    i = int(np.argmax(ba))
    return float(xs[0] - 1e-9 if i == 0 else xs[-1] if i == len(xs) else (xs[i - 1] + xs[i]) / 2)


def pct(x): return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", default="api_cache/gwhs.coco.json")
    ap.add_argument("--both-share", type=float, default=0.2, help="side 2 counts as 'on both sides' if at least this share of it is on the smaller side")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    df = load(a.coco); n_all = len(df); d = df.dropna(subset=["offset"]).copy()
    t = d[d.view_tag.isin(["frontal", "side"])]
    is_side = (t.view_tag == "side").values
    T = fit_threshold(t.offset.abs().values, is_side)                            # separated left / right above T, fitted on tagged spikes
    acc = score(t.offset.abs().values, is_side, T)
    ratio_cut = float(fit_cut(t.ratio.values, is_side))
    d["position"] = np.where(d.offset > T, "right", np.where(d.offset < -T, "left", "middle"))
    d["side2_both_sides"] = d.side2_minor_share >= a.both_share
    d["suggested_on_flip"] = d.position.map({"right": "swap", "middle": "keep", "left": "check"})
    d["ratio_band"] = np.where(d.ratio < ratio_cut, "below cut", np.where(d.ratio <= 1.25, "cut to 1.25", "above 1.25"))

    names = {"side": "side_view", "frontal": "frontal_view", "intermediate": "no view tag"}
    print(f"\nspikes: {n_all}; scored: {len(d)} (the rest have fewer than 2 side-1 or side-2 spikelets); upright: {int(d.upright.sum())}")
    print(f"offset threshold fitted on {len(t)} tagged spikes: {T:.2f} spikelet widths "
          f"(side vs frontal by left / right separation alone: balanced accuracy {acc['balanced_acc']:.3f}); area-ratio cut {ratio_cut:.3f}")
    print("\n1. Where side 1 sits relative to side 2")
    print(f"   {'view tag':<13}{'n':>6}{'median offset':>15}{'side 1 right':>14}{'middle':>9}{'side 1 LEFT':>13}{'side 2 on both sides':>22}")
    tab1 = {}
    for v in ("side", "frontal", "intermediate"):
        g = d[d.view_tag == v]
        if not len(g): continue
        r = {"n": int(len(g)), "median_offset": float(g.offset.median()), "right": float((g.position == "right").mean()),
             "middle": float((g.position == "middle").mean()), "left": float((g.position == "left").mean()),
             "side2_both_sides": float(g.side2_both_sides.mean())}
        tab1[names[v]] = r
        print(f"   {names[v]:<13}{r['n']:>6}{r['median_offset']:>15.2f}{pct(r['right']):>14}{pct(r['middle']):>9}{pct(r['left']):>13}{pct(r['side2_both_sides']):>22}")

    print("\n2. Spikes with no view tag: position by area ratio (counts)")
    u = d[d.view_tag == "intermediate"]
    tab2 = pd.crosstab(u.position, u.ratio_band).reindex(index=["right", "middle", "left"], columns=["below cut", "cut to 1.25", "above 1.25"], fill_value=0)
    print("   " + tab2.to_string().replace("\n", "\n   "))

    print("\n3. What the two rules would do on a flipped image, against the view tags")
    print(f"   {'':<36}{'side_view (should swap)':>26}{'frontal_view (should keep)':>29}")
    s, f = d[d.view_tag == "side"], d[d.view_tag == "frontal"]
    rules = {"always swap (current config)": (1.0, 0.0),
             "keep if side 2 is on both sides": (float((~s.side2_both_sides).mean()) if len(s) else np.nan, float(f.side2_both_sides.mean()) if len(f) else np.nan),
             "keep if side 1 is in the middle": (float((s.suggested_on_flip == "swap").mean()) if len(s) else np.nan, float((f.suggested_on_flip == "keep").mean()) if len(f) else np.nan)}
    for k, (cs, cf) in rules.items(): print(f"   {k:<36}{pct(cs) + ' correct':>26}{pct(cf) + ' correct':>29}")

    conf = pd.concat([
        d[(d.position == "left")].assign(why="side 1 is on the LEFT of side 2"),
        d[(d.view_tag == "side") & (d.position == "middle")].assign(why="tagged side_view but no left/right separation"),
        d[(d.view_tag == "frontal") & (d.position == "right")].assign(why="tagged frontal_view but side 1 is to the right")])
    conf = conf.drop_duplicates("image_id")
    print(f"\n4. Possible conflict cases: {len(conf)}")
    for why, g in conf.groupby("why"): print(f"   {len(g):>5}  {why}   " + str(g.view_tag.map(names).value_counts().to_dict()))

    cols = ["image_id", "api_row", "view_tag", "env", "visibility", "ratio", "offset", "position", "side2_left", "side2_right",
            "side2_both_sides", "suggested_on_flip", "upright", "n_side1", "n_side2"]
    d["view_tag"] = d.view_tag.map(names); conf["view_tag"] = conf.view_tag.map(names)
    for c in ("ratio", "offset"): d[c] = d[c].round(3); conf[c] = conf[c].round(3)
    d[cols].sort_values("offset").to_csv(out / "flip_swap_per_image.csv", index=False)
    conf[["why"] + cols].sort_values(["why", "offset"]).to_csv(out / "flip_conflicts.csv", index=False)
    (out / "flip_check_summary.json").write_text(json.dumps({
        "n_spikes": n_all, "n_scored": int(len(d)), "offset_threshold": T, "position_alone_balanced_acc": acc["balanced_acc"],
        "ratio_cut": ratio_cut, "by_view_tag": tab1, "untagged_position_by_ratio": tab2.to_dict(),
        "rules_vs_tags": {k: {"side_view_correct": v[0], "frontal_view_correct": v[1]} for k, v in rules.items()},
        "suggested_on_flip": d.suggested_on_flip.value_counts().to_dict(), "n_conflicts": int(len(conf))}, indent=2))
    print(f"\nsuggested on a flip: {d.suggested_on_flip.value_counts().to_dict()}")
    print(f"saved: {out / 'flip_swap_per_image.csv'}, {out / 'flip_conflicts.csv'}, {out / 'flip_check_summary.json'}")


if __name__ == "__main__":
    main()
