#!/usr/bin/env python
"""Task 1: a review list of the flagged ears, and picture sheets for it.

  --make-list   writes out_task1/view_tags_to_review.csv from the table of task1_view_score.py:
                  1  tag and masks clearly disagree            (tag_check "different, clear")
                  2  in between, tag does not fit the rows     (tag_check "different, in between")
                  3  rows you add by hand with --also
                  4  no view score
                most extreme score first within a group, with two empty columns (correct_view, comment)
                for the person who checks. An existing list is never overwritten.
  (no option)   draws the ears of the list: one sheet per group and one PDF with all sheets. Each ear has
                the outlines of its side-1 and side-2 spikelets. Under each ear: the dataset row, the human
                view tag, the view score and the view that the masks suggest.

What it needs
  * out_task1/view_score_all_photos.csv (examples/task1_view_score.py) for --make-list
  * task1_view_tag_check_sheet.py next to this script (it downloads the photos and draws the outlines)
  * for the sheets: the API key in the environment (GLOBAL_WHEAT_API_KEY) or as a Renku secret. One row is
    read per photo; reading rows does not use the inference quota. The key is not printed or stored.

Outputs (the list holds picture names and the sheets show dataset photos: keep both inside the team)
  out_task1/view_tags_to_review.csv
  out_task1/review_sheets/review_sheet_<priority>.png
  out_task1/review_sheets/view_tags_to_review_sheets.pdf

Run from the repo folder:
  python examples/task1_review_sheets.py --make-list --also 6 1454
  python examples/task1_review_sheets.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for place in (HERE, HERE / "examples", Path.cwd() / "examples"):
    if (place / "task1_view_tag_check_sheet.py").exists():
        sys.path.insert(0, str(place))
        break
try:
    import task1_view_tag_check_sheet as cs
except ImportError:
    print("\nSTOPPED: task1_view_tag_check_sheet.py was not found. Run this from the repo folder (GWHS_Team1_AH).")
    sys.exit(1)

TITLES = {1: "Tag and masks clearly disagree",
          2: "In between, and the tag does not fit how the rows sit",
          3: "Added by hand: an earlier check disagreed with the tag",
          4: "No view score"}
WHY = {1: "tag and masks clearly disagree",
       2: "in between, and the tag does not fit how the two rows sit",
       3: "added by hand (--also): an earlier check disagreed with the tag",
       4: "no view score: the masks give no size ratio for the two rows"}


def make_list(score_csv, also, out_path):
    """The review list from the view-score table. Stops if a list is already there."""
    score_csv, out_path = Path(score_csv), Path(out_path)
    if not score_csv.exists():
        cs.stop(f"{score_csv} not found. Make it with:\n    python examples/task1_view_score.py")
    if out_path.exists():
        cs.stop(f"{out_path} is already there and may hold corrections, so it is not overwritten.\n"
                "Move or rename it first, then run this again.")
    a = pd.read_csv(score_csv, keep_default_na=False)
    need = {"dataset_index", "image_id", "view_tag", "view_score", "zone", "rows", "proposed_tag", "tag_check", "env"}
    if not need.issubset(a.columns):
        cs.stop(f"{score_csv} misses these columns: {sorted(need - set(a.columns))}")
    a["dataset_index"] = a["dataset_index"].astype(int)
    clear = a.loc[a["tag_check"] == "different, clear", "dataset_index"].tolist()
    mid = a.loc[a["tag_check"] == "different, in between", "dataset_index"].tolist()
    unknown = [r for r in also if r not in set(a["dataset_index"])]
    if unknown:
        cs.stop(f"--also names rows that are not in {score_csv}: {unknown}")
    hand = [r for r in also if r not in clear and r not in mid]
    none = [r for r in a.loc[a["zone"] == "no score", "dataset_index"].tolist() if r not in hand]
    related = {}
    pairs = score_csv.with_name("repeat_photo_pairs.csv")
    if pairs.exists():
        for _, r in pd.read_csv(pairs, keep_default_na=False).iterrows():
            for me, other in (("a", "b"), ("b", "a")):
                related.setdefault(int(r[f"dataset_index_{me}"]), []).append(
                    f"{r['kind']}: row {int(r[f'dataset_index_{other}'])} ({r[f'view_tag_{other}']}, score {r[f'view_score_{other}']})")
    first = score_csv.with_name("view_tag_check_photos.csv")
    on_first = set(pd.read_csv(first)["row"].astype(int)) if first.exists() else None
    a = a.set_index("dataset_index")
    rows = []
    for p, idx in ((1, clear), (2, mid), (3, hand), (4, none)):
        for k in idx:
            r = a.loc[k]
            score = pd.to_numeric(pd.Series([r["view_score"]]), errors="coerce").iloc[0]
            line = {"priority": p, "why_listed": WHY[p], "dataset_index": k, "image_id": r["image_id"], "environment": r["env"],
                    "human_view_tag": r["view_tag"], "view_score": r["view_score"], "mask_zone": r["zone"], "rows_sit": r["rows"],
                    "tag_proposed_from_masks": r["proposed_tag"] if r["zone"] != "no score" else "",
                    "spikelets_bigger_row": r.get("spikelets_bigger_row", ""), "spikelets_smaller_row": r.get("spikelets_smaller_row", "")}
            if on_first is not None:
                line["on_sheets_of_step_16"] = "yes" if k in on_first else "no"
            line.update({"related_pictures": "; ".join(related.get(k, [])), "correct_view": "", "comment": "",
                         "_far": 0.0 if pd.isna(score) else abs(float(score) - 0.575)})
            rows.append(line)
    t = pd.DataFrame(rows).sort_values(["priority", "_far"], ascending=[True, False]).drop(columns="_far").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_path, index=False)
    print(f"{len(t)} ears: {t['priority'].value_counts().sort_index().to_dict()}")
    print(f"Wrote {out_path}. It holds picture names: keep it inside the team.")


def short(tag):
    tag = str(tag).replace("_view", "").strip()
    return tag if tag else "none"


def caption(r):
    lines = [f"row {int(r.dataset_index)}", f"tag: {short(r.human_view_tag)}"]
    score = pd.to_numeric(pd.Series([r.view_score]), errors="coerce").iloc[0]
    if pd.isna(score):
        lines.append("no score")
    else:
        lines += [f"score {score:.2f}", f"masks: {short(r.tag_proposed_from_masks)}"]
    return lines


def sheet(part, got, title, path, cols):
    """One sheet: the ears of `part` that were downloaded, `cols` per line, four caption lines under each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    part = part[part["dataset_index"].isin(got)].reset_index(drop=True)
    n = len(part)
    if n == 0:
        print(f"  nothing to draw for: {title}")
        return False
    pics, any_outline = [], False
    for row in part["dataset_index"]:
        a, drawn = cs.picture(*got[int(row)])
        pics.append(a)
        any_outline |= drawn > 0
    W, TITLE, NOTE, NUM = cs.W_IN, cs.TITLE, cs.NOTE, cs.NUM
    pt = 1 / 72
    nrows = int(np.ceil(n / cols))
    shape = float(np.clip(np.median([a.shape[0] / a.shape[1] for a in pics]), 1.0, 3.5))
    side = 0.02 * W
    tile = (W - 2 * side) / cols
    pic_w = tile * 0.9
    pic_h = pic_w * shape
    line = 1.3 * NUM * pt
    cap_h = 4 * line + 0.3 * NUM * pt
    gap = 0.9 * NUM * pt
    head = 1.6 * TITLE * pt + (1.9 * NOTE * pt if any_outline else 0.5 * NOTE * pt)
    row_h = pic_h + cap_h + gap
    H = head + nrows * row_h
    plt.rcParams.update({"font.size": NUM})
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    rend = fig.canvas.get_renderer()
    size = TITLE
    head_text = ax.text(side, H - 0.3 * TITLE * pt, title, ha="left", va="top", fontsize=size, color="#111111")
    while head_text.get_window_extent(rend).width / fig.dpi > W - 2 * side and size > NUM:
        size -= 1
        head_text.set_fontsize(size)
    if any_outline:
        y_key = H - 1.6 * TITLE * pt - 0.8 * NOTE * pt
        x = side
        for colour, words in ((cs.SIDE1, "side-1 outlines"), (cs.SIDE2, "side-2 outlines")):
            sw = 0.8 * NOTE * pt
            ax.add_patch(Rectangle((x, y_key - sw / 2), sw, sw, color=colour, lw=0))
            x += sw * 1.4
            t = ax.text(x, y_key, words, ha="left", va="center", fontsize=NOTE, color="#333333")
            x += t.get_window_extent(rend).width / fig.dpi + 1.4 * NOTE * pt
    for k, r in enumerate(part.itertuples(index=False)):
        rr, c = divmod(k, cols)
        x0 = side + c * tile + (tile - pic_w) / 2
        top = H - head - rr * row_h
        a = pics[k]
        w_in = min(pic_w, pic_h * a.shape[1] / a.shape[0])
        h_in = w_in * a.shape[0] / a.shape[1]
        xl = x0 + (pic_w - w_in) / 2
        yb = top - pic_h + (pic_h - h_in) / 2
        ax.imshow(a, extent=(xl, xl + w_in, yb, yb + h_in), aspect="auto", zorder=2)
        for i, words in enumerate(caption(r)):
            ax.text(x0 + pic_w / 2, top - pic_h - 0.25 * NUM * pt - i * line, words, ha="center", va="top",
                    fontsize=NUM, color="#222222")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  saved {path}  ({n} ears)")
    return True


def main():
    ap = argparse.ArgumentParser(description="A review list of the flagged ears, and picture sheets for it.")
    ap.add_argument("--list", help="the review list (default: view_tags_to_review.csv here or in out_task1/)")
    ap.add_argument("--make-list", action="store_true", help="write the review list from the view-score table, then stop")
    ap.add_argument("--scores", default="out_task1/view_score_all_photos.csv", help="table written by task1_view_score.py")
    ap.add_argument("--also", nargs="*", type=int, default=[], help="with --make-list: extra rows to add by hand (group 3)")
    ap.add_argument("--dataset", default="gwhs")
    ap.add_argument("--cols", type=int, default=6, help="ears per line (default 6)")
    ap.add_argument("--cache", default="api_cache/check_images")
    ap.add_argument("--out", default="out_task1/review_sheets")
    a = ap.parse_args()
    if a.make_list:
        make_list(a.scores, a.also, a.list or "out_task1/view_tags_to_review.csv")
        return
    try:
        import matplotlib  # noqa: F401
        import PIL  # noqa: F401
        import requests  # noqa: F401
    except ImportError as e:
        cs.stop(f"a Python package is missing ({e.name}). Run this line, then run the script again:\n    pip install matplotlib pillow requests")
    places = [Path(a.list)] if a.list else [Path("view_tags_to_review.csv"), Path("out_task1/view_tags_to_review.csv"), HERE / "view_tags_to_review.csv"]
    found = next((p for p in places if p.exists()), None)
    if found is None:
        cs.stop("view_tags_to_review.csv was not found. Make it with:\n"
                "    python examples/task1_review_sheets.py --make-list --also 6 1454\n"
                "or put your copy in the repo folder, or name it with --list.")
    t = pd.read_csv(found, keep_default_na=False)
    need = {"priority", "dataset_index", "human_view_tag", "view_score", "tag_proposed_from_masks"}
    if not need.issubset(t.columns):
        cs.stop(f"{found} misses these columns: {sorted(need - set(t.columns))}")
    t["priority"] = t["priority"].astype(int)
    t["dataset_index"] = t["dataset_index"].astype(int)
    print(f"{len(t)} ears in {found}; by priority: {t['priority'].value_counts().sort_index().to_dict()}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    got = cs.fetch(t["dataset_index"].tolist(), a.dataset, a.cache)
    missing = [r for r in t["dataset_index"] if r not in got]
    made = []
    for p, part in t.groupby("priority", sort=True):
        here = int(part["dataset_index"].isin(got).sum())
        why = str(part["why_listed"].iloc[0]) if "why_listed" in part else "Ears to review"
        words = TITLES.get(p, why[:1].upper() + why[1:])
        title = f"{p}. {words} ({here} ears" + (")" if here == len(part) else f", {len(part) - here} not downloaded)")
        path = out / f"review_sheet_{p}.png"
        if sheet(part, got, title, path, a.cols):
            made.append(path)
    if made:
        from PIL import Image
        pages = [Image.open(p).convert("RGB") for p in made]
        pdf = out / "view_tags_to_review_sheets.pdf"
        pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=160)
        print(f"  saved {pdf}  ({len(pages)} pages)")
    print(f"\n{len(t) - len(missing)} of {len(t)} ears drawn" + (f"; {len(missing)} could not be downloaded (rows {missing})" if missing else "") + ".")
    print("The sheets show dataset photos: please keep them inside the team.")


if __name__ == "__main__":
    main()
