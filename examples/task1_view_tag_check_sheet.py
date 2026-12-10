#!/usr/bin/env python
"""Task 1: picture sheets for checking view tags by eye.

Draws the photos whose view tag and mask areas disagree (default), or any rows you name, with the
outlines of the side-1 and side-2 spikelets marked.

Which photos (default): tagged side_view or frontal_view, both sides annotated, and the area ratio
(median side-2 spikelet area / median side-1 spikelet area) falls on the other side of the cut stored
in out_task1/flip_check_summary.json. Two sheets: "tagged side, area says frontal" and "tagged frontal,
area says side", each ordered from the largest disagreement to the smallest.

What it needs
  * out_task1/flip_swap_per_image.csv and flip_check_summary.json   (examples/task1_flip_check.py)
  * the API key in the environment (GLOBAL_WHEAT_API_KEY) or as a Renku secret. One row is read per
    photo; reading rows does not use the inference quota. The key is sent to the API only, never to
    the image host, and is not printed.

Outputs (the sheets show dataset photos: keep them inside the team)
  out_task1/view_tag_check_tagged_side_area_frontal.png
  out_task1/view_tag_check_tagged_frontal_area_side.png
  out_task1/view_tag_check_photos.csv     the photos on the sheets (names and numbers only, no links)
  api_cache/check_images/                 downloaded photos and annotations (not committed)

Run from the repo folder:
  python examples/task1_view_tag_check_sheet.py
  python examples/task1_view_tag_check_sheet.py --rows 1379 50 3379     # any rows, on one sheet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

API = os.environ.get("GLOBAL_WHEAT_API", "https://api.global-wheat.com")
SIDE1, SIDE2 = "#00C8F0", "#FF2E9A"          # outline colours: side 1 light blue, side 2 pink
W_IN, TITLE, NOTE, NUM = 13.33, 24, 20, 18   # sheet width in inches; text sizes in points


def stop(msg):
    print("\nSTOPPED: " + msg)
    sys.exit(1)


def load_key():
    k = os.environ.get("GLOBAL_WHEAT_API_KEY")
    if not k and Path("/secrets/GLOBAL_WHEAT_API_KEY").exists():
        k = Path("/secrets/GLOBAL_WHEAT_API_KEY").read_text().strip()
    if not k:
        stop("no API key. Run this line on its own, paste the key at the blank prompt, press Enter:\n"
             "    read -rs GLOBAL_WHEAT_API_KEY && export GLOBAL_WHEAT_API_KEY")
    return k


# ---------------------------------------------------------------- which photos

def disagreements(flip_path, cut):
    flip_path = Path(flip_path)
    if not flip_path.exists():
        stop(f"{flip_path} not found. Make it with:\n"
             "    python examples/task1_flip_check.py --coco api_cache/gwhs.coco.json --out out_task1")
    if cut is None:
        summary = flip_path.with_name("flip_check_summary.json")
        if not summary.exists():
            stop(f"{summary} not found, so the area-ratio cut is unknown. Add  --cut 0.6112  to the command.")
        cut = json.load(open(summary))["ratio_cut"]
    d = pd.read_csv(flip_path)
    d = d[d["view_tag"].isin(["side_view", "frontal_view"]) & d["ratio"].notna() & (d["ratio"] > 0)].copy()
    d["area_view"] = np.where(d["ratio"] > cut, "side", "frontal")
    d["tag"] = d["view_tag"].str.replace("_view", "", regex=False)
    n_tagged = len(d)
    d = d[d["area_view"] != d["tag"]].copy()
    d["times_from_cut"] = np.maximum(d["ratio"] / cut, cut / d["ratio"])
    d = d.sort_values("times_from_cut", ascending=False).rename(columns={"api_row": "row"})
    print(f"Tagged photos with both sides annotated: {n_tagged:,}. Tag and mask areas disagree for {len(d)} "
          f"(cut {cut:.3f}): {(d['tag'] == 'side').sum()} tagged side, {(d['tag'] == 'frontal').sum()} tagged frontal.")
    keep = [c for c in ["row", "image_id", "tag", "area_view", "ratio", "n_side1", "n_side2", "env", "visibility"] if c in d.columns]
    return d[keep].reset_index(drop=True), cut


def chosen_rows(rows, flip_path, cut):
    """Rows given on the command line, with whatever the flip table knows about them."""
    d = pd.DataFrame({"row": [int(r) for r in rows]})
    flip_path = Path(flip_path)
    if flip_path.exists():
        f = pd.read_csv(flip_path).rename(columns={"api_row": "row"})
        if cut is None and flip_path.with_name("flip_check_summary.json").exists():
            cut = json.load(open(flip_path.with_name("flip_check_summary.json")))["ratio_cut"]
        f["tag"] = f["view_tag"].where(f["view_tag"].isin(["side_view", "frontal_view"]), "none").str.replace("_view", "", regex=False)
        if cut is not None:
            f["area_view"] = np.where(f["ratio"] > cut, "side", "frontal")
        d = d.merge(f[[c for c in ["row", "image_id", "tag", "area_view", "ratio", "n_side1", "n_side2", "env", "visibility"] if c in f.columns]],
                    on="row", how="left")
    return d, cut


# ---------------------------------------------------------------- photos and annotations from the API

def fetch(rows, dataset, cache):
    """Returns {row: (photo file, annotation dict)}. Skips what is already downloaded."""
    import requests
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    have, todo = {}, []
    for row in rows:
        pics = [p for p in sorted(cache.glob(f"{dataset}_{row}.*")) if p.suffix != ".json"]
        note = cache / f"{dataset}_{row}.json"
        if pics and note.exists():
            have[row] = (pics[0], json.loads(note.read_text()))
        else:
            todo.append(row)
    if not todo:
        print(f"All {len(have)} photos are already downloaded.")
        return have
    api = requests.Session()
    api.headers["X-API-Key"] = load_key()      # the key goes to the API only
    plain = requests.Session()                 # image host: signed link, no key
    print(f"Downloading {len(todo)} photos ({len(have)} already here) ...", flush=True)
    for k, row in enumerate(todo, 1):
        try:
            j = None
            for attempt in range(6):
                r = api.get(f"{API}/datasets/{dataset}/images/{row}", timeout=90)
                if r.status_code == 200:
                    j = r.json()
                    break
                if r.status_code in (401, 403):
                    stop(f"the API refused the key (HTTP {r.status_code}). Set it again and run the script again.")
                if r.status_code in (429, 502, 503, 504):
                    time.sleep(float(r.headers.get("Retry-After", 2 * (attempt + 1))))
                    continue
                break
            if j is None:
                print(f"  skipped row {row}: the API gave HTTP {r.status_code}")
                continue
            url = j.pop("image_url", None)
            j.pop("mask_url", None)            # no links are kept on disk
            if not url:
                print(f"  skipped row {row}: no image link")
                continue
            g = plain.get(url, timeout=180)
            if g.status_code != 200:
                print(f"  skipped row {row}: image download gave HTTP {g.status_code}")
                continue
            ext = Path(urlparse(url).path).suffix.lower() or ".jpg"
            pic = cache / f"{dataset}_{row}{ext}"
            pic.write_bytes(g.content)
            (cache / f"{dataset}_{row}.json").write_text(json.dumps(j))
            have[row] = (pic, j)
        except requests.RequestException as e:
            print(f"  skipped row {row}: {type(e).__name__}")
        if k % 5 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}", flush=True)
    return have


# ---------------------------------------------------------------- outlines

def rle_counts(counts):
    """Run lengths from a COCO run-length string (or a plain list of numbers)."""
    if isinstance(counts, (list, tuple)):
        return [int(c) for c in counts]
    s = counts.encode("ascii") if isinstance(counts, str) else bytes(counts)
    out, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = s[p] - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(out) > 2:
            x += out[-2]
        out.append(x)
    return out


def rle_mask(rle):
    """Mask (height x width, True inside) from a COCO run-length record."""
    h, w = (int(v) for v in rle["size"])
    flat = np.zeros(h * w, bool)
    pos = 0
    for i, c in enumerate(rle_counts(rle["counts"])):
        if i % 2:
            flat[pos:pos + c] = True
        pos += c
    return flat.reshape((w, h)).T


def side_of(category):
    c = str(category).lower().replace(" ", "")
    return "side1" if "side1" in c else "side2" if "side2" in c else None


def picture(pic, note, outlines=True, box=(420, 1500)):
    """The photo as a small RGB array, with the side-1 and side-2 spikelet outlines drawn on it."""
    from PIL import Image, ImageColor, ImageFilter, ImageOps
    im0 = Image.open(pic)
    im1 = ImageOps.exif_transpose(im0)
    want = (int(note.get("height") or 0), int(note.get("width") or 0))
    im = im0 if (im0.height, im0.width) == want else im1
    fits = (im.height, im.width) == want
    im = im.convert("RGB")
    full = (im.width, im.height)
    im.thumbnail(box)
    a = np.asarray(im).copy()
    drawn = 0
    if outlines and fits:
        for o in note.get("objects") or []:
            side, rle = side_of(o.get("category")), o.get("rle")
            if side is None or not rle:
                continue
            try:
                m = rle_mask(rle)
                if (m.shape[1], m.shape[0]) != full:
                    continue
                small = Image.fromarray(m.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)
                edge = (np.asarray(small.filter(ImageFilter.MaxFilter(5))) > 0) & ~(np.asarray(small.filter(ImageFilter.MinFilter(3))) > 0)
                a[edge] = ImageColor.getrgb(SIDE1 if side == "side1" else SIDE2)
                drawn += 1
            except Exception:
                continue
    return a, drawn


# ---------------------------------------------------------------- the sheet

def draw(sel, got, title, path, cut, cols=9, outlines=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    sel = sel[sel["row"].isin(got)].reset_index(drop=True)
    n = len(sel)
    if n == 0:
        print(f"  nothing to draw for: {title}")
        return 0
    pics, any_outline = [], False
    for i, row in enumerate(sel["row"], 1):
        a, drawn = picture(*got[row], outlines=outlines)
        pics.append(a)
        any_outline |= drawn > 0
        if i % 10 == 0:
            print(f"  prepared {i}/{n} photos", flush=True)
    cols = min(cols, n)
    nrows = int(np.ceil(n / cols))
    shape = float(np.clip(np.median([a.shape[0] / a.shape[1] for a in pics]), 1.0, 3.5))
    pt = 1 / 72
    side = 0.02 * W_IN
    tile = (W_IN - 2 * side) / cols
    pic_w = tile * 0.9
    pic_h = pic_w * shape
    cap_h = 2.9 * NUM * pt
    gap = 0.9 * NUM * pt
    head = 1.6 * TITLE * pt + 1.9 * NOTE * pt
    row_h = pic_h + cap_h + gap
    H = head + nrows * row_h
    plt.rcParams.update({"font.size": NUM})
    fig = plt.figure(figsize=(W_IN, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(side, H - 0.3 * TITLE * pt, title, ha="left", va="top", fontsize=TITLE, color="#111111")
    y_key = H - 1.6 * TITLE * pt - 0.8 * NOTE * pt
    x = side
    rend = fig.canvas.get_renderer()
    keys = ([(SIDE1, "side-1 outlines"), (SIDE2, "side-2 outlines")] if any_outline else []) + \
           [(None, "numbers: row, then side-2 / side-1 area ratio" + (f" (cut {cut:.2f})" if cut else ""))]
    for colour, words in keys:
        if colour:
            sw = 0.8 * NOTE * pt
            ax.add_patch(Rectangle((x, y_key - sw / 2), sw, sw, color=colour, lw=0))
            x += sw * 1.4
        t = ax.text(x, y_key, words, ha="left", va="center", fontsize=NOTE, color="#333333")
        x += t.get_window_extent(rend).width / fig.dpi + 1.4 * NOTE * pt
    for k in range(n):
        r, c = divmod(k, cols)
        x0 = side + c * tile + (tile - pic_w) / 2
        top = H - head - r * row_h
        a = pics[k]
        w_in = min(pic_w, pic_h * a.shape[1] / a.shape[0])
        h_in = w_in * a.shape[0] / a.shape[1]
        xl = x0 + (pic_w - w_in) / 2
        yb = top - pic_h + (pic_h - h_in) / 2
        ax.imshow(a, extent=(xl, xl + w_in, yb, yb + h_in), aspect="auto", zorder=2)
        ratio = sel["ratio"][k] if "ratio" in sel.columns else np.nan
        ax.text(x0 + pic_w / 2, top - pic_h - 0.25 * NUM * pt, f"row {int(sel['row'][k])}", ha="center", va="top", fontsize=NUM, color="#222222")
        ax.text(x0 + pic_w / 2, top - pic_h - 1.55 * NUM * pt, "" if pd.isna(ratio) else f"{ratio:.2f}", ha="center", va="top", fontsize=NUM, color="#222222")
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  saved {path}  ({n} photos)")
    return n


def main():
    ap = argparse.ArgumentParser(description="Picture sheets of the photos whose view tag and mask areas disagree.")
    ap.add_argument("--flip", default="out_task1/flip_swap_per_image.csv", help="table written by task1_flip_check.py")
    ap.add_argument("--cut", type=float, help="area-ratio cut (default: read from flip_check_summary.json)")
    ap.add_argument("--rows", nargs="+", type=int, help="draw these rows instead (dataset row numbers), on one sheet")
    ap.add_argument("--dataset", default="gwhs")
    ap.add_argument("--cols", type=int, default=9, help="photos per line (default 9)")
    ap.add_argument("--no-outlines", action="store_true", help="plain photos, without the spikelet outlines")
    ap.add_argument("--cache", default="api_cache/check_images")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args()
    try:
        import matplotlib  # noqa: F401
        import PIL  # noqa: F401
        import requests  # noqa: F401
    except ImportError as e:
        stop(f"a Python package is missing ({e.name}). Run this line, then run the script again:\n    pip install matplotlib pillow requests")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.rows:
        sel, cut = chosen_rows(a.rows, a.flip, a.cut)
        sheets = [("Selected photos", sel, out / "view_tag_check_selected.png")]
    else:
        sel, cut = disagreements(a.flip, a.cut)
        s = sel[sel["tag"] == "side"]
        f = sel[sel["tag"] == "frontal"]
        sheets = [(f"Tagged side view, mask areas say frontal ({len(s)} photos)", s, out / "view_tag_check_tagged_side_area_frontal.png"),
                  (f"Tagged frontal view, mask areas say side ({len(f)} photos)", f, out / "view_tag_check_tagged_frontal_area_side.png")]
    got = fetch([int(r) for r in sel["row"]], a.dataset, a.cache)
    missing = [int(r) for r in sel["row"] if int(r) not in got]
    done = 0
    for title, part, path in sheets:
        done += draw(part, got, title, path, cut, cols=a.cols, outlines=not a.no_outlines)
    listing = out / ("view_tag_check_selected.csv" if a.rows else "view_tag_check_photos.csv")
    sel.assign(on_sheet=sel["row"].isin(got)).to_csv(listing, index=False)
    print(f"\n{done} photos drawn" + (f"; {len(missing)} could not be downloaded (rows {missing})" if missing else "") + ".")
    print(f"List: {listing} (names and numbers only).")
    print("The sheets show dataset photos: please keep them inside the team.")


if __name__ == "__main__":
    main()
