"""Task 1: a picture panel. Real spike photos in order of the area ratio, from frontal-like to side-like.

The ratio is the median visible area of side-2 spikelets divided by that of side-1 spikelets
(column `frontality` of truth_per_spike.csv): about 1 in a side view, well below 1 in a frontal view.

How the photos are chosen (fixed rule, same result every run)
  * only spikes tagged Entirely_visible, without low_quality or Bent_wheat_ears  (--include all turns this off)
  * N target ratios, evenly spaced on a log scale between the 3rd and 97th percentile of those spikes
  * for each target, the spike whose ratio is nearest, each spike used once
So the panel shows the scale; it is not a random sample, and it says nothing about accuracy.

What it needs
  * out_full/truth_per_spike.csv   (gwhs_eval.py truth)
  * api_cache/gwhs/rows            (gwhs_api_pull.py), to find each image's row number
  * the API key in the environment (GLOBAL_WHEAT_API_KEY) or as a Renku secret. The image links in
    the cache expire, so a fresh link is requested for each chosen row. Reading rows does not use
    the inference quota. The key is sent to the API only, never to the image host, and is not printed.

Outputs
  out_task1/task1_view_panel.png   the panel (slide width by default)
  out_task1/task1_view_panel.csv   which images are in it (no links)
  api_cache/panel_images/          the downloaded photos (not committed)

  python examples/task1_view_panel.py out_full/truth_per_spike.csv --rows api_cache/gwhs/rows --out out_task1
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
from urllib.parse import urlparse
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from task1_view_report import fit_cut

API = os.environ.get("GLOBAL_WHEAT_API", "https://api.global-wheat.com")
COL = {"frontal": "#1f6fb4", "side": "#e07b22", "intermediate": "#8a8a8a"}      # same colours as task1_frontality.png
NAME = {"frontal": "tagged frontal view", "side": "tagged side view", "intermediate": "no view tag"}
SIZES = {"slide": (24, 20, 18), "paper": (9, 8, 7)}                              # title, notes, numbers (points)
WIDTH = {"slide": 13.33, "paper": 7.2}                                           # inches


def load_key():
    k = os.environ.get("GLOBAL_WHEAT_API_KEY")
    if not k and Path("/secrets/GLOBAL_WHEAT_API_KEY").exists():
        k = Path("/secrets/GLOBAL_WHEAT_API_KEY").read_text().strip()
    if not k:
        sys.exit("No API key. Run this line on its own, paste the key at the blank prompt, press Enter:\n"
                 "  read -rs GLOBAL_WHEAT_API_KEY && export GLOBAL_WHEAT_API_KEY")
    return k


# ---------------------------------------------------------------- choosing the spikes
def choose(df, n, include="clean", env="any"):
    d = df.dropna(subset=["frontality"]); d = d[d.frontality > 0].copy()
    tags = d.tags.fillna("").str.split("|")
    if include == "clean":
        d = d[tags.map(lambda t: "Entirely_visible" in t and "low_quality" not in t and "Bent_wheat_ears" not in t)]
    if env != "any":
        want = "Labo" if env == "Lab" else "Field"
        d = d[d.tags.fillna("").str.split("|").map(lambda t: want in t)]
    d = d[~d.image_id.duplicated(keep=False)].sort_values(["frontality", "image_id"]).reset_index(drop=True)
    if len(d) < n: sys.exit(f"only {len(d)} spikes pass the filter, fewer than --n {n}")
    lo, hi = np.quantile(d.frontality, [0.03, 0.97])
    logr = np.log(d.frontality.values); used = np.zeros(len(d), bool); picks = []
    for t in np.log(np.geomspace(lo, hi, n)):
        dist = np.abs(logr - t); dist[used] = np.inf
        i = int(np.argmin(dist)); used[i] = True; picks.append(i)
    return d.iloc[sorted(picks)].reset_index(drop=True), (float(lo), float(hi)), len(d)


def row_numbers(rows_dir, wanted):
    """image_id -> API row, from the cached row files. Names that occur twice are dropped."""
    files = sorted(Path(rows_dir).glob("*.json"))
    if not files: sys.exit(f"no cached rows in {rows_dir}. Run examples/gwhs_api_pull.py first.")
    print(f"reading {len(files)} cached rows to find the row numbers ...")
    seen, twice = {}, set()
    for p in files:
        j = json.loads(p.read_text()); iid = j.get("image_id")
        if iid in seen: twice.add(iid)
        seen[iid] = j.get("row", p.stem)
    return {i: seen[i] for i in wanted if i in seen and i not in twice}


# ---------------------------------------------------------------- fetching the photos
def fetch(rows, dataset, cache):
    """rows: {image_id: api_row}. Returns {image_id: local file}. Skips what is already downloaded."""
    import requests
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    have = {}
    for iid, row in rows.items():
        hit = sorted(cache.glob(f"{dataset}_{row}.*"))
        if hit: have[iid] = hit[0]
    todo = {i: r for i, r in rows.items() if i not in have}
    if not todo:
        print(f"all {len(have)} photos already downloaded"); return have
    api = requests.Session(); api.headers["X-API-Key"] = load_key()      # the key goes to the API only
    plain = requests.Session()                                           # image host: signed link, no key
    print(f"downloading {len(todo)} photos ({len(have)} already here) ...")
    for k, (iid, row) in enumerate(todo.items(), 1):
        try:
            j = None
            for attempt in range(6):
                r = api.get(f"{API}/datasets/{dataset}/images/{row}", timeout=90)
                if r.status_code == 200: j = r.json(); break
                if r.status_code in (401, 403): sys.exit(f"the API refused the key (HTTP {r.status_code}). Set it again and re-run.")
                if r.status_code in (429, 502, 503, 504): time.sleep(float(r.headers.get("Retry-After", 2 * (attempt + 1)))); continue
                break
            if j is None: print(f"  skipped {iid}: row {row} gave HTTP {r.status_code}"); continue
            url = j.get("image_url")
            if not url: print(f"  skipped {iid}: row {row} has no image link"); continue
            g = plain.get(url, timeout=180)
            if g.status_code != 200: print(f"  skipped {iid}: image download gave HTTP {g.status_code}"); continue
            ext = Path(urlparse(url).path).suffix.lower() or ".jpg"
            path = cache / f"{dataset}_{row}{ext}"; path.write_bytes(g.content); have[iid] = path
        except requests.RequestException as e:
            print(f"  skipped {iid}: {type(e).__name__}")
        if k % 5 == 0 or k == len(todo): print(f"  {k}/{len(todo)}")
    return have


# ---------------------------------------------------------------- drawing (plain matplotlib)
def draw(sel, files, cut, path, use="slide", cols=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image, ImageOps
    s_title, s_note, s_num = SIZES[use]; W = WIDTH[use]; pt = 1 / 72
    plt.rcParams.update({"font.size": s_title, "pdf.fonttype": 42, "ps.fonttype": 42})
    sel = sel[sel.image_id.isin(files)].reset_index(drop=True); n = len(sel)
    cols = min(cols or n, n); nrows = int(np.ceil(n / cols))

    imgs = []
    for iid in sel.image_id:
        im = ImageOps.exif_transpose(Image.open(files[iid])).convert("RGB")
        im.thumbnail((500, 1600)); imgs.append(im)
    shape = float(np.clip(np.median([im.height / im.width for im in imgs]), 1.0, 3.5))   # cell height / width

    side = 0.02 * W; tile = (W - 2 * side) / cols; pic_w = tile * 0.88; pic_h = pic_w * shape
    bar_h = max(0.05, 0.35 * s_num * pt); num_h = 1.5 * s_num * pt; gap = 1.0 * s_num * pt
    arrow_h = 1.9 * s_note * pt; cut_h = 1.7 * s_note * pt                    # cut_h: room above each row for the cut label
    row_h = cut_h + bar_h + pic_h + num_h + arrow_h + gap
    head = 1.5 * s_title * pt + 2.2 * s_note * pt                            # title, key line
    H = head + nrows * row_h
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    ax.text(side, H - 0.25 * s_title * pt, "Spike photos in order of the side-2 / side-1 spikelet area ratio",
            ha="left", va="top", fontsize=s_title, color="#111111")
    # key line: one swatch per view tag present, then the cut
    y_key = H - 1.5 * s_title * pt - 1.1 * s_note * pt; x = side; rend = fig.canvas.get_renderer()
    for key in ("frontal", "side", "intermediate"):
        if key not in set(sel.view_gt): continue
        sw = 0.8 * s_note * pt
        ax.add_patch(Rectangle((x, y_key - sw / 2), sw, sw, color=COL[key], lw=0))
        t = ax.text(x + sw * 1.4, y_key, NAME[key], ha="left", va="center", fontsize=s_note, color="#222222")
        x += sw * 1.4 + t.get_window_extent(rend).width / fig.dpi + 1.6 * s_note * pt
    ax.text(x, y_key, "number = ratio", ha="left", va="center", fontsize=s_note, color="#555555")

    crossing = int((sel.frontality.values <= cut).sum())      # the cut lies between tile crossing-1 and crossing
    for k in range(n):
        r, c = divmod(k, cols); x0 = side + c * tile + (tile - pic_w) / 2
        top = H - head - r * row_h - cut_h
        view = sel.view_gt[k]
        ax.add_patch(Rectangle((x0, top - bar_h), pic_w, bar_h, color=COL.get(view, "#8a8a8a"), lw=0))
        im = imgs[k]; w_in = min(pic_w, pic_h * im.width / im.height); h_in = w_in * im.height / im.width
        xl = x0 + (pic_w - w_in) / 2; yb = top - bar_h - pic_h + (pic_h - h_in) / 2
        ax.imshow(np.asarray(im), extent=(xl, xl + w_in, yb, yb + h_in), aspect="auto", zorder=2)
        ax.text(x0 + pic_w / 2, top - bar_h - pic_h - 0.25 * s_num * pt, f"{sel.frontality[k]:.2f}",
                ha="center", va="top", fontsize=s_num, color="#222222")
        if k == crossing and 0 < crossing < n:                # dashed line left of the first tile above the cut
            xc = side + c * tile if c > 0 else side * 0.5
            ax.plot([xc, xc], [top - bar_h - pic_h, top + 0.2 * s_note * pt], color="#222222", lw=1.2 if use == "slide" else 0.8,
                    ls=(0, (3, 2)), zorder=3)
            near_right = xc > W * 0.8
            ax.text(xc + (-0.3 if near_right else 0.3) * s_note * pt, top + 0.3 * s_note * pt, f"cut {cut:.2f}",
                    ha="right" if near_right else "left", va="bottom", fontsize=s_note, color="#222222")
    # one arrow under each row; the two ends are named once
    for r in range(nrows):
        y = H - head - r * row_h - cut_h - bar_h - pic_h - num_h - arrow_h * 0.5
        last = min(cols, n - r * cols)
        xa, xb = side + 0.06 * tile, side + last * tile - 0.06 * tile
        left = ax.text(xa, y, "frontal-like", ha="left", va="center", fontsize=s_note, color="#555555") if r == 0 else None
        right = ax.text(xb, y, "side-like", ha="right", va="center", fontsize=s_note, color="#555555") if r == nrows - 1 else None
        a0 = xa + (left.get_window_extent(rend).width / fig.dpi + 0.6 * s_note * pt if left else 0)
        a1 = xb - (right.get_window_extent(rend).width / fig.dpi + 0.6 * s_note * pt if right else 0)
        if a1 - a0 > 0.3:
            ax.annotate("", xy=(a1, y), xytext=(a0, y), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0 if use == "slide" else 0.6))
    fig.savefig(path, dpi=200 if use == "slide" else 400)
    return fig, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth_csv", help="out_full/truth_per_spike.csv from gwhs_eval.py truth")
    ap.add_argument("--rows", default="api_cache/gwhs/rows", help="cached API rows (gwhs_api_pull.py)")
    ap.add_argument("--dataset", default="gwhs")
    ap.add_argument("--n", type=int, default=15, help="number of photos (default 15)")
    ap.add_argument("--cols", type=int, help="photos per row (default: all in one row)")
    ap.add_argument("--include", choices=("clean", "all"), default="clean")
    ap.add_argument("--env", choices=("any", "Lab", "Field"), default="any")
    ap.add_argument("--for", dest="use", choices=("slide", "paper"), default="slide", help="slide: 13.33 in wide, large type; paper: 7.2 in wide")
    ap.add_argument("--cache", default="api_cache/panel_images")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    df = pd.read_csv(a.truth_csv); df["tags"] = df["tags"].fillna("")
    t = df.dropna(subset=["frontality"]); t = t[(t.frontality > 0) & t.view_gt.isin(["frontal", "side"])]
    cut = float(fit_cut(t.frontality.values, (t.view_gt == "side").values))

    if not any(Path(a.cache).glob(f"{a.dataset}_*")): load_key()          # stop early if photos are needed and there is no key
    sel, (lo, hi), n_pool = choose(df, a.n, a.include, a.env)
    rows = row_numbers(a.rows, list(sel.image_id))
    missing = [i for i in sel.image_id if i not in rows]
    if missing: print(f"note: no row number for {len(missing)} chosen images (left out): {missing[:3]}")
    files = fetch(rows, a.dataset, a.cache)
    if not files: sys.exit("no photos could be downloaded, so no panel was drawn. Paste the messages above to get help.")

    name = "task1_view_panel" + ("" if a.env == "any" else f"_{a.env}") + ("" if a.use == "slide" else "_paper")
    fig, n = draw(sel, files, cut, out / f"{name}.png", a.use, a.cols)
    shown = sel[sel.image_id.isin(files)].copy(); shown["api_row"] = shown.image_id.map(rows)
    shown["ratio"] = shown.frontality.round(3)
    shown[["image_id", "api_row", "ratio", "view_gt", "tags"]].to_csv(out / f"{name}.csv", index=False)

    w, h = fig.get_size_inches()
    print(f"\nchosen from {n_pool} spikes ({'fully visible, not low quality, not bent' if a.include == 'clean' else 'all with a ratio'}"
          f"{'' if a.env == 'any' else ', ' + a.env}); ratio range {lo:.2f} to {hi:.2f}; cut {cut:.3f}")
    print(f"photos in the panel: {n} of {a.n}  ->  " + ", ".join(f"{k} {v}" for k, v in shown.view_gt.value_counts().items()))
    print(f"saved: {out / (name + '.png')}  ({w:.2f} x {h:.2f} in), {out / (name + '.csv')}")


if __name__ == "__main__":
    main()
