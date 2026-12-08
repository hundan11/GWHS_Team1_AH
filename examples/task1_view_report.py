"""Task 1 (frontal vs side view) report for GWHS.

Reads the per-spike table that `gwhs_eval.py truth|view` writes (column `frontality` =
median visible area of side-2 spikelets / side-1 spikelets, `view_gt`, `tags`) and reports:

  * the single frontal/side cut, fitted on all tagged spikes (in-sample)
  * the same, cross-validated (stratified 5-fold, repeated 20x)  <- the number to quote
  * accuracy split by Lab/Field and by Entirely_visible/Partially_hidden
  * cross-environment: cut fitted on Lab, tested on Field, and the reverse
  * tagged spikes on the wrong side of the cut (candidate mis-tags, for a human to look at)
  * a proposed frontal-like / side-like label for every untagged (intermediate) spike, with margin
  * one figure: the ratio's distribution per view class, with the cut

Ground truth here is the annotated masks, so this shows the labels are geometrically consistent;
the pipeline test is the same rule on predicted masks (`gwhs_eval.py view --pred-yolo ...`).

Usage (from the repo root, after `gwhs_eval.py truth --coco ... --out out_full`):
  python examples/task1_view_report.py out_full/truth_per_spike.csv --rows api_cache/gwhs/rows --out out_task1
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

# ---------------------------------------------------------------- thresholding
def fit_cut(x, is_side):
    """Cut on log(ratio) maximising balanced accuracy: side if ratio > cut."""
    x = np.asarray(x, float); y = np.asarray(is_side, bool)
    order = np.argsort(x); xs, ys = x[order], y[order]
    n_side, n_front = ys.sum(), (~ys).sum()
    # predicting side for everything above position i: side recall = side above / n_side
    side_below = np.concatenate([[0], np.cumsum(ys)])          # side count at or below index i-1
    front_below = np.concatenate([[0], np.cumsum(~ys)])
    tpr = (n_side - side_below) / max(n_side, 1)               # side correctly above
    tnr = front_below / max(n_front, 1)                        # frontal correctly below
    ba = (tpr + tnr) / 2
    i = int(np.argmax(ba))
    if i == 0: cut = xs[0] - 1e-9
    elif i == len(xs): cut = xs[-1]
    else: cut = float(np.sqrt(xs[i - 1] * xs[i]))              # geometric midpoint between neighbours
    return cut

def score(x, is_side, cut):
    x = np.asarray(x, float); y = np.asarray(is_side, bool); p = x > cut
    tpr = float((p & y).sum() / max(y.sum(), 1)); tnr = float((~p & ~y).sum() / max((~y).sum(), 1))
    return {"balanced_acc": (tpr + tnr) / 2, "side_recall": tpr, "frontal_recall": tnr,
            "accuracy": float((p == y).mean()), "n_side": int(y.sum()), "n_frontal": int((~y).sum())}

def cv_cut(x, is_side, k=5, repeats=20, seed=0):
    x = np.asarray(x, float); y = np.asarray(is_side, bool); rng = np.random.default_rng(seed)
    bas, cuts = [], []
    for _ in range(repeats):
        fold = np.empty(len(y), int)
        for cls in (True, False):                              # stratified folds
            idx = np.flatnonzero(y == cls); rng.shuffle(idx); fold[idx] = np.arange(len(idx)) % k
        for f in range(k):
            tr, te = fold != f, fold == f
            c = fit_cut(x[tr], y[tr]); cuts.append(c); bas.append(score(x[te], y[te], c)["balanced_acc"])
    bas = np.array(bas)
    return {"balanced_acc_mean": float(bas.mean()), "balanced_acc_sd": float(bas.std(ddof=1)),
            "cut_median": float(np.median(cuts)), "cut_range": [float(min(cuts)), float(max(cuts))],
            "folds": k, "repeats": repeats}

# ---------------------------------------------------------------- figure (plain matplotlib)
COL = {"frontal": "#1f6fb4", "side": "#e07b22", "untagged": "#8a8a8a"}

def make_figure(df, cut, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
                         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
    groups = [("frontal", "frontal view"), ("side", "side view"), ("intermediate", "no view tag (intermediate)")]
    lo, hi = 0.05, 5.0
    bins = np.geomspace(lo, hi, 41)
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.4), sharex=True, gridspec_kw={"hspace": 0.35})
    for ax, (key, label) in zip(axes, groups):
        v = df.loc[df.view_gt == key, "frontality"].dropna().clip(lo * 1.0001, hi * 0.9999)
        c = COL["untagged" if key == "intermediate" else key]
        ax.hist(v, bins=bins, color=c, alpha=0.9 if key != "intermediate" else 0.7, linewidth=0)
        ax.axvline(cut, ymax=0.8, color="#222222", lw=0.8, ls=(0, (3, 2)))
        ax.set_xscale("log")
        counts, _ = np.histogram(v, bins=bins)
        ax.set_ylim(0, max(counts.max(), 1) * 1.55)          # headroom so the label clears the bars
        ax.text(0.015, 0.97, f"{label}, n = {len(v)}", transform=ax.transAxes, ha="left", va="top", color=c, fontsize=8)
    axes[0].text(cut * 1.08, axes[0].get_ylim()[1] * 0.45, f"cut {cut:.2f}", fontsize=7, color="#222222", ha="left", va="center")
    ticks = [0.1, 0.3, 1, 3]
    axes[-1].xaxis.set_major_locator(FixedLocator(ticks)); axes[-1].xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    axes[-1].xaxis.set_minor_locator(NullLocator())
    axes[-1].set_xlim(lo, hi)
    axes[-1].set_xlabel("side-2 / side-1 visible spikelet area (median)")
    axes[1].set_ylabel("spikes")
    axes[0].set_title("Area ratio separates frontal from side views", pad=4)
    fig.savefig(path)
    return fig

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth_csv"); ap.add_argument("--rows", help="api_cache/gwhs/rows, to add image URLs")
    ap.add_argument("--out", default="out_task1"); ap.add_argument("--flag-ratio", type=float, default=1.25)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    df = pd.read_csv(a.truth_csv); df["tags"] = df["tags"].fillna("")
    n_nan = int(df.frontality.isna().sum()); df = df.dropna(subset=["frontality"])
    df = df[df.frontality > 0]
    tagged = df[df.view_gt.isin(["frontal", "side"])]
    x, y = tagged.frontality.values, (tagged.view_gt == "side").values

    cut = fit_cut(x, y)
    rep = {"n_spikes": int(len(df) + n_nan), "n_no_ratio(missing a side)": n_nan,
           "n_tagged": int(len(tagged)), "n_untagged": int((df.view_gt == "intermediate").sum()),
           "in_sample": {"cut": cut, **score(x, y, cut)},
           "cross_validated": cv_cut(x, y),
           "median_ratio": df.groupby("view_gt").frontality.median().round(3).to_dict()}

    # strata, at the in-sample cut
    strata = {}
    for name, tag in (("Lab", "Labo"), ("Field", "Field"), ("Entirely_visible", "Entirely_visible"),
                      ("Partially_hidden", "Partially_hidden"), ("healthy", "healthy"), ("stress", "stress")):
        s = tagged[tagged.tags.str.contains(tag, regex=False)]
        if len(s) >= 10: strata[name] = score(s.frontality, s.view_gt == "side", cut)
    rep["by_stratum_at_cut"] = strata

    # cross-environment
    lab = tagged[tagged.tags.str.contains("Labo", regex=False)]; fld = tagged[tagged.tags.str.contains("Field", regex=False)]
    if len(lab) >= 10 and len(fld) >= 10:
        c_lab = fit_cut(lab.frontality, lab.view_gt == "side"); c_fld = fit_cut(fld.frontality, fld.view_gt == "side")
        rep["cross_environment"] = {
            "fit_Lab_test_Field": {"cut": c_lab, **score(fld.frontality, fld.view_gt == "side", c_lab)},
            "fit_Field_test_Lab": {"cut": c_fld, **score(lab.frontality, lab.view_gt == "side", c_fld)}}

    # untagged spikes: proposal + margin (log distance from the cut)
    inter = df[df.view_gt == "intermediate"].copy()
    inter["proposed_view"] = np.where(inter.frontality > cut, "side-like", "frontal-like")
    inter["margin_log"] = np.log(inter.frontality / cut).round(3)
    inter["ratio_above_flag"] = inter.frontality > a.flag_ratio
    rep["untagged"] = {"frontal_like": int((inter.proposed_view == "frontal-like").sum()),
                       "side_like": int((inter.proposed_view == "side-like").sum()),
                       "clear(|margin|>log2)": int((inter.margin_log.abs() > np.log(2)).sum()),
                       f"ratio_above_{a.flag_ratio}(side 2 larger than side 1)": int(inter.ratio_above_flag.sum())}

    # candidate mis-tags among tagged spikes
    wrong = tagged[(tagged.frontality > cut) != (tagged.view_gt == "side")].copy()
    wrong["margin_log"] = np.log(wrong.frontality / cut).round(3)
    wrong = wrong.reindex(wrong.margin_log.abs().sort_values(ascending=False).index)
    rep["n_candidate_mistags"] = int(len(wrong))

    # optional: image URLs and row ids from the API cache
    if a.rows and Path(a.rows).exists():
        meta = {}
        for p in Path(a.rows).glob("*.json"):
            j = json.loads(p.read_text()); meta[j.get("image_id")] = (j.get("row"), j.get("image_url"))
        for t in (wrong, inter):
            t["api_row"] = t.image_id.map(lambda i: meta.get(i, (None, None))[0])
            t["image_url"] = t.image_id.map(lambda i: meta.get(i, (None, None))[1])

    keep = [c for c in ["image_id", "api_row", "view_gt", "frontality", "margin_log", "side1_total", "side2_total", "tags", "image_url"] if c in wrong]
    wrong[keep].to_csv(out / "task1_candidate_mistags.csv", index=False)
    keep_i = [c for c in ["image_id", "api_row", "proposed_view", "frontality", "margin_log", "ratio_above_flag", "side1_total", "side2_total", "tags", "image_url"] if c in inter]
    inter.sort_values("margin_log")[keep_i].to_csv(out / "task1_untagged_proposed.csv", index=False)
    json.dump(rep, open(out / "task1_summary.json", "w"), indent=1)
    make_figure(df, cut, out / "task1_frontality.png")

    cv = rep["cross_validated"]; ins = rep["in_sample"]
    print(f"tagged spikes: {rep['n_tagged']} (frontal {ins['n_frontal']}, side {ins['n_side']}); untagged: {rep['n_untagged']}; no ratio: {n_nan}")
    print(f"cut (in-sample): {cut:.3f} -> balanced acc {ins['balanced_acc']:.3f} (side {ins['side_recall']:.3f}, frontal {ins['frontal_recall']:.3f})")
    print(f"cross-validated balanced acc: {cv['balanced_acc_mean']:.3f} +/- {cv['balanced_acc_sd']:.3f}; cut range {cv['cut_range'][0]:.3f}-{cv['cut_range'][1]:.3f}")
    for k, v in strata.items(): print(f"  {k:<17} n={v['n_side'] + v['n_frontal']:>5}  balanced acc {v['balanced_acc']:.3f}")
    if "cross_environment" in rep:
        for k, v in rep["cross_environment"].items(): print(f"  {k:<19} cut {v['cut']:.3f}  balanced acc {v['balanced_acc']:.3f}")
    print("untagged:", rep["untagged"])
    print(f"candidate mis-tags: {len(wrong)} -> {out/'task1_candidate_mistags.csv'}")
    print(f"figure: {out/'task1_frontality.png'}; summary: {out/'task1_summary.json'}")

if __name__ == "__main__":
    main()
