#!/usr/bin/env python
"""Task 1: a view score for every ear, read from the spikelet masks.

In a side view both rows of spikelets show about the same area. In a frontal view one row
faces the camera and the other is mostly hidden behind it. The score is

    view score = typical visible area of a spikelet in the smaller-looking row
                 divided by the same for the bigger-looking row

It runs from near 0 (one row hidden: frontal) to 1 (both rows look equal: side), and it
does not matter which row was annotated as side 1 and which as side 2.

For every picture the script writes
  zone           frontal (score below --low), in between, or side (score at or above --high)
  rows           "one behind the other" or "side by side" (where side 1 sits, from step 11)
  proposed_tag   frontal_view or side_view: the zone, and inside the in-between zone the
                 arrangement of the rows
  tag_check      how the human view tag compares with that proposal
and the number of annotated spikelets in each row, because the row turned away from the
camera loses spikelets as the view becomes frontal.

Needs out_task1/flip_swap_per_image.csv (made by examples/task1_flip_check.py) and
examples/task1_grouped_scoring.py next to this script. No photos and no API key are used.

Run from the repo folder:
    python examples/task1_view_score.py
To also test what Wei's saved image features know about the score:
    python examples/task1_view_score.py --wei ~/work/project-storage/share/view_classifier_api_outputs
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOW, HIGH = 0.40, 0.75
ZONES = ["frontal", "in between", "side"]
GROUPS = ["frontal", "side", "untagged"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
A_GRID = [1, 10, 100, 1000, 10000, 100000]
NEEDED = ["image_id", "api_row", "view_tag", "ratio", "position", "n_side1", "n_side2"]


def stop(msg):
    print("\nSTOPPED: " + msg)
    sys.exit(1)


sys.path.insert(0, str(Path(__file__).resolve().parent))  # the other Task 1 scripts sit next to this one
try:
    from task1_grouped_scoring import balanced_accuracy, make_folds, rounds, source_photo
except ImportError:
    stop("examples/task1_grouped_scoring.py is needed next to this script (it holds the source-photo rule and the folds).")


# ---------------------------------------------------------------- the score table

def score_table(flip, low=LOW, high=HIGH):
    """One row per picture: view score, zone, arrangement of the rows, proposed tag and tag check."""
    missing = [c for c in NEEDED if c not in flip.columns]
    if missing:
        stop(f"the flip table has no column {missing}. Make it again with examples/task1_flip_check.py.")
    r = pd.to_numeric(flip["ratio"], errors="coerce").to_numpy(float)
    ok = np.isfinite(r) & (r > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.round(np.where(ok, np.minimum(r, 1 / r), np.nan), 4)  # zones use the rounded score that is written out
    t = pd.DataFrame({"dataset_index": flip["api_row"].to_numpy(), "image_id": flip["image_id"].astype(str).to_numpy(),
                      "view_tag": flip["view_tag"].astype(str).to_numpy()})
    t["view_score"] = score
    t["area_ratio_side2_over_side1"] = np.where(ok, r, np.nan)
    t["bigger_row"] = np.where(~ok, "", np.where(r <= 1, "side 1", "side 2"))
    t["zone"] = np.where(~ok, "no score", np.where(score < low, "frontal", np.where(score >= high, "side", "in between")))
    pos = flip["position"].astype(str).to_numpy()
    t["rows"] = np.where(pos == "middle", "one behind the other", np.where(np.isin(pos, ["right", "left"]), "side by side", ""))
    in_between_tag = np.where(t["rows"] == "one behind the other", "frontal_view", "side_view")
    t["proposed_tag"] = np.where(~ok, "", np.where(t["zone"] == "frontal", "frontal_view", np.where(t["zone"] == "side", "side_view", in_between_tag)))
    tagged = t["view_tag"].isin(["side_view", "frontal_view"]).to_numpy()
    same = (t["view_tag"] == t["proposed_tag"]).to_numpy()
    t["tag_check"] = np.where(~tagged, "no tag", np.where(~ok, "no score", np.where(same, "same", np.where(
        t["zone"] == "in between", "different, in between", "different, clear"))))
    n1, n2 = pd.to_numeric(flip["n_side1"], errors="coerce").to_numpy(float), pd.to_numeric(flip["n_side2"], errors="coerce").to_numpy(float)
    t["spikelets_bigger_row"] = np.where(~ok, np.nan, np.where(r <= 1, n1, n2))
    t["spikelets_smaller_row"] = np.where(~ok, np.nan, np.where(r <= 1, n2, n1))
    t["row_difference"] = t["spikelets_bigger_row"] - t["spikelets_smaller_row"]
    for col in ("env", "visibility"):
        t[col] = flip[col].astype(str).to_numpy() if col in flip.columns else ""
    t["source_photo"] = [source_photo(i, "photo") for i in t["image_id"]]
    t["source_series"] = [source_photo(i, "series") for i in t["image_id"]]
    t["tag_group"] = np.where(t["view_tag"] == "side_view", "side", np.where(t["view_tag"] == "frontal_view", "frontal", "untagged"))
    return t.sort_values("dataset_index").reset_index(drop=True)


def add_unscored(t, tags_csv):
    """Pictures that are in the tag table but not in the flip table (too few spikelet masks for a score)."""
    p = Path(tags_csv)
    if not p.exists():
        return t, 0
    g = pd.read_csv(p)
    if not {"dataset_index", "image_id", "side_view", "frontal_view"} <= set(g.columns):
        return t, 0
    g = g[~g["dataset_index"].isin(t["dataset_index"])]
    if g.empty:
        return t, 0
    add = pd.DataFrame({"dataset_index": g["dataset_index"].to_numpy(), "image_id": g["image_id"].astype(str).to_numpy(),
                        "view_tag": np.where(g["side_view"] == 1, "side_view", np.where(g["frontal_view"] == 1, "frontal_view", "no view tag"))})
    add["zone"], add["tag_check"] = "no score", np.where(add["view_tag"] == "no view tag", "no tag", "no score")
    add["source_photo"] = [source_photo(i, "photo") for i in add["image_id"]]
    add["source_series"] = [source_photo(i, "series") for i in add["image_id"]]
    add["tag_group"] = np.where(add["view_tag"] == "side_view", "side", np.where(add["view_tag"] == "frontal_view", "frontal", "untagged"))
    for col in ("bigger_row", "rows", "proposed_tag", "env", "visibility"):
        add[col] = ""
    return pd.concat([t, add], ignore_index=True).sort_values("dataset_index").reset_index(drop=True), len(add)


# ---------------------------------------------------------------- the numbers

def summarise(t, low, high):
    s = t[t["zone"] != "no score"]
    S = {"pictures": int(len(t)), "pictures_with_score": int(len(s)), "low": low, "high": high}
    zt = pd.crosstab(s["zone"], s["tag_group"]).reindex(index=ZONES, columns=GROUPS, fill_value=0)
    S["zone_by_tag"] = {z: {g: int(zt.loc[z, g]) for g in GROUPS} for z in ZONES}
    S["untagged_share_by_zone"] = {z: round(float(zt.loc[z, "untagged"] / max(zt.loc[z].sum(), 1)), 4) for z in ZONES}
    tagged, untagged = s[s["tag_group"] != "untagged"], s[s["tag_group"] == "untagged"]
    S["tagged"], S["untagged"] = int(len(tagged)), int(len(untagged))
    S["tagged_in_between"], S["untagged_in_between"] = int((tagged["zone"] == "in between").sum()), int((untagged["zone"] == "in between").sum())
    S["tag_check"] = {k: int(v) for k, v in tagged["tag_check"].value_counts().items()}
    S["proposed_tag_agreement"] = round(float((tagged["tag_check"] == "same").mean()), 4) if len(tagged) else None
    is_side, said_side = (tagged["tag_group"] == "side").to_numpy(), (tagged["proposed_tag"] == "side_view").to_numpy()
    if is_side.any() and (~is_side).any():
        S["proposed_tag_side_recall"] = round(float(said_side[is_side].mean()), 4)
        S["proposed_tag_frontal_recall"] = round(float((~said_side[~is_side]).mean()), 4)
        S["proposed_tag_balanced"] = round(balanced_accuracy(is_side, said_side), 4)
    mid = s[s["zone"] == "in between"]
    rt = pd.crosstab(mid["rows"], mid["tag_group"]).reindex(index=["one behind the other", "side by side"], columns=GROUPS, fill_value=0)
    S["in_between_rows_by_tag"] = {r: {g: int(rt.loc[r, g]) for g in GROUPS} for r in rt.index}
    S["proposed_for_untagged"] = {p: {z: int(((untagged["proposed_tag"] == p) & (untagged["zone"] == z)).sum()) for z in ZONES}
                                  for p in ("frontal_view", "side_view")}
    S["in_between_share_by_env"] = {e: round(float((d["zone"] == "in between").mean()), 4) for e, d in s.groupby("env") if e and e != "nan"}
    g = s.groupby("zone")
    S["spikelets_by_zone"] = {z: {"ears": int(len(d)), "bigger_row_mean": round(float(d["spikelets_bigger_row"].mean()), 2),
                                  "smaller_row_mean": round(float(d["spikelets_smaller_row"].mean()), 2),
                                  "row_difference_mean": round(float(d["row_difference"].mean()), 2),
                                  "share_difference_2_or_more": round(float((d["row_difference"] >= 2).mean()), 4)}
                              for z, d in ((z, g.get_group(z)) for z in ZONES if z in g.groups)}
    return S


def report(S):
    zt, low, high = S["zone_by_tag"], S["low"], S["high"]
    print(f"\nZones of the view score (frontal below {low:.2f}, side at {high:.2f} or above) against the human view tag:")
    print(f"  {'zone':<12}{'pictures':>9}   {'tagged frontal':>15}{'tagged side':>12}{'no view tag':>12}   {'share with no tag':>18}")
    for z in ZONES:
        n = sum(zt[z].values())
        print(f"  {z:<12}{n:>9,}   {zt[z]['frontal']:>15,}{zt[z]['side']:>12,}{zt[z]['untagged']:>12,}   {S['untagged_share_by_zone'][z]:>18.0%}")
    if S["tagged"] and S["untagged"]:
        print(f"  In between: {S['tagged_in_between']:,} of {S['tagged']:,} tagged pictures ({S['tagged_in_between'] / S['tagged']:.1%}) "
              f"and {S['untagged_in_between']:,} of {S['untagged']:,} untagged ones ({S['untagged_in_between'] / S['untagged']:.1%}).")
    rb = S["in_between_rows_by_tag"]
    print("\nInside the in-between zone, the human tag follows the arrangement of the rows:")
    for r in rb:
        print(f"  {r:<22} tagged frontal {rb[r]['frontal']:>4,}   tagged side {rb[r]['side']:>4,}   no view tag {rb[r]['untagged']:>4,}")
    tc = S["tag_check"]
    if S["tagged"]:
        print(f"\nHuman tag against the proposed tag ({S['tagged']:,} tagged pictures with a score): same {tc.get('same', 0):,} "
              f"({S['proposed_tag_agreement']:.1%}); different in a clear zone {tc.get('different, clear', 0):,}; "
              f"different in the in-between zone {tc.get('different, in between', 0):,}.")
        if "proposed_tag_balanced" in S:
            print(f"  As side or frontal: side recall {S['proposed_tag_side_recall']:.3f}, frontal recall {S['proposed_tag_frontal_recall']:.3f}, "
                  f"balanced {S['proposed_tag_balanced']:.3f} (the edges were set on these same pictures, so this describes them, it is not a test).")
    if S["untagged"]:
        pu = S["proposed_for_untagged"]
        print(f"Proposed tags for the {S['untagged']:,} pictures with no view tag: "
              + "; ".join(f"{p} {sum(pu[p].values()):,} ({pu[p]['in between']:,} of them in between)" for p in pu) + ".")
    if S["in_between_share_by_env"]:
        print("Share of pictures in between: " + ", ".join(f"{e} {v:.0%}" for e, v in S["in_between_share_by_env"].items()) + ".")
    print("\nAnnotated spikelets per ear in the two rows (bigger-looking row, smaller-looking row):")
    print(f"  {'zone':<12}{'ears':>7}{'bigger row':>12}{'smaller row':>13}{'difference':>12}   {'ears with a difference of 2 or more':>36}")
    for z, d in S["spikelets_by_zone"].items():
        print(f"  {z:<12}{d['ears']:>7,}{d['bigger_row_mean']:>12.2f}{d['smaller_row_mean']:>13.2f}{d['row_difference_mean']:>12.2f}   {d['share_difference_2_or_more']:>36.0%}")
    print("  The two rows of an ear hold the same number of spikelets, give or take one. A difference therefore means")
    print("  spikelets of the row turned away from the camera could not be annotated.")


# ---------------------------------------------------------------- the figure

def draw(t, low, high, path):
    """Two panels on one score axis: pictures with a view tag (frontal, side) and pictures with none."""
    import matplotlib.pyplot as plt
    style = {"font.size": 24, "axes.titlesize": 24, "axes.labelsize": 24, "legend.fontsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18,
             "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
             "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"}
    col = {"frontal": "#E8B25A", "side": "#7FAEDB", "untagged": "#6A2C91", "band": "#DDDDDD", "note": "#555555"}
    s = t[t["zone"] != "no score"]
    v = {g: s.loc[s["tag_group"] == g, "view_score"].to_numpy(float) for g in GROUPS}
    n_tag, n_un = len(v["frontal"]) + len(v["side"]), len(v["untagged"])
    mid = lambda a: int(((a >= low) & (a < high)).sum())
    in_tag, in_un = mid(v["frontal"]) + mid(v["side"]), mid(v["untagged"])
    bins = np.linspace(0, 1, 21)
    with plt.rc_context(style):
        fig, (a, b) = plt.subplots(2, 1, figsize=(13.33, 7.5), sharex=True, gridspec_kw={"hspace": 0.42})
        for ax in (a, b):
            ax.axvspan(low, high, color=col["band"], lw=0, zorder=0)
            ax.set_ylabel("Ears")
            ax.set_xlim(0, 1)
        counts, _, _ = a.hist([v["frontal"], v["side"]], bins=bins, stacked=True, color=[col["frontal"], col["side"]], edgecolor="white", linewidth=0.8, zorder=2,
                              label=[f"tagged frontal ({len(v['frontal']):,})", f"tagged side ({len(v['side']):,})"])
        top = max(float(np.max(counts[-1])), 1.0) if n_tag else 1.0
        a.set_ylim(0, top * 1.12)
        a.set_title(f"Ears with a view tag: {in_tag:,} of {n_tag:,} lie in between ({in_tag / max(n_tag, 1):.0%})")
        a.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=1.0, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.3)
        a.text((low + high) / 2, top * 0.86, "in between", color=col["note"], ha="center", va="bottom", fontsize=20)
        cu, _, _ = b.hist(v["untagged"], bins=bins, color=col["untagged"], edgecolor="white", linewidth=0.8, zorder=2)
        b.set_ylim(0, max(float(np.max(cu)) if n_un else 1.0, 1.0) * 1.12)
        b.set_title(f"Ears with no view tag: {in_un:,} of {n_un:,} lie in between ({in_un / max(n_un, 1):.0%})")
        b.set_xlabel("View score  (0 = one spikelet row hidden, 1 = both rows look equal)")
        b.set_xticks(np.arange(0, 1.01, 0.2))
        b.tick_params(axis="x", pad=10)
        fig.align_ylabels([a, b])
        fig.savefig(path)
    return fig


# ---------------------------------------------------------------- what the image features know about the score

def boot_difference(y, p, q, rounds_=2000):
    """95% bootstrap interval of balanced accuracy of p minus that of q, on the same pictures."""
    y, p, q = np.asarray(y, bool), np.asarray(p, bool), np.asarray(q, bool)
    idx = np.random.default_rng(0).integers(0, len(y), (rounds_, len(y)))
    Y = y[idx]

    def b(P):
        with np.errstate(invalid="ignore", divide="ignore"):
            return ((P & Y).sum(1) / Y.sum(1) + (~P & ~Y).sum(1) / (~Y).sum(1)) / 2

    lo, hi = np.nanpercentile(b(p[idx]) - b(q[idx]), [2.5, 97.5])
    return float(lo), float(hi)


def image_test(wei, t, low, high, out):
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    wei = Path(wei).expanduser()
    caches = [d for d in (wei / "feature_cache").iterdir() if d.is_dir()] if (wei / "feature_cache").is_dir() else []
    if not caches:
        stop(f"no feature_cache folder with saved features inside {wei}.")
    cache = max(caches, key=lambda d: sum(1 for _ in d.glob("*.npy")))
    # folds are made on every picture in the table, so that they equal those of task1_grouped_scoring.py when photo_tags.csv is there
    fold_all = make_folds(t["image_id"].to_numpy(), np.where(t["tag_group"] == "untagged", "others", t["view_tag"]))
    scored = (t["zone"] != "no score").to_numpy()
    u, fold = t[scored].reset_index(drop=True), fold_all[scored]
    files = [cache / f"{int(i):06d}.npy" for i in u["dataset_index"]]
    missing = sum(not f.exists() for f in files)
    if missing:
        stop(f"{cache} has no saved features for {missing:,} of {len(files):,} pictures.")
    if (wei / "image_labels.csv").exists():  # make sure the picture numbers mean the same pictures as here
        his = pd.read_csv(wei / "image_labels.csv").set_index("dataset_index")["class_name"]
        mine = u.set_index("dataset_index")["view_tag"].where(lambda c: c.isin(["side_view", "frontal_view"]), "others").reindex(his.index).dropna()
        if (his.reindex(mine.index) != mine).any():
            stop("the classes in image_labels.csv do not match the pictures of the flip table, so the features cannot be lined up.")
    X = np.stack([np.load(f).ravel() for f in files]).astype(np.float32)
    score = u["view_score"].to_numpy(float)
    tagged = (u["tag_group"] != "untagged").to_numpy()
    tag_side = (u["tag_group"] == "side").to_numpy()
    clear = u["zone"].isin(["frontal", "side"]).to_numpy()
    zone_side = (u["zone"] == "side").to_numpy()
    between = (u["zone"] == "in between").to_numpy()
    rs = rounds(fold)
    print(f"\nImage features: {X.shape[1]} saved numbers per picture, {len(u):,} pictures with a score, 7 rounds with sources kept together.")

    def classifier(train, validation, test, use, target):
        best = None
        for C in C_GRID:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[train & use], target[train & use])
            sc = balanced_accuracy(target[validation & use], m.predict_proba(X[validation & use])[:, 1] > 0.5)
            if best is None or sc > best[0] + 1e-9:
                best = (sc, m)
        return best[1].predict_proba(X[test])[:, 1]

    def regression(train, validation, test):
        best = None
        for A in A_GRID:
            m = make_pipeline(StandardScaler(), Ridge(alpha=A)).fit(X[train], score[train])
            sc = -float(np.mean((m.predict(X[validation]) - score[validation]) ** 2))
            if best is None or sc > best[0] + 1e-12:
                best = (sc, m)
        return best[1].predict(X[test])

    ways = [("human view tags", lambda r: classifier(*r, tagged, tag_side), 0.5, int(tagged.sum())),
            ("mask zones (no human tags)", lambda r: classifier(*r, clear, zone_side), 0.5, int(clear.sum())),
            ("the view score itself", lambda r: regression(*r), (low + high) / 2, len(u))]
    rows, said, raw = [], {}, {}
    for name, fn, cut, n_use in ways:
        got = Parallel(n_jobs=-1)(delayed(fn)(r) for r in rs)
        p = np.zeros(len(u))
        for (_, _, test), g in zip(rs, got):
            p[test] = g
        raw[name], said[name] = p, p > cut
        s_ = said[name]
        rows.append({"trained_on": name, "pictures_used_for_training_and_validation": n_use,
                     "tagged_side_recall": round(float(s_[tagged & tag_side].mean()), 4), "tagged_frontal_recall": round(float((~s_[tagged & ~tag_side]).mean()), 4),
                     "tagged_balanced": round(balanced_accuracy(tag_side[tagged], s_[tagged]), 4),
                     "mask_zone_balanced": round(balanced_accuracy(zone_side[clear], s_[clear]), 4),
                     "rank_agreement_with_score_all": round(float(spearmanr(p, score).statistic), 3),
                     "rank_agreement_with_score_in_between": round(float(spearmanr(p[between], score[between]).statistic), 3)})
        print(f"  trained on {name}: done", flush=True)
    base = "human view tags"
    for r in rows:
        if r["trained_on"] != base:
            lo, hi = boot_difference(tag_side[tagged], said[r["trained_on"]][tagged], said[base][tagged])
            r["tagged_balanced_minus_tag_trained"] = round(r["tagged_balanced"] - rows[0]["tagged_balanced"], 4)
            r["difference_low"], r["difference_high"] = round(lo, 4), round(hi, 4)
    reg = raw["the view score itself"]
    extra = {"regression_pearson": round(float(np.corrcoef(reg, score)[0, 1]), 3),
             "regression_r2": round(float(1 - np.sum((reg - score) ** 2) / np.sum((score - score.mean()) ** 2)), 3),
             "regression_mean_abs_error": round(float(np.mean(np.abs(reg - score))), 3)}
    pd.DataFrame(rows).to_csv(out / "view_score_image_features.csv", index=False)
    print(f"\n  {'trained on':<28}{'labels':>9}   {'side':>6}{'frontal':>8}{'balanced':>9}   {'vs mask zone':>13}   {'follows the score: all, in between':>35}")
    for r in rows:
        print(f"  {r['trained_on']:<28}{r['pictures_used_for_training_and_validation']:>9,}   {r['tagged_side_recall']:>6.3f}{r['tagged_frontal_recall']:>8.3f}"
              f"{r['tagged_balanced']:>9.3f}   {r['mask_zone_balanced']:>13.3f}   {r['rank_agreement_with_score_all']:>24.2f}{r['rank_agreement_with_score_in_between']:>11.2f}")
    for r in rows[1:]:
        d = r["tagged_balanced_minus_tag_trained"]
        print(f"  {r['trained_on']} minus human view tags, on the tagged pictures: {'0.000' if abs(d) < 0.0005 else f'{d:+.3f}'} "
              f"(95% interval {r['difference_low']:+.3f} to {r['difference_high']:+.3f})")
    print(f"  The score predicted from the image against the score from the masks: correlation {extra['regression_pearson']:.2f}, "
          f"R2 {extra['regression_r2']:.2f}, typical error {extra['regression_mean_abs_error']:.2f}.")
    print("  labels: pictures that carry a training label of that kind (each round trains on five sevenths of them).")
    print("  side, frontal, balanced: held-out answers against the human tag (tagged pictures). vs mask zone: against the zone, clear zones only.")
    print("  follows the score: rank correlation between the model's output and the view score (1 = same order, 0 = none).")
    print(f"Wrote {out / 'view_score_image_features.csv'}")
    return {"image_features": rows, **extra}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flip", default="out_task1/flip_swap_per_image.csv", help="table from task1_flip_check.py")
    ap.add_argument("--tags", default="out_task1/photo_tags.csv", help="table from task1_photo_tags.py (optional: adds the pictures that have no score)")
    ap.add_argument("--low", type=float, default=LOW, help=f"below this score the zone is frontal (default {LOW})")
    ap.add_argument("--high", type=float, default=HIGH, help=f"at or above this score the zone is side (default {HIGH})")
    ap.add_argument("--wei", help="Wei's view_classifier_api_outputs folder: also test the saved image features")
    ap.add_argument("--no-figure", action="store_true", help="skip the figure")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args()
    if not 0 < a.low < a.high <= 1:
        stop("--low and --high must satisfy 0 < low < high <= 1.")
    flip_path = Path(a.flip)
    if not flip_path.exists():
        stop(f"{flip_path} not found. Make it with:\n    python examples/task1_flip_check.py --coco api_cache/gwhs.coco.json --out out_task1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t = score_table(pd.read_csv(flip_path), a.low, a.high)
    t, added = add_unscored(t, a.tags)
    print(f"Pictures: {len(t):,}; with a view score: {int((t['zone'] != 'no score').sum()):,}"
          + (f" ({added} more come from {a.tags} and have too few spikelet masks for a score)." if added else "."))
    S = summarise(t, a.low, a.high)
    report(S)

    cols = ["dataset_index", "image_id", "view_tag", "view_score", "zone", "rows", "proposed_tag", "tag_check", "area_ratio_side2_over_side1",
            "bigger_row", "spikelets_bigger_row", "spikelets_smaller_row", "row_difference", "env", "visibility", "source_photo", "source_series"]
    t[cols].to_csv(out / "view_score_all_photos.csv", index=False)
    check = t[t["tag_check"].str.startswith("different")].copy()
    check["distance_from_edge"] = np.minimum((check["view_score"] - a.low).abs(), (check["view_score"] - a.high).abs())
    check = check.sort_values(["tag_check", "distance_from_edge"], ascending=[True, False])
    check[["dataset_index", "image_id", "view_tag", "proposed_tag", "tag_check", "view_score", "zone", "rows", "env"]].to_csv(out / "view_score_tag_check.csv", index=False)
    clear_rows = check.loc[check["tag_check"] == "different, clear", "dataset_index"].tolist()
    if clear_rows:
        print(f"\nTo look at the {len(clear_rows)} pictures whose tag differs in a clear zone (needs the API key):")
        print("    python examples/task1_view_tag_check_sheet.py --rows " + " ".join(str(int(r)) for r in clear_rows))
    wrote = ["view_score_all_photos.csv", "view_score_tag_check.csv"]
    if not a.no_figure:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("\nThe package matplotlib is missing, so the figure is skipped (pip install matplotlib).")
        else:
            plt.close(draw(t, a.low, a.high, out / "view_score_distribution.png"))
            wrote.append("view_score_distribution.png")
    if a.wei:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            stop("the package scikit-learn is missing. Run this line, then run the script again:\n    pip install scikit-learn")
        S.update(image_test(a.wei, t, a.low, a.high, out))
    json.dump(S, open(out / "view_score_summary.json", "w"), indent=1)
    wrote.append("view_score_summary.json")
    print(f"\nWrote in {out}/: " + ", ".join(wrote) + " (picture names and numbers only, no photos and no links).")


if __name__ == "__main__":
    main()
