#!/usr/bin/env python
"""Task 1: score a view classifier with ears of one source photo kept together.

Many pictures in the dataset are ears cut from the same photo, and some ears were
photographed again on later days. If one of them is a training picture and another a
test picture, the test is easier than it should be. This file gives:

  source_photo(image_id)   the photo a picture comes from, read from the picture's name
  make_folds(...)          a number 0..6 for every picture; pictures from one source
                           always get the same number
  rounds(fold)             7 rounds of (train, validation, test); every picture is a
                           test picture exactly once
  score(truth, predicted)  3-class accuracy and macro F1, and for the tagged pictures
                           the side recall, the frontal recall and their average
                           (balanced accuracy)

Run from the repo folder to write the fold numbers for all pictures:
    python examples/task1_grouped_scoring.py
This writes out_task1/grouped_folds.csv (picture names and numbers only).

To see a worked example on Wei's saved features (logistic regression, the pictures dealt
at random and then with sources kept together):
    python examples/task1_grouped_scoring.py --wei ~/work/project-storage/share/view_classifier_api_outputs

In a notebook:
    import sys; sys.path.insert(0, "examples")
    from task1_grouped_scoring import make_folds, rounds, score
    fold = make_folds(image_ids, class_names)            # same order as your features
    for train, validation, test in rounds(fold):         # three True/False arrays
        ...fit on X[train], choose settings on X[validation], predict X[test]...
    print(score(class_names, predicted))
"""
import argparse
import json
import re
import sys
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
FOLDS = 7
CLASSES = ["side_view", "frontal_view", "others"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
DATA = "/home/renku/work/project-storage/GWHS_v1.0/data/"
ENDING = re.compile(r"\.(jpe?g|png|tiff?|bmp|webp)$", re.I)
# tag order as printed in the dataset card (README.md); used only if the files do not carry the names
CARD_TAGS = ["All_spikelets_visible", "Anthers_visible", "Bent_wheat_ears", "Entirely_visible", "Field", "Labo",
             "Partially_hidden", "frontal_view", "good_quality", "healthy", "low_quality", "side_view", "stress"]


def stop(msg):
    print("\nSTOPPED: " + msg)
    sys.exit(1)


# ---------------------------------------------------------------- the grouping rule

def source_photo(image_id, level="series"):
    """The photo a picture comes from, read from the picture's own name.

    level "photo"   the file ending and a trailing _ear_<number> are removed:
                    100.JPG and 100_ear_001.JPG -> 100
                    DQ230105-017-08a_ear_003.png -> DQ230105-017-08a
    level "series"  as "photo", and a trailing _<number>DAI is removed as well, so that
                    170185_Ring_1_2_7DAI.png and 170185_Ring_1_2_14DAI.png stay together
                    (the same name on different days)
    Pictures of the same plot taken as separate photos are NOT joined by this rule.
    """
    s = ENDING.sub("", str(image_id).strip())
    s = ENDING.sub("", re.sub(r"_ear_\d+$", "", s))
    if level == "series":
        s = re.sub(r"_\d+DAI$", "", s)
    elif level != "photo":
        raise ValueError('level must be "photo" or "series"')
    return s


def make_folds(image_ids, classes, level="series", folds=FOLDS, seed=SEED):
    """A number 0..folds-1 for every picture: the round in which it is a test picture.

    Pictures with the same source_photo() always get the same number, and every fold gets
    about the same share of each class. level=None deals the pictures at random instead
    (for comparison only).
    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    classes = np.asarray(classes).astype(str)
    groups = None if level is None else np.array([source_photo(i, level) for i in image_ids])
    cutter = (StratifiedKFold if level is None else StratifiedGroupKFold)(n_splits=folds, shuffle=True, random_state=seed)
    number = np.zeros(len(classes), int)
    for k, (_, test) in enumerate(cutter.split(classes, classes, groups=groups)):
        number[test] = k
    return number


def rounds(fold):
    """Round k: test = fold k, validation = fold k+1, training = the other folds."""
    fold = np.asarray(fold)
    n = int(fold.max()) + 1
    return [(~np.isin(fold, [k, (k + 1) % n]), fold == (k + 1) % n, fold == k) for k in range(n)]


def shared_sources(image_ids, fold, level="series"):
    """How many test pictures have a picture from the same source in their own training set (summed over the rounds)."""
    src = np.array([source_photo(i, level) for i in image_ids])
    return int(sum(np.isin(src[test], src[train]).sum() for train, _, test in rounds(fold)))


# ---------------------------------------------------------------- scoring

def balanced_accuracy(truth_side, said_side):
    """Average of the side recall and the frontal recall. Both inputs are True for side, False for frontal."""
    y, p = np.asarray(truth_side, bool), np.asarray(said_side, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    return float(((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum()) / 2)


def score(truth, predicted, p_side=None):
    """Scores for one set of test pictures.

    truth, predicted   class names: side_view, frontal_view or others
    p_side (optional)  for each picture, chance of side when the only choice is side or
                       frontal, that is prob_side / (prob_side + prob_frontal)

    All three classes: accuracy and macro F1 (as in Wei's notebook).
    Tagged pictures only (truth is side_view or frontal_view): the side recall is the share
    of the side pictures that were called side, the frontal recall the same for frontal,
    and "balanced" is the plain average of the two. A tagged picture called "others" counts
    as a miss here. With p_side, the "two_way" numbers ask only "side or frontal?".
    """
    from sklearn.metrics import accuracy_score, f1_score
    truth, predicted = np.asarray(truth).astype(str), np.asarray(predicted).astype(str)
    tagged = np.isin(truth, ["side_view", "frontal_view"])
    side, front = truth == "side_view", truth == "frontal_view"
    out = {"pictures": int(len(truth)),
           "accuracy_3_classes": round(float(accuracy_score(truth, predicted)), 4),
           "macro_f1_3_classes": round(float(f1_score(truth, predicted, average="macro", labels=sorted(set(truth)))), 4),
           "tagged_pictures": int(tagged.sum()), "side_pictures": int(side.sum()), "frontal_pictures": int(front.sum())}
    if side.any() and front.any():
        rs, rf = float((predicted[side] == "side_view").mean()), float((predicted[front] == "frontal_view").mean())
        out.update(side_recall=round(rs, 4), frontal_recall=round(rf, 4), balanced=round((rs + rf) / 2, 4),
                   tagged_called_others=int((predicted[tagged] == "others").sum()))
        if p_side is not None:
            said = np.asarray(p_side, float) > 0.5
            out.update(side_recall_two_way=round(float(said[side].mean()), 4),
                       frontal_recall_two_way=round(float((~said[front]).mean()), 4),
                       balanced_two_way=round(balanced_accuracy(side[tagged], said[tagged]), 4))
    return out


# ---------------------------------------------------------------- the list of pictures

def tag_names(parquet_file):
    try:
        node = json.loads(parquet_file.schema_arrow.metadata[b"huggingface"])["info"]["features"]["tags"]
        while not (isinstance(node, dict) and "names" in node):
            node = node[0] if isinstance(node, list) else node["feature"]
        names = node["names"]
        return [names[k] for k in sorted(names, key=int)] if isinstance(names, dict) else list(names)
    except Exception:
        return CARD_TAGS


def picture_list(tags_csv, data):
    """One row per picture in dataset order: dataset_index, image_id, class_name (as in Wei's notebook)."""
    def cls(side, front):
        return "conflict" if side and front else "side_view" if side else "frontal_view" if front else "others"

    tags_csv = Path(tags_csv)
    if tags_csv.exists():
        t = pd.read_csv(tags_csv)
        if not {"dataset_index", "image_id", "side_view", "frontal_view"} <= set(t.columns):
            stop(f"{tags_csv} does not have the columns dataset_index, image_id, side_view, frontal_view.")
        t = t.sort_values("dataset_index")
        print(f"Pictures: {len(t):,} read from {tags_csv}.")
        return pd.DataFrame({"dataset_index": t["dataset_index"].to_numpy(), "image_id": t["image_id"].astype(str).to_numpy(),
                             "class_name": [cls(s == 1, f == 1) for s, f in zip(t["side_view"], t["frontal_view"])]})
    d = Path(data).expanduser()
    files = sorted(d.glob("*.parquet")) or sorted(d.glob("data/*.parquet"))
    if not files:
        stop(f"found neither {tags_csv} nor .parquet files in {d}.\n"
             "Run  python examples/task1_photo_tags.py  first, or give the dataset folder with --data.")
    import pyarrow.parquet as pq
    names = tag_names(pq.ParquetFile(files[0]))
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["image_id", "tags"]).to_pydict()
        for iid, tags in zip(t["image_id"], t["tags"]):
            tg = {names[int(v)] if isinstance(v, Integral) else str(v) for v in (tags or []) if v is not None}
            rows.append({"dataset_index": len(rows), "image_id": str(iid), "class_name": cls("side_view" in tg, "frontal_view" in tg)})
    print(f"Pictures: {len(rows):,} read from {len(files)} dataset files in {d}.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- worked example on Wei's saved features

def example(wei, table, out):
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    wei = Path(wei).expanduser()
    caches = [d for d in (wei / "feature_cache").iterdir() if d.is_dir()] if (wei / "feature_cache").is_dir() else []
    if not caches:
        stop(f"no feature_cache folder with saved features inside {wei}.")
    cache = max(caches, key=lambda d: sum(1 for _ in d.glob("*.npy")))
    files = [cache / f"{i:06d}.npy" for i in table["dataset_index"]]
    missing = sum(not f.exists() for f in files)
    if missing:
        stop(f"{cache} has no saved features for {missing:,} of {len(files):,} pictures.")
    if (wei / "image_labels.csv").exists():  # make sure the picture numbers mean the same pictures as here
        his = pd.read_csv(wei / "image_labels.csv").set_index("dataset_index")["class_name"]
        mine = table.set_index("dataset_index")["class_name"].reindex(his.index)
        if (his != mine).any():
            stop("the classes in image_labels.csv do not match the picture order read here, so the features cannot be lined up.")
    X = np.stack([np.load(f).ravel() for f in files]).astype(np.float32)
    y = table["class_name"].to_numpy()
    ids = table["image_id"].to_numpy()
    print(f"\nWorked example: {X.shape[1]} saved numbers per picture, logistic regression, strength chosen on the validation pictures.")

    def fit(train, C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X[train], y[train])

    def one_round(train, validation, test):
        best = None
        for C in C_GRID:
            model = fit(train, C)
            s = f1_score(y[validation], model.predict(X[validation]), average="macro")
            if best is None or s > best[0] + 1e-9:
                best = (s, C, model)
        _, C, model = best
        P, cl = model.predict_proba(X[test]), list(model.classes_)
        s, f = P[:, cl.index("side_view")], P[:, cl.index("frontal_view")]
        return model.predict(X[test]), s / np.maximum(s + f, 1e-12), C

    ways = [("pictures dealt at random", None), ("one photo kept together", "photo"), ("photo and day series kept together", "series")]
    rows = []
    for name, level in ways:
        fold = make_folds(ids, y, level)
        rs = rounds(fold)
        got = Parallel(n_jobs=-1)(delayed(one_round)(*r) for r in rs)
        predicted, p = np.empty(len(y), object), np.zeros(len(y))
        for (_, _, test), (pr, ps, _) in zip(rs, got):
            predicted[test], p[test] = pr, ps
        rows.append({"split": name, **score(y, predicted, p), "strength_chosen": " ".join(str(g[2]) for g in got),
                     "test_pictures_with_their_source_in_training": shared_sources(ids, fold)})
        print(f"  {name} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "grouped_scoring_example.csv", index=False)
    print(f"\n{'split':<36}{'accuracy':>9}{'macro F1':>9}   {'side':>6}{'frontal':>8}{'balanced':>9}   {'test pictures with their source in training'}")
    for r in rows:
        print(f"{r['split']:<36}{r['accuracy_3_classes']:>9.3f}{r['macro_f1_3_classes']:>9.3f}   {r['side_recall_two_way']:>6.3f}"
              f"{r['frontal_recall_two_way']:>8.3f}{r['balanced_two_way']:>9.3f}   {r['test_pictures_with_their_source_in_training']:,}")
    print("accuracy, macro F1: all three classes.  side, frontal, balanced: tagged pictures, asked only 'side or frontal?'.")
    print(f"Wrote {out / 'grouped_scoring_example.csv'}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", default="out_task1/photo_tags.csv", help="table from task1_photo_tags.py (used if it is there)")
    ap.add_argument("--data", default=DATA, help="folder with the dataset's .parquet files (used if --tags is not there)")
    ap.add_argument("--wei", help="Wei's view_classifier_api_outputs folder: also run the worked example on his saved features")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args()
    try:
        import sklearn
    except ImportError:
        stop("the package scikit-learn is missing. Run this line, then run the script again:\n    pip install scikit-learn")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t = picture_list(a.tags, a.data)
    n_conflict = int((t["class_name"] == "conflict").sum())
    if n_conflict:
        print(f"{n_conflict} pictures carry both view tags and are left out (as in Wei's notebook).")
        t = t[t["class_name"] != "conflict"].reset_index(drop=True)
    ids, y = t["image_id"].to_numpy(), t["class_name"].to_numpy()
    t["source_photo"] = [source_photo(i, "photo") for i in ids]
    t["source_series"] = [source_photo(i, "series") for i in ids]
    t["fold"] = make_folds(ids, y, "series")
    t["split_round_0"] = np.where(t["fold"] == 0, "test", np.where(t["fold"] == 1, "validation", "train"))
    t["fold_random"] = make_folds(ids, y, None)

    print(f"\nHow the {len(t):,} pictures group (scikit-learn {sklearn.__version__}, seed {SEED}, {FOLDS} folds):")
    for col, what in (("source_photo", "one photo (file ending and _ear_<number> removed)"),
                      ("source_series", "photo and day series (also _<number>DAI removed)")):
        s = t[col].value_counts()
        print(f"  {what:<52} {len(s):>5,} groups; {int((s > 1).sum()):,} groups hold more than one picture "
              f"({int(s[s > 1].sum()):,} pictures); largest {int(s.max())}")
    print("\nPictures per fold (column 'fold', photo and day series kept together):")
    print(pd.crosstab(t["fold"], t["class_name"]).reindex(columns=[c for c in CLASSES if c in set(y)], fill_value=0)
          .assign(all=lambda d: d.sum(axis=1)).to_string())
    print(f"\nTest pictures with a picture from the same source in their training set, summed over the {FOLDS} rounds:")
    print(f"  dealt at random (column 'fold_random'): {shared_sources(ids, t['fold_random']):,}")
    print(f"  kept together   (column 'fold'):        {shared_sources(ids, t['fold']):,}")
    t.to_csv(out / "grouped_folds.csv", index=False)
    print(f"\nWrote {out / 'grouped_folds.csv'} (picture names and numbers only, no photos and no links).")
    if a.wei:
        example(a.wei, t, out)


if __name__ == "__main__":
    main()
