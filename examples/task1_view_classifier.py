#!/usr/bin/env python
"""Task 1: does a different way of labelling the training photos help the view classifier?

Wei's classifier sorts photos into three classes: side view, frontal view and "others"
(photos with no view tag). This script keeps his split and his kind of model (features
from a pretrained network, then logistic regression) and changes only the labels:

  3 classes (as now)              side / frontal / others
  2 classes, tagged only          only photos with a view tag are used for training
  2 classes, + untagged (ratio)   untagged photos get a side or frontal label from the
                                  annotations (area ratio of neighbouring spikelets,
                                  see task1_flip_check.py)
  2 classes, + untagged (clear)   as above, but an untagged photo is used only where the
                                  area ratio and the spikelet positions agree

Every version is then asked the same question on the same test photos: side or frontal?
  tagged test photos     scored against the human tag
  untagged test photos   compared with the label from the annotations (not a human check)

Photos and tags are read from the dataset files in project-storage (the Parquet files).
Features: Wei's saved DINOv3 features are used if his output folder is found (--wei, or
project-storage/share/view_classifier_api_outputs). Otherwise the script makes its own
features from the photos with an ImageNet ResNet. No API calls are made either way.

Run from the repo folder:
    python examples/task1_view_classifier.py
Needs out_task1/flip_swap_per_image.csv and out_task1/flip_check_summary.json
(made by examples/task1_flip_check.py).
"""
import argparse
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
CLASSES3 = ["side_view", "frontal_view", "others"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
FOLDS = 7
DATA = "/home/renku/work/project-storage/GWHS_v1.0/data/"
WEI_PLACES = ["~/work/project-storage/share/view_classifier_api_outputs",
              "/home/renku/work/project-storage/share/view_classifier_api_outputs",
              "view_classifier_api_outputs"]
# tag order as printed in the dataset card (README.md); used only if the files do not carry the names
CARD_TAGS = ["All_spikelets_visible", "Anthers_visible", "Bent_wheat_ears", "Entirely_visible", "Field", "Labo",
             "Partially_hidden", "frontal_view", "good_quality", "healthy", "low_quality", "side_view", "stress"]


def stop(msg):
    print("\nSTOPPED: " + msg)
    sys.exit(1)


sys.path.insert(0, str(Path(__file__).resolve().parent))  # the other Task 1 scripts sit next to this one
try:
    from task1_grouped_scoring import source_photo  # one rule for "which pictures come from the same source"
except ImportError:
    stop("examples/task1_grouped_scoring.py is needed next to this script (it holds the source-photo rule).")


# ---------------------------------------------------------------- photos and labels

def dataset_files(data, required=True):
    d = Path(data).expanduser()
    files = sorted(d.glob("*.parquet")) or sorted(d.glob("data/*.parquet"))
    if not files and required:
        stop(f"no .parquet files found in {d}. Give the dataset folder with --data.")
    return files


def wei_meta(wei):
    """Photo list from Wei's image_labels.csv, for running without the dataset files (photo names come from the flip table)."""
    f = wei / "image_labels.csv"
    if not f.exists():
        stop(f"no dataset files found and no image_labels.csv in {wei}. Give the dataset folder with --data.")
    d = pd.read_csv(f)
    m = pd.DataFrame({"dataset_index": range(int(d["dataset_index"].max()) + 1)}).merge(
        d[["dataset_index", "class_name"]], on="dataset_index", how="left").rename(columns={"class_name": "class3"})
    m["class3"] = m["class3"].fillna("conflict")
    return m.assign(image_id="", env="", width=np.nan, height=np.nan)


def tag_names(parquet_file):
    """Names of the image tags, read from the dataset files themselves."""
    try:
        node = json.loads(parquet_file.schema_arrow.metadata[b"huggingface"])["info"]["features"]["tags"]
        while not (isinstance(node, dict) and "names" in node):
            node = node[0] if isinstance(node, list) else node["feature"]
        names = node["names"]
        return [names[k] for k in sorted(names, key=int)] if isinstance(names, dict) else list(names)
    except Exception:
        return CARD_TAGS


def dataset_meta(files):
    """One row per photo, in dataset order: image name, size, class from the view tags (as in Wei's notebook)."""
    import pyarrow.parquet as pq
    names = tag_names(pq.ParquetFile(files[0]))
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["image_id", "tags", "width", "height"]).to_pydict()
        for iid, tags, w, h in zip(t["image_id"], t["tags"], t["width"], t["height"]):
            tg = {names[int(v)] if isinstance(v, Integral) else str(v) for v in (tags or []) if v is not None}
            side, front = "side_view" in tg, "frontal_view" in tg
            cls = "conflict" if side and front else "side_view" if side else "frontal_view" if front else "others"
            rows.append({"dataset_index": len(rows), "image_id": str(iid), "class3": cls,
                         "env": "Field" if "Field" in tg else "Lab" if "Labo" in tg else "", "width": w, "height": h})
    return pd.DataFrame(rows)


def attach_labels(meta, flip, cut):
    """Join the flip-check table to the dataset rows and add the two-class label."""
    flip = flip.copy()
    flip["ratio_view"] = np.where(flip["ratio"] > cut, "side", "frontal")
    flip.loc[flip["ratio"].isna(), "ratio_view"] = None
    flip["position_view"] = flip["position"].map({"right": "side", "middle": "frontal"})
    flip["tag3"] = flip["view_tag"].where(flip["view_tag"].isin(["side_view", "frontal_view"]), "others")
    flip["flip_image_id"], flip["flip_env"] = flip["image_id"].astype(str), flip.get("env", "")
    keep = ["tag3", "api_row", "ratio", "position", "ratio_view", "position_view", "flip_image_id", "flip_env"]

    def stem(s):
        return Path(str(s)).stem

    ways = [("image name", meta["image_id"], flip["image_id"].astype(str)),
            ("image name without ending", meta["image_id"].map(stem), flip["image_id"].map(stem)),
            ("row number", meta["dataset_index"].astype(str), flip["api_row"].astype(str))]
    for how, key_meta, key_flip in ways:
        f = flip[keep].assign(_key=key_flip.to_numpy()).drop_duplicates("_key")
        m = meta.assign(_key=key_meta.to_numpy()).merge(f, on="_key", how="left").drop(columns="_key")
        hit = m["tag3"].notna()
        agree = (m.loc[hit, "tag3"] == m.loc[hit, "class3"]).mean() if hit.any() else 0.0
        if hit.mean() >= 0.95 and agree >= 0.99:
            print(f"Labels joined by {how}: {int(hit.sum()):,} of {len(m):,} photos are in the flip table; "
                  f"view tags agree for {agree:.1%} of them.")
            same_row = (m.loc[hit, "api_row"] == m.loc[hit, "dataset_index"]).mean()
            if same_row < 0.99:
                print(f"  Note: the photo order differs from the API row numbers ({same_row:.0%} the same). "
                      "This does not change the results here.")
            break
    else:
        stop("could not line up the dataset photos with out_task1/flip_swap_per_image.csv "
             "(image names and row numbers do not match). Please paste this message to Claude.")

    no_name = m["image_id"] == ""  # only when the photo list came from Wei's files
    m.loc[no_name, "image_id"] = m.loc[no_name, "flip_image_id"].fillna("row_" + m.loc[no_name, "dataset_index"].astype(str))
    m.loc[no_name, "env"] = m.loc[no_name, "flip_env"].fillna("")
    m = m.drop(columns=["flip_image_id", "flip_env"])
    m["label2"] = m["ratio_view"]
    m.loc[m["class3"] == "side_view", "label2"] = "side"
    m.loc[m["class3"] == "frontal_view", "label2"] = "frontal"
    m["untagged_clear"] = (m["class3"] == "others") & m["ratio_view"].notna() & (m["ratio_view"] == m["position_view"])
    m["source_photo"] = m["image_id"].map(source_photo)  # a photo, its cut ears and the same name on other days
    return m


# ---------------------------------------------------------------- split

def split_like_wei(meta):
    """Same code and seed as cell 3 of Wei's notebooks (70 / 15 / 15, stratified on the three classes)."""
    from sklearn.model_selection import train_test_split
    view_df = meta[["dataset_index", "class3"]].copy()
    view_df["target"] = view_df["class3"].map({c: i for i, c in enumerate(CLASSES3)})
    train_df, rest = train_test_split(view_df, test_size=0.30, stratify=view_df["target"], random_state=SEED)
    val_df, test_df = train_test_split(rest, test_size=0.50, stratify=rest["target"], random_state=SEED)
    return {"train": train_df["dataset_index"], "validation": val_df["dataset_index"], "test": test_df["dataset_index"]}


def split_grouped(meta):
    """Ears cut from the same source photo stay together (about 71 / 14 / 14)."""
    from sklearn.model_selection import StratifiedGroupKFold
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    parts = [test for _, test in folds.split(meta, meta["class3"], groups=meta["source_photo"])]
    idx = meta["dataset_index"].to_numpy()
    return {"test": idx[parts[0]], "validation": idx[parts[1]], "train": idx[np.concatenate(parts[2:])]}


def fold_numbers(meta, grouped):
    """A number 0..6 for every photo: the round in which it is a test photo."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    folds = (StratifiedGroupKFold if grouped else StratifiedKFold)(n_splits=FOLDS, shuffle=True, random_state=SEED)
    number = np.zeros(len(meta), int)
    for k, (_, test) in enumerate(folds.split(meta, meta["class3"], groups=meta["source_photo"] if grouped else None)):
        number[test] = k
    return number


def find_wei(arg):
    for p in ([arg] if arg else WEI_PLACES):
        d = Path(p).expanduser()
        if (d / "feature_cache").is_dir():
            return d
    if arg:
        stop(f"no feature_cache folder inside {arg}")
    return None


# ---------------------------------------------------------------- features

def wei_features(wei, meta):
    caches = [d for d in (wei / "feature_cache").iterdir() if d.is_dir()]
    if not caches:
        return None
    cache = max(caches, key=lambda d: sum(1 for _ in d.glob("*.npy")))
    files = [cache / f"{i:06d}.npy" for i in range(len(meta))]
    missing = sum(not f.exists() for f in files)
    if missing:
        print(f"Wei's feature folder has no file for {missing:,} of {len(meta):,} photos, so it is not used.")
        return None
    if (wei / "image_labels.csv").exists():  # make sure his photo numbers mean the same photos as here
        his = pd.read_csv(wei / "image_labels.csv").set_index("dataset_index")["class_name"]
        mine = meta.set_index("dataset_index")["class3"].reindex(his.index)
        if (his != mine).any():
            print("Wei's photo numbering does not match the photo order read here, so his features are not used.")
            return None
    return np.stack([np.load(f).ravel() for f in files]).astype(np.float32)


def open_photo(item, w0, h0, target):
    """Open one photo the way the dataset library shows it: turned upright if the camera stored an orientation
    note (EXIF). Exception: if the stored size already matches the un-turned photo, the annotations were made
    on the un-turned photo, so it is left as it is. Returns the photo and what was done."""
    from PIL import Image, ImageOps
    img = Image.open(io.BytesIO(item["bytes"])) if item.get("bytes") else Image.open(item["path"])
    orient, raw = img.getexif().get(0x0112), img.size
    img.draft("RGB", (target[0] * 2, target[1] * 2))  # quicker reading of large JPEG files; no effect on PNG
    done = ""
    if orient not in (None, 1):
        if orient in (5, 6, 7, 8) and raw == (w0, h0) and w0 != h0:
            done = "left"
        else:
            img, done = ImageOps.exif_transpose(img), "turned"
    return img.convert("RGB"), done


def own_features(files, ids, out, model_name, size, batch, pretrained=True):
    """Features from a frozen ImageNet ResNet. Each photo is fitted into a tall canvas, shape kept. Saved for re-use."""
    w, h = size
    cache = out / f"view_features_{model_name}_{w}x{h}{'' if pretrained else '_untrained'}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["image_id"]) == list(ids):
            print(f"Features: read from {cache} (made in an earlier run).")
            return z["X"]
    try:
        import torch
        import torchvision
    except ImportError:
        stop("PyTorch is not installed in this session. Run this line, then run the script again:\n"
             "    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
    import pyarrow.parquet as pq
    from PIL import Image
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        net = getattr(torchvision.models, model_name)(weights="DEFAULT" if pretrained else None)
    except Exception as e:  # the pretrained weights are downloaded once from download.pytorch.org
        stop(f"could not get the pretrained {model_name} weights ({type(e).__name__}: {e}).\n"
             "This needs internet access to download.pytorch.org. Please paste this message to Claude.")
    net.fc = torch.nn.Identity()
    net = net.eval().to(device)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    fill = tuple(int(round(v * 255)) for v in mean)

    notes = {"turned": 0, "left": 0}

    def prepare(row):
        img, did = open_photo(row["image"], row["width"], row["height"], (w, h))
        if did:
            notes[did] += 1
        s = min(w / img.width, h / img.height)
        nw, nh = max(1, round(img.width * s)), max(1, round(img.height * s))
        canvas = Image.new("RGB", (w, h), fill)
        canvas.paste(img.resize((nw, nh), Image.BICUBIC, reducing_gap=3.0), ((w - nw) // 2, (h - nh) // 2))
        return ((np.asarray(canvas, np.float32) / 255 - mean) / std).transpose(2, 0, 1)

    def photos():
        for f in files:
            for b in pq.ParquetFile(f).iter_batches(batch_size=batch, columns=["image", "width", "height"]):
                yield from b.to_pylist()

    n = len(ids)
    print(f"Features: making them here with {model_name} at {w}x{h} pixels on {device.upper()} "
          f"({n:,} photos, no API calls). The first lines can be slow.", flush=True)
    feats, group, done, t0, shown = [], [], 0, time.time(), 0

    def run(group):
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            x = np.stack(list(pool.map(prepare, group)))
        with torch.inference_mode():
            feats.append(net(torch.from_numpy(x).to(device)).float().cpu().numpy())

    for item in photos():
        group.append(item)
        if len(group) == batch:
            run(group)
            done, group = done + batch, []
            if time.time() - shown > 20:
                shown = time.time()
                print(f"  {done:>5,} of {n:,} photos, about {(shown - t0) / done * (n - done) / 60:.0f} min left", flush=True)
    if group:
        run(group)
    X = np.concatenate(feats).astype(np.float32)
    if len(X) != n:
        stop(f"read {len(X):,} photos but expected {n:,}.")
    np.savez(cache, X=X, image_id=np.array(list(ids)))
    if notes["turned"] or notes["left"]:
        print(f"  {notes['turned']:,} photos carried a camera orientation note and were turned upright, as the dataset "
              f"library does; {notes['left']:,} were left as stored because their size matched the annotations.")
    print(f"  done in {(time.time() - t0) / 60:.1f} min; saved to {cache}")
    return X


# ---------------------------------------------------------------- scoring

def bal(y, p):
    """Balanced accuracy for side (True) vs frontal (False): average of the two recalls."""
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    return float(((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum()) / 2)


def boot(y, p, q=None, rounds=2000):
    """95% bootstrap interval of the balanced accuracy of p, or of the difference p minus q on the same photos."""
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    if len(y) < 10 or y.sum() == 0 or (~y).sum() == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(0).integers(0, len(y), (rounds, len(y)))
    Y = y[idx]

    def b(P):
        with np.errstate(invalid="ignore", divide="ignore"):
            return ((P & Y).sum(1) / Y.sum(1) + (~P & ~Y).sum(1) / (~Y).sum(1)) / 2

    v = b(p[idx]) if q is None else b(p[idx]) - b(np.asarray(q, bool)[idx])
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X, y)


def p_side(model, X):
    """Chance of side when the only choice is side or frontal (for three classes: 'others' is left out)."""
    P = model.predict_proba(X)
    cls = list(model.classes_)
    if "others" in cls:
        s, f = P[:, cls.index("side_view")], P[:, cls.index("frontal_view")]
        return s / np.maximum(s + f, 1e-12)
    return P[:, cls.index("side")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA, help="folder with the dataset's .parquet files")
    ap.add_argument("--flip", default="out_task1/flip_swap_per_image.csv", help="table from task1_flip_check.py")
    ap.add_argument("--cut", type=float, help="area-ratio cut (default: read from flip_check_summary.json)")
    ap.add_argument("--wei", help="Wei's view_classifier_api_outputs folder (default: looked for in the share folder)")
    ap.add_argument("--own-features", action="store_true", help="make features here even if Wei's are found")
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    ap.add_argument("--size", default="192x576", help="width x height the photo is fitted into (default 192x576)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--split", default="wei", choices=["wei", "grouped", "cv", "cv-grouped"],
                    help="wei = same split as Wei's notebooks; grouped = one split with ears of one source photo kept "
                         "together; cv = 7 rounds so that every photo is a test photo once (photos dealt at random); "
                         "cv-grouped = the same with ears of one source photo kept together")
    ap.add_argument("--out", default="out_task1")
    ap.add_argument("--untrained", action="store_true", help=argparse.SUPPRESS)  # for offline tests only
    a = ap.parse_args()

    try:
        import pyarrow  # noqa: F401
        import sklearn  # noqa: F401
        from sklearn.metrics import accuracy_score, f1_score
    except ImportError as e:
        stop(f"a Python package is missing ({e.name}). Run this line, then run the script again:\n"
             "    pip install scikit-learn pyarrow")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    flip_path = Path(a.flip)
    if not flip_path.exists():
        stop(f"{flip_path} not found. Either drag flip_swap_per_image.csv and flip_check_summary.json\n"
             f"into the {flip_path.parent} folder, or make them again with:\n"
             "    python examples/task1_flip_check.py --coco api_cache/gwhs.coco.json --out out_task1")
    cut = a.cut
    if cut is None:
        summary = flip_path.with_name("flip_check_summary.json")
        if not summary.exists():
            stop(f"{summary} not found, so the area-ratio cut is unknown. Add  --cut 0.6112  to the command (the value from the flip check).")
        cut = json.load(open(summary))["ratio_cut"]
    try:
        w, h = (int(v) for v in a.size.lower().split("x"))
    except ValueError:
        stop("--size must look like 192x576")

    # 1. photos and labels
    wei = None if a.own_features else find_wei(a.wei)
    files = dataset_files(a.data, required=wei is None)
    meta = dataset_meta(files) if files else wei_meta(wei)
    n_conflict = int((meta["class3"] == "conflict").sum())
    c3 = meta["class3"].value_counts()
    where = f"in {len(files)} dataset files" if files else "listed in Wei's image_labels.csv (dataset files not found here)"
    print(f"Photos: {len(meta):,} {where} = {c3.get('side_view', 0):,} tagged side, "
          f"{c3.get('frontal_view', 0):,} tagged frontal, {c3.get('others', 0):,} with no view tag"
          + (f", {n_conflict} with both tags (left out)" if n_conflict else "") + ".")
    if files:
        tall = (meta["height"] / meta["width"]).to_numpy(float)
        print(f"Photo shape: half of the photos are more than {np.median(tall):.1f} times taller than wide "
              f"(middle 80% of photos: {np.percentile(tall, 10):.1f} to {np.percentile(tall, 90):.1f} times); "
              f"typical size {int(meta['width'].median()):,} x {int(meta['height'].median()):,} pixels.")
    meta = attach_labels(meta, pd.read_csv(flip_path), cut)
    unt = meta[meta["class3"] == "others"]
    print(f"Untagged photos by area ratio (cut {cut:.3f}): {(unt['label2'] == 'side').sum():,} side-like, "
          f"{(unt['label2'] == 'frontal').sum():,} frontal-like, {unt['label2'].isna().sum():,} without a ratio; "
          f"{int(unt['untagged_clear'].sum()):,} are 'clear' (ratio and spikelet positions agree).")

    # 2. split
    use = meta[meta["class3"] != "conflict"].reset_index(drop=True)
    cv = a.split.startswith("cv")
    src = use["source_photo"].to_numpy()
    if cv:
        grouped = a.split == "cv-grouped"
        fold = fold_numbers(use, grouped)
        rounds = [(~np.isin(fold, [k, (k + 1) % FOLDS]), fold == (k + 1) % FOLDS, fold == k) for k in range(FOLDS)]
        split_note = (f"{FOLDS} rounds, every photo is a test photo once, "
                      + ("ears of one source photo kept together" if grouped else "photos dealt at random"))
        shared = int(sum(np.isin(src[te], src[tr]).sum() for tr, _, te in rounds))
        print(f"\nSplit ({split_note}):")
        print(f"  each round trains on about {int(np.mean([r[0].sum() for r in rounds])):,} photos, chooses the strength "
              f"on about {int(np.mean([r[1].sum() for r in rounds])):,} and tests on about {int(np.mean([r[2].sum() for r in rounds])):,}.")
        print(f"  {shared:,} of {len(use):,} test ears come from a source photo that also has ears in training in the same round.")
    else:
        split_note = "same code and seed as Wei's notebooks"
        if a.split == "grouped":
            parts, split_note = split_grouped(use), "ears of one source photo kept together"
        elif wei is not None and all((wei / f"{k}_split.csv").exists() for k in ("train", "validation", "test")):
            parts = {k: pd.read_csv(wei / f"{k}_split.csv")["dataset_index"] for k in ("train", "validation", "test")}
            split_note = f"read from Wei's files in {wei}"
        else:
            parts = split_like_wei(use)
        use["split"] = ""
        for k, v in parts.items():
            use.loc[use["dataset_index"].isin(np.asarray(v)), "split"] = k
        use = use[use["split"] != ""].reset_index(drop=True)
        src = use["source_photo"].to_numpy()
        counts = pd.crosstab(use["split"], use["class3"]).reindex(index=["train", "validation", "test"], columns=CLASSES3, fill_value=0)
        print(f"\nSplit ({split_note}):")
        for k, r in counts.iterrows():
            print(f"  {k:<10} {int(r.sum()):>5,} photos   side {r['side_view']:>5,}  frontal {r['frontal_view']:>4,}  others {r['others']:>5,}")
        rounds = [tuple((use["split"] == k).to_numpy() for k in ("train", "validation", "test"))]
        shared = int(np.isin(src[rounds[0][2]], src[rounds[0][0]]).sum())
        print(f"  {shared:,} of {int(rounds[0][2].sum()):,} test ears come from a source photo that also has ears in training.")

    # 3. features
    print()
    X_all = wei_features(wei, meta) if wei is not None else None
    if X_all is not None:
        feature_name = "Wei's saved DINOv3 features"
        print(f"Features: Wei's saved DINOv3 features from {wei} ({X_all.shape[1]} numbers per photo).")
    elif not files:
        stop("the dataset files were not found and Wei's saved features could not be used, so there are no photos to work from.")
    else:
        feature_name = f"{a.model} {w}x{h}" + (" untrained" if a.untrained else "")
        X_all = own_features(files, meta["image_id"], out, a.model, (w, h), a.batch, pretrained=not a.untrained)
    X = X_all[use["dataset_index"].to_numpy()]

    # 4. the versions
    y3 = use["class3"].to_numpy()
    lab = use["label2"].to_numpy(object)
    has_lab = use["label2"].notna().to_numpy()
    is_side = lab == "side"
    tagged = y3 != "others"
    clear = use["untagged_clear"].to_numpy()
    names = ["3 classes (as now)", "2 classes, tagged only", "2 classes, + untagged (ratio)", "2 classes, + untagged (clear)"]
    P = {n: np.full(len(use), np.nan) for n in names}
    pred3 = np.empty(len(use), object)
    log = {n: {"C": [], "train": [], "val": []} for n in names}
    te = np.zeros(len(use), bool)
    print(f"\nFitting {len(names)} versions (logistic regression, strength chosen on the validation photos) ...", flush=True)
    for r, (m_train, m_val, m_test) in enumerate(rounds, 1):
        versions = [(names[0], m_train, m_val, "3"),
                    (names[1], m_train & tagged, m_val & tagged, "2"),
                    (names[2], m_train & has_lab, m_val & has_lab, "2"),
                    (names[3], m_train & (tagged | clear), m_val & (tagged | clear), "2")]
        for name, m_tr, m_va, kind in versions:
            target = y3 if kind == "3" else lab
            best = None
            for C in C_GRID:
                model = fit(X[m_tr], target[m_tr], C)
                if kind == "3":
                    score = f1_score(y3[m_va], model.predict(X[m_va]), average="macro")
                else:
                    score = bal(is_side[m_va], p_side(model, X[m_va]) > 0.5)
                if best is None or score > best[0] + 1e-9:
                    best = (score, C, model)
            score, C, model = best
            P[name][m_test] = p_side(model, X[m_test])
            if kind == "3":
                pred3[m_test] = model.predict(X[m_test])
            log[name]["C"].append(C), log[name]["train"].append(int(m_tr.sum())), log[name]["val"].append(float(score))
        te |= m_test
        if cv:
            print(f"  round {r} of {FOLDS} done", flush=True)
    guesses = {n: P[n][te] for n in names}
    rows = [{"version": n, "features": feature_name, "split": a.split, "train_photos": int(round(np.mean(log[n]["train"]))),
             "C": float(np.median(log[n]["C"])), "validation_score": round(float(np.mean(log[n]["val"])), 4)} for n in names]
    extra = {"test_accuracy_3_classes": round(float(accuracy_score(y3[te], pred3[te])), 4),
             "test_macro_f1_3_classes": round(float(f1_score(y3[te], pred3[te], average="macro")), 4),
             "tagged_test_photos_called_others": int((pred3[te & tagged] == "others").sum())}
    sets = {"tagged": te & tagged, "untagged": te & ~tagged & has_lab,
            "untagged_clear": te & ~tagged & has_lab & clear, "untagged_unclear": te & ~tagged & has_lab & ~clear}
    truth = {k: (y3[m] == "side_view") if k == "tagged" else is_side[m] for k, m in sets.items()}

    # Wei's own saved predictions, if they are there and belong to this split
    if wei is not None and a.split == "wei" and (wei / "test_predictions.csv").exists():
        wp = pd.read_csv(wei / "test_predictions.csv").set_index("dataset_index")
        te_idx = use.loc[te, "dataset_index"].to_numpy()
        if {"prob_side_view", "prob_frontal_view"} <= set(wp.columns) and set(te_idx) <= set(wp.index):
            s, f = wp.loc[te_idx, "prob_side_view"].to_numpy(), wp.loc[te_idx, "prob_frontal_view"].to_numpy()
            name = "Wei's saved model (3 classes)"
            guesses = {name: s / np.maximum(s + f, 1e-12), **guesses}
            rows.insert(0, {"version": name, "features": feature_name, "split": a.split, "train_photos": int(rounds[0][0].sum())})

    # 5. score every version on the same test photos
    base = guesses["3 classes (as now)"] > 0.5
    te_pos = {k: m[te] for k, m in sets.items()}
    for row in rows:
        g = guesses[row["version"]] > 0.5
        t, u = te_pos["tagged"], te_pos["untagged"]
        yt, yu = truth["tagged"], truth["untagged"]
        row.update(tagged_test_n=int(t.sum()),
                   side_recall=round(float(g[t][yt].mean()), 4), frontal_recall=round(float((~g[t][~yt]).mean()), 4),
                   tagged_balanced=round(bal(yt, g[t]), 4))
        row["tagged_low"], row["tagged_high"] = (round(v, 4) for v in boot(yt, g[t]))
        row.update(untagged_test_n=int(u.sum()), untagged_balanced_agreement=round(bal(yu, g[u]), 4))
        row["untagged_low"], row["untagged_high"] = (round(v, 4) for v in boot(yu, g[u]))
        for k in ("untagged_clear", "untagged_unclear"):
            mk = te_pos[k]
            row[k + "_n"] = int(mk.sum())
            row[k + "_agreement"] = round(float((g[mk] == truth[k]).mean()), 4) if mk.any() else float("nan")
        if row["version"] != "3 classes (as now)":
            row["untagged_change"] = round(bal(yu, g[u]) - bal(yu, base[u]), 4)
            row["change_low"], row["change_high"] = (round(v, 4) for v in boot(yu, g[u], base[u]))

    # 6. report
    res = pd.DataFrame(rows)
    nt, nu = int(sets["tagged"].sum()), int(sets["untagged"].sum())
    if cv:
        print(f"\nSide or frontal? All {int(te.sum()):,} photos, each one tested once in {FOLDS} rounds. Features: {feature_name}.\n")
    else:
        print(f"\nSide or frontal? Same {int(te.sum())} test photos for every version. Features: {feature_name}.\n")
    print(f"{'':32}{'train':>7}   {'tagged test photos (' + str(nt) + ')':<27}  {'untagged test photos (' + str(nu) + ')'}")
    print(f"{'labels used for training':<32}{'photos':>7}   {'side':>6} {'frontal':>8} {'balanced':>9}    {'same answer as the area ratio'}")
    for r in rows:
        print(f"{r['version']:<32}{r['train_photos']:>7,}   {r['side_recall']:>6.3f} {r['frontal_recall']:>8.3f} {r['tagged_balanced']:>9.3f}"
              f"    {r['untagged_balanced_agreement']:.3f}  ({r['untagged_low']:.2f} to {r['untagged_high']:.2f})")
    print("\nChange on the untagged test photos, compared with '3 classes (as now)':")
    for r in rows:
        if "untagged_change" in r:
            print(f"  {r['version']:<32}{r['untagged_change']:+.3f}  (95% interval {r['change_low']:+.2f} to {r['change_high']:+.2f})")
    cu, uu = int(sets["untagged_clear"].sum()), int(sets["untagged_unclear"].sum())
    print(f"\nUntagged test photos in two groups: {cu} 'clear' and {uu} not clear. Share with the same answer as the area ratio:")
    for r in rows:
        print(f"  {r['version']:<32}clear {r['untagged_clear_agreement']:.3f}    not clear {r['untagged_unclear_agreement']:.3f}")
    if extra:
        print(f"\n'3 classes (as now)' scored the usual three-class way: accuracy {extra['test_accuracy_3_classes']:.3f}, "
              f"macro F1 {extra['test_macro_f1_3_classes']:.3f}; it calls {extra['tagged_test_photos_called_others']} "
              f"of the {nt} tagged test photos 'others'.")
    print("\nHow to read this")
    print("  tagged test photos    truth is the human view tag. 'balanced' is the average of the side and frontal columns.")
    print("  untagged test photos  there is no human answer. The number says how often the classifier, from the pixels alone,")
    print("                        gives the same answer as the area ratio from the annotations (0.5 = chance, 1 = always).")
    print("  Brackets are 95% bootstrap intervals over the test photos. If the interval of a change includes 0,")
    print("  the change is not clearly different from no change.")

    tag = re.sub(r"[^a-z0-9]+", "-", feature_name.lower()).strip("-") + ("" if a.split == "wei" else "_" + a.split)
    res.to_csv(out / f"view_classifier_results_{tag}.csv", index=False)
    per = use.loc[te, ["dataset_index", "image_id", "env", "class3", "label2", "untagged_clear"]].reset_index(drop=True)
    for name, g in guesses.items():
        per["p_side: " + name] = np.round(g, 4)
    per.to_csv(out / f"view_classifier_test_predictions_{tag}.csv", index=False)
    json.dump({"features": feature_name, "split": a.split, "split_note": split_note, "ratio_cut": cut, "C_grid": C_GRID,
               "test_ears_sharing_a_source_photo_with_training": shared, "three_class_baseline": extra,
               "C_chosen_per_round": {n: log[n]["C"] for n in names},
               "results": json.loads(res.to_json(orient="records"))},
              open(out / f"view_classifier_summary_{tag}.json", "w"), indent=2)
    print(f"\nWrote {out}/view_classifier_results_{tag}.csv, view_classifier_test_predictions_{tag}.csv "
          f"and view_classifier_summary_{tag}.json")


if __name__ == "__main__":
    main()
