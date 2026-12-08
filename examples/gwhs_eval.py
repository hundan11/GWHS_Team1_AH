"""GWHS evaluation harness (v2) — scores any spikelet model against the GWHS ground truth.

Works on:
  * the HF/parquet sample (examples/train-00000-of-00001.parquet or GlobalWheat/GWHS_v1.0_sample)
  * a full COCO-format export (instances JSON + images dir), once its path is known

Usage
-----
  # ground-truth table + fragmentation stats, no predictions
  python gwhs_eval.py truth --parquet examples/train-00000-of-00001.parquet
  python gwhs_eval.py truth --coco /path/to/annotations.json

  # score count predictions (CSV: image_id,spikelets_total[,side1_total,side2_total])
  python gwhs_eval.py score --parquet ... --pred-counts preds.csv

  # score YOLO-seg predictions (labels dir with one .txt per image, YOLO polygon format)
  python gwhs_eval.py score --parquet ... --pred-yolo runs/predict/labels --names side1,side2,...

Outputs: truth table CSV, per-image scores CSV, and a JSON summary with
overall + per-tag (Field/Labo, healthy/stress, frontal/side, fragmented/not) metrics.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from pycocotools import mask as coco_mask
from scipy import ndimage

# ---------------------------------------------------------------- categories
# Confirmed from GlobalWheat/GWHS_v1.0_sample (2026-12-08). Full export may add
# 'spikelet_-_underdeveloped_terminal'; the normaliser below handles it.
def norm_cat(name: str) -> str:
    n = name.lower().replace(" ", "").replace("spikelet_-_", "").replace("spikelet-", "")
    n = n.replace("underdeveloped_", "under_").replace("_underdeveloped", "_under")
    mapping = {"peduncle": "peduncle", "terminal": "terminal", "side1": "side1", "side2": "side2",
               "under_side1": "side1_under", "under_side2": "side2_under",
               "under_terminal": "terminal_under", "side1_under": "side1_under",
               "side2_under": "side2_under", "terminal_under": "terminal_under"}
    return mapping.get(n, n)

SIDE1 = {"side1", "side1_under"}; SIDE2 = {"side2", "side2_under"}
TERM = {"terminal", "terminal_under"}
SAMPLE_TAGS = ['1','10','3','5','6','7','9','All_spikelets_visible','Bent_wheat_ears','Entirely_visible',
               'Field','Labo','Partially_hidden','frontal_view','good_quality','healthy','side_view','stress']
STRATA = [("setting", ["Field", "Labo"]), ("health", ["healthy", "stress"]),
          ("view", ["frontal_view", "side_view"]), ("visibility", ["Entirely_visible", "Partially_hidden"])]

# ---------------------------------------------------------------- loaders
def _decode(rle_size, counts):
    if isinstance(counts, str): counts = counts.encode()
    return coco_mask.decode({"size": list(rle_size), "counts": counts}).astype(bool)

def load_parquet(path: str, cat_names=None):
    """Yield dicts: image_id, width, height, tags(list[str]), objects[list of {cat, mask}]"""
    df = pd.read_parquet(path)
    if cat_names is None:  # sample order, confirmed
        cat_names = ['peduncle', 'spikelet _-_underdeveloped_side1', 'spikelet _-_underdeveloped_side2',
                     'spikelet_-_side1', 'spikelet_-_side2', 'spikelet_-_terminal']
    for _, r in df.iterrows():
        objs = [{"cat": norm_cat(cat_names[int(o["category"])]),
                 "mask": _decode(o["rle"]["size"], o["rle"]["counts"])} for o in r["objects"]]
        tags = [SAMPLE_TAGS[int(t)] for t in r["tags"]] if len(r["tags"]) else []
        yield {"image_id": r["image_id"], "width": int(r["width"]), "height": int(r["height"]),
               "tags": tags, "objects": objs}

def load_coco(json_path: str):
    """COCO instances JSON (RLE or polygon segmentation). Tags read from image['tags'] if present,
    else parsed from the file name (…__Field__…, …FHB symptoms…)."""
    d = json.load(open(json_path))
    cats = {c["id"]: norm_cat(c["name"]) for c in d["categories"]}
    by_img = {}
    for a in d["annotations"]: by_img.setdefault(a["image_id"], []).append(a)
    for im in d["images"]:
        h, w = im["height"], im["width"]; objs = []
        for a in by_img.get(im["id"], []):
            seg = a["segmentation"]
            if isinstance(seg, dict): m = _decode(seg["size"], seg["counts"])
            else:
                rles = coco_mask.frPyObjects(seg, h, w); m = coco_mask.decode(coco_mask.merge(rles)).astype(bool)
            objs.append({"cat": cats[a["category_id"]], "mask": m})
        tags = im.get("tags") or tags_from_name(im["file_name"])
        yield {"image_id": Path(im["file_name"]).name, "width": w, "height": h, "tags": tags, "objects": objs}

def tags_from_name(fn: str):
    t = []; low = fn.lower()
    if "field" in low: t.append("Field")
    if "labo" in low or "/lab/" in low: t.append("Labo")
    if "fhb" in low or "symptom" in low or "stress" in low: t.append("stress")
    elif "healthy" in low: t.append("healthy")
    return t

# ---------------------------------------------------------------- truth table
def n_components(mask):
    return int(ndimage.label(mask, structure=np.ones((3, 3)))[1])

def truth_table(images):
    rows, inst = [], []
    for im in images:
        c = {}
        frag = 0
        for o in im["objects"]:
            c[o["cat"]] = c.get(o["cat"], 0) + 1
            nc = n_components(o["mask"]); frag += nc > 1
            inst.append({"image_id": im["image_id"], "cat": o["cat"], "area": int(o["mask"].sum()), "n_components": nc})
        side1 = sum(v for k, v in c.items() if k in SIDE1); side2 = sum(v for k, v in c.items() if k in SIDE2)
        term = sum(v for k, v in c.items() if k in TERM)
        rows.append({"image_id": im["image_id"], "w": im["width"], "h": im["height"],
                     **{k: c.get(k, 0) for k in ["peduncle", "side1", "side2", "terminal", "side1_under", "side2_under", "terminal_under"]},
                     "spikelets_total": side1 + side2 + term, "side1_total": side1, "side2_total": side2,
                     "has_peduncle": c.get("peduncle", 0) > 0, "has_terminal": term > 0,
                     "n_fragmented": frag, "any_fragmented": frag > 0, "tags": "|".join(im["tags"])})
    return pd.DataFrame(rows), pd.DataFrame(inst)

# ---------------------------------------------------------------- predictions
def read_pred_counts(csv):
    p = pd.read_csv(csv); p["image_id"] = p["image_id"].map(lambda s: Path(str(s)).name); return p

def read_pred_yolo(labels_dir, names, sizes):
    """YOLO-seg txt: 'cls x1 y1 x2 y2 ... [conf]' normalised polygons. Returns counts df + masks dict."""
    names = [norm_cat(n) for n in names]; rows, masks = [], {}
    for txt in Path(labels_dir).glob("*.txt"):
        stem = txt.stem; img_id = next((k for k in sizes if Path(k).stem == stem), None)
        if img_id is None: continue
        h, w = sizes[img_id]; cnt = {}; ms = []
        for line in txt.read_text().splitlines():
            parts = line.split()
            if len(parts) < 7: continue
            cls = names[int(parts[0])]; coords = list(map(float, parts[1:]))
            if len(coords) % 2: coords = coords[:-1]  # trailing conf
            poly = [[x * w if i % 2 == 0 else x * h for i, x in enumerate(coords)]]
            m = coco_mask.decode(coco_mask.merge(coco_mask.frPyObjects(poly, h, w))).astype(bool)
            cnt[cls] = cnt.get(cls, 0) + 1; ms.append({"cat": cls, "mask": m})
        s1 = sum(v for k, v in cnt.items() if k in SIDE1); s2 = sum(v for k, v in cnt.items() if k in SIDE2)
        t = sum(v for k, v in cnt.items() if k in TERM)
        rows.append({"image_id": img_id, "spikelets_total": s1 + s2 + t, "side1_total": s1, "side2_total": s2}); masks[img_id] = ms
    return pd.DataFrame(rows), masks

# ---------------------------------------------------------------- metrics
def count_metrics(m: pd.DataFrame, col):
    e = m[f"{col}_pred"] - m[f"{col}_gt"]
    return {"MAE": float(e.abs().mean()), "bias": float(e.mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "exact": float((e == 0).mean()), "within1": float((e.abs() <= 1).mean()), "n": int(len(e))}

def mask_metrics(gt_objs, pr_objs, iou_thr=0.5, spikelets_only=True):
    """Greedy one-to-one matching at IoU>=thr. Returns TP, FP, FN, mean matched IoU."""
    g = [o["mask"] for o in gt_objs if not spikelets_only or o["cat"] != "peduncle"]
    p = [o["mask"] for o in pr_objs if not spikelets_only or o["cat"] != "peduncle"]
    if not g or not p: return {"tp": 0, "fp": len(p), "fn": len(g), "miou": float("nan")}
    G = coco_mask.encode(np.asfortranarray(np.stack(g, -1).astype(np.uint8)))
    P = coco_mask.encode(np.asfortranarray(np.stack(p, -1).astype(np.uint8)))
    iou = coco_mask.iou(P, G, [0] * len(G))  # (n_pred, n_gt)
    used_g, tp, ious = set(), 0, []
    for pi in np.argsort(-iou.max(1)):
        gi = int(np.argmax(iou[pi]));
        if iou[pi, gi] >= iou_thr and gi not in used_g: used_g.add(gi); tp += 1; ious.append(float(iou[pi, gi]))
    return {"tp": tp, "fp": len(p) - tp, "fn": len(g) - tp, "miou": float(np.mean(ious)) if ious else float("nan")}

def summarise(truth, pred, per_img_mask=None):
    m = truth.merge(pred, on="image_id", suffixes=("_gt", "_pred"))
    missing = sorted(set(truth.image_id) - set(pred.image_id))
    cols = [c for c in ("spikelets_total", "side1_total", "side2_total") if f"{c}_pred" in m]
    out = {"n_scored": int(len(m)), "n_missing_predictions": len(missing), "overall": {c: count_metrics(m, c) for c in cols}, "strata": {}}
    for name, vals in STRATA:
        for v in vals:
            sub = m[m["tags"].str.contains(v, regex=False)]
            if len(sub): out["strata"][f"{name}={v}"] = {c: count_metrics(sub, c) for c in cols}
    for v, lab in ((True, "fragmented=yes"), (False, "fragmented=no")):
        sub = m[m["any_fragmented"] == v]
        if len(sub): out["strata"][lab] = {c: count_metrics(sub, c) for c in cols}
    if per_img_mask:
        tp = sum(d["tp"] for d in per_img_mask.values()); fp = sum(d["fp"] for d in per_img_mask.values()); fn = sum(d["fn"] for d in per_img_mask.values())
        ious = [d["miou"] for d in per_img_mask.values() if d["miou"] == d["miou"]]
        out["mask@0.5"] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                           "f1": 2 * tp / max(2 * tp + fp + fn, 1), "mean_matched_iou": float(np.mean(ious)) if ious else None}
    return m, out

# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["truth", "score"])
    ap.add_argument("--parquet"); ap.add_argument("--coco"); ap.add_argument("--out", default="gwhs_eval_out")
    ap.add_argument("--pred-counts"); ap.add_argument("--pred-yolo"); ap.add_argument("--names", default="peduncle,side1_under,side2_under,side1,side2,terminal")
    a = ap.parse_args()
    if not (a.parquet or a.coco): sys.exit("give --parquet or --coco")
    images = list(load_parquet(a.parquet) if a.parquet else load_coco(a.coco))
    out = Path(a.out); out.mkdir(exist_ok=True)
    truth, inst = truth_table(images)
    truth.to_csv(out / "truth_per_spike.csv", index=False); inst.to_csv(out / "truth_per_instance.csv", index=False)
    frag = inst.groupby("cat")["n_components"].apply(lambda s: float((s > 1).mean())).round(3).to_dict()
    print(f"{len(truth)} spikes, {len(inst)} instances; fragmented instances: {(inst.n_components>1).mean():.1%}; by class: {frag}")
    if a.cmd == "truth": return
    per_mask = None
    if a.pred_counts: pred = read_pred_counts(a.pred_counts)
    elif a.pred_yolo:
        sizes = {im["image_id"]: (im["height"], im["width"]) for im in images}
        pred, pmasks = read_pred_yolo(a.pred_yolo, a.names.split(","), sizes)
        gt = {im["image_id"]: im["objects"] for im in images}
        per_mask = {k: mask_metrics(gt[k], v) for k, v in pmasks.items() if k in gt}
    else: sys.exit("give --pred-counts or --pred-yolo")
    m, summary = summarise(truth, pred, per_mask)
    m.to_csv(out / "scores_per_image.csv", index=False); json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary["overall"], indent=1)); print("mask@0.5:", summary.get("mask@0.5")); print("strata:", list(summary["strata"]))

if __name__ == "__main__": main()
