"""GWHS evaluation harness (v6, streaming) — scores any spikelet model against the GWHS ground truth.

Memory-safe for the full 3,600-image set: images are processed one at a time and masks are
decoded only when a task needs pixels (fragmentation, mask IoU). Counts, areas and the view
rule use the annotation's own `area` field.

Ground truth: --parquet (HF sample) or --coco (output of gwhs_api_pull.py, or any COCO RLE/polygon file)

  python gwhs_eval.py truth      --coco api_cache/gwhs.coco.json --out out_full
  python gwhs_eval.py view       --coco api_cache/gwhs.coco.json --out out_full
  python gwhs_eval.py visibility --coco ... --pred-yolo labels_dir [--names ...]
  python gwhs_eval.py score      --coco ... --pred-counts preds.csv | --pred-yolo labels_dir
  add --limit 200 to any command for a quick run, --no-fragmentation to skip mask decoding in `truth`
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from pycocotools import mask as coco_mask

# ---------------------------------------------------------------- categories & tags
def norm_cat(name: str) -> str:
    n = str(name).lower().replace(" ", "").replace("spikelet_-_", "").replace("spikelet-", "")
    n = n.replace("underdeveloped_", "under_").replace("_underdeveloped", "_under")
    return {"peduncle": "peduncle", "terminal": "terminal", "side1": "side1", "side2": "side2",
            "under_side1": "side1_under", "under_side2": "side2_under", "under_terminal": "terminal_under",
            "side1_under": "side1_under", "side2_under": "side2_under", "terminal_under": "terminal_under"}.get(n, n)

SIDE1 = {"side1", "side1_under"}; SIDE2 = {"side2", "side2_under"}; TERM = {"terminal", "terminal_under"}
CLASS_COLS = ["peduncle", "side1", "side2", "terminal", "side1_under", "side2_under", "terminal_under"]
SAMPLE_TAGS = ['1','10','3','5','6','7','9','All_spikelets_visible','Bent_wheat_ears','Entirely_visible',
               'Field','Labo','Partially_hidden','frontal_view','good_quality','healthy','side_view','stress']
SYMPTOMS = ("Green-Spikelet", "Bleached-Spikelet", "Bleached-spikelet-black-spots", "Brown-Spikelet",
            "Blackened-Spikelet", "Other-Symptom", "Other_Symptom")
STRATA = [("setting", ["Field", "Labo"]), ("health", ["healthy", "stress"]),
          ("view", ["frontal_view", "side_view"]), ("visibility", ["Entirely_visible", "Partially_hidden"])]

# ---------------------------------------------------------------- lazy objects
# An object is a dict: cat, rle (dict size/counts) or poly (list, with hw), area (int|None), bbox ([x,y,w,h]|None), attrs
def obj_mask(o) -> np.ndarray:
    """Full-size boolean mask, decoded on demand."""
    if "rle" in o:
        r = dict(o["rle"]);
        if isinstance(r["counts"], str): r["counts"] = r["counts"].encode()
        return coco_mask.decode(r).astype(bool)
    h, w = o["hw"]
    return coco_mask.decode(coco_mask.merge(coco_mask.frPyObjects(o["poly"], h, w))).astype(bool)

def obj_rle(o):
    if "rle" in o:
        r = dict(o["rle"]);
        if isinstance(r["counts"], str): r["counts"] = r["counts"].encode()
        return r
    h, w = o["hw"]; return coco_mask.merge(coco_mask.frPyObjects(o["poly"], h, w))

def obj_area(o) -> int:
    if o.get("area"): return int(o["area"])
    o["area"] = int(coco_mask.area(obj_rle(o))); return o["area"]

def obj_bbox(o):
    if o.get("bbox") is None: o["bbox"] = [float(v) for v in coco_mask.toBbox(obj_rle(o))]
    return o["bbox"]

def n_components(o) -> int:
    """Connected components (8-connectivity) on the bbox crop only — cheap."""
    from scipy import ndimage
    m = obj_mask(o); x, y, w, h = obj_bbox(o)
    x0, y0 = max(int(x) - 1, 0), max(int(y) - 1, 0)
    crop = m[y0:int(y + h) + 2, x0:int(x + w) + 2]
    return int(ndimage.label(crop, structure=np.ones((3, 3)))[1])

# ---------------------------------------------------------------- loaders (generators)
def load_parquet(path, cat_names=None, limit=None):
    df = pd.read_parquet(path)
    if cat_names is None:
        cat_names = ['peduncle', 'spikelet _-_underdeveloped_side1', 'spikelet _-_underdeveloped_side2',
                     'spikelet_-_side1', 'spikelet_-_side2', 'spikelet_-_terminal']
    for i, (_, r) in enumerate(df.iterrows()):
        if limit and i >= limit: break
        objs = [{"cat": norm_cat(cat_names[int(o["category"])]),
                 "rle": {"size": [int(v) for v in o["rle"]["size"]], "counts": o["rle"]["counts"]},
                 "area": int(o["area"]) if "area" in o and o["area"] else None,
                 "bbox": [float(v) for v in o["bbox"]] if "bbox" in o and o["bbox"] is not None else None,
                 "attrs": []} for o in r["objects"]]
        tags = [SAMPLE_TAGS[int(t)] for t in r["tags"]] if len(r["tags"]) else []
        yield {"image_id": r["image_id"], "width": int(r["width"]), "height": int(r["height"]), "tags": tags, "objects": objs}

def load_coco(json_path, limit=None):
    d = json.load(open(json_path))
    cats = {c["id"]: norm_cat(c["name"]) for c in d["categories"]}
    by_img = {}
    for a in d["annotations"]: by_img.setdefault(a["image_id"], []).append(a)
    for i, im in enumerate(d["images"]):
        if limit and i >= limit: break
        h, w = im["height"], im["width"]; objs = []
        for a in by_img.get(im["id"], []):
            seg = a["segmentation"]
            o = {"cat": cats[a["category_id"]], "area": a.get("area") or None, "bbox": a.get("bbox") or None,
                 "attrs": list(a.get("attributes") or [])}
            if isinstance(seg, dict): o["rle"] = seg
            else: o["poly"] = seg; o["hw"] = (h, w)
            objs.append(o)
        tags = im.get("tags") or tags_from_name(im["file_name"])
        yield {"image_id": Path(im["file_name"]).name, "width": w, "height": h, "tags": [str(t) for t in tags], "objects": objs}

def tags_from_name(fn: str):
    t = []; low = fn.lower()
    if "field" in low: t.append("Field")
    if "labo" in low or "/lab/" in low: t.append("Labo")
    if "fhb" in low or "symptom" in low or "stress" in low: t.append("stress")
    elif "healthy" in low: t.append("healthy")
    return t

def load_images(a):
    if a.parquet: return load_parquet(a.parquet, limit=a.limit)
    if a.coco: return load_coco(a.coco, limit=a.limit)
    sys.exit("give --parquet or --coco")

def progress(i, every=250, t0=[None]):
    if t0[0] is None: t0[0] = time.time()
    if i and i % every == 0: print(f"  {i} images ({time.time() - t0[0]:.0f}s)", flush=True)

# ---------------------------------------------------------------- per-image features
def view_label(tags):
    if "frontal_view" in tags: return "frontal"
    if "side_view" in tags: return "side"
    return "intermediate"   # annotation protocol: no view tag when intermediate / rotated

def frontality(objs) -> float:
    """median visible area of side-2 spikelets / side-1 spikelets. ~1 side view, <<1 frontal."""
    a1 = [obj_area(o) for o in objs if o["cat"] in SIDE1]; a2 = [obj_area(o) for o in objs if o["cat"] in SIDE2]
    return float(np.median(a2) / np.median(a1)) if a1 and a2 else float("nan")

def image_row(im, fragmentation=True):
    c = {k: 0 for k in CLASS_COLS}; frag = occ = bleached = 0; inst = []
    for o in im["objects"]:
        c[o["cat"]] = c.get(o["cat"], 0) + 1
        nc = n_components(o) if fragmentation else -1; frag += nc > 1
        is_occ = "occluded" in o["attrs"]; occ += is_occ
        sym = next((s for s in o["attrs"] if s in SYMPTOMS), ""); bleached += sym.startswith("Bleached")
        inst.append({"image_id": im["image_id"], "cat": o["cat"], "area": obj_area(o), "n_components": nc,
                     "occluded": is_occ, "symptom": sym})
    side1 = sum(v for k, v in c.items() if k in SIDE1); side2 = sum(v for k, v in c.items() if k in SIDE2)
    term = sum(v for k, v in c.items() if k in TERM)
    row = {"image_id": im["image_id"], "w": im["width"], "h": im["height"], **{k: c.get(k, 0) for k in CLASS_COLS},
           "spikelets_total": side1 + side2 + term, "side1_total": side1, "side2_total": side2,
           "has_peduncle": c.get("peduncle", 0) > 0, "has_terminal": term > 0,
           "n_fragmented": frag, "any_fragmented": frag > 0, "n_occluded": occ, "any_occluded": occ > 0,
           "n_bleached": bleached, "frontality": frontality(im["objects"]),
           "view_gt": view_label(im["tags"]), "tags": "|".join(im["tags"])}
    return row, inst

def truth_tables(images, fragmentation=True, keep_instances=True):
    rows, inst = [], []
    for i, im in enumerate(images):
        r, ins = image_row(im, fragmentation); rows.append(r)
        if keep_instances: inst.extend(ins)
        progress(i)
    return pd.DataFrame(rows), pd.DataFrame(inst)

# ---------------------------------------------------------------- predictions
def read_pred_counts(csv):
    p = pd.read_csv(csv); p["image_id"] = p["image_id"].map(lambda s: Path(str(s)).name); return p

def read_pred_yolo(labels_dir, names, sizes):
    """YOLO-seg txt per image: 'cls x1 y1 ... [conf]' normalised polygons. Lazy objects (rasterised only when scoring masks)."""
    names = [norm_cat(n) for n in names]; stems = {Path(k).stem: k for k in sizes}; preds = {}
    for txt in Path(labels_dir).glob("*.txt"):
        img_id = stems.get(txt.stem)
        if img_id is None: continue
        h, w = sizes[img_id]; objs = []
        for line in txt.read_text().splitlines():
            parts = line.split()
            if len(parts) < 7: continue
            coords = list(map(float, parts[1:]))
            if len(coords) % 2: coords = coords[:-1]
            poly = [[v * w if i % 2 == 0 else v * h for i, v in enumerate(coords)]]
            objs.append({"cat": names[int(parts[0])], "poly": poly, "hw": (h, w), "area": None, "bbox": None, "attrs": []})
        preds[img_id] = objs
    return preds

def pred_counts_from_objs(preds):
    rows = []
    for img_id, objs in preds.items():
        cats = [o["cat"] for o in objs]
        s1 = sum(c in SIDE1 for c in cats); s2 = sum(c in SIDE2 for c in cats); t = sum(c in TERM for c in cats)
        rows.append({"image_id": img_id, "spikelets_total": s1 + s2 + t, "side1_total": s1, "side2_total": s2,
                     "pred_peduncle": sum(c == "peduncle" for c in cats), "pred_terminal": t,
                     "frontality_pred": frontality(objs)})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- metrics
def count_metrics(m, col):
    e = m[f"{col}_pred"] - m[f"{col}_gt"]
    return {"MAE": float(e.abs().mean()), "bias": float(e.mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "exact": float((e == 0).mean()), "within1": float((e.abs() <= 1).mean()), "n": int(len(e))}

def mask_metrics(gt_objs, pr_objs, iou_thr=0.5, spikelets_only=True):
    g = [obj_rle(o) for o in gt_objs if not spikelets_only or o["cat"] != "peduncle"]
    p = [obj_rle(o) for o in pr_objs if not spikelets_only or o["cat"] != "peduncle"]
    if not g or not p: return {"tp": 0, "fp": len(p), "fn": len(g), "miou": float("nan")}
    iou = coco_mask.iou(p, g, [0] * len(g))
    used, tp, ious = set(), 0, []
    for pi in np.argsort(-iou.max(1)):
        gi = int(np.argmax(iou[pi]))
        if iou[pi, gi] >= iou_thr and gi not in used: used.add(gi); tp += 1; ious.append(float(iou[pi, gi]))
    return {"tp": tp, "fp": len(p) - tp, "fn": len(g) - tp, "miou": float(np.mean(ious)) if ious else float("nan")}

def binary_metrics(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, bool)
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum()); tn = int((~y & ~p).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "accuracy": (tp + tn) / max(len(y), 1), "n": int(len(y))}

def summarise_counts(truth, pred, per_img_mask=None):
    m = truth.merge(pred, on="image_id", suffixes=("_gt", "_pred"))
    cols = [c for c in ("spikelets_total", "side1_total", "side2_total") if f"{c}_pred" in m]
    out = {"n_scored": int(len(m)), "n_missing_predictions": int(len(set(truth.image_id) - set(pred.image_id))),
           "overall": {c: count_metrics(m, c) for c in cols}, "strata": {}}
    for name, vals in STRATA:
        for v in vals:
            sub = m[m["tags"].str.contains(v, regex=False)]
            if len(sub): out["strata"][f"{name}={v}"] = {c: count_metrics(sub, c) for c in cols}
    for flag, name in (("any_fragmented", "fragmented"), ("any_occluded", "occluded")):
        for v in (True, False):
            sub = m[m[flag] == v]
            if len(sub): out["strata"][f"{name}={'yes' if v else 'no'}"] = {c: count_metrics(sub, c) for c in cols}
    if per_img_mask:
        tp = sum(d["tp"] for d in per_img_mask.values()); fp = sum(d["fp"] for d in per_img_mask.values()); fn = sum(d["fn"] for d in per_img_mask.values())
        ious = [d["miou"] for d in per_img_mask.values() if d["miou"] == d["miou"]]
        out["mask@0.5"] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                           "f1": 2 * tp / max(2 * tp + fp + fn, 1), "mean_matched_iou": float(np.mean(ious)) if ious else None}
    return m, out

def view_summary(df, col, lo, hi):
    cls = lambda r: "frontal" if r < lo else ("side" if r > hi else "intermediate")
    sub = df.dropna(subset=[col]).copy(); sub["rule"] = sub[col].map(cls)
    tagged = sub[sub.view_gt != "intermediate"]
    desc = sub.groupby("view_gt")[col].describe()[["count", "mean", "25%", "50%", "75%"]].round(3)
    return {"n": int(len(sub)), "thresholds": [lo, hi], "acc_3class": float((sub.view_gt == sub.rule).mean()),
            "acc_tagged_only_2class": float((tagged.view_gt == tagged.rule).mean()) if len(tagged) else None,
            "confusion(rows=gt, cols=rule)": pd.crosstab(sub.view_gt, sub.rule).to_dict(),
            "frontality_by_gt_view": desc.to_dict()}

def best_threshold(df, col="frontality"):
    """Single cut between frontal and side on tagged spikes, maximising balanced accuracy."""
    t = df[(df.view_gt != "intermediate")].dropna(subset=[col])
    if len(t) < 4: return None
    best = None
    for thr in np.unique(np.round(t[col], 3)):
        pred_side = t[col] > thr; y = t.view_gt == "side"
        tpr = float((pred_side & y).sum() / max(y.sum(), 1)); tnr = float((~pred_side & ~y).sum() / max((~y).sum(), 1))
        ba = (tpr + tnr) / 2
        if best is None or ba > best["balanced_acc"]: best = {"threshold": float(thr), "balanced_acc": ba, "tpr_side": tpr, "tnr_frontal": tnr}
    return best

# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["truth", "score", "visibility", "view"])
    ap.add_argument("--parquet"); ap.add_argument("--coco"); ap.add_argument("--out", default="gwhs_eval_out")
    ap.add_argument("--limit", type=int); ap.add_argument("--no-fragmentation", action="store_true")
    ap.add_argument("--pred-counts"); ap.add_argument("--pred-yolo")
    ap.add_argument("--names", default="peduncle,side1_under,side2_under,side1,side2,terminal,terminal_under")
    ap.add_argument("--view-lo", type=float, default=0.5); ap.add_argument("--view-hi", type=float, default=0.85)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    # pass 1: per-image truth (streams; masks decoded one object at a time only for fragmentation)
    frag = not a.no_fragmentation and a.cmd in ("truth", "score")
    truth, inst = truth_tables(load_images(a), fragmentation=frag, keep_instances=(a.cmd == "truth"))
    truth.to_csv(out / "truth_per_spike.csv", index=False)
    if len(inst): inst.to_csv(out / "truth_per_instance.csv", index=False)
    print(f"{len(truth)} spikes, {int(truth[CLASS_COLS].sum().sum())} instances")
    if a.cmd == "truth":
        if frag: print(f"fragmented instances: {(inst.n_components > 1).mean():.1%}; by class: "
                       f"{inst.groupby('cat')['n_components'].apply(lambda s: float((s > 1).mean())).round(3).to_dict()}")
        print(f"occluded instances: {inst.occluded.mean():.1%} ({int(inst.occluded.sum())}); images with any occluded: {int(truth.any_occluded.sum())}")
        print("symptoms:", inst.symptom.value_counts().to_dict())
        print("view tags:", truth.view_gt.value_counts().to_dict())
        print(f"fully visible (peduncle+terminal annotated): {int((truth.has_peduncle & truth.has_terminal).sum())}/{len(truth)} | "
              f"tagged Entirely_visible: {int(truth.tags.str.contains('Entirely_visible').sum())}/{len(truth)}")
        print("spikelets per spike:", truth.spikelets_total.describe()[["mean", "min", "50%", "max"]].round(1).to_dict())
        return

    if a.cmd == "view":
        rep = {"rule_on_gt_masks": view_summary(truth, "frontality", a.view_lo, a.view_hi),
               "best_single_threshold_on_gt": best_threshold(truth)}
        if a.pred_yolo:
            sizes = {r.image_id: (r.h, r.w) for r in truth.itertuples()}
            pc = pred_counts_from_objs(read_pred_yolo(a.pred_yolo, a.names.split(","), sizes))
            tv = truth.merge(pc[["image_id", "frontality_pred"]], on="image_id")
            rep["rule_on_predicted_masks"] = view_summary(tv, "frontality_pred", a.view_lo, a.view_hi)
        json.dump(rep, open(out / "view_summary.json", "w"), indent=1); print(json.dumps(rep, indent=1)); return

    # predictions
    if a.pred_counts: pred = read_pred_counts(a.pred_counts); preds = None
    elif a.pred_yolo:
        sizes = {r.image_id: (r.h, r.w) for r in truth.itertuples()}
        preds = read_pred_yolo(a.pred_yolo, a.names.split(","), sizes); pred = pred_counts_from_objs(preds)
    else: sys.exit("give --pred-counts or --pred-yolo")

    if a.cmd == "visibility":
        if preds is None: sys.exit("visibility needs --pred-yolo (per-class predictions)")
        t = truth.merge(pred, on="image_id"); t["pred_visible"] = (t.pred_peduncle >= 1) & (t.pred_terminal >= 1)
        t["gt_struct"] = t.has_peduncle & t.has_terminal; t["gt_tag"] = t.tags.str.contains("Entirely_visible", regex=False)
        rep = {"vs_structure_gt": binary_metrics(t.gt_struct, t.pred_visible), "vs_tag_gt": binary_metrics(t.gt_tag, t.pred_visible),
               "gt_agreement(struct vs tag)": binary_metrics(t.gt_tag, t.gt_struct)}
        t.to_csv(out / "visibility_per_image.csv", index=False); json.dump(rep, open(out / "visibility_summary.json", "w"), indent=1)
        print(json.dumps(rep, indent=1)); return

    # score: counts always; masks when YOLO given (second streaming pass over GT, one image at a time)
    per_mask = None
    if preds is not None:
        per_mask = {}
        for i, im in enumerate(load_images(a)):
            if im["image_id"] in preds: per_mask[im["image_id"]] = mask_metrics(im["objects"], preds[im["image_id"]])
            progress(i)
    m, summary = summarise_counts(truth, pred, per_mask)
    m.to_csv(out / "scores_per_image.csv", index=False); json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary["overall"], indent=1)); print("mask@0.5:", summary.get("mask@0.5")); print("strata:", list(summary["strata"]))

if __name__ == "__main__": main()
