"""Task 1, step 3: the view measures on a trained model's predicted masks (Mask2Former R50 test predictions).

Inputs
  --gt     COCO ground truth for the test images (gwhs_test.json)
  --pred   COCO-style predictions (R50_structure_all_test_predictions.json): a list of
           {image_id, category_id, score, segmentation (RLE)} (also accepts {"annotations": [...]})
  --api    api_cache/gwhs.coco.json from gwhs_api_pull.py: supplies the view / Lab / Field tags,
           and the non-test spikes on which the cuts are fitted

What it reports, on the tagged test spikes
  * view accuracy from GROUND-TRUTH masks and from PREDICTED masks, for
      ratio      = median area of side-2 / side-1 spikelets (uses the predicted classes)
      neighbour  = median over adjacent spikelets of min/max area (uses no classes)
    with the cut fitted on ground truth of the NON-test spikes (so nothing is tuned on test)
  * Lab / Field split, and a sweep over the prediction score threshold
  * spikelet counts per spike: predicted vs ground truth (MAE, bias)

  python examples/task1_predictions.py --gt kaiyu/r50_test_results/gwhs_test.json \
      --pred kaiyu/r50_test_results/R50_structure_all_test_predictions.json \
      --api api_cache/gwhs.coco.json --out out_task1c
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from pycocotools import mask as cm
sys.path.insert(0, str(Path(__file__).parent))
from task1_view_report import fit_cut, score
from task1_classfree import measures, bbox_centre, view_of
from gwhs_eval import norm_cat, SIDE1, SIDE2, TERM

def rle_of(seg, h, w):
    if isinstance(seg, dict):
        r = dict(seg)
        if isinstance(r["counts"], str): r["counts"] = r["counts"].encode()
        elif isinstance(r["counts"], list): r = cm.frPyObjects(r, h, w)     # uncompressed RLE
        return r
    return cm.merge(cm.frPyObjects(seg, h, w))                               # polygons

def ratio_measure(objs):
    a1 = [o["area"] for o in objs if o["cat"] in SIDE1]; a2 = [o["area"] for o in objs if o["cat"] in SIDE2]
    return float(np.median(a2) / np.median(a1)) if a1 and a2 else float("nan")

def per_image(objs):
    sp = [o for o in objs if o["cat"] != "peduncle"]
    m = measures([o["area"] for o in sp], [bbox_centre(o["bbox"]) for o in sp]) if sp else {"neighbour": np.nan, "n_objects": 0}
    return {"ratio": ratio_measure(sp), "neighbour": m["neighbour"], "n_spikelets": len(sp),
            "n_side1": sum(o["cat"] in SIDE1 for o in sp), "n_side2": sum(o["cat"] in SIDE2 for o in sp),
            "has_peduncle": any(o["cat"] == "peduncle" for o in objs), "has_terminal": any(o["cat"] in TERM for o in sp)}

def nms(objs, thr):
    """Drop a prediction whose mask overlaps a higher-scored kept one (IoU > thr), whatever the class."""
    if thr is None or len(objs) < 2: return objs
    objs = sorted(objs, key=lambda o: -o["score"]); keep = []
    for o in objs:
        if keep and cm.iou([o["rle"]], [k["rle"] for k in keep], [0] * len(keep)).max() > thr: continue
        keep.append(o)
    return keep

def evaluate(df, col, cut, label):
    t = df[df.view_gt.isin(["frontal", "side"])].dropna(subset=[col]); t = t[t[col] > 0]
    if t.view_gt.nunique() < 2: return {"label": label, "n": int(len(t)), "note": "one class only"}
    r = score(t[col].values, (t.view_gt == "side").values, cut)
    out = {"label": label, "n": int(len(t)), "n_unscorable": int((df.view_gt.isin(["frontal", "side"])).sum() - len(t)),
           "balanced_acc": r["balanced_acc"], "side_recall": r["side_recall"], "frontal_recall": r["frontal_recall"]}
    for env in ("Lab", "Field"):
        e = t[t.env == env]
        if e.view_gt.nunique() == 2: out[env] = score(e[col].values, (e.view_gt == "side").values, cut)["balanced_acc"]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--api", required=True)
    ap.add_argument("--out", default="out_task1c"); ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--nms", type=float, default=0.5, help="mask IoU above which a lower-scored duplicate is dropped; 0 = off")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    # ---- ground truth for the test images
    gt = json.load(open(a.gt)); cats = {c["id"]: norm_cat(c["name"]) for c in gt["categories"]}
    imgs = {im["id"]: im for im in gt["images"]}
    gt_objs = {i: [] for i in imgs}
    for an in gt["annotations"]:
        gt_objs[an["image_id"]].append({"cat": cats[an["category_id"]], "area": float(an["area"]), "bbox": an["bbox"]})

    # ---- predictions
    raw = json.load(open(a.pred))
    if isinstance(raw, dict):
        print("prediction file keys:", list(raw)[:10]); raw = raw.get("annotations") or raw.get("predictions") or next(v for v in raw.values() if isinstance(v, list))
    p0 = raw[0]; print(f"predictions: {len(raw)}; fields: {list(p0)}")
    print("  example:", {k: (v if not isinstance(v, (dict, list)) else type(v).__name__) for k, v in p0.items()})
    pc = sorted({p["category_id"] for p in raw}); print("  prediction category ids:", pc, "| GT category ids:", sorted(cats))
    catmap = cats if set(pc) <= set(cats) else dict(zip(range(len(cats)), [cats[k] for k in sorted(cats)]))
    if catmap is not cats: print("  note: prediction ids are 0-based; mapped onto GT categories in order")
    scores = np.array([p["score"] for p in raw]); print(f"  scores: min {scores.min():.2f}, median {np.median(scores):.2f}; above 0.5: {(scores > 0.5).sum()}")
    by_img = {}
    for p in raw: by_img.setdefault(p["image_id"], []).append(p)
    missing = [i for i in imgs if i not in by_img]; unknown = [i for i in by_img if i not in imgs]
    print(f"  test images with no predictions: {len(missing)}; prediction image ids not in GT: {len(unknown)}")

    def pred_objs(i, thr, nms_thr):
        im = imgs[i]; objs = []
        for p in by_img.get(i, []):
            if p["score"] < thr: continue
            r = rle_of(p["segmentation"], im["height"], im["width"])
            objs.append({"cat": catmap[p["category_id"]], "score": p["score"], "rle": r, "area": float(cm.area(r)),
                         "bbox": [float(v) for v in cm.toBbox(r)]})
        return nms(objs, nms_thr or None)

    # ---- tags from the API annotations, joined on the image file name
    api = json.load(open(a.api)); acat = {c["id"]: norm_cat(c["name"]) for c in api["categories"]}
    names = pd.Series([Path(im["file_name"]).name for im in api["images"]])
    dup = set(names[names.duplicated()]); tagrow = {}
    for im in api["images"]:
        tags = [str(t) for t in im.get("tags", [])]
        tagrow[Path(im["file_name"]).name] = {"api_id": im["id"], "view_gt": view_of(tags), "env": "Field" if "Field" in tags else ("Lab" if "Labo" in tags else ""),
                                              "hidden": "Partially_hidden" in tags}
    test_names = {Path(im["file_name"]).name for im in imgs.values()}
    print(f"\ntest images: {len(imgs)}; matched to API tags by file name: {len(test_names & set(tagrow))}; ambiguous (duplicate names in dataset): {len(test_names & dup)}")

    # ---- cuts fitted on ground truth of the NON-test spikes
    aobjs = {}
    for an in api["annotations"]: aobjs.setdefault(an["image_id"], []).append({"cat": acat[an["category_id"]], "area": float(an["area"]), "bbox": an["bbox"]})
    rows = []
    for name, t in tagrow.items():
        if name in test_names or name in dup or t["view_gt"] == "intermediate": continue
        rows.append({"view_gt": t["view_gt"], **per_image(aobjs.get(t["api_id"], []))})
    tr = pd.DataFrame(rows); cuts = {}
    for col in ("ratio", "neighbour"):
        s = tr.dropna(subset=[col]); s = s[s[col] > 0]; cuts[col] = float(fit_cut(s[col].values, (s.view_gt == "side").values))
    print(f"cuts fitted on {len(tr)} tagged non-test spikes (ground truth): ratio {cuts['ratio']:.3f}, neighbour {cuts['neighbour']:.3f}")

    # ---- per-image table at the main threshold
    def table(thr, nms_thr):
        rws = []
        for i, im in imgs.items():
            name = Path(im["file_name"]).name; t = tagrow.get(name, {"view_gt": "unknown", "env": "", "hidden": False})
            if name in dup: t = {"view_gt": "unknown", "env": "", "hidden": False}
            g = per_image(gt_objs[i]); p = per_image(pred_objs(i, thr, nms_thr))
            rws.append({"image": im["file_name"], "view_gt": t["view_gt"], "env": t["env"], "hidden": t["hidden"],
                        **{f"gt_{k}": v for k, v in g.items()}, **{f"pred_{k}": v for k, v in p.items()}})
        return pd.DataFrame(rws)
    df = table(a.score, a.nms); df.to_csv(out / "per_image.csv", index=False)
    print(f"\ntagged test spikes: frontal {(df.view_gt == 'frontal').sum()}, side {(df.view_gt == 'side').sum()}, untagged {(df.view_gt == 'intermediate').sum()}")

    res = []
    for col in ("ratio", "neighbour"):
        res.append(evaluate(df, f"gt_{col}", cuts[col], f"{col:<9} on ground-truth masks"))
        res.append(evaluate(df, f"pred_{col}", cuts[col], f"{col:<9} on predicted masks   "))
    print(f"\n== view accuracy on test spikes (score >= {a.score}, duplicate removal IoU {a.nms}) ==")
    for r in res:
        if "balanced_acc" not in r: print("  ", r); continue
        print(f"  {r['label']}  n={r['n']:<4} balanced acc {r['balanced_acc']:.3f} (side {r['side_recall']:.3f}, frontal {r['frontal_recall']:.3f})"
              f"  Lab {r.get('Lab', float('nan')):.3f} Field {r.get('Field', float('nan')):.3f}  unscorable {r['n_unscorable']}")

    # ---- counts
    e = df.pred_n_spikelets - df.gt_n_spikelets
    cnt = {"spikelets_MAE": float(e.abs().mean()), "bias": float(e.mean()), "exact": float((e == 0).mean()), "within1": float((e.abs() <= 1).mean()),
           "side1_MAE": float((df.pred_n_side1 - df.gt_n_side1).abs().mean()), "side2_MAE": float((df.pred_n_side2 - df.gt_n_side2).abs().mean())}
    print(f"\n== spikelet counts per spike, predicted vs ground truth ({len(df)} test spikes) ==")
    print(f"  total: MAE {cnt['spikelets_MAE']:.2f}, bias {cnt['bias']:+.2f}, exact {cnt['exact']:.1%}, within 1: {cnt['within1']:.1%}; side-1 MAE {cnt['side1_MAE']:.2f}, side-2 MAE {cnt['side2_MAE']:.2f}")
    for env in ("Lab", "Field"):
        s = df[df.env == env]; ee = s.pred_n_spikelets - s.gt_n_spikelets
        if len(s): print(f"  {env}: n={len(s)}, MAE {ee.abs().mean():.2f}, bias {ee.mean():+.2f}")

    # ---- sweep
    print("\n== sweep (predicted masks) ==")
    sweep = []
    for thr in (0.3, 0.5, 0.7):
        for n in (0.0, a.nms):
            d = table(thr, n); ee = d.pred_n_spikelets - d.gt_n_spikelets
            r1 = evaluate(d, "pred_ratio", cuts["ratio"], ""); r2 = evaluate(d, "pred_neighbour", cuts["neighbour"], "")
            sweep.append({"score": thr, "nms": n, "ratio_acc": r1.get("balanced_acc"), "neighbour_acc": r2.get("balanced_acc"),
                          "count_MAE": float(ee.abs().mean()), "count_bias": float(ee.mean())})
            print(f"  score>={thr} nms={n}: ratio {r1.get('balanced_acc', float('nan')):.3f}, neighbour {r2.get('balanced_acc', float('nan')):.3f}, count MAE {ee.abs().mean():.2f} (bias {ee.mean():+.2f})")
    json.dump({"cuts": cuts, "view": res, "counts": cnt, "sweep": sweep}, open(out / "summary.json", "w"), indent=1)
    print(f"\nsaved: {out}/per_image.csv, {out}/summary.json")

if __name__ == "__main__": main()
