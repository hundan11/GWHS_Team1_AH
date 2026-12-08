"""GWHS offline starter — needs NO API key.
Reads the 10-image GWHS_v1.0_sample parquet shipped in the SDSC repo
(examples/train-00000-of-00001.parquet), decodes the COCO RLE masks and
builds the per-spike ground-truth table that any model (YOLO11, SAM3.1 via
the API, ...) can be scored against.

Usage:  python gwhs_offline_eval.py path/to/train-00000-of-00001.parquet
"""
import sys, json
import numpy as np, pandas as pd
from pycocotools import mask as coco_mask

# Category ids — confirmed from GlobalWheat/GWHS_v1.0_sample features (2026-12-08).
# The full dataset adds a 7th class (underdeveloped terminal); extend CATS when it appears.
CATS = {0: "peduncle",
        1: "side1_underdeveloped", 2: "side2_underdeveloped",
        3: "side1", 4: "side2",
        5: "terminal", 6: "terminal_underdeveloped"}
TAGS = ['1','10','3','5','6','7','9','All_spikelets_visible','Bent_wheat_ears','Entirely_visible',
        'Field','Labo','Partially_hidden','frontal_view','good_quality','healthy','side_view','stress']

def decode(obj):
    rle = {"size": list(obj["rle"]["size"]), "counts": obj["rle"]["counts"].encode()}
    return coco_mask.decode(rle).astype(bool)

def per_spike_truth(df):
    rows = []
    for _, r in df.iterrows():
        objs = list(r["objects"])
        counts = {name: 0 for name in CATS.values()}
        n_components = 0
        for o in objs:
            counts[CATS.get(int(o["category"]), f"cat{o['category']}")] += 1
        rows.append({
            "image_id": r["image_id"], "w": r["width"], "h": r["height"],
            **counts,
            "spikelets_total": sum(v for k, v in counts.items() if k != "peduncle"),
            "side1_total": counts["side1"] + counts["side1_underdeveloped"],
            "side2_total": counts["side2"] + counts["side2_underdeveloped"],
            "has_peduncle": counts["peduncle"] > 0,
            "has_terminal": counts["terminal"] + counts["terminal_underdeveloped"] > 0,
            "tags": [TAGS[int(t)] for t in r["tags"]],
        })
    return pd.DataFrame(rows)

def score(truth: pd.DataFrame, pred: pd.DataFrame):
    """pred needs columns image_id, spikelets_total[, side1_total, side2_total]."""
    m = truth.merge(pred, on="image_id", suffixes=("_gt", "_pred"))
    out = {}
    for col in ("spikelets_total", "side1_total", "side2_total"):
        if f"{col}_pred" in m:
            e = m[f"{col}_pred"] - m[f"{col}_gt"]
            out[col] = {"MAE": float(e.abs().mean()), "bias": float(e.mean()),
                        "exact": float((e == 0).mean()), "n": int(len(e))}
    return out

if __name__ == "__main__":
    df = pd.read_parquet(sys.argv[1])
    truth = per_spike_truth(df)
    pd.set_option("display.width", 200)
    print(truth.drop(columns=["tags"]).to_string(index=False))
    truth.to_csv("gwhs_sample_truth.csv", index=False)
    # sanity: decode one mask and check area
    o = df.iloc[0]["objects"][0]; m = decode(o)
    print("\nmask", m.shape, "px =", int(m.sum()), "| bbox", list(map(float, o["bbox"])))
    # demo of the scorer with a dummy prediction (replace with real model output)
    dummy = truth[["image_id"]].assign(spikelets_total=truth.spikelets_total + 1)
    print("\ndummy score:", json.dumps(score(truth, dummy), indent=1))
