"""Task 1, step 2: a view measure that needs NO side-1/side-2 labels, so it can run on predicted masks.

Measure (per spike): order spikelets along the spike's main axis, then for each consecutive pair take
min(area)/max(area); the spike's score is the median over pairs. Side view: neighbours similar (score high).
Frontal view: big front-row spikelet next to a small back-row sliver (score low).
Two alternatives are reported too: odd/even-position area ratio, and the 25th/75th percentile of areas.

  # A) on ground-truth masks with labels hidden (free, no inference):
  python examples/task1_classfree.py gt --coco api_cache/gwhs.coco.json --out out_task1b

  # B) on SAM 3.1 predictions via the API (uses inference quota; cached, resumable):
  python examples/task1_classfree.py predict --coco api_cache/gwhs.coco.json --per-class 30 --out out_task1b
  python examples/task1_classfree.py predict --coco api_cache/gwhs.coco.json --per-class 150 --out out_task1b

Key: env GLOBAL_WHEAT_API_KEY (never in a file).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from task1_view_report import fit_cut, score, cv_cut

MEASURES = ["neighbour", "parity", "q25_q75"]

def view_of(tags):
    return "frontal" if "frontal_view" in tags else ("side" if "side_view" in tags else "intermediate")

def measures(areas, centres):
    """areas: (n,), centres: (n,2) of spikelet masks (no classes needed)."""
    a = np.asarray(areas, float); c = np.asarray(centres, float)
    keep = a > 0; a, c = a[keep], c[keep]
    if len(a) >= 4:                                   # drop a whole-spike mask if the model returned one
        big = a > 5 * np.median(a); a, c = a[~big], c[~big]
    if len(a) < 4: return dict.fromkeys(MEASURES, np.nan) | {"n_objects": int(len(a))}
    cc = c - c.mean(0); _, _, vt = np.linalg.svd(cc, full_matrices=False)
    order = np.argsort(cc @ vt[0]); s = a[order]
    pair = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    odd, even = np.median(s[0::2]), np.median(s[1::2])
    return {"neighbour": float(np.median(pair)), "parity": float(min(odd, even) / max(odd, even)),
            "q25_q75": float(np.percentile(s, 25) / np.percentile(s, 75)), "n_objects": int(len(s))}

def bbox_centre(b): return (b[0] + b[2] / 2, b[1] + b[3] / 2)

def load_gt(coco_path):
    d = json.load(open(coco_path))
    cat = {c["id"]: c["name"] for c in d["categories"]}
    by = {}
    for an in d["annotations"]:
        if "peduncle" in cat[an["category_id"]].lower(): continue
        by.setdefault(an["image_id"], []).append(an)
    rows = []
    for im in d["images"]:
        anns = by.get(im["id"], [])
        m = measures([x["area"] for x in anns], [bbox_centre(x["bbox"]) for x in anns]) if anns else dict.fromkeys(MEASURES, np.nan) | {"n_objects": 0}
        tags = [str(t) for t in im.get("tags", [])]
        rows.append({"row": im.get("row", im["id"]), "image_id": im["file_name"], "view_gt": view_of(tags),
                     "env": "Field" if "Field" in tags else ("Lab" if "Labo" in tags else ""), "n_gt": len(anns), **m})
    return pd.DataFrame(rows)

def evaluate(df, label, cuts=None):
    """Fit + CV per measure on tagged spikes; if `cuts` given, also score with those fixed cuts (transfer)."""
    t = df[df.view_gt.isin(["frontal", "side"])]; rep = {}
    for m in MEASURES:
        s = t.dropna(subset=[m]); s = s[s[m] > 0]
        if s.view_gt.nunique() < 2 or len(s) < 20: rep[m] = {"n": int(len(s)), "note": "too few"}; continue
        x, y = s[m].values, (s.view_gt == "side").values
        cut = fit_cut(x, y); r = {"n": int(len(s)), "cut": float(cut), "in_sample": score(x, y, cut)["balanced_acc"]}
        if len(s) >= 50: cv = cv_cut(x, y); r["cv_balanced_acc"] = cv["balanced_acc_mean"]; r["cv_sd"] = cv["balanced_acc_sd"]
        if cuts and m in cuts: r["with_gt_cut"] = {"cut": cuts[m], **score(x, y, cuts[m])}
        for env in ("Lab", "Field"):
            e = s[s.env == env]
            if e.view_gt.nunique() == 2 and len(e) >= 20: r[env] = score(e[m].values, (e.view_gt == "side").values, cut)["balanced_acc"]
        r["median_by_view"] = s.groupby("view_gt")[m].median().round(3).to_dict(); rep[m] = r
    print(f"\n== {label} ==")
    for m, r in rep.items():
        if "cut" not in r: print(f"  {m:<10} {r}"); continue
        line = f"  {m:<10} n={r['n']:<5} cut {r['cut']:.3f}  in-sample {r['in_sample']:.3f}"
        if "cv_balanced_acc" in r: line += f"  CV {r['cv_balanced_acc']:.3f}+/-{r['cv_sd']:.3f}"
        if "with_gt_cut" in r: line += f"  | with GT cut: {r['with_gt_cut']['balanced_acc']:.3f}"
        line += f"  Lab {r.get('Lab', float('nan')):.3f} Field {r.get('Field', float('nan')):.3f}  medians {r['median_by_view']}"
        print(line)
    return rep

# ---------------------------------------------------------------- API predictions (SAM 3.1, prompt 'spikelet')
def api_predict(row, model, prompt, dataset, cache, session, api, conf=None):
    f = cache / f"{row}.json"
    if f.exists(): return json.loads(f.read_text())
    params = {"prompt": prompt} | ({"confidence_threshold": conf} if conf is not None else {})
    for attempt in range(10):
        r = session.post(f"{api}/models/{model}/predict", params=params,
                         json={"dataset": dataset, "row": int(row)}, timeout=300)
        if r.status_code == 200: f.write_text(r.text); return r.json()
        if r.status_code in (429, 502, 503, 504): time.sleep(float(r.headers.get("Retry-After", 3 * (attempt + 1)))); continue
        raise SystemExit(f"HTTP {r.status_code} row {row}: {r.text[:300]}")
    raise SystemExit(f"gave up on row {row}")

def objects_to_measures(resp, min_score):
    areas, centres = [], []
    for o in resp.get("objects", []):
        if o.get("score") is not None and o["score"] < min_score: continue
        area, bbox = o.get("area"), o.get("bbox")
        if (not area or not bbox) and o.get("rle"):
            from pycocotools import mask as cm
            r = dict(o["rle"]); r["counts"] = r["counts"].encode() if isinstance(r["counts"], str) else r["counts"]
            area = area or float(cm.area(r)); bbox = bbox or [float(v) for v in cm.toBbox(r)]
        if area and bbox: areas.append(area); centres.append(bbox_centre(bbox))
    return measures(areas, centres) if areas else dict.fromkeys(MEASURES, np.nan) | {"n_objects": 0}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gt", "predict", "probe"])
    ap.add_argument("--conf", type=float, help="confidence_threshold sent to the model (default: model's own)")
    ap.add_argument("--coco", required=True); ap.add_argument("--out", default="out_task1b")
    ap.add_argument("--per-class", type=int, default=30, help="tagged spikes per view x environment to predict")
    ap.add_argument("--model", default="sam3.1-meta"); ap.add_argument("--prompt", default="spikelet")
    ap.add_argument("--dataset", default="gwhs"); ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    gt = load_gt(a.coco); gt.to_csv(out / "classfree_gt.csv", index=False)
    rep = {"gt_masks_labels_hidden": evaluate(gt, f"ground-truth masks, labels hidden ({len(gt)} spikes)")}
    gt_cuts = {m: r["cut"] for m, r in rep["gt_masks_labels_hidden"].items() if "cut" in r}
    if a.cmd == "gt":
        json.dump(rep, open(out / "classfree_summary.json", "w"), indent=1); return

    import requests
    key = os.environ.get("GLOBAL_WHEAT_API_KEY") or sys.exit("export GLOBAL_WHEAT_API_KEY first (read -rs)")
    api = os.environ.get("GLOBAL_WHEAT_API", "https://api.global-wheat.com")
    s = requests.Session(); s.headers["X-API-Key"] = key
    def cache_dir(prompt, conf):
        d = Path("api_cache") / f"pred_{a.model}_{prompt.replace(' ', '_')}" / ("conf_default" if conf is None else f"conf_{conf}")
        d.mkdir(parents=True, exist_ok=True); return d
    if a.cmd == "probe":
        # 2 spikes x 4 prompts x 2 thresholds = 16 calls: find a prompt/threshold that returns spikelets
        t = gt[gt.view_gt.isin(["frontal", "side"])]
        picks = [t[t.view_gt == "side"].iloc[0], t[t.view_gt == "frontal"].iloc[0]]
        try: print("model parameters:", json.dumps(s.get(f"{api}/models/{a.model}", timeout=60).json())[:900])
        except Exception as e: print("could not read model description:", e)
        print(f"\n{'prompt':<18}{'conf':<9}" + "".join(f"{p.view_gt + ' row ' + str(p.row) + ' (GT ' + str(p.n_gt) + ')':<28}" for p in picks))
        for prompt in ["spikelet", "wheat spikelet", "grain", "wheat head"]:
            for conf in [None, 0.1]:
                cells = []
                for p in picks:
                    resp = api_predict(p.row, a.model, prompt, a.dataset, cache_dir(prompt, conf), s, api, conf)
                    objs = resp.get("objects", []); sc = [o["score"] for o in objs if o.get("score") is not None]
                    cells.append(f"{len(objs)} objs" + (f", score {min(sc):.2f}-{max(sc):.2f}" if sc else "") + (" W" if resp.get("warnings") else ""))
                print(f"{prompt:<18}{str(conf):<9}" + "".join(f"{c:<28}" for c in cells))
        return
    cache = cache_dir(a.prompt, a.conf)
    old = Path("api_cache") / f"pred_{a.model}_{a.prompt.replace(' ', '_')}"      # move v1 cache files (default threshold) into place
    if a.conf is None:
        for f in old.glob("*.json"): f.rename(cache / f.name)
    tagged = gt[gt.view_gt.isin(["frontal", "side"]) & gt.env.isin(["Lab", "Field"])]
    sample = pd.concat([g.sample(min(a.per_class, len(g)), random_state=a.seed)
                        for _, g in tagged.groupby(["view_gt", "env"])])
    rows = sample.row.tolist(); todo = [r for r in rows if not (cache / f"{r}.json").exists()]
    print(f"\npredicting {len(todo)} spikes with {a.model} (prompt '{a.prompt}'); {len(rows) - len(todo)} already cached")
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(api_predict, r, a.model, a.prompt, a.dataset, cache, s, api, a.conf) for r in todo]):
            f.result(); done += 1
            if done % 20 == 0: print(f"  {done}/{len(todo)}", flush=True)
    resps = {r: json.loads((cache / f"{r}.json").read_text()) for r in rows}
    n_obj = np.array([len(v.get("objects", [])) for v in resps.values()])
    nonempty = next((v for v in resps.values() if v.get("objects")), None)
    print(f"responses: {len(resps)}; with 0 objects: {int((n_obj == 0).sum())}; objects per response: median {np.median(n_obj):.0f}, max {n_obj.max()}")
    print("object keys:", list(nonempty["objects"][0])[:10] if nonempty else "none (every response is empty)")
    if (n_obj == 0).mean() > 0.5:
        sys.exit("More than half the responses are empty: the prompt/threshold does not find spikelets. Run the `probe` command first.")
    pr = []
    for r in rows:
        m = objects_to_measures(json.loads((cache / f"{r}.json").read_text()), a.min_score); pr.append({"row": r, **m})
    pred = sample[["row", "image_id", "view_gt", "env", "n_gt"]].merge(pd.DataFrame(pr), on="row")
    pred.to_csv(out / "classfree_pred.csv", index=False)
    print(f"spikelets found per spike: median {pred.n_objects.median():.0f} (GT median {pred.n_gt.median():.0f}); spikes with <4 found: {int((pred.n_objects < 4).sum())}")
    rep["same_spikes_gt"] = evaluate(gt[gt.row.isin(rows)], f"same {len(rows)} spikes, ground-truth masks")
    rep["predicted_masks"] = evaluate(pred, f"{a.model} predicted masks ({len(pred)} spikes)", cuts=gt_cuts)
    json.dump(rep, open(out / "classfree_summary.json", "w"), indent=1)
    print(f"\nsaved: {out}/classfree_pred.csv, {out}/classfree_summary.json")

if __name__ == "__main__": main()
