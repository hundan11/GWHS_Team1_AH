"""Pull GWHS annotations from the Global Wheat BioHackathon API into a COCO JSON
that gwhs_eval.py can read (--coco). Annotation reads do NOT count against the
inference quota, so this is free to run on the whole dataset.

Key: read from env GLOBAL_WHEAT_API_KEY, or from the Renku secret file
/secrets/GLOBAL_WHEAT_API_KEY. Never hard-code or print it.

Usage
-----
  python gwhs_api_pull.py                       # lists datasets, pulls 'gwhs' if served, else 'gwhs-temp'
  python gwhs_api_pull.py --dataset gwhs-temp   # force a dataset
  python gwhs_api_pull.py --probe               # only print the shape of one listing entry + one row, no pull

Output: api_cache/<dataset>/rows/<row>.json (raw), api_cache/<dataset>.coco.json (for the harness)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

API = os.environ.get("GLOBAL_WHEAT_API", "https://api.global-wheat.com")

def load_key():
    k = os.environ.get("GLOBAL_WHEAT_API_KEY")
    if not k and Path("/secrets/GLOBAL_WHEAT_API_KEY").exists():
        k = Path("/secrets/GLOBAL_WHEAT_API_KEY").read_text().strip()
    if not k:
        sys.exit("No key. In the terminal: export GLOBAL_WHEAT_API_KEY='<paste at prompt>'  (or add it as a Renku session secret)")
    return k

S = requests.Session()

def get(path, **params):
    for attempt in range(8):
        r = S.get(f"{API}{path}", params=params, timeout=90)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 502, 503, 504):
            time.sleep(float(r.headers.get("Retry-After", 2 * (attempt + 1)))); continue
        raise SystemExit(f"HTTP {r.status_code} on {path}: {r.text[:300]}")
    raise SystemExit(f"gave up on {path}")

def short(obj, n=600):
    """JSON preview with long strings (RLE counts) elided."""
    def trim(x):
        if isinstance(x, dict): return {k: trim(v) for k, v in x.items()}
        if isinstance(x, list): return [trim(v) for v in x[:3]] + (["..."] if len(x) > 3 else [])
        if isinstance(x, str) and len(x) > 60: return x[:40] + f"...(+{len(x)-40} chars)"
        return x
    return json.dumps(trim(obj), indent=1)[:n]

def list_rows(ds):
    rows, cursor = [], None
    while True:
        page = get(f"/datasets/{ds}/images", **({"cursor": cursor} if cursor else {}))
        items = page.get("images") or page.get("items") or page.get("rows") or []
        rows.extend(items)
        cursor = page.get("next_cursor")
        if not cursor: break
    return rows, page

def row_id(entry):
    for k in ("row", "index", "id"):
        if k in entry: return entry[k]
    raise SystemExit(f"cannot find row id in listing entry: {list(entry)}")

def pick(d, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None: return d[k]
    return default

def to_coco(ds, desc, rows_json):
    # category names: dataset description first, else whatever the objects carry
    classes = pick(desc, "classes", "categories", default=[])
    names = {}
    if isinstance(classes, list):
        for i, c in enumerate(classes):
            if isinstance(c, dict): names[pick(c, "id", "index", default=i)] = pick(c, "name", "label", default=str(i))
            else: names[i] = str(c)
    elif isinstance(classes, dict):
        names = {int(k) if str(k).isdigit() else k: v for k, v in classes.items()}
    images, anns, cat_ids = [], [], {}
    def cat_id(name):
        if name not in cat_ids: cat_ids[name] = len(cat_ids) + 1
        return cat_ids[name]
    aid = 1
    for r in rows_json:
        rid = pick(r, "row", "index", "id")
        fn = pick(r, "name", "file_name", "image", "image_id", default=f"{ds}_{rid}")
        w, h = pick(r, "width", "w"), pick(r, "height", "h")
        tags = pick(r, "tags", "labels", default=[]) or []
        tags = [str(names.get(t, t)) if not isinstance(t, str) else t for t in tags]
        images.append({"id": rid, "file_name": str(fn), "width": w, "height": h, "tags": tags, "row": rid})
        for o in pick(r, "objects", "annotations", "instances", default=[]):
            cat = pick(o, "category_name", "label", "class", "name")
            if cat is None:
                c = pick(o, "category", "category_id", "class_id")
                cat = names.get(c, str(c))
            seg = pick(o, "rle", "segmentation")
            if seg is None: continue
            if isinstance(seg, dict) and isinstance(seg.get("counts"), bytes): seg["counts"] = seg["counts"].decode()
            if isinstance(seg, dict) and "size" in seg and (not w or not h): h, w = seg["size"]
            anns.append({"id": aid, "image_id": rid, "category_id": cat_id(str(cat)), "segmentation": seg,
                         "area": pick(o, "area", default=0), "bbox": pick(o, "bbox", default=[]), "iscrowd": 0,
                         **({"attributes": o["attributes"]} if "attributes" in o else {})})
            aid += 1
    cats = [{"id": i, "name": n} for n, i in cat_ids.items()]
    return {"images": images, "annotations": anns, "categories": cats}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset"); ap.add_argument("--probe", action="store_true")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="api_cache")
    a = ap.parse_args()
    S.headers["X-API-Key"] = load_key()

    dsets = get("/datasets")
    entries = dsets.get("datasets", dsets) if isinstance(dsets, dict) else dsets
    print("datasets served:")
    for d in entries:
        print("  ", json.dumps(d)[:200] if isinstance(d, dict) else d)
    ids = [pick(d, "id", "name") if isinstance(d, dict) else d for d in entries]
    ds = a.dataset or ("gwhs" if "gwhs" in ids else "gwhs-temp")
    print(f"\n-> using dataset: {ds}\n")

    desc = get(f"/datasets/{ds}")
    print("dataset description:\n", short(desc, 1500), "\n")

    listing, lastpage = list_rows(ds)
    print(f"listing: {len(listing)} images; first entry:\n", short(listing[0] if listing else lastpage), "\n")
    if not listing: sys.exit("empty listing")

    r0 = get(f"/datasets/{ds}/images/{row_id(listing[0])}")
    print("first row:\n", short(r0, 1500), "\n")
    if a.probe: return

    cache = Path(a.out) / ds / "rows"; cache.mkdir(parents=True, exist_ok=True)
    todo = [row_id(e) for e in listing if not (cache / f"{row_id(e)}.json").exists()]
    print(f"fetching {len(todo)} rows ({len(listing) - len(todo)} cached) with {a.workers} workers ...")
    def fetch(rid):
        j = get(f"/datasets/{ds}/images/{rid}"); j.setdefault("row", rid)
        (cache / f"{rid}.json").write_text(json.dumps(j)); return rid
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(fetch, rid) for rid in todo]):
            f.result(); done += 1
            if done % 200 == 0: print(f"  {done}/{len(todo)}")
    rows_json = [json.loads(p.read_text()) for p in sorted(cache.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)]
    coco = to_coco(ds, desc, rows_json)
    outp = Path(a.out) / f"{ds}.coco.json"; outp.write_text(json.dumps(coco))
    print(f"\nwrote {outp}: {len(coco['images'])} images, {len(coco['annotations'])} annotations, "
          f"categories = {[c['name'] for c in coco['categories']]}")
    print(f"\nnext:  python examples/gwhs_eval.py view --coco {outp} --out out_view_{ds}")

if __name__ == "__main__":
    main()
