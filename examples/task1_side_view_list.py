"""Task 1: a list of the side-view spike images, for training or testing on side view only.

Reads the per-spike table that `gwhs_eval.py truth` writes and puts every image into one of:

  tagged side_view      the annotators tagged it side_view
  ratio (no view tag)   no view tag, but the area ratio (median area of side-2 / side-1
                        spikelets) is above the cut, so it looks like a side view

Frontal-tagged images and untagged images below the cut are left out.
The cut is fitted on the tagged images, as in task1_view_report.py (about 0.61).

Columns of side_view_images.csv
  image_id         file name in the dataset
  api_row          row number in the Global Wheat API (blank without --rows)
  source           "tagged side_view" or "ratio (no view tag)"
  ratio            side-2 / side-1 area ratio; about 1 for a side view, well below 1 for a frontal view
  margin           how far the ratio is above the cut, as a factor (2.0 = twice the cut).
                   Below 1.0 only for tagged images whose ratio disagrees with their tag.
  env, visibility  Lab / Field, Entirely_visible / Partially_hidden (from the tags)
  n_spikelets      annotated spikelets on the spike
  in_test_split    True if the image is in the test split given with --test-json (keep these out of training)

The file holds no image links, so it can be shared inside the team.

  python examples/task1_side_view_list.py out_full/truth_per_spike.csv \
      --rows api_cache/gwhs/rows --test-json kaiyu/r50_test_results/gwhs_test.json --out out_task1
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from task1_view_report import fit_cut


def tag_value(tags, options):
    return next((o for o in options if o in tags), "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth_csv", help="out_full/truth_per_spike.csv from gwhs_eval.py truth")
    ap.add_argument("--rows", help="api_cache/gwhs/rows, to add the API row number")
    ap.add_argument("--test-json", help="COCO file of a test split (e.g. kaiyu/r50_test_results/gwhs_test.json), to flag its images")
    ap.add_argument("--out", default="out_task1")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

    df = pd.read_csv(a.truth_csv); df["tags"] = df["tags"].fillna("")
    n_all = len(df)
    has_ratio = df.frontality.notna() & (df.frontality > 0)
    tagged = df[has_ratio & df.view_gt.isin(["frontal", "side"])]
    cut = float(fit_cut(tagged.frontality.values, (tagged.view_gt == "side").values))

    is_tag = df.view_gt == "side"                                   # kept even if it has no ratio
    is_ratio = (df.view_gt == "intermediate") & has_ratio & (df.frontality > cut)
    s = df[is_tag | is_ratio].copy()
    s["source"] = np.where(s.view_gt == "side", "tagged side_view", "ratio (no view tag)")
    s["ratio"] = s.frontality.round(3)
    s["margin"] = (s.frontality / cut).round(2)
    tagl = s.tags.str.split("|")
    s["env"] = tagl.map(lambda t: "Field" if "Field" in t else ("Lab" if "Labo" in t else ""))
    s["visibility"] = tagl.map(lambda t: tag_value(t, ("Entirely_visible", "Partially_hidden")))
    s["n_spikelets"] = s["spikelets_total"] if "spikelets_total" in s else np.nan

    s["api_row"] = ""
    if a.rows and Path(a.rows).exists():
        files = sorted(Path(a.rows).glob("*.json")); meta = {}
        print(f"reading {len(files)} cached rows for the API row numbers ...")
        for p in files:
            j = json.loads(p.read_text()); meta[j.get("image_id")] = j.get("row")
        s["api_row"] = s.image_id.map(lambda i: meta.get(i, ""))
    elif a.rows:
        print(f"note: {a.rows} not found, api_row left blank")

    s["in_test_split"] = ""
    if a.test_json and Path(a.test_json).exists():
        test = {Path(im["file_name"]).name for im in json.load(open(a.test_json))["images"]}
        s["in_test_split"] = s.image_id.map(lambda i: Path(str(i)).name in test)
    elif a.test_json:
        print(f"note: {a.test_json} not found, in_test_split left blank")

    dup = int(s.image_id.duplicated().sum())
    cols = ["image_id", "api_row", "source", "ratio", "margin", "env", "visibility", "n_spikelets", "in_test_split"]
    s = s.sort_values(["source", "margin"], ascending=[False, False])[cols]
    path = out / "side_view_images.csv"; s.to_csv(path, index=False)

    tag = s[s.source == "tagged side_view"]; rat = s[s.source != "tagged side_view"]
    print(f"\nspikes in table: {n_all}; with a ratio: {int(has_ratio.sum())}; cut fitted on {len(tagged)} tagged spikes: {cut:.3f}")
    print(f"side-view images: {len(s)}")
    print(f"  tagged side_view:     {len(tag):>5}   (Lab {(tag.env == 'Lab').sum()}, Field {(tag.env == 'Field').sum()};"
          f" {(tag.margin < 1).sum()} of them have a ratio below the cut, i.e. the ratio disagrees with the tag)")
    print(f"  ratio (no view tag):  {len(rat):>5}   (Lab {(rat.env == 'Lab').sum()}, Field {(rat.env == 'Field').sum()};"
          f" {(rat.margin >= 1.25).sum()} are at least 1.25x above the cut)")
    if a.test_json and Path(a.test_json).exists():
        print(f"  in the given test split: {int(tag.in_test_split.sum())} tagged, {int(rat.in_test_split.sum())} by ratio  (keep these out of training)")
    if dup: print(f"  note: {dup} file names occur more than once in the dataset; check those rows by api_row")
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()
