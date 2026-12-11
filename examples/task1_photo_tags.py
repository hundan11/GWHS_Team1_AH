#!/usr/bin/env python
"""Task 1: one row per photo with its tags.

Reads only the photo names and tags from the dataset's .parquet files (no photos are opened)
and writes out_task1/photo_tags.csv with one 0/1 column per tag. The table is used to look at
classifier results by tag (good_quality, low_quality, Field, Labo, Partially_hidden, ...).

Run from the repo folder:
    python examples/task1_photo_tags.py
"""
import argparse
import json
import sys
from numbers import Integral
from pathlib import Path

import pandas as pd

DATA = "/home/renku/work/project-storage/GWHS_v1.0/data/"
# tag order as printed in the dataset card (README.md); used only if the files do not carry the names
CARD_TAGS = ["All_spikelets_visible", "Anthers_visible", "Bent_wheat_ears", "Entirely_visible", "Field", "Labo",
             "Partially_hidden", "frontal_view", "good_quality", "healthy", "low_quality", "side_view", "stress"]


def stop(msg):
    print("\nSTOPPED: " + msg)
    sys.exit(1)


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


def main():
    ap = argparse.ArgumentParser(description="Write one row per photo with its tags.")
    ap.add_argument("--data", default=DATA, help="folder with the dataset's .parquet files")
    ap.add_argument("--out", default="out_task1", help="folder for photo_tags.csv")
    a = ap.parse_args()
    try:
        import pyarrow.parquet as pq
    except ImportError:
        stop("the Python package pyarrow is missing. Run this line, then run the script again:\n    pip install pyarrow")
    d = Path(a.data).expanduser()
    files = sorted(d.glob("*.parquet")) or sorted(d.glob("data/*.parquet"))
    if not files:
        stop(f"no .parquet files found in {d}. Give the dataset folder with --data.")
    names = tag_names(pq.ParquetFile(files[0]))
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["image_id", "tags"]).to_pydict()
        for iid, tags in zip(t["image_id"], t["tags"]):
            tg = {names[int(v)] if isinstance(v, Integral) else str(v) for v in (tags or []) if v is not None}
            rows.append({"dataset_index": len(rows), "image_id": str(iid), **{n: int(n in tg) for n in names},
                         "other_tags": "|".join(sorted(tg - set(names)))})
    table = pd.DataFrame(rows)
    if not table["other_tags"].any():
        table = table.drop(columns="other_tags")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "photo_tags.csv", index=False)

    print(f"Photos: {len(table):,} in {len(files)} dataset files.")
    print("Photos with each tag:")
    for n in names:
        print(f"  {n:<24}{int(table[n].sum()):>6,}")
    if {"good_quality", "low_quality", "side_view", "frontal_view"} <= set(names):
        quality = table["good_quality"].map({1: "good_quality"}).fillna(table["low_quality"].map({1: "low_quality"})).fillna("no quality tag")
        both = int(((table["good_quality"] == 1) & (table["low_quality"] == 1)).sum())
        view = table["side_view"].map({1: "side_view"}).fillna(table["frontal_view"].map({1: "frontal_view"})).fillna("no view tag")
        print("\nQuality tag by view tag (number of photos):")
        print(pd.crosstab(quality.rename("quality"), view.rename("view"), margins=True, margins_name="all").to_string())
        if both:
            print(f"Note: {both} photos carry both good_quality and low_quality; they are counted as good_quality above.")
    print(f"\nWrote {out / 'photo_tags.csv'} (photo names and tags only, no photos and no links).")


if __name__ == "__main__":
    main()
