# GWHS evaluation harness

Scores any spikelet model against the GWHS ground truth. Count metrics, mask metrics, and breakdowns by tag.

## Inputs
- Ground truth: the HF sample parquet (`examples/train-00000-of-00001.parquet`) **or** a COCO instances JSON of the full export (`--coco annotations.json`).
- Predictions, one of:
  - `--pred-counts preds.csv` — columns `image_id,spikelets_total[,side1_total,side2_total]` (any model, any framework)
  - `--pred-yolo labels_dir --names cls0,cls1,...` — YOLO-seg `.txt` polygons, one file per image; also gives mask metrics

## Run
```bash
pip install pycocotools scipy            # once
python gwhs_eval.py truth --parquet examples/train-00000-of-00001.parquet
python gwhs_eval.py score --parquet examples/train-00000-of-00001.parquet --pred-counts preds.csv
python gwhs_eval.py score --parquet ... --pred-yolo runs/predict/labels --names peduncle,side1_under,side2_under,side1,side2,terminal
```

## Outputs (`gwhs_eval_out/`)
- `truth_per_spike.csv` — per image: side1 / side2 / terminal / peduncle counts, totals, visibility flags, n fragmented instances, tags
- `truth_per_instance.csv` — per annotation: class, area, connected components
- `scores_per_image.csv` — GT vs prediction per image
- `summary.json` — MAE / bias / RMSE / exact / within±1 for total, side1, side2; the same per stratum
  (Field/Labo, healthy/stress, frontal/side view, entirely visible/partially hidden, fragmented/not);
  and for YOLO input: precision / recall / F1 at IoU≥0.5 and mean matched IoU, spikelets only

## Conventions
- Side 1 / side 2 follow the labelling guide (side 1 = majority-visible side). Underdeveloped spikelets count toward their side.
- `spikelets_total` = side1 + side2 + terminal; peduncle is excluded.
- Ground truth is the **original RLE**, not bridged polygons, so RLE→polygon conversion loss shows up in the mask IoU rather than being hidden.
- Class names are normalised, so `spikelet_-_side1`, `spikelet _-_underdeveloped_side1`, `side1` etc. all map correctly.

## Sanity check on the 10-image sample
Removing one GT spikelet per image and scoring the rest gives bias −1.0, precision 1.0, recall 0.947, mean IoU 0.937 — as expected.
Fragmentation: 10.6 % of instances (side 2: 20 %, side 1: 4.8 %), consistent with the full-set figure of 10.7 %.
