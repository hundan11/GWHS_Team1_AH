# Task 1 (frontal vs side view): how to reproduce

Run in a Renku session terminal (2 CPU / 4 GB is enough). About 12 minutes, plus the optional SAM test.

## 1. Get the code
```bash
cd ~/work/GWHS_Team1_AH
git fetch origin
git checkout tammy/eval-harness
pip install pycocotools scipy -q
```

## 2. Set the API key
Run this line on its own, paste the key at the blank prompt, press Enter. The key is never written to a file.
```bash
read -rs GLOBAL_WHEAT_API_KEY && export GLOBAL_WHEAT_API_KEY
```

## 3. Pull the annotations (about 5 min, no inference quota used)
```bash
python examples/gwhs_api_pull.py
```
Expected: `wrote api_cache/gwhs.coco.json: 3600 images, 70077 annotations`

## 4. Ground-truth table (about 2 min)
```bash
python examples/gwhs_eval.py truth --coco api_cache/gwhs.coco.json --out out_full
```
Expected: 3600 spikes, 70077 instances, 10.7% fragmented; view tags side 1592, intermediate 1372, frontal 636.

## 5. View measure using the side labels
```bash
python examples/task1_view_report.py out_full/truth_per_spike.csv --rows api_cache/gwhs/rows --out out_task1
```
Expected: cut about 0.61; cross-validated balanced accuracy 0.981 +/- 0.007; Lab 0.990, Field 0.971; 37 disagreements.
Outputs: `out_task1/task1_frontality.png`, `task1_summary.json`, `task1_candidate_mistags.csv`, `task1_untagged_proposed.csv`.

## 6. View measure without side labels
```bash
python examples/task1_classfree.py gt --coco api_cache/gwhs.coco.json --out out_task1b
```
Expected: neighbour 0.973 +/- 0.008 (Lab 0.983, Field 0.965); parity 0.944; q25_q75 0.915.

## 7. Optional: SAM 3.1 zero-shot test (about 136 inference calls on the team key)
```bash
python examples/task1_classfree.py probe --coco api_cache/gwhs.coco.json --out out_task1b
python examples/task1_classfree.py predict --coco api_cache/gwhs.coco.json --per-class 30 --conf 0.1 --min-score 0.2 --out out_task1b_sam
```
Expected: SAM finds a median of about 4 spikelets per spike (truth about 19) and view accuracy is about 0.75 on the spikes it can score. At the default threshold (0.5) it finds almost nothing.

## Notes
- All accuracies use the annotated (ground-truth) masks. Not yet tested on Mask2Former or YOLO11 predictions.
- `api_cache/` and `out_*/` hold data and results and are not committed. The CSVs contain image links signed with the team's access; do not share them publicly.
- Sessions do not share files: each person runs steps 1 to 3 in their own session.
