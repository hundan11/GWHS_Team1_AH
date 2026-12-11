# Task 1 (frontal vs side view): how to reproduce

Run in a Renku session terminal (2 CPU / 4 GB is enough, no GPU). Steps 1 to 6 take about 12 minutes. Steps 8 to 11 add a few minutes. Step 7 (SAM) is optional.
Steps 12 to 19 take a few minutes more. A one-page summary of the results is in `TASK1_SUMMARY.md`.

## 1. Get the code
```bash
cd ~/work
git clone -b tammy/eval-harness https://github.com/hundan11/GWHS_Team1_AH.git gwhs-task1
cd gwhs-task1
pip install pycocotools scipy -q
```

## 2. Set the API key (run this line on its own, paste the key at the blank prompt, press Enter)
```bash
read -rs GLOBAL_WHEAT_API_KEY && export GLOBAL_WHEAT_API_KEY
```
The key is never written to a file.

## 3. Pull the annotations (about 5 min; does not use the inference quota)
```bash
python examples/gwhs_api_pull.py
```
Expected last line: `wrote api_cache/gwhs.coco.json: 3600 images, 70077 annotations ...`

## 4. Ground-truth table (about 2 min)
```bash
python examples/gwhs_eval.py truth --coco api_cache/gwhs.coco.json --out out_full
```
Expected: 3600 spikes, 70077 instances, 10.7% fragmented; view tags side 1592 / intermediate 1372 / frontal 636.

## 5. View measure using the side labels (seconds)
```bash
python examples/task1_view_report.py out_full/truth_per_spike.csv --rows api_cache/gwhs/rows --out out_task1
```
Expected: cut about 0.61; cross-validated balanced accuracy 0.981 +/- 0.007; Lab 0.990, Field 0.971; 37 disagreements.
Outputs in `out_task1/`: `task1_frontality.png`, `task1_summary.json`, `task1_candidate_mistags.csv`, `task1_untagged_proposed.csv`.

## 6. View measure without side labels (seconds)
```bash
python examples/task1_classfree.py gt --coco api_cache/gwhs.coco.json --out out_task1b
```
Expected: neighbour 0.973 +/- 0.008 (Lab 0.983, Field 0.965); parity 0.944; q25_q75 0.915.

## 7. Optional: SAM 3.1 zero-shot test (uses about 136 inference calls on the team key; several minutes)
```bash
python examples/task1_classfree.py probe --coco api_cache/gwhs.coco.json --out out_task1b
python examples/task1_classfree.py predict --coco api_cache/gwhs.coco.json --per-class 30 --conf 0.1 --min-score 0.2 --out out_task1b_sam
```
Expected: SAM finds a median of about 4 spikelets per spike (truth about 19) at this filter, and view accuracy is about 0.75 on the spikes it can score. At the default threshold (0.5) it finds almost nothing. Responses are cached in `api_cache/`, so re-running with another `--min-score` costs no calls.

## 8. The measures on a trained model's masks (Mask2Former R50 test predictions, about 2 min)
Kaiyu shared the R50 test predictions with the team (please ask in the team channel for the link; it is left out of this public guide).
Put the folder `r50_test_results` (it holds `gwhs_test.json` and `R50_structure_all_test_predictions.json`) into `kaiyu/`, then:
```bash
python examples/task1_predictions.py \
  --gt kaiyu/r50_test_results/gwhs_test.json \
  --pred kaiyu/r50_test_results/R50_structure_all_test_predictions.json \
  --api api_cache/gwhs.coco.json --out out_task1c
```
Expected, on the 310 test spikes that have a view tag (85 frontal, 225 side), with predictions kept at score >= 0.5 and
overlapping duplicates removed (mask IoU > 0.5): neighbour measure 0.974 on predicted masks (0.976 on annotated masks);
side ratio 0.644 on predicted masks (0.982 on annotated masks); spikelet count MAE 0.88 per spike.
The cuts are fitted on the tagged spikes outside the test split, so nothing is tuned on the test images.

## 9. List of side-view images (seconds)
```bash
python examples/task1_side_view_list.py out_full/truth_per_spike.csv --rows api_cache/gwhs/rows \
  --test-json kaiyu/r50_test_results/gwhs_test.json --out out_task1
```
Expected: 2482 side-view images: 1592 tagged side_view (25 of them have a ratio below the cut) and 890 without a view tag
whose ratio is above the cut. 225 + 141 of them are in the R50 test split.
Output: `out_task1/side_view_images.csv` (no image links in it). `--test-json` is optional.

## 10. Picture panel (about 1 min; needs the API key from step 2)
```bash
python examples/task1_view_panel.py out_full/truth_per_spike.csv --rows api_cache/gwhs/rows --out out_task1
```
Fifteen spike photos in order of the area ratio, from frontal-like to side-like. The photos are chosen by a fixed rule
(see the top of the script), so the panel shows the scale and is not a random sample.
Output: `out_task1/task1_view_panel.png` and `.csv`. Reading image rows does not use the inference quota.
Options: `--n 30 --cols 15` for two rows, `--env Lab` or `--env Field`, `--for paper` for a 7.2 in wide version.

## 11. Flip check: where side 1 sits relative to side 2 (about 1 min, no API key)
The Mask2Former structure config swaps the side-1 / side-2 labels whenever a training image is flipped left-right.
That fits side views (side 1 is the right-hand row) but not frontal views (side 1 is the front row). This check
measures, from the annotations, where side 1 sits in every spike.
```bash
python examples/task1_flip_check.py --coco api_cache/gwhs.coco.json --out out_task1
```
Expected: 3597 of 3600 spikes scored; threshold 0.55 spikelet widths; side 1 is to the right of side 2 in 97.2% of the
side_view spikes and in the middle in 94.9% of the frontal_view spikes; suggested on a flip: swap 2546, keep 916, check 135
(side 1 on the left). Outputs: `flip_swap_per_image.csv` (one row per spike), `flip_conflicts.csv` (191 spikes where tag and
position disagree, or side 1 is on the left) and `flip_check_summary.json`. Uses bounding boxes, not masks.

## 12. View classifier: does a different labelling of the training photos help? (minutes, no API key)
Wei's classifier uses three classes: side view, frontal view and "others" (no view tag). This script keeps his kind of
model (saved features, then logistic regression) and changes only the labels: three classes as now, or two classes where
the untagged photos get a side or frontal label from the area ratio of step 11. Every version is then asked
"side or frontal?" on the same test photos. Tagged photos are scored against the human tag; for untagged photos the
script reports how often the classifier gives the same answer as the area ratio (not a human check).

With Wei's saved DINOv3 features (his `view_classifier_api_outputs` folder, here in the share folder):
```bash
python examples/task1_view_classifier.py --wei ~/work/project-storage/share/view_classifier_api_outputs
python examples/task1_view_classifier.py --wei ~/work/project-storage/share/view_classifier_api_outputs --split cv-grouped
```
The first line uses Wei's own train / validation / test split. The second tests every photo once in 7 rounds, with pictures
from the same source kept together (the rule and the folds of step 14; `--split cv` deals the photos at random instead).

Expected, first line (540 test photos): Wei's saved model read as "side or frontal" gets 0.962 balanced accuracy on the
334 tagged test photos (side 0.967, frontal 0.958) and agrees with the area ratio on 0.753 of the 206 untagged ones;
two classes with untagged photos labelled by ratio: 0.973 and 0.820.
Expected, second line (all 3,600 photos): three classes 0.958 on tagged and 0.773 on untagged photos; two classes with
untagged photos labelled by ratio 0.962 and 0.784; change on untagged photos +0.012 with a 95% interval of -0.01 to +0.03,
so no clear gain. Three-class accuracy 0.705. The gain seen on the single split (+0.06) did not hold over all photos.
Last digits can differ with other library versions.

Outputs in `out_task1/`: `view_classifier_results_*.csv` (one row per version), `view_classifier_test_predictions_*.csv`
(one row per test photo, no image links) and `view_classifier_summary_*.json`.

Without Wei's folder the script makes its own features from the dataset photos with an ImageNet ResNet18
(`python examples/task1_view_classifier.py`, roughly 10 to 20 min on CPU). That path has been tested on stand-in data only.

## 13. Proposed view tags for the photos that have none (seconds)
1,372 photos have no view tag. This step proposes one where two opinions agree: the classifier of step 12 (its held-out
answer from the `cv-grouped` run, trained on human tags only) and the area ratio of step 11. Photos where they disagree
are marked `check` for a person to look at.
```bash
python examples/task1_view_tag_proposals.py
```
Expected, check on the 2,225 tagged photos: classifier, area ratio and position agree for 2,062, and that answer equals the
human tag for 2,057 of them; classifier and area ratio disagree for 97 (there the area ratio is right for 74%).
Expected, photos with no tag: 887 with all three agreeing (690 side, 197 frontal), 192 where classifier and area ratio
agree but the position does not, 293 to check. Output: `out_task1/view_tag_proposals.csv` (`check` photos first).
These are proposals for a person to confirm. Tagged photos are the clearer views, so the proposals for untagged photos
are probably less reliable than the check suggests. Step 17 gives a second set of proposals from the masks alone, with an
in-between zone; where all three opinions agree here, 99% of the proposals are the same there.

## 14. Fold numbers that keep one source together, and the scoring (about 1 min, no API key)
Many pictures are ears cut from one photo, and some lab ears were photographed again on later days. This step reads the
source from each picture's name and gives every picture a fold number 0 to 6, so that pictures from one source are never
split between training and test. Anyone can then test their own model on the same folds with the same scores.
```bash
python examples/task1_grouped_scoring.py
python examples/task1_grouped_scoring.py --wei ~/work/project-storage/share/view_classifier_api_outputs
```
The first line writes `out_task1/grouped_folds.csv` (picture names and numbers only). The second also runs a worked
example on Wei's saved features. The rule: remove the file ending and a trailing `_ear_<number>` (`100.JPG` and
`100_ear_001.JPG` -> `100`), and a trailing `_<number>DAI` (the same name on different days). Step 18 shows that
pictures joined this way really belong together. Steps 12 and 17 use the same rule and the same folds.

Expected: 3,600 pictures in 2,150 photos, or 1,960 groups once the day series are joined; 772 groups hold more than one
picture (2,412 pictures). Dealt at random, 2,148 test pictures have a picture from their own source in training; kept
together, 0. Worked example (three-class accuracy / tagged "side or frontal" balanced accuracy): dealt at random
0.704 / 0.955, one photo kept together 0.709 / 0.956, photo and day series kept together 0.706 / 0.958. So for this model
(saved features and logistic regression) the grouping changes the scores very little. This has not been tested for
fine-tuned models. Last digits can differ with other library versions, and so can the fold numbers, so share the CSV.

In a notebook: `from task1_grouped_scoring import make_folds, rounds, score` (see the top of the script).
Not joined by the rule: pictures of the same plot taken as separate photos, and 9 pictures with unusual names
(`..._patch_<number>.png` and `504_ear_0.10.png`). 3 of these 9 have other ears of their photo in the dataset. The rule
was left as it is so that fold numbers already shared stay the same.

## 15. Table of all tags per picture (seconds, no API key)
```bash
python examples/task1_photo_tags.py
```
Reads the picture names and tags from the dataset files in project-storage (no pictures are opened).
Expected: 3,600 pictures in 16 dataset files; side_view 1,592, frontal_view 636, no view tag 1,372; good_quality 2,735,
low_quality 430. Output: `out_task1/photo_tags.csv` (one 0/1 column per tag). Steps 14 and 17 use it when it is there.

## 16. Picture sheets for checking view tags by eye (about 1 min; needs the API key from step 2)
```bash
python examples/task1_view_tag_check_sheet.py
python examples/task1_view_tag_check_sheet.py --rows 1356 2438 3256
```
The first line draws the pictures whose view tag and area ratio (step 11, one cut at 0.61) disagree, with the outlines of
the side-1 and side-2 spikelets. Expected: two sheets, 25 pictures tagged side where the area says frontal and 12 tagged
frontal where the area says side. The second line draws any rows you name on one sheet, for example the rows that step 17
prints. Reading rows does not use the inference quota. The sheets show dataset pictures: keep them inside the team.

## 17. View score: a number per ear instead of a tag (seconds, no API key)
The view tag has two values, but ears are photographed at every angle. This step gives each ear a score from the masks:
the typical (median) visible area of a spikelet in the smaller-looking row, divided by the same for the bigger-looking
row. It is near 1 when both rows look equal (side view) and near 0.3 when one row is mostly hidden (frontal view), and
it does not matter which row was annotated as side 1. Zones: frontal below 0.40, in between, side from 0.75
(`--low` and `--high` move the edges).
```bash
python examples/task1_view_score.py
python examples/task1_view_score.py --wei ~/work/project-storage/share/view_classifier_api_outputs
```
Expected: 3,597 of 3,600 pictures have a score. Frontal zone 751 pictures (497 tagged frontal, 6 tagged side, 248 with no
view tag), in between 981 (133, 164, 684), side zone 1,865 (3, 1,422, 440). So 70% of the in-between pictures have no view
tag, against 33% and 24% in the clear zones, and half of all untagged pictures (684 of 1,372) are in between.
Inside the in-between zone the tag follows the arrangement of the rows (one behind the other: 124 tagged frontal, 7 tagged
side; side by side: 9 and 157). The proposed tag (zone, and the arrangement inside the in-between zone) equals the human
tag for 2,200 of 2,225 tagged pictures (98.9%; side 0.992, frontal 0.981, balanced 0.986); 9 differ in a clear zone and 16
in the in-between zone. The edges were set on these same pictures, so this is a description, not a test.
Annotated spikelets, bigger-looking row minus smaller-looking row: frontal zone 0.80 per ear (26% of the ears differ by
2 or more), in between 0.32, side zone -0.06. In between: Field 36% of the pictures, Lab 18%.

Outputs in `out_task1/`: `view_score_all_photos.csv` (score, zone, arrangement, proposed tag, tag check and spikelet
numbers for every picture), `view_score_tag_check.csv` (tagged pictures whose tag differs from the proposal, clear zones
first), `view_score_distribution.png` and `view_score_summary.json`. The script prints the command for a picture sheet
of the 9 clear cases (step 16).

Expected with `--wei` (saved image features, logistic regression, the 7 rounds of step 14; balanced accuracy against the
human tag on the tagged pictures): trained on the human tags 0.947; trained on the mask zones with no human tag 0.950
(difference +0.003, 95% interval -0.006 to +0.011); trained on the score itself 0.941. The score predicted from the image
against the score from the masks: correlation 0.81, R2 0.65. Output: `view_score_image_features.csv`.
With `out_task1/photo_tags.csv` from step 15 in place, the folds are exactly those of step 14 (the numbers above).

## 18. Pictures that share a source: repeat photos and opposite views (seconds, no API key)
Uses the table of step 17 and the source rule of step 14.
```bash
python examples/task1_repeat_photos.py
```
Expected, day series (same name on different days): 378 pictures in 188 series, 115 series with 2 or more pictures, 265
pairs. Same number of annotated spikelets in 90% of the pairs and within one in 98% (pictures of different series: 13% and
39%), so these are the same ears photographed again and the spikelet annotation is repeatable. Both pictures tagged in 152
pairs, same tag in 149. Of 196 pairs in the same zone, 40 have one picture with a view tag and one without.
Expected, photo and crop (`100.JPG` and `100_ear_001.JPG`): 223 pairs from 222 photos; only 6 pairs fall in the same zone.
In the 156 pairs with one picture in the side zone and one in the frontal zone, the side-view picture has 1.38 more
annotated spikelets (95% interval 1.01 to 1.76; means 19.88 and 18.50, so the frontal view shows 7.0% fewer).
The names do not say whether the two pictures show the same ear or two ears from one photo.
Outputs: `out_task1/repeat_photo_pairs.csv` and `repeat_photos_summary.json`.

## 19. Review list and picture sheets for the flagged ears (about 1 min; the sheets need the API key from step 2)
```bash
python examples/task1_review_sheets.py --make-list --also 6 1454
python examples/task1_review_sheets.py
```
The first line writes `out_task1/view_tags_to_review.csv` from the table of step 17, for the people who curate the tags:
9 ears where the tag and the masks clearly disagree, 16 in-between ears where the tag does not fit how the rows sit, the
rows named with `--also` (here two ears where an earlier check disagreed with the tag) and the 3 ears with no view score.
The most extreme score comes first within a group, and the last two columns are empty, for the corrections. Expected:
`30 ears: {1: 9, 2: 16, 3: 2, 4: 3}`. A list that is already there is not overwritten, because it may hold corrections.

The second line draws the ears of the list with their spikelet outlines: one sheet per group and one PDF with all sheets,
in `out_task1/review_sheets/`. Expected last line: `30 of 30 ears drawn.` The list holds picture names and the sheets
show dataset pictures: keep both inside the team.

A first look at the sheets (11 December, by a non-specialist; the curators' check is still open): of the 9 clear cases,
about 4 look like wrong tags, 4 like turned ears between the two views, and in 1 the score is misled because the back row
shows on both sides of the front row. The 16 in-between ears look like turned ears where either tag can be defended. The
3 ears with no score show one row only (hardly any side-2 outline): they are frontal views and their tag fits.

## Notes
- Steps 5 and 6 use the annotated (ground-truth) masks. Step 8 is the test on a model's masks: one model (Mask2Former R50)
  and one random image-level split. The measures have not been tested on the other backbones or on YOLO11 predictions.
- `api_cache/`, `out_*/` and `kaiyu/` hold data and results and are not committed. Some CSVs from step 5 contain image links
  signed with the team's access, so do not share those publicly. The picture panel shows dataset images: keep it inside the team.
- Sessions do not share files: each person runs steps 1 to 3 in their own session.
- Step 12 was run on Wei's saved features (DINOv3 ViT-L/16 class token, photos sent at 384 px) with logistic regression only.
  It says nothing yet about fine-tuned models or larger photo sizes.
- Source rule: results posted before the evening of 9 December used a looser rule that kept the file ending on whole
  photos, so a photo and the ears cut from it (222 names, 445 pictures) and the day series could be split between training
  and test (594 of 3,600 test pictures). All scripts now use the rule of step 14. Re-run with it, the three-class accuracy
  moved from 0.710 to 0.705 and the tagged "side or frontal" score from 0.956 to 0.958, so the conclusions did not change.
- Steps 17 and 18 use the annotated masks only. The view score needs the side-1 / side-2 labels and has not been tested
  on predicted masks; step 8 shows that a ratio built on predicted labels does poorly (0.644) while the label-free
  neighbour measure holds (0.974), so that one is the measure to use on predictions. Most pictures behind the numbers
  of steps 17 and 18 have not been looked at by a person: the lists are for checking.
