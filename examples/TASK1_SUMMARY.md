# Task 1 (frontal vs side view): a view score from the spikelet masks

Tammy Sisodiya, Team 1, 5th BioHackathon Germany (Global Wheat track), December 2026.
Every number below can be made again with `REPRODUCE_task1.md` (steps 3, 11 and 14 to 18).
Only totals are given here: no pictures and no picture names.

## The idea
The view tag has two values, but ears are photographed at every angle. So each ear gets a number,
read from the annotation masks alone:

**view score = typical (median) visible area of a spikelet in the smaller-looking row,
divided by the same for the bigger-looking row**

In a side view both rows look equal (score near 1). In a frontal view one row is mostly hidden
(score near 0.3). It does not matter which row was annotated as side 1. A second reading of the same
masks is how the rows are arranged: one behind the other, or side by side.

Three zones: **frontal** below 0.40, **in between** from 0.40 up to 0.75, **side** from 0.75. The edges sit
where the tagged ears are almost all of one view. They are options of the script, so they can be moved.

## What it shows
3,597 of the 3,600 ears have a score. 2,225 of them carry a view tag and 1,372 have none.

| Zone | Ears | Tagged frontal | Tagged side | No view tag |
|---|---|---|---|---|
| Frontal | 751 | 497 | 6 | 248 (33%) |
| In between | 981 | 133 | 164 | 684 (70%) |
| Side | 1,865 | 3 | 1,422 | 440 (24%) |

1. **Tags and masks agree where the view is clear.** In the frontal and side zones, 1,919 of 1,928 tagged
   ears carry the matching tag. The other 9 are listed for a person to look at.
2. **In-between ears are the ones left untagged.** 70% of them have no view tag, and half of all untagged
   ears (684 of 1,372) are in between. Inside the zone the tag follows the arrangement of the rows: with one
   row behind the other, 124 of 131 tagged ears are tagged frontal; with the rows side by side, 157 of 166
   are tagged side. Zone and arrangement together give a proposed tag that equals the human tag for 2,200 of
   2,225 tagged ears (98.9%), and a proposal for every untagged ear (1,012 side, 360 frontal).
3. **The view changes how many spikelets can be annotated.** The two rows of an ear hold the same number of
   spikelets, give or take one. In the side zone the annotated numbers are equal (difference -0.06 per ear).
   In the frontal zone the row turned away from the camera has 0.80 fewer, and 26% of the ears miss two or
   more. A matched comparison agrees: in 156 pairs of pictures that come from one photo and show opposite
   views, the frontal-view picture has 1.38 fewer annotated spikelets (95% interval 1.01 to 1.76), about 7%.
4. **The spikelet annotation is repeatable.** 115 lab ears appear on two or three days (same name, different
   day), which gives 265 pairs of pictures. The number of annotated spikelets is the same in 90% of the pairs
   and within one in 98% (unrelated pictures: 13% and 39%). So these are the same ears photographed again, and
   such pictures must stay together in a train / test split (step 14).
5. **A missing view tag does not always mean an unclear view.** In 40 of the 196 day-series pairs that fall in
   the same zone, one picture has a view tag and the other has none. None of these pairs carries two different
   tags.
6. **The image model can be trained without human view tags.** With Wei Guo's saved DINOv3 features and
   logistic regression (7 rounds, sources kept together), a model trained on the mask zones alone reaches 0.950
   balanced accuracy against the human tags. Trained on the human tags it reaches 0.947 (difference +0.003,
   95% interval -0.006 to +0.011). The image features follow the score only roughly (correlation 0.81), so
   the masks remain the better source: the proposed tag from the masks reaches 0.986 on the same scale.

## Limits
- The score uses the row labels (side 1, side 2) of the annotation and has not been tested on predicted masks.
  On one model's predicted masks (guide, step 8) an earlier ratio that needs these labels fell from 0.98 to 0.64,
  while the measure without labels (smaller over bigger area of neighbouring spikelets, step 6) held at 0.97.
  So for predicted masks the label-free measure is the one to use. How closely it follows the view score on
  annotated masks has not been checked.
- The edges and the proposal rule were set on the same tagged ears they are compared with. So 98.9% and
  0.986 describe these ears; they are not a test on new data.
- In a frontal view of a loose ear the back row shows through the gaps, which raises the score. This came out
  when the flagged pictures were looked at. The arrangement of the rows helps in such cases.
- Most pictures behind these numbers have not been looked at by a person. The lists are for checking.
- The names do not say whether the two pictures of a pair in result 3 show the same ear or two ears from
  one photo.
- Result 6 is for one set of frozen image features and linear models. Fine-tuned models were not tested.

## Files
| Script in `examples/` | What it writes in `out_task1/` (not committed) |
|---|---|
| `task1_view_score.py` | `view_score_all_photos.csv`, `view_score_tag_check.csv`, `view_score_distribution.png`, `view_score_summary.json` |
| `task1_repeat_photos.py` | `repeat_photo_pairs.csv`, `repeat_photos_summary.json` |
| `task1_grouped_scoring.py` | `grouped_folds.csv`: a fold number per picture that keeps one source together |
| `task1_view_tag_check_sheet.py` | picture sheets of listed ears with the spikelet outlines (keep inside the team) |

Thanks to Wei Guo for the saved image features and the classifier set-up, to Andreas Hund for going through
the flagged pictures, to Haozhou Wang for the API, and to Kaiyu Guo for sharing the Mask2Former R50 test
predictions (guide, step 8). Thanks also to Wopke and all of Team 1, to everyone in the Global Wheat track for
the discussions and feedback, and to the organisers of the 5th BioHackathon Germany.

The code was written with an AI coding assistant (Claude) and is meant to be read and re-run: see
`REPRODUCE_task1.md`.
