# Openings of the sealed parts

A part is opened once, for all questions of [PLAN.md](PLAN.md) together. Failures are listed too.

| Date | Part | Commit of beaker | Commit of the plan | Rule | Result |
|---|---|---|---|---|---|
| 2026-12-26 | test1 | dd8e043 | ff45f3e | all | 7 rules of 16 passed, 8 are undecided, and the bird threshold failed: 21% [16, 26] of the photos without birds get one. The third judge had evaluated dev; it answered its 15 items before the opening. [Results](RESULTS.md) |
| 2026-12-29 | test2, with the flock photos, the photos of one bird, 2,000 other animals and 3,000 COCO photos of [PLAN-small.md](PLAN-small.md) | 0.7.0 | 4be80bf | present detector, small detector, coarser weights of the present one | Small detector: birds found +0.6 [−1.0, +2.5] in test2 and +2.7 [+1.5, +4.0] in flocks. Of 14 criteria, 9 pass and 5 fail: false birds (+1.3 [−6.1, +10.5] per 100 photos, limit +1), beaks, habitat, the order in `cull`, and WebGPU. [Results](PLAN-small.md) |
| 2026-12-31 | test2, the flock photos and the photos of one bird **for the second time**, 4,473 photos | pull request #125 | no plan | version 3.0.0 of the detector, its 32-bit weights, and three files with these weights in fewer bits: `e-12`, which became version 3.1.0, `e-7` and `e-20`. `e-12` had been chosen on dev | Birds found +0.40 [−0.19, +0.86] in test2 and −0.68 [−1.49, +0.06] in flocks, compared to version 3.0.0. False birds +0.86 [−0.01, +1.79] per 100 photos. [Results](../../docs/training/smaller-files.md#results) |

Changed since, with test2 and test3 shut:

- `score.py` leaves photos "without birds" that show one out of F1 and false birds, as the plan says. No verdict changed.
- 5 photos of test2 and 14 of test3 were dropped, unseen: their photographers have other photos in the training data
  (`TRAINED_ON` in `fetch.py`).
- `curves.py` computes precision and recall at every threshold for dev and test1, from the stored output of the
  network, for a plot in the detector's README. No threshold was chosen from it.
