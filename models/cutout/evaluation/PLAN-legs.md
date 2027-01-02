# Cutout: plan for the model that loses fewer legs

The cutout model of [PLAN-small-model.md](./PLAN-small-model.md) loses a leg of about a quarter of the birds that have thin legs
([RESULTS.md](./RESULTS.md#legs-beaks-and-tails)). We trained it further, with more outlines drawn by people and with a loss for thin parts
([models/cutout/training/](../training/README.md#version-2-fewer-lost-legs)). This file sets the final test of the second version against the
first one. It was committed before anybody opened the photos. The photos, labels and measures are those of [PLAN.md](./PLAN.md), and legs
are measured as described in [thin.py](./thin.py).

**Outcome:** questions 1 and 3 passed. Questions 2 and 4 failed by 0.12 and 0.05 points, so the first version stays
([RESULTS.md](./RESULTS.md#a-second-version-that-loses-fewer-legs)).

## Photos

The test uses `sealed-3`, once. This is the last part of the test set, so there is no second attempt. It has 945 photos with a bird
of 150 pixels or more. None of its photos is among the training photos, and it has no photo by the photographer of a training photo from
Open Images. The training photos are the same as for the first version, except that more of their outlines are used.

Before the opening, the labels are checked as those of `sealed-2` were: one AI judge looks at the photos and outlines without any cutout,
rejects wrong outlines, and marks the photos of Open Images in which the "bird" is food. The answers go to `labels/sealed-3.csv` and
`checks/sealed-3.csv`, which are committed first. `coco-511088` and the clip `ovis-f3c0f0cf` are left out in any case
([OPENED.md](./OPENED.md)).

This has been done. The judge left out 143 of 756 photos, answered 48 of the 49 questions about photos with known answers correctly, and
gave the same verdict on all 76 photos that were shown twice. The photos with known answers are those of `sealed-2`, since this judge had
not seen them. In 2 photos of Open Images, the "bird" is food. `checks/sealed-3-food.csv` lists them together with `coco-511088` and the
4 photos of the clip.

## Runs

All runs get the same boxes from `beaker detect`, and the cutouts come from [evaluate.py](../training/evaluate.py), as for
`sealed-2`. The architecture of both versions is the same, so size, speed and memory are not measured again.

| Name | Model |
|---|---|
| `small-768` | the first version, which beaker uses now |
| `legs` | the second version, `bird-cutout-768-v2.onnx`: HGNetV2 b0, 768 pixels, 8-bit weights |
| `lite`, `isnet` | BiRefNet_lite and ISNet, only for the report |

The files have these SHA-256 sums:

- `small-768`, `bird-cutout-768.onnx`: `1edea4a002e62fddfa534e847f8c9c632b51645f282c490a848788dbfee9bbbc`
- `legs`, `bird-cutout-768-v2.onnx`: `bdb811f782f2e62a8d1623b44240a603706352e37bd9763097cbdec9d439b5b9`
- `isnet`, `isnet-general-use.onnx`: `60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a`
- `lite`, `birefnet-lite-768-8-bit.onnx`: `ef6e3428b0bfba40b3b1fa02ba041df02a6934669c951cd086d02042e7226a36`

## Questions and criteria

Differences are `legs` minus `small-768` on the same photos or birds, in percentage points, with the 95% intervals of `score.py` and
`thin.py`, which resample whole groups of related photos.

| # | Question | Measure | Passes if | On the validation photos |
|---|---|---|---|---|
| 1 | Does it lose fewer legs? | birds that lost a leg | the whole interval is below 0 | 25.9% → 20.7%: -5.2 (-6.9 to -3.4), of 811 birds |
| 2 | Does it fail as rarely? | failure rate | the upper end of the interval is at most 1 point | 11.1% → 10.8%: -0.3 (-0.8 to 0.2) |
| 3 | Is the background as clean? | hazy photos | the upper end is at most 1.5 points | 0.9% → 0.7%: -0.2 (-0.5 to 0.2) |
| 4 | Does it keep no more twigs and perches? | birds with a thin piece of background | the upper end is at most 2 points | 5.2% → 4.9%: -0.2 (-1.2 to 0.8), of 2,144 birds |

**If all four pass,** the second version replaces the first one. If 2, 3 or 4 fails, the first version stays. If only 1 fails, the second
version is released only if the difference is below 0 and the upper end of its interval is at most 1 point, and the documentation then
doesn't claim that it loses fewer legs on the test photos.

The limits of questions 2 to 4 allow for chance: `sealed-3` has fewer than half as many photos as the validation set, so the intervals will
be about 1.5 times as wide.

**Looking at the cutouts.** Before the opening, 60 photos in which the largest bird is 200 pixels or longer are shown as in a collage, with
`small-768`, `legs`, `lite` and `isnet` side by side in random order and without names. In 30 of them, the largest bird has thin legs
according to its outline. The judge ranks the cutouts and notes defects, and the names are uncovered after the answers are committed. If
`legs` looks worse than `small-768` in more photos than it looks better, with a 95% interval that excludes a tie, the first version stays.

The cutouts don't come from `beaker cutout` as the [protocol](../../../evaluation/README.md#protocol) asks, since the program has to be built with a model
first. If the second version passes, the program has to repeat the result of `legs` on the validation photos.

We also report, without a criterion: the failure rate in each subgroup of `score.py`, all measures for `lite` and `isnet`, the thin pixels kept, the error at the outline and on the reduced
photos, and failures only where the detector found all birds.

One opening, after all four runs are there. `evaluate.py` names a run after its file, so the files are copied under the names above first:

    python evaluate.py --data DATA --boxes BOXES.jsonl --part sealed-3 --masks MODEL ...
    thin.py measure --data DATA --part sealed-3 --boxes BOXES.jsonl small-768 legs lite isnet
    score.py report sealed-3 small-768 legs lite isnet --open "Does the second version of the small cutout model lose fewer legs, without failing more often?"
    thin.py report --data DATA --part sealed-3 small-768 legs lite isnet
