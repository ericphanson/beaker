# Cutout: plan for the small model

**Outcome:** both new models pass all six questions. In the blind comparison of 80 cutouts, `small-768` was better than `small` in 31
photos and worse in 12, so we release `small-768`, as planned below. The results are in
[RESULTS.md](./RESULTS.md#the-small-cutout-model). We ranked the 80 cutouts before the opening and not after it, so the judge didn't
know any result.

Beaker cuts out birds with BiRefNet_lite, which needs 46 MB, 1.7 GB of memory and 3 seconds or more per bird in a browser.
[models/cutout/training/](../training/) trains a small network on birds alone to replace it. This file sets the final test: what we
compare, on which photos, and what counts as a pass. It was committed before anybody opened the photos. The photos, labels and
measures are those of [PLAN.md](./PLAN.md).

The quality we ask for is that of ISNet, the model of beaker 0.6, which people were content with. Above that, a smaller download and
less time count for more than fewer failures.

## Photos

The test uses `sealed-2`, once, after the model files, the scripts and this plan are committed. `sealed-3` stays closed.

None of the photos in `files.parquet` is among the training photos. The test parts also have no photo by the photographer of a training
photo from Open Images, and no COCO photo whose Flickr number is within 2,000 of a training photo's. The validation set does: 1,620 of its
1,675 photos from Open Images and 39 from COCO, since the photographers of the detector's training photos were put there. This makes the
validation results of our own models slightly optimistic.

Before the opening, the labels of `sealed-2` are checked as PLAN.md describes under "Labels still to make", with these differences:

- **One AI judge instead of two.** On `sealed-1`, the two judges agreed on 966 of 987 photos. With only one of them, 20 or 26 more photos
  would have stayed, and the failure rate would have been 0.8 or 1.3 points higher. We expect the same here, for all models alike.
- **No photos without birds.** All models get the same detected boxes, so these photos only test the detector.
- **Food.** The judge also looks at all photos of Open Images, and leaves out those in which the "bird" is food
  ([OPENED.md](./OPENED.md)).

This has been done. The judge left out 152 of 758 photos, answered 48 of the 49 questions about photos with known answers correctly, and
gave the same verdict on all 76 photos that were shown twice. In 6 photos of Open Images, the "bird" is food. The answers are in
`labels/sealed-2.csv`, and `checks/` has the photos to leave out.

## Runs

All runs get the same boxes, which `beaker detect` finds; only the model differs. The program cannot give a model the box yet, so the
cutouts come from [evaluate.py](../training/evaluate.py), which repeats the rules of `cutout.rs`, and not from `beaker cutout` as
the [protocol](../../../evaluation/README.md#protocol) asks. With BiRefNet_lite on the validation photos, a script like it finds 328
failures, and the program 327 ([MODELS.md](./MODELS.md#what-we-compared-and-how)). The program has to repeat the result on the validation photos once
the model is built in.

| Name | Model |
|---|---|
| `small` | the new model, `bird-cutout-v1.onnx`: MobileNetV4 small, 512 pixels, 8-bit weights |
| `small-768` | its alternative, `bird-cutout-768.onnx`: HGNetV2 b0, 768 pixels, 8-bit weights |
| `edgetam` | EdgeTAM, the best small existing model of [MODELS.md](./MODELS.md), `edgetam-512-8.onnx`: 512 pixels, 8-bit weights, with the sharpening described there |
| `isnet` | ISNet general use, 1,024 pixels |
| `lite` | BiRefNet_lite, 768 pixels, 8-bit weights, as released |

## Questions and criteria

Differences are paired by photo and given in percentage points, with the 95% intervals of `score.py`, which resamples whole groups of
related photos.

| # | Question | Measure | Passes if | Otherwise |
|---|---|---|---|---|
| 1 | Is the small model at least as good as ISNet? | failure rate, `small` minus `isnet` | the whole interval is below 0 | it is not released |
| 2 | Can it replace BiRefNet_lite everywhere, not only in browsers? | failure rate, `small` minus `lite` | the upper end of the interval is at most 3 points | the command keeps BiRefNet_lite as its default |
| 3 | Is the background clean? | hazy photos, `small` minus `lite` | the upper end of the interval is at most 3 points | the levels in the exported graph are chosen again on the validation photos, and the claim is left out |
| 4 | Are the edges good? | edge error on the reduced photos, `small` divided by `lite` | the ratio is at most 1.15, and `small` is lower than `isnet` | the documentation says that the edges are coarser |
| 5 | Is there a kind of photo on which it is worse than ISNet? | failure rate in each subgroup of 100 photos or more | no 99% interval lies above 0 | the documentation names the subgroup |
| 6 | Is it at least as good as the best existing model of its size? | failure rate, `small` minus `edgetam` | the upper end of the interval is at most 2 points | EdgeTAM is released instead, if it passes questions 1, 3 and 4 |

`small-768` has crisper edges and takes more than twice as long. If `small` fails question 1, 3 or 4 and `small-768` passes all three, we
release `small-768` instead. Otherwise its numbers are only reported.

On the validation photos, `small` fails on 11.1%, `small-768` on 11.1%, `lite` on 13.4% and `isnet` on 25.8%. `small` minus `isnet` is
-14.7 points (-16.4 to -13.2), and `small` minus `lite` is -2.3 (-3.4 to -1.4). It has 1.5 points more hazy photos than `lite` (0.9 to
2.0). The ratio of the edge errors of `small` and `lite` is 0.88.

The third candidate of [models/cutout/training/](../training/README.md#choosing-the-network), a head on the detector's features, does not
take part. It needs another output in every version of the detector, so it would have to fail on 2 points fewer photos in the same time,
or take half the time. On the validation photos the difference is 0.3 points (-0.4 to 0.9), and it is no faster.

The files have these SHA-256 sums:

- `bird-cutout-v1.onnx`: `24da2a68c2a52dfdf0049dcabf036da1658258298d277cad140f7c59a54e7ca9`
- `bird-cutout-768.onnx`: `1edea4a002e62fddfa534e847f8c9c632b51645f282c490a848788dbfee9bbbc`
- `edgetam-512-8.onnx`: `e39d0af91578a831e66111c378dece99367452cd7b1b7a4ece5d49946c761624`
- `isnet-general-use.onnx`: `60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a`
- `birefnet-lite-768-8-bit.onnx`: `ef6e3428b0bfba40b3b1fa02ba041df02a6934669c951cd086d02042e7226a36`

Two properties are measured without the photos: the size of the file, and the time per bird in a browser on the machine of
[evaluation/web/RESULTS.md](../../../evaluation/web/RESULTS.md#how-long-it-takes), with one thread and with four. The aim is at most 6 MB, 0.5 s with one thread and 0.2 s with four,
and at most 250 MB of memory.

We also report, without a criterion: failures only where the detector found all birds, since most of the others are the detector's;
failure rates at limits of 5% and 20%; the share of photos with several birds that fail; and 60 random failures, judged as failures of
the model, the detector or the label.

**Looking at the cutouts.** After the opening, 80 random photos of `sealed-2` in which a bird is detected and the largest is 200
pixels or longer are shown as they would appear in a collage: the largest bird, about 300 pixels long, on a light, a dark or a red background, with `small`, `small-768`, `edgetam`, `lite`
and `isnet` side by side in random order and without names. The judge notes missing legs, beaks and tails, holes, pale rims and
neighbors, and ranks the cutouts before the names are uncovered. If `small` passes the questions above but its cutouts look worse than
those of `small-768` or `edgetam` in more photos than they look better, with a 95% interval that excludes a tie, we release the other one.

One opening, after all five runs are there:

    score.py report sealed-2 small small-768 edgetam isnet lite --open "Can the small cutout model replace ISNet and BiRefNet_lite?"
