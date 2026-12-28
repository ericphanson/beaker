# Cutout: plan for the small model

Beaker cuts out birds with BiRefNet_lite, which needs 46 MB, 1.7 GB of memory and 3 seconds or more per bird in a browser.
[cutout-model/](../../cutout-model/) trains a small network on birds alone to replace it. This file sets the final test: what we
compare, on which photos, and what counts as a pass. It was committed before anybody opened the photos. The photos, labels and
measures are those of [PLAN.md](./PLAN.md).

The quality we ask for is that of ISNet, the model of beaker 0.6, which people were content with. Above that, a smaller download and
less time count for more than fewer failures.

## Photos

The test uses `sealed-2`, once, after the model file, the rules in `cutout.rs` and this plan are committed. Before that, the labels of
`sealed-2` are checked as PLAN.md describes under "Labels still to make", including the photos of Open Images that are also tagged as
food ([OPENED.md](./OPENED.md)). `sealed-3` stays closed.

None of the photos in `files.parquet` is among the training photos. For Open Images, their photographers are left out as well.

## Runs

All runs use the same commit of beaker and the same detected boxes; only the model differs.

| Name | Model |
|---|---|
| `small` | the new model, `bird-cutout-v1.onnx`: MobileNetV4 small, 512 pixels, 8-bit weights |
| `small-768` | its alternative, `bird-cutout-768.onnx`: HGNetV2 b0, 768 pixels, 8-bit weights |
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

`small-768` has crisper edges and takes more than twice as long. If `small` fails question 1, 3 or 4 and `small-768` passes all three, we
release `small-768` instead. Otherwise its numbers are only reported.

On the validation photos, `small` fails on 11.1%, `small-768` on 11.1%, `lite` on 13.4% and `isnet` on 25.8%. `small` minus `isnet` is
-14.7 points (-16.4 to -13.2), and `small` minus `lite` is -2.3 (-3.4 to -1.4). It has 1.5 points more hazy photos than `lite` (0.9 to
2.0). The ratio of the edge errors of `small` and `lite` is 0.88.

The files have these SHA-256 sums:

- `bird-cutout-v1.onnx`: `24da2a68c2a52dfdf0049dcabf036da1658258298d277cad140f7c59a54e7ca9`
- `bird-cutout-768.onnx`: `1edea4a002e62fddfa534e847f8c9c632b51645f282c490a848788dbfee9bbbc`

Two properties are measured without the photos: the size of the file, and the time per bird in a browser on the machine of
[docs/web.md](../../docs/web.md), with one thread and with four. The aim is at most 6 MB, 0.5 s with one thread and 0.2 s with four,
and at most 250 MB of memory.

We also report, without a criterion: failures only where the detector found all birds, since most of the others are the detector's;
failure rates at limits of 5% and 20%; the share of photos with several birds that fail; and 60 random failures, judged as failures of
the model, the detector or the label.

One opening, after all four runs are there:

    score.py report sealed-2 small small-768 isnet lite --open "Can the small cutout model replace ISNet and BiRefNet_lite?"
