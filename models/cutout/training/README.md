# The cutout model

A small convolutional network that cuts one bird out of a photo. It gets the view around a detected bird and the bird's bounding box,
and returns the opacity of every pixel. We trained it on birds alone, with masks from much larger models as labels, so that beaker can
cut out birds quickly on a phone. [docs/models.md](../docs/models.md) has a summary, along with those of beaker's other models.

| | ISNet (beaker 0.6) | BiRefNet_lite | this model |
|---|---|---|---|
| Failures on 1,340 test photos | 40.4% | 25.1% | **20.0%** |
| Failures on the 2,450 validation photos | 25.8% | 13.4% | **11.1%** |
| Test photos with a hazy background | 14.5% | 0.6% | 1.1% |
| Download | 179 MB | 46 MB | **2.6 MB** |
| Time per bird in WebAssembly, 1 thread | 8.3 s | 9.4 s | **0.18 s** |
| Time per bird in WebAssembly, 4 threads | 2.2 s | 2.9 s | **0.07 s** |
| WebAssembly memory | 0.8 GB | 1.6 GB | **87 MB** |

The measures are those of [evaluation/cutout/PLAN.md](../evaluation/cutout/PLAN.md), with the boxes that beaker detects. Compared photo by
photo on the test set, this model fails on 5.1 points fewer than BiRefNet_lite (95% interval: 3.3 to 6.8) and on 20.4 points fewer than
ISNet (18.2 to 22.7). In 158 of the 268 photos that still fail, the detector misses a bird, which no cutout model can repair.
[RESULTS.md](../evaluation/cutout/RESULTS.md#the-small-cutout-model) has all the results.

![Failures on the test photos against download size and time per bird, with 95% intervals. This model fails on 20.0% of the photos with 2.6 MB and 0.07 s, MobileNetV4 on 20.2% with 1.9 MB and 0.03 s, EdgeTAM on 22.6% with 9.8 MB and 0.15 s, BiRefNet_lite on 25.1% with 46 MB and 2.9 s, and ISNet on 40.4% with 179 MB and 2.2 s.](../docs/models/cutout-comparison.svg)

In this comparison, the larger models fail more often. A likely reason is that the three existing models are made for any subject, while
ours only have to learn birds. MobileNetV4 is the smaller network that we [trained as well](#choosing-the-network). The lines are 95%
intervals. All models ran on the same photos, so the differences between them are more certain than the intervals suggest: this model fails
on 2.6 points fewer than EdgeTAM (1.3 to 3.9). [`results/test.csv`](results/test.csv) contains the data.

The times come from two different machines, so small differences between them don't mean much. Those for this model and MobileNetV4 were
measured with onnxruntime-web in Node.js on an AMD EPYC 9554, without preparing the photo or writing the result. Those for the existing
models were measured in Chromium on an AMD EPYC 4564P for our earlier comparison ([MODELS.md](../evaluation/cutout/MODELS.md)).

**What goes wrong:** parts of large birds are missing now and then, such as the head of a gannet behind its own wing. In front of a bird,
driftwood or a tree trunk of the same color may be kept. A clear reflection in the water may be kept as well.
Legs are lost as well: 25% of the birds in the [test photos](../evaluation/cutout/RESULTS.md#a-second-version-that-loses-fewer-legs) whose
outline has thin legs lose at least part of one. BiRefNet_lite loses them in 33%, and ISNet in 35%.

## The network

- **Input:** `image`, `[1, 3, 768, 768]` with values from 0 to 1, and `box`, `[1, 4]`: the left, top, right and bottom edge of the bounding
  box as fractions of the image. The image is the bounding box plus a margin of 25% of its longer side, squeezed into a square, exactly as
  for the other models in `beaker/src/cutout.rs`.
- **Output:** `opacity`, `[1, 1, 768, 768]`, from 0 to 1.
- **Encoder:** HGNetV2 b0 with weights from ImageNet (Apache 2.0, from [timm](https://github.com/huggingface/pytorch-image-models)). It sees
  the image at 384 pixels, with the bounding box as a fourth channel, so it can tell the bird from its neighbors.
- **Decoder:** two small attention layers at the lowest resolution, then a few depthwise convolutions per level. A narrow branch reads
  the full 768 pixels to sharpen the edges. At the end, opacities below 0.1 become 0 and those above 0.9 become 1, which removes a faint haze
  from the background.

The depthwise convolutions of the decoder are 3x3, because onnxruntime is slow with larger ones when it runs in a browser without a GPU.

## Training data

`prepare.py` cuts 134,000 birds out of the detector's training photos and out of Open Images, COCO and CUB-200-2011. None of the photos
in `evaluation/` is among them. The test sets there also have no other photo by the same photographers, as far as Open Images names them,
but the validation set does.

`label.py` labels them with two models. BiRefNet has fine, soft edges but doesn't know which object is meant. SAM 2.1 (large) gets
the bounding box and finds the right bird, but its edges are coarse. The label combines them: the bird from SAM, or from a person's
outline if there is one, and the edges from BiRefNet. Pixels on which they contradict each other are ignored in training, and crops on
which they don't agree at all are dropped. We labeled 34,000 crops and kept 30,000, which show birds of 28 to 1,600 pixels. Almost half
of the crops contain more than one bird. The [second version](#version-2-fewer-lost-legs) uses more outlines by people. For the first 14,000 labels, the measured agreement was lost when we stopped the run early, so
we dropped the crops whose label doesn't fill the bounding box (intersection over union below 0.8) instead.

The photos remain under their own licenses. Several sources only allow non-commercial research, so beaker does not redistribute any of the
photos.

## Training

[How the cutout model was trained](../docs/training/cutouts.md) explains why we trained it like this.

    python prepare.py open-images --pack PACK --out DIR
    python prepare.py crops --pack PACK --out DIR --cub SEGMENTATIONS --cub-names images.txt
    python label.py DIR
    python pack.py DIR --out CROPS
    python train.py CROPS --out RUN --encoder hgnetv2_b0.ssld_stage2_ft_in1k --size 768 --samples 1400000
    python export.py RUN/last.pt --out MODELS --name bird-cutout-768
    python evaluate.py --data DATA --boxes BOXES.jsonl --masks RUN/last.pt
    python sheets.py photos --data DATA --out sheet.jpg --runs birefnet-lite RUN --ids ID ...

PACK is the training set of the detector (`detector_model/pack.py`), and DATA is the folder that `evaluation/cutout/score.py` uses. Labeling took about
90 minutes on two consumer GPUs (an RTX 5080 and an RTX 3090), and training took about 1 hour and 45 minutes on the RTX 3090.

Training varies the crops on the GPU: imprecise bounding boxes, other margins, birds cut off by the edge of the photo, colors, blur, noise,
and a second bird pasted in front of or behind the first one.

## Training curves

![Training losses and validation results against the number of crops seen. All three losses fall quickly over the first 120,000 crops and then slowly until the end. On validation photos, the failure rate stays between 9.6 and 10%, hazy photos go down from 11.6 to 6.4%, and the error at the outline from 0.225 to 0.200.](../docs/models/cutout-training.svg)

The complete log of this training run was not kept. The blue points are the nine lines of it that we had printed to the terminal while the
training was running ([`results/training.jsonl`](results/training.jsonl)). Each one is an average over 200 steps, or 6,400 crops. The orange
points also come from terminal output: we evaluated four checkpoints on 613 photos, which is a quarter of the validation set
([`results/checkpoints.csv`](results/checkpoints.csv)).

- The **cross-entropy** compares the opacity of each pixel with the label. Pixels along the outline count five times as much.
- The **overlap loss** is 1 minus the intersection over union of the bird and its label.
- The **edge loss** is the mean difference in opacity along the outline.
- The total loss, which is also in the log, has two more terms: one for the sharpness of the edges and one for the coarse masks inside the
  decoder. It falls from 0.96 to 0.33.
- A photo is **hazy** if more than 1% of its background has an opacity between 0.02 and 0.5.
- The **error at the outline** is the mean difference in opacity close to the outline, on a scale from 0 to 1.

**The failure rate hardly changes after the first 160,000 crops:** 61, 60, 60 and 59 of the 613 photos fail. A cutout only fails if a large
part is wrong, and most of the failures on the test set are photos in which the detector missed a bird. More training mostly improved the
edges and removed haze from the background. The plot shows the haze in the direct output of the network. The released model also sets
opacities below 0.1 to 0. With this step, haze is left in 0.3% of the photos instead of 6.4% (`hazy_released` in the file, which we didn't
measure for the third checkpoint).

**There is no sign of overfitting.** The network saw each crop about 47 times on average, with different variations each time, and the
validation results didn't get worse. They stayed about the same after 960,000 crops, although the training losses still fell by 5 to 6%
between 1.0 and 1.3 million, so a longer training would probably not have helped much.

## Version 2: fewer lost legs

**Beaker doesn't use this version.** On the [test photos](../evaluation/cutout/RESULTS.md#a-second-version-that-loses-fewer-legs), it loses a
leg of 22.4% of the birds instead of 25.1%, but it narrowly missed two criteria that we had set before: failures may be more than 1
point more frequent, and thin pieces of background more than 2 points. The rest of this page describes the first version.

The first version loses a leg of about a quarter of the birds that have thin legs. We continued its training with two changes:

- **More outlines by people.** We labeled the remaining 17,000 crops with an outline, and kept 47,000 crops in total, 23,000 of them with an
  outline. Most outlines include the legs. Where BiRefNet misses an outlined leg, `label.py` now puts it back. This changes about 9% of the
  outlined crops. The labels from SAM and BiRefNet alone rarely lack a leg that BiRefNet has found, so they stay as they were.
- **A loss for thin parts.** It is the overlap (intersection over union) in and around the thin parts of the label, and those of the
  output. Without the second half, the model keeps twigs and grass as well as legs. `--twigs` sets how much they count. Crops with thin
  parts are also sampled more often.

| On the validation photos | Birds that lost a leg | Birds with a thin piece of background | Failures | Hazy |
|---|---|---|---|---|
| Version 1 | 25.4% | 4.9% | 11.1% | 0.8% |
| *short:* more outlines | 24.9% | 5.2% | 10.9% | 1.4% |
| *short:* and the loss, only around the label's thin parts | 18.5% | 11.3% | 11.2% | 1.3% |
| *short:* and the loss, also around the output's | 22.7% | 4.8% | 10.9% | 1.1% |
| A: the same, 1 million samples | 23.1% | 3.9% | 10.8% | 0.7% |
| B: A and 300,000 samples with `--twigs 0.2` | 19.6% | 5.5% | 10.6% | 0.9% |
| **Version 2: 70% of A and 30% of B** | **20.8%** | 4.7% | 10.7% | 0.6% |
| Version 1, 8-bit weights | 25.9% | 5.2% | 11.1% | 0.9% |
| **Version 2, 8-bit weights** | **20.7%** | 4.9% | 10.8% | 0.7% |

The short runs had 130,000 samples. Averaging the weights of A and B gives a model between the two, and we chose the share for which twigs
aren't kept more often than by the first version. With 8-bit weights, version 2 loses a leg of 5.2 points fewer birds than version 1 (95%
interval: 3.4 to 6.9). The differences in failures, haze and thin pieces of background aren't significant. The error at the outline is
0.205 instead of 0.210 (0.001 to 0.008 lower).

Not all of the remaining 21% are visible errors. We looked at 30 birds that the first version counts as having lost a leg. In about half
of them, the missing part is the tip of a toe below a perch, or the outline itself is imprecise.

    python label.py DIR --drawn --not-in OLD
    python label.py DIR --again OLD
    python pack.py DIR --out CROPS
    python train.py CROPS --out A --init bird-cutout-768.pt --encoder hgnetv2_b0.ssld_stage2_ft_in1k --size 768 --samples 1000000 --rate 7e-4
    python train.py CROPS --out B --init A/last.pt --encoder hgnetv2_b0.ssld_stage2_ft_in1k --size 768 --samples 300000 --rate 4e-4 --twigs 0.2
    python blend.py A/last.pt B/last.pt --share 0.3 --out bird-cutout-768-v2.pt
    python export.py bird-cutout-768-v2.pt --out MODELS --name bird-cutout-768-v2

OLD has the labels of the first version. Labeling took 35 minutes on an RTX 5080, and the two trainings 62 and 19 minutes. The network is the
same, so size (2.6 MB), speed and memory don't change. On 400 validation photos, the 8-bit file differs from PyTorch by 0.004 in opacity on average
where there is a bird.

## Choosing the network

First, we trained each candidate on 120,000 samples from 11,500 crops, which takes 4 to 7 minutes, and compared them on a quarter of the
validation photos of [evaluation/cutout](../evaluation/cutout/). Times are for onnxruntime-web on an AMD EPYC 9554, per bird, with one
thread and with four.

| Network | Input | Weights | Time | Failures | Hazy | Error at the outline |
|---|---|---|---|---|---|---|
| **HGNetV2 b0** | 768 | 2.3 million | 171 / 69 ms | 9.9% | 10.9% | 0.235 |
| MobileNetV4 small | 768 | 1.7 million | 158 / 64 ms | 9.8% | 14.0% | 0.244 |
| MobileNetV4 small | 512 | 1.7 million | 71 / 30 ms | 10.6% | 18.9% | 0.274 |
| MobileNetV4 small, half as wide | 768 | 0.5 million | 84 / 42 ms | 11.1% | 25.3% | 0.320 |
| Detector's features only | 512 | 0.1 million | 12 / 6 ms | 9.1% | 5.1% | 0.278 |
| Detector's features and an edge branch | 512 | 0.2 million | 76 / 31 ms | 9.1% | 3.9% | 0.244 |
| the same, with a narrower edge branch | 768 | 0.2 million | 79 / 38 ms | 9.5% | 4.6% | 0.245 |
| the same, with a wider edge branch | 768 | 0.4 million | 119 / 55 ms | 8.7% | 3.3% | 0.235 |
| *for comparison:* BiRefNet_lite | 768 | 44 million | | 12.7% | 0.3% | 0.177 |
| *for comparison:* ISNet | 1024 | 44 million | | 24.6% | 13.2% | 0.222 |

"Hazy" and "failures" are the measures of [PLAN.md](../evaluation/cutout/PLAN.md). The error at the outline is the mean difference in
opacity within 1% of the bird's length around outlines that were drawn with care.

The rows with the detector's features don't look at the bird with an encoder of their own. They reuse the detector's 36 x 36 map
between its backbone and its decoder, cut to the view of the bird. At equal training, this was better than a small encoder.

Then we trained the best three on 1.4 million samples from all 30,000 crops (1.3 million for the detector's features), and evaluated
them on all validation photos:

| Network | Input | Download | Time | Memory | Failures | Hazy | Soft edges | Error at the outline |
|---|---|---|---|---|---|---|---|---|
| MobileNetV4 small | 512 | 1.9 MB | 71 / 32 ms | 50 MB | 11.1% | 1.7% | 0.146 | 0.236 |
| **HGNetV2 b0** | 768 | 2.6 MB | 175 / 70 ms | 87 MB | 11.1% | 0.9% | 0.138 | 0.210 |
| Detector's features, narrow edge branch | 768 | 0.2 MB | 81 / 38 ms | 49 MB | 10.8% | 0.4% | 0.123 | 0.211 |
| *for comparison:* BiRefNet_lite | 768 | 46 MB | | | 13.4% | 0.2% | 0.166 | 0.200 |
| *for comparison:* ISNet | 1024 | 179 MB | | | 25.8% | 12.7% | 0.273 | 0.250 |

None of the three fails significantly more often than another. On the [test set](../evaluation/cutout/RESULTS.md#the-small-cutout-model),
MobileNetV4 (20.2%) and HGNetV2 (20.0%) were equally good again. We then ranked 80 of their cutouts at the size of a collage without
knowing which model had made them. Those of HGNetV2 were better in 31 photos and worse in 12, because feet and beaks are complete more
often and less of the perch is left. It takes more than twice as long, but 0.07 s per bird is still fast, so we use HGNetV2.

The detector's features are fast and have the best edges on the validation set, but beaker would have to keep them for every photo or run
the detector again (0.6 to 0.9 s in a browser) whenever somebody cuts out a bird later. It would also need another output in every version
of the detector, and a new cutout model whenever the detector changes.

## How beaker uses it

The file is `bird-cutout-768.onnx` (2,763,094 bytes, MD5 `c74b8d111ff21e5fd80c66b67936755f`) in the release `beaker-cutout-model-v4.1`. It
has the weights of the second version, [stored in fewer bytes](../docs/training/smaller-files.md) than in release `beaker-cutout-model-v4`. The
same file works for the command and in browsers, on the CPU and with WebGPU.

- **`Cutter` in `beaker/src/cutout.rs`** passes the second input, `box`: the bounding box in whole pixels as a fraction of the view, which
  includes the margin (see `crops.inside`). The image stays between 0 and 1, because the model normalizes it itself. Everything outside the
  bounding box is removed, and the views are joined. The output needs no sharpening.
- **`--any-subject`** still uses BiRefNet_lite, because this model only knows birds. If you pass the whole photo as the bounding box, it often
  finds a bird, but it also leaves pieces of the background.
- **New versions:** round the weights with `tools/fewer_bits`, and make the file with `tools/finish.py cutout`, which also saves the masks that
  beaker compares the output of a GPU with. Enter the name, size and checksums in `beaker/src/models.rs` and in `beaker-gui/web/models.md5`. Then run `just web-compare`.
  For the GPU of a Mac, change the file name in `tools/coreml.py` and run `tools/coreml.py cutout`.

## What is left to do

- **Legs:** a third version would have to keep the legs of the second one with less background. It needs new test photos, because all
  parts of the test set have been used.
- **Detector:** most of the remaining failures are birds that the detector misses, often with a confidence just below its threshold.
