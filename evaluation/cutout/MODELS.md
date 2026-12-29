# Models for the cutout

Beaker 0.6 cut out birds with ISNet, and now uses BiRefNet_lite with an input of 768 pixels. It is better, but too large and too
slow for a browser without WebGPU, and above all for phones. This report looks for the smallest and fastest existing model that is
at least as good as ISNet. The results are from 28 December 2026.

## Summary

- **Update:** the model that we have trained since then is better than all of these, and smaller
  ([RESULTS.md](./RESULTS.md#the-small-cutout-model)). Beaker should use it on all platforms.
- **EdgeTAM with an input of 512 pixels is the best existing model for phones.** Beaker's bounding box tells it which bird to cut out.
  It is a 9.8 MB download and takes 0.15 s on 4 threads or 0.34 s on one thread in wasm, with 0.15 GB of memory. ISNet needs 15 to
  24 times as long. The failure rate is 12 points lower than ISNet's, and about the same as with today's model (0.4 points higher,
  -0.7 to 1.6). Its edges are the best of the small models.
- **D-FINE-seg N with 416 pixels is even smaller**, with 4.9 MB and 0.13 or 0.26 s. The failure rate is 10 points lower than
  ISNet's, but 2.0 points higher than EdgeTAM's, and it leaves a visible rim of background around many birds.
- **RF-DETR Seg Nano has the lowest failure rate of the three**, 1.6 points below today's model, and is 5 to 7 times as fast. It
  is a 36 MB download, needs 0.4 GB, and leaves rims too.
- The masks of all three are hazy, and need the [sharpening](#what-we-compared-and-how) described below. We have not run any of
  them on a phone yet, and have not used the test set.

## What we compared, and how

Every model got the same input that beaker gives its model now: a crop around each detected bird with a margin of 25%, scaled to
the input size of the model. The masks then went through the same rules as in `beaker/src/cutout.rs`, which
[models.py](./models.py) reimplements. The photos and the main metric, the failure rate, are explained in
[RESULTS.md](./RESULTS.md). We only used the validation set.

To check the script, we compared it with beaker itself. With today's model, the same 63 of 409 photos fail in both, and on all
2,450 photos 328 fail instead of 327. ISNet's failure rate is 12.4 points higher than that of today's model, and 12.5 in
RESULTS.md.

All candidates ran on every sixth photo (409 photos, stratified by source). The best small ones then ran on all 2,450 photos, and
we looked at 60 birds side by side on dark, light and red backgrounds. There are three kinds of models:

- **Background removal** (ISNet, U²-Net, BiRefNet) only gets the crop.
- **Models with a box prompt** (the SAM family) also get the bounding box from beaker's detector.
- **Instance segmentation** (RF-DETR Seg, D-FINE-seg) detects objects by itself. We use the mask of the object with the highest
  product of its bird probability and its overlap (IoU) with beaker's bounding box, without a threshold.

**Sharpening.** The failure rate only looks at pixels with an opacity of at least 50%, so it does not notice haze. Without
sharpening, 60% of the cutouts from D-FINE-seg N have haze over more than 1% of the background; with today's model it is 0.2%. For
the last two kinds of models, we therefore enlarge the logits instead of the opacity and multiply them by 3 before the sigmoid.
This leaves the failure rate almost unchanged, and costs hardly any time. EdgeTAM is often unsure about parts of the bird and
leaves holes in them, so for the input of 512 pixels we add 0.5 to the logits and multiply by 6. This reduces the failure rate
from 14.3 to 13.8%. We chose these numbers on the 409 photos, which are also part of the final 2,450.

## Results on all 2,450 photos

Ordered by speed in wasm. The instance segmentation models and EdgeTAM are sharpened. RF-DETR Seg Small (11.6%) is between Nano
and Medium.

| Model, input size | 8-bit size | wasm, 4 / 1 threads | Memory | Failure rate | Against ISNet | Against today's | Outline | Soft edge | Hazy |
|---|---|---|---|---|---|---|---|---|---|
| **D-FINE-seg N, 416** | 4.9 MB | 0.13 / 0.26 s | 0.13 GB | 15.8% (14.2 to 17.5) | -10.0 (-11.6 to -8.4) | +2.4 (1.3 to 3.7) | 16.0 (13.7) | 18.1 (20.2) | 6.5 |
| **EdgeTAM, 512** | 9.8 MB | 0.15 / 0.34 s | 0.15 GB | 13.8% (12.3 to 15.4) | -12.0 (-13.7 to -10.3) | +0.4 (-0.7 to 1.6) | 14.4 (13.7) | 12.1 (21.2) | 4.1 |
| U²-Net small, 320 ¹ | 1.2 MB | 0.29 / 1.05 s | 0.24 GB | 25.4% (23.5 to 27.4) | -0.4 (-1.9 to 1.1) | +12.0 (10.5 to 13.6) | 14.7 (13.5) | 18.1 (19.6) | 16.6 |
| D-FINE-seg S, 416 ¹ ² | 12.8 MB | 0.51 / 0.83 s | 0.20 GB | 14.6% (13.0 to 16.2) | -11.2 (-12.8 to -9.6) | +1.2 (0.1 to 2.3) | 14.9 (13.8) | 16.7 (21.1) | 3.2 |
| EdgeTAM, 1024 ² | 9.8 MB | 0.52 / 1.28 s | 0.26 GB | 14.9% (13.4 to 16.6) | -10.9 (-12.5 to -9.2) | +1.6 (0.4 to 2.8) | 15.1 (13.7) | 12.2 (20.9) | 9.6 |
| **RF-DETR Seg Nano, 312** | 36 MB | 0.54 / 1.28 s | 0.41 GB | 11.8% (10.3 to 13.4) | -14.0 (-15.6 to -12.3) | -1.6 (-2.6 to -0.5) | 13.8 (13.8) | 12.6 (20.8) | 1.5 |
| RF-DETR Seg Medium, 432 ¹ ² | 35 MB | 0.89 / 2.35 s | 0.49 GB | 11.9% (10.4 to 13.4) | -13.9 (-15.5 to -12.2) | -1.5 (-2.6 to -0.4) | 13.0 (13.8) | 12.1 (21.0) | 1.8 |
| ISNet, 1024 ¹ | 47 MB | 2.2 / 8.3 s | 0.84 GB | 25.8% (23.8 to 27.8) | | +12.4 (10.8 to 14.0) | 13.9 | 21.5 | 12.8 |
| BiRefNet_lite, 768 (today) | 46 MB | 2.9 / 9.4 s | 1.6 GB | 13.4% (11.9 to 15.0) | -12.4 (-14.0 to -10.8) | | 12.7 (13.8) | 10.7 (21.5) | 0.2 |

- **Outline** is the percentage of wrong pixels in a narrow band around the outline (2% of the bird's length on both sides).
  **Soft edge** is the mean error of the opacity at the edge, in percent, on 124 photos with precise outlines. Both only count
  photos on which ISNet and the model succeed, with ISNet's value on them in parentheses. **Hazy** is the percentage of photos
  with haze over more than 1% of the background.
- Rows marked with ¹ were evaluated with 32-bit weights. 8 bits add 0.5 points to the failure rate of D-FINE-seg N, 0.7 to
  EdgeTAM's (409 photos), and nothing to that of RF-DETR Seg Nano (409 photos).
- Times are the median for the model alone, for one bird, with ONNX Runtime Web 1.31.1 in Chromium on an EPYC 4564P. Rows marked
  with ² ran on busier machines, where today's model took 3.6 and 9.3 s. Memory is the wasm heap at its largest.

**Native and WebGPU.** With ONNX Runtime on 4 threads of the same processor, EdgeTAM at 512 takes 55 ms, D-FINE-seg N at 416 64
ms, RF-DETR Seg Nano 178 ms, ISNet 1.09 s and today's model 1.71 s. All three also run on WebGPU, with the same answers: RF-DETR
Seg Nano in 36 ms (RTX A4500) and EdgeTAM at 512 in 45 ms (RTX A4000). D-FINE-seg N takes 0.3 s there, no less than in wasm.

Percentage of photos that fail, by the kind of failure (a photo can have several), by the length of the largest bird relative to
the photo's longer side, and by source (without the 102 photos from OVIS, EntitySeg and BIG):

| | Photos | ISNet | Today | EdgeTAM, 512 | D-FINE-seg N, 416 | RF-DETR Seg Nano |
|---|---|---|---|---|---|---|
| More than 10% of the birds' area is missing | 2,450 | 19.3 | 7.3 | 7.6 | 8.3 | 6.7 |
| Background, more than 10% of the birds' area | 2,450 | 3.5 | 4.2 | 4.3 | 5.4 | 2.6 |
| A bird is mostly missing | 2,450 | 16.9 | 8.2 | 7.5 | 7.9 | 7.8 |
| Largest bird under 10% | 176 | 82.4 | 54.0 | 42.0 | 44.9 | 46.6 |
| 10 to 30% | 419 | 38.4 | 22.9 | 21.2 | 23.2 | 17.2 |
| 30 to 60% | 880 | 18.9 | 10.7 | 11.5 | 15.0 | 9.3 |
| 60% or more | 975 | 16.5 | 4.4 | 7.7 | 8.2 | 5.5 |
| Open Images | 1,446 | 12.2 | 3.4 | 5.8 | 7.0 | 4.0 |
| COCONut | 556 | 43.5 | 27.2 | 22.7 | 23.4 | 20.1 |
| PASCAL VOC | 201 | 30.8 | 20.4 | 16.9 | 18.4 | 13.4 |
| COD10K, hidden birds | 145 | 51.7 | 23.4 | 30.3 | 42.1 | 28.3 |

All three beat ISNet for birds of every size and for every source, but today's model still fails least on large birds and on Open
Images. RF-DETR Seg and D-FINE-seg were trained on COCO, whose outlines are similar to those of COCONut, which may explain part of
their advantage there.

**What the cutouts look like.** ISNet and BiRefNet_lite reproduce single feathers and hairs, and none of the small models does.
EdgeTAM comes closest and has the narrowest rims, but sometimes a patch of the bird is missing, for example the white flank of a
duck, or has holes in a checkerboard pattern. RF-DETR Seg Nano returns the whole bird most reliably, but its outline is smooth:
the gaps between flight feathers are filled with sky, and dark birds have a thin rim of the background's color. D-FINE-seg N has
wider rims, and sometimes includes a piece of a branch.

## First round, 409 photos

The 95% intervals are about ±4 points here. For comparison: ISNet 26.9%, today's model 15.4%, EdgeTAM at 512 15.2%, D-FINE-seg N
at 416 16.1%, RF-DETR Seg Nano 13.0%. All licenses are Apache 2.0 or MIT, except that of SAM 3.

| Kind | Failure rates | Why not |
|---|---|---|
| ISNet with smaller inputs | 768: 25.2%, 512: 29.8%, 384: 39.1% | worse at 512, and still a 47 MB download |
| BiRefNet_lite with other inputs | 384: 20.3%, 512: 16.1%, 1024: 13.5% | slow, and at 512 still 1.8 s in wasm and 2.2 GB |
| BiRefNet_lite, other weights | 2K: 19.6%, matting: 25.2% | worse than today's |
| BiRefNet, large | general: 12.5%, 512: 12.0%, dynamic: 11.0%, DIS5K: 17.6%, massive: 20.8% | about 230 MB; "dynamic" is a good teacher |
| Other background removal | U²-Net: 23.0%, BEN2: 17.4%, BEN3: 16.4%, ormbg: 38.1%, MODNet: 61.6%, Finegrain box segmenter: 15.2% | larger or worse |
| SAM 2.1, SAM 3 | 2.1 tiny: 13.9%, 2.1 small: 12.7%, 3: 13.7% | 2.1 tiny already takes 3.3 s in wasm |
| Other small SAMs | EfficientTAM Ti: 13.0%, Ti at 512: 15.4%, S at 512: 13.9%, EfficientSAM Ti and S: 15.2%, MobileSAM: 20.8%, SlimSAM: 20.1% | not clearly better than EdgeTAM at 512, or worse. EfficientTAM is not timed |
| Instance segmentation | RF-DETR Seg Large: 13.0%, D-FINE-seg M: 15.2%, L: 14.2%, N at 320: 17.1% | larger or worse. D-FINE-seg M at 416 has 13.1% on all 2,450 photos, but about 22 MB |

- **The position of the head**, as a second prompt, may help a little: EdgeTAM goes from 14.9% to 13.7% at 1024 and from 15.4% to
  14.9% at 512, SAM 2.1 tiny from 13.9% to 13.2%, but EfficientSAM stays the same.
- **Refining a coarse mask on the photo did not help.** With a guided filter, the error along the outline of RF-DETR Seg Nano
  rises from 15.9 to 16.3%. Closed-form matting raises it from 15.8 to 17.2%, and the failure rate from 13.0 to 13.9%.

## Recommendations

- **Phones and browsers:** EdgeTAM at 512 pixels, with its own sharpening. It passes on every count we could measure: quality,
  download size, memory, and speed in wasm and on WebGPU. If 5 MB matter more than the edges, D-FINE-seg N at 416.
- **Native:** keep BiRefNet_lite where edges matter, since it is still the best at feathers and large birds. As a fast option,
  RF-DETR Seg Nano or the same EdgeTAM as in the browser.
- **Our own model** has to beat 13.8% in 0.15 s with 9.8 MB, or 15.8% in 0.13 s with 4.9 MB.
- Before a release, the choice has to be confirmed on the test set and timed on a phone. Beaker's `Cutter` also needs an input for
  the box, and the sharpening.

## Limitations

- InSPyReNet returned nothing usable in our script, which is probably our mistake. silueta and bria-rmbg 2.0, whose license does
  not allow us to ship it, did not finish within our time limit. We did not try non-commercial (ECSeg, EdgeSAM) or AGPL models,
  nor withoutBG, RTMDet-Ins and EfficientSAM3.
- We did not count the defects in the 60 birds, and saw 15 of them only with EdgeTAM at 1024 and D-FINE-seg N at 640. Some of the
  validation photos may be among the training photos of the SAM family.

## Reproducing the results

`models.sh` prepares a rented machine with a GPU. `adapters.py` has the models, and `models_export.py` writes them as ONNX files.

```bash
python3 models.py --data DATA --boxes boxes.jsonl --every 6 isnet today edgetam@512 dfine-n@416
python3 models.py --data DATA --boxes boxes.jsonl --refine sharp filled -- edgetam@512 dfine-n@416
python3 models_table.py --data DATA isnet today edgetam@512+filled dfine-n@416+sharp
```
