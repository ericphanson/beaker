# The cutout model

A small convolutional network that cuts one bird out of a photo. It gets the view around a detected bird and the bird's bounding box,
and returns the opacity of every pixel. We trained it on birds alone, with masks from much larger models as labels, so that beaker can
cut out birds quickly on a phone.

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

Times for this model were measured with onnxruntime-web in Node.js on an AMD EPYC 9554, without preparing the photo or writing the
result. Those for the other two are from Chromium on a different machine and come from our comparison of existing models
([MODELS.md](../evaluation/cutout/MODELS.md)).

**What goes wrong:** parts of large birds are missing now and then, such as the head of a gannet behind its own wing. In front of a bird,
driftwood or a tree trunk of the same color may be kept. A clear reflection in the water may be kept as well.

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
of the crops contain more than one bird. For the first 14,000 labels, the measured agreement was lost when we stopped the run early, so
we dropped the crops whose label doesn't fill the bounding box (intersection over union below 0.8) instead.

The photos remain under their own licenses. Several sources only allow non-commercial research, so beaker does not redistribute any of the
photos.

## Training

    python prepare.py open-images --pack PACK --out DIR
    python prepare.py crops --pack PACK --out DIR --cub SEGMENTATIONS --cub-names images.txt
    python label.py DIR
    python pack.py DIR --out CROPS
    python train.py CROPS --out RUN --encoder hgnetv2_b0.ssld_stage2_ft_in1k --size 768 --samples 1400000
    python export.py RUN/last.pt --out MODELS --name bird-cutout-768
    python evaluate.py --data DATA --boxes BOXES.jsonl --masks RUN/last.pt
    python sheets.py photos --data DATA --out sheet.jpg --runs birefnet-lite RUN --ids ID ...

PACK is the training set of the detector (`detector/pack.py`), and DATA is the folder that `evaluation/cutout/score.py` uses. Labeling took about
90 minutes on two consumer GPUs (an RTX 5080 and an RTX 3090), and training took 40 minutes on the RTX 5080.

Training varies the crops on the GPU: imprecise bounding boxes, other margins, birds cut off by the edge of the photo, colors, blur, noise,
and a second bird pasted in front of or behind the first one.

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

## What is left to do

Beaker does not use the model yet. The file is `bird-cutout-768.onnx` (2,556,792 bytes, MD5 `f67809ebe33d592aea3d6ba982b127a1`), which will be in the
release `beaker-cutout-model-v4`. The same file works for the command and in browsers.

- **`beaker/src/models.rs`:** replace the entries for `Role::Cutout`, both the one for the command and the one for the web.
- **`beaker/src/cutout.rs`:** `Cutter` has to pass the second input, `box`. It is `region`, the bounding box in whole
  pixels, as a fraction of `view`, which includes the margin (see `crops.inside`). The image stays between 0 and 1, and the model normalizes it itself. The metadata has
  `beaker.mean` 0 and `beaker.sd` 1 for this reason. The rest stays as it is: the margin of 25%, bilinear resizing, removing everything
  outside the box, and joining the views. The output needs no sharpening.
- **Check:** with the program, the failure rate on the validation photos should be 11.1% (`evaluation/cutout/score.py`). `evaluate.py` gives the
  same number for the file.
- **`--any-subject`** runs the cutout model on the whole photo, without a bounding box. The new model only knows birds, and we have not tested
  it on anything else. Either keep BiRefNet_lite for this option, or test a box of `[0, 0, 1, 1]` first.
- **Browsers:** WebAssembly is fast enough, so a GPU isn't needed. We have not tried the file with WebGPU. The web app hides cutouts on phones
  because of the memory that BiRefNet needs, and this restriction can go after a test on a real phone.
- **Core ML:** `tools/coreml.py` and the engine for Apple silicon are built around BiRefNet_lite. On a Mac, the new model can run on the CPU.
- **Documentation:** the README, NOTICE and `docs/web.md` still describe BiRefNet_lite. The new model is for non-commercial use only, so its
  license note belongs next to that of the detector.
- **Detector:** most of the remaining failures are birds that the detector misses, often with a confidence just below its threshold.
