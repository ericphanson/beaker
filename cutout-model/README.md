# The cutout model

A small convolutional network that cuts one bird out of a photo. It gets the view around a detected bird and the bird's bounding box,
and returns the opacity of every pixel. We trained it on birds alone, with masks from much larger models as labels, so that beaker can
cut out birds quickly on a phone.

| | ISNet (beaker 0.6) | BiRefNet_lite | this model |
|---|---|---|---|
@@TABLE@@

@@TABLETEXT@@

## The network

- **Input:** `image`, `[1, 3, 768, 768]` with values from 0 to 1, and `box`, `[1, 4]`: the left, top, right and bottom edge of the bounding
  box as fractions of the image. The image is the bounding box plus a margin of 25% of its longer side, squeezed into a square, exactly as
  for the other models in `beaker/src/cutout.rs`.
- **Output:** `opacity`, `[1, 1, 768, 768]`, from 0 to 1.
- **Encoder:** HGNetV2 b0 with weights from ImageNet (Apache 2.0, from [timm](https://github.com/huggingface/pytorch-image-models)). It sees
  the image at 384 pixels, with the bounding box as a fourth channel, so it can tell the bird from its neighbors.
- **Decoder:** two small attention layers at the lowest resolution, then a few depthwise convolutions per level. A narrow branch reads
  the full 768 pixels to sharpen the edges.

All depthwise convolutions are 3x3, because onnxruntime is slow with larger ones when it runs in a browser without a GPU.

## Training data

`prepare.py` cuts 134,000 birds out of the detector's training photos and out of Open Images, COCO and CUB-200-2011. None of the photos
in `evaluation/` is among them, nor any other photo by the same photographers, as far as Open Images names them.

`label.py` labels them with two models. BiRefNet has fine, soft edges but doesn't know which object is meant. SAM 2.1 (large) gets
the bounding box and finds the right bird, but its edges are coarse. The label combines them: the bird from SAM, or from a person's
outline if there is one, and the edges from BiRefNet. Pixels on which they contradict each other are ignored in training, and crops on
which they don't agree at all are dropped. We labeled 34,000 crops and kept 30,000, which show birds of 28 to 1,600 pixels. Almost half
of the crops contain more than one bird.

The photos remain under their own licenses. Several sources only allow non-commercial research, so beaker does not redistribute any of the
photos.

## Training

    python prepare.py open-images --pack PACK --out DIR
    python prepare.py crops --pack PACK --out DIR --cub SEGMENTATIONS --cub-names images.txt
    python label.py DIR
    python pack.py DIR --out CROPS
    python train.py CROPS --out RUN --encoder hgnetv2_b0.ssld_stage2_ft_in1k --samples 1400000
    python export.py RUN/last.pt --out MODELS --name bird-cutout-v1
    python evaluate.py --data DATA --boxes BOXES.jsonl --masks RUN/last.pt
    python sheets.py photos --data DATA --out sheet.jpg --runs birefnet-lite RUN --ids ID ...

PACK is the training set of the detector (`detector/pack.py`), and DATA is the folder that `evaluation/cutout/score.py` uses. @@COST@@

Training varies the crops on the GPU: imprecise bounding boxes, other margins, birds cut off by the edge of the photo, colors, blur, noise,
and a second bird pasted in front of or behind the first one.

## Choosing the network

We trained each candidate on 120,000 samples from 11,500 crops, which takes 4 to 7 minutes, and compared them on a quarter of the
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

@@HEADTEXT@@
