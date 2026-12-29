# The small quality model

A small network that copies the scores of PaQ-2-PiQ, the model behind `beaker quality`. It is much faster and smaller to download, which matters
in browsers and on phones.

@TABLE@

Times are for one photo of 224 × 224 pixels, without opening and resizing it, on an @CPU@. [evaluation/quality](../../evaluation/quality/RESULTS.md) has all results.

## The network

- **Input:** `input`, `[1, 3, 224, 224]` with values from 0 to 1. The whole photo is squeezed into a square, as for PaQ-2-PiQ.
- **Output:** `output`, `[1, 1]`, the score. PaQ-2-PiQ also returns the scores of 420 blocks of the photo, which beaker doesn't use.
- **Encoder:** HGNetV2 b0 with weights from ImageNet (Apache 2.0, from [timm](https://github.com/huggingface/pytorch-image-models)), without its last,
  wide layer. The average and the maximum of its features go into one linear layer.

The same file works natively and in browsers. PaQ-2-PiQ needs a second version for browsers, which [web_models.py](../../tools/web_models.py) makes.

## Training

`prepare.py` downloads the photos of a list and stores each of them as a square of 224 pixels, together with a random crop. The list for the released model
has 121,454 photos under CC BY or CC0: 103,941 from Open Images and 17,513 from iNaturalist. We left out photographers with photos in
`evaluation/`, as far as we know their names, and the photos themselves.

`train.py` shows both networks the same picture and trains the small one to return the same score (smooth L1 loss). It also has to predict the features of
the present model's last layer, which is only needed for training. 30% of the pictures are crops, and half of the pictures are made worse on the GPU: blurred,
enlarged, noisy, compressed, too dark or too bright. Without them, most of the scores would lie between 70 and 80.

| Run | Network | Photos | Samples | Rank correlation with the present score | Mean difference |
|---|---|---|---|---|---|
@RUNS@

These are 1,648 validation photos by other photographers. The runs with 0.5 million samples were pilots to choose the network.

![Training curves](../../docs/models/quality-training.svg)

@PEOPLE@

The training took @TIME@ on an RTX 3090, including @PREPARE@ to download and prepare the photos, and cost about @COST@. The logs are in [results](results).

```sh
python prepare.py photos.parquet --out DATA
python prepare.py photos.parquet --out DATA --split val2
python train.py DATA --present quality-model-v1-web.onnx --out RUN --samples 9000000 --encoder hgnetv2_b0.ssld_stage2_ft_in1k
python export.py RUN/last.pt --out quality-model-v2.onnx --photos DATA/val2.npy
```

## Data and license

The photos remain under their own licenses, and beaker does not redistribute them. PaQ-2-PiQ, whose scores the model learned, is under the MIT license, and the
photos can be used commercially, so this model isn't limited to non-commercial use like beaker's other models.
