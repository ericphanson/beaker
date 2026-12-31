# Quality model

The model behind `beaker quality`: a small network that copies the scores of [PaQ-2-PiQ](../archive/paq2piq/README.md), which beaker used until version 0.7. It is much faster and smaller to download, which matters
in browsers and on phones.

| | PaQ-2-PiQ | This model |
|---|---|---|
| Download (compressed by the server) | 11.8 MB (7.8 MB) | **2.0 MB** (1.7 MB) |
| WebAssembly, 1 / 2 / 4 threads | 165 / 97 / 64 ms | **35 / 25 / 17 ms** |
| WebAssembly memory | 231 MB | **35 MB** |
| ONNX Runtime on the CPU, 1 thread | 65 ms | **10 ms** |

Times are for one photo of 224 × 224 pixels, without opening and resizing it, on an AMD EPYC 7702. [evaluation/quality](../evaluation/quality/RESULTS.md) has all results.

## The network

- **Input:** `input`, `[1, 3, 224, 224]` with values from 0 to 1. The whole photo is squeezed into a square, as for PaQ-2-PiQ.
- **Output:** `output`, `[1, 1]`, the score. PaQ-2-PiQ also scores blocks of the photo, which beaker doesn't use.
- **Encoder:** HGNetV2 b0 with weights from ImageNet (Apache 2.0, from [timm](https://github.com/huggingface/pytorch-image-models)), without its last,
  wide layer. The average and the maximum of its features go into one linear layer.

The same file works natively and in browsers. PaQ-2-PiQ needed a second version for browsers.

## Training

[How the quality model was trained](../docs/training/quality.md) explains why we trained it like this.

`prepare.py` downloads the photos of a list and stores each of them as a square of 224 pixels, together with a random crop. The list for the chosen model
has 121,454 photos under CC BY or CC0: 103,941 from Open Images and 17,513 from iNaturalist. We left out photographers with photos in
`evaluation/`, as far as we know their names. We missed 43 photographers of `series/`, so the test leaves out [their photos](../evaluation/quality/left-out.csv) instead.

`train.py` shows both networks the same picture and trains the small one to return the same score (smooth L1 loss). It also has to predict the features of
PaQ-2-PiQ's last layer, which is only needed for training. 30% of the pictures are crops, and half of the pictures are made worse on the GPU: blurred,
enlarged, noisy, compressed, too dark or too bright. Without them, most of the scores would lie between 70 and 80.

| Run | Network | Photos | Samples | Rank correlation with PaQ-2-PiQ | Mean difference |
|---|---|---|---|---|---|
| 1 | MobileNetV4 small | 142,000 | 3 million | 0.968 | 0.64 |
| Pilot | MobileNetV4 small | 121,454 | 0.5 million | 0.959 | 0.73 |
| Pilot, 25% instead of 50% made worse | MobileNetV4 small | 121,454 | 0.5 million | 0.959 | 0.72 |
| Pilot | HGNetV2 b0 | 121,454 | 0.5 million | 0.960 | 0.72 |
| **2 (chosen)** | HGNetV2 b0 | 121,454 | 9 million | **0.975** | **0.56** |

The rows are in the order of the training. The results are for 1,648 validation photos by other photographers.

![Training curves](../docs/models/quality-training.svg)

**Why HGNetV2 b0?** Both networks copied the scores equally well in the pilots, but HGNetV2 b0 agreed better with people on KonIQ-10k and LIVE in the Wild,
two datasets of photos with ratings. It is 0.6 MB larger.

**What limits the copy?** The score of PaQ-2-PiQ depends on arbitrary details. If the photo is mirrored, it changes by 1.1 points on average, twice as much as the
difference between the two models, and the rank correlation is only 0.91. In the last third of the run, the loss still went down on the training photos, but
the result on the validation photos didn't improve. For a closer copy, we would use more photos rather than a longer run.

**Why another list of photos?** Run 1 used 56,167 photos from iNaturalist collections that include photos for non-commercial use.

Downloading and preparing the photos took 9 minutes, and run 2 took 75 minutes on an RTX 3090. All runs and the test together cost about $0.65. The logs are in [results](results).

```sh
python prepare.py photos.parquet --out DATA
python prepare.py photos.parquet --out DATA --split val2
python train.py DATA --present quality-model-v1-web.onnx --out RUN --samples 9000000 --encoder hgnetv2_b0.ssld_stage2_ft_in1k
python export.py RUN/last.pt --out quality-32-bit.onnx --photos DATA/val2.npy
# Then round the weights (../tools/fewer_bits/README.md) and make the file for beaker
../tools/finish.py quality ROUNDED.onnx --name quality-model-v2.1 --out .
```

## Data and license

The photos remain under their own licenses, and beaker does not redistribute them. PaQ-2-PiQ is under the MIT license, the weights that we started from are under Apache 2.0,
and the photos are listed as CC BY or CC0. We chose them so that this model doesn't have to be limited to non-commercial use like beaker's other models.
