# How the cutout model was trained

This page explains the decisions behind the model of `beaker cutout`. The [README of the model](../../cutout-model/README.md) describes how
to train it, and [models.md](../models.md#cutouts) summarizes how well it works. Claude, an AI model, made the decisions on 28 December
2026, except where we mention the author.

## In short

| | |
|---|---|
| Network | HGNetV2 b0 with a small decoder, 2.3 million weights, 768 × 768 pixels |
| Starting weights | ImageNet for the encoder, random for the decoder |
| Data | 30,000 crops of birds, labeled by two larger models |
| Length | 1.4 million samples (one crop shown once), about 47 per crop |
| Time | 1 hour 45 minutes on an RTX 3090, after 90 minutes of labeling on two GPUs |
| Cost | About $2.50 (limit: $9), including pilots and two other long runs |
| Result | 20.0% of the test photos fail (BiRefNet_lite: 25.1%, ISNet: 40.4%), with a file of 2.6 MB |

A photo fails if more than 10% of the birds' area is missing, if as much background is left, or if a bird is mostly missing. All models fail
more often on the test photos than on the validation photos (our model: 11.1%), mostly because more of them come from difficult sources.

The most important decision came from the author, an hour after the work had started: the quality of ISNet, the model of beaker 0.6, was
good enough, and speed and size mattered more. We then switched to much smaller networks.

## The problem

During the development of 0.7, we had replaced ISNet with BiRefNet_lite. It failed on 13.4% instead of 25.8% of the validation photos, but
took 1.6 times the CPU time. In browsers, it needed at least 1.6 GB of memory, too much for a phone, and 3 to 14 seconds per photo without
a GPU.

Our first goal was a model as good as BiRefNet_lite with at most 12 MB, 0.4 GB of memory and 1 second per bird. After the author's decision,
it only had to fail no more often than ISNet. Among such models, the smallest and fastest would win.

At the author's request, we also compared more than 30 [existing models and variants](../../evaluation/cutout/MODELS.md) for about $0.90.
The best small one, EdgeTAM, has 9.8 MB and failed on 13.8% of the validation photos. Our first pilots already did better, so we continued
and kept EdgeTAM as the fallback.

## Why this network

We only considered small encoders with pretrained weights under a free license. ONNX Runtime is slow in browsers with some kinds of layers,
so we timed nine encoders before we trained any, and only used 3 × 3 depthwise convolutions in the decoder. RepViT m0.9 took almost twice
as long as HGNetV2 b0, and EfficientViT b0 was faster than it. We trained neither of them, and didn't record why.

We trained these candidates on 120,000 samples each, which took 4 to 7 minutes, and compared them on 613 validation photos:

| Network, input | Time, 4 threads | Failures | Hazy photos |
|---|---|---|---|
| **HGNetV2 b0, 768** | 69 ms | 9.9% | 10.9% |
| MobileNetV4 small, 768 | 64 ms | 9.8% | 14.0% |
| MobileNetV4 small, 512 | 30 ms | 10.6% | 18.9% |
| the same at half width, 768 | 42 ms | 11.1% | 25.3% |
| Layers on the detector's features, 768 | 38 ms | 9.5% | 4.6% |
| *BiRefNet_lite* | | 12.7% | 0.3% |

A photo is hazy if some of its background stays slightly visible. The failure rates were similar, because most failures were birds that the
detector had missed. We picked three networks for long runs: HGNetV2 b0, MobileNetV4 at 512 pixels because it was twice as fast, and the
layers on the detector's features.

**The detector's features** were the author's suggestion. Beaker runs the detector anyway, and we expected this design to win. But every new
detector would need a new cutout model, so we set a condition before we had any results: 2 points fewer failures at the same speed, or the
same quality in half the time. After the long runs, it had the least haze and the best soft edges. But it failed on 10.8% of all validation
photos instead of 11.1%, and it wasn't faster than MobileNetV4 at 512 pixels, so we didn't use it. It never took part in a blind comparison.

**The other two** both failed on 11.1%. We saw no difference at the size of a collage, so we first chose the faster MobileNetV4. But the
plan for the final test included a blind comparison of 80 cutouts by an AI judge. There, HGNetV2 was better in 31 and worse in 12, because
it kept more toes and beaks. The plan had said that such a result would decide, so beaker uses HGNetV2, although it
takes more than twice as long.

## The data

We cut 134,000 birds out of photos from iNaturalist (72%), Open Images, CUB-200-2011 and COCO. The detector had been trained on most of
these photos. We left out the evaluation photos and all photographers of the test photos, as far as Open Images names them. The validation
photos do share photographers with the training photos, so their results are slightly optimistic.

Many of these photos are only licensed for non-commercial use, so the same applies to our model, but not to ISNet and BiRefNet_lite. We knew
this before the training.

Large models made the labels, and only 18% of the birds also had an outline drawn by a person. On our validation photos, SAM 2.1 failed
least often (10.6%), and it gets the bounding box, so it knows which bird is meant. The full BiRefNet (11.3%) had more precise and less hazy
edges. The labels take the bird from SAM, or from a person's outline if there is one, and the edges from BiRefNet. We ignored pixels on
which they contradict each other, and dropped crops on which they mostly disagreed.

**GPU time set the number of labels.** We had expected that 60,000 to 150,000 would be plenty, and planned 80,000. But a pilot that shared
its GPU with the labeling only reached 27 crops per second instead of 280. We therefore stopped labeling on this machine after 14,000
crops, and on the second one after 20,000, when the long run needed it. After filtering, 30,000 were left. We never measured whether more
would have helped.

## The recipe

- **Input:** The encoder sees the crop at 384 pixels, and a narrow branch reads all 768 pixels to sharpen the edges. The bounding box is a
  fourth channel, so that the network can tell the bird from its neighbors. Almost half of the crops show more than one bird.
- **Losses:** cross-entropy with five times the weight along the outline, overlap, the error at the edges, and their sharpness (weight 2).
- **Optimizer:** AdamW, batches of 32, a learning rate of 0.001 (0.0003 for the encoder) with a cosine schedule, and averaged weights.
- **Sampling:** Crops with a person's outline were used more often because they are rare, and so were those on which the two models agreed
  less.
- **Augmentation:** imprecise boxes, other margins, birds cut off by the edge, colors, blur, noise, and a second bird pasted into the crop.

We didn't compare other losses, weights or learning rates, so these are guesses. We only tested the pasted bird: MobileNetV4 did equally
well without it.

## How long

We didn't record why we chose 1.4 million samples, and there was no rule for stopping early.

![Training losses and validation results of the cutout model](../models/cutout-training.svg)

After 160,000 samples, the failure rate hardly changed. The edges improved until about a million samples, so a longer run would probably
not have helped much.

At 160,000 samples, 11.6% of the 613 photos were hazy, so we added a step to the exported file that sets opacities below 0.1 to 0 and those
above 0.9 to 1. In the final model, it lowers this share from 6.4 to 0.3%.

## What gave us confidence, and what were the risks

When we changed the goal, we thought that a small model had a good chance: ISNet is made for any subject, while ours only had to learn birds
and is told where the bird is. The large models also failed less than half as often as ISNet, so there was room to improve. The first pilot
then failed on 9.8% of the 613 photos, compared with 24.6% for ISNet. We checked that no evaluation photo had been used for training.

| Risk | What we did | What happened |
|---|---|---|
| Too slow in browsers | Timed networks before training | 0.07 s with four threads of a server, not timed on a phone |
| An existing model is better | EdgeTAM in the same final test | It failed on 2.6 points more photos |
| Labels repeat the errors of the large models | Two different models, contradictions ignored | BiRefNet missed legs in 9% of the outlined crops, but our model fails less often than BiRefNet_lite |
| Validation photos used for too many choices | Six criteria for unused test photos, set in advance | All six passed |
| The numbers miss visible errors | Blind comparison | It changed our choice |
| Beaks and legs are lost | We asked for complete ones, but didn't measure it | A quarter of the birds with thin legs lose part of one |

## Version 2, which we didn't use

After the test, we noticed that the model removes a leg that ISNet keeps in the photo at the top of beaker's README. The failure rate
ignores this, because a leg is less than 10% of a bird's area. We built a measure for thin parts, and it contradicted our impression: of
the birds with thin legs in the validation photos, our model lost a leg of 25.6%, but ISNet of 35.3%. That was still a lot for a collage,
so we tried one more round.

We suspected that the labels marked legs as background, which was mostly wrong: 17,000 more crops with outlines by people hardly helped (25.4
to 24.9%). A loss for thin parts did, but at first the model also kept more twigs, until the loss also counted thin parts that only the
output has. On the validation photos, version 2 lost a leg of 20.7% instead of 25.9%.

On the last unused test photos, it was 22.4 instead of 25.1%. This is about half of the gain on the validation photos, which we had also
used to choose this version. Two of four criteria failed narrowly: the upper ends of the intervals were 1.12 points for the increase of
the failure rate (limit: 1) and 2.05 points for leftover pieces of background (limit: 2). In a blind comparison of 60 photos, version 2 was
better in 14 and worse in 5, but by our plan this could only rule out a model. So beaker keeps version 1. This round cost another $2 to
$2.50.

## Expected and actual results

| | Goal | Measured |
|---|---|---|
| Failures | No more than ISNet, but perhaps more than BiRefNet_lite | Half as many as ISNet, 5.1 points fewer than BiRefNet_lite |
| File | 2 to 6 MB | 2.6 MB |
| Time per bird, four threads | 0.1 to 0.2 s | 0.07 s |

## What we would do differently

- **Save the complete log.** We ended the rented machine without copying it, so only nine lines remain.
- **Compare cutouts blind before choosing a network,** and measure thin parts from the start.
- **Look for photos with permissive licenses,** as we did a day later for the [quality model](quality.md).
- **Vary the number of labels and the weights of the losses.** We don't know whether they limit the model.
- **Improve the detector first.** In 158 of the 268 failed test photos, it had missed a bird.
