# How the small species model was trained, and why

Beaker 0.8 may get a smaller species model. This chapter explains how we chose the network, the photos and the length of the training, and what we expected before the test. See the [plan](../../evaluation/PLAN-smaller-models.md#species-model) for all measurements and [`distill.py`](../../identify/distill.py) for the training code.

Claude, an AI model, made these decisions on 29 December 2026. The author wanted smaller models for 0.8 where that is feasible, and we limited the cost of all of them to $8.

## In short

| | |
|---|---|
| Network | 8 of the 12 blocks of the present model (DINOv2 ViT-S/14), 280 px |
| Starting weights | the present model |
| Teacher | the present model, 336 px |
| Photos | 1,439,112 of 7,306 species |
| Training | 62,500 steps, 12 million samples |
| GPU and time | RTX 5080, about 4 hours and 45 minutes |
| Cost | about $3 with preparation and pilots, but without the test |

The most important decision was to test the candidates in short pilots. By speed alone, we would have chosen a network with convolutions, but in the pilots, these were too far behind the present model.

## The problem

The present model is slow in a browser. On our test machine, it took 427 ms per bird with two threads and needed 352 MB of memory. Visitors download 26.6 MB.

The download is the easy part. If the weights are rounded more coarsely, it shrinks to 14.9 MB, which costs 0.2 to 0.4 points of accuracy. This needs no training, but doesn't change the time or the memory. Other shortcuts lost too much: leaving out a single one of its 12 blocks cost 2 to 3 points, and an input of 280 px instead of 336 px 1 point. So we planned to train a smaller network, if a pilot was promising.

We set the criteria before the training. If S1, S2, S3 or S5 fails, beaker keeps the present model:

| | The small model, compared to the present one |
|---|---|
| S1 | At most 1.5 points fewer correct species, and no 95% interval below −2.0 |
| S2 | The same for species with fewer than 100 observations, with −2.5 |
| S3 | At the default setting, at most 0.3 points more wrong species names, and at most 5 points fewer birds with a name |
| S4 | At most 2 points more names for birds of unknown species |
| S5 | At most 13 MB to download, at least twice as fast, at most 80% of the memory |

We didn't record why we chose 1.5 points. The limit for the memory was two thirds at first. We changed it to 80% before the training, because we had forgotten the 43 MB of the location network.

## Which networks we compared

We first measured the speed of untrained networks, because it doesn't depend on the training. These three went into the pilots:

| Network, input | Two threads | Memory |
|---|---|---|
| Present model, 336 px | 427 ms | 352 MB |
| MobileNetV4 medium, 320 px | 61 ms | 196 MB |
| TinyViT 11M, 224 px | 77 ms | 213 MB |
| 8 of the present 12 blocks, 280 px | 187 ms | 276 MB |

MobileNetV4 consists of convolutions, and TinyViT mixes them with attention. We expected to end up with a network of this kind: 80 ms, 200 MB, 8 MB to download, and 1 to 2.5 points fewer correct answers. The plan called the accuracy "a guess until the pilot", and the upper end would have failed S1.

We left out ConvNeXt nano and ViT-Tiny because they were slower, EfficientViT b1 and RepViT because they had only been pretrained on the smaller ImageNet-1k, and FastViT because of its license.

### The pilots

In another project of the author, the gap between a student and its teacher had shrunk with the number of samples to the power of −0.43. According to this rule, 41% of the gap after 1.5 million samples is left after 12 million. So the plan was to train each candidate with 1.5 million samples, and to continue with the fastest one that was at most 2.5 points behind. The first version of the plan allowed 3 points, but then the final network would just have missed S1.

| Network | Samples | Points behind |
|---|---|---|
| MobileNetV4 | 1,500,000 | 6.8 |
| TinyViT | 512,000 | 11.2 |
| 8 blocks | 390,000 | 4.2 |

These are balanced validation photos without location, on which the present model gets 88.4% right.

MobileNetV4 failed, because the rule predicts a gap of 2.8 points even after the long training. TinyViT was so far behind after a third of its pilot that we didn't continue. By the rule, it would have been about 7 points behind at the end of the pilot, like MobileNetV4.

The 8 blocks were the slowest candidate, but the only one left. The rule predicted a gap of 2.4 points after 1.5 million samples and 1.0 after 12 million, so we skipped the rest of their pilot and started the long training.

The likely reason for their lead is that they start with weights that already know the species, while the others only know the categories of ImageNet. We didn't test this explanation.

### Which 8 blocks

We removed one block at a time, always the one that increased the loss the least on 6,000 validation photos. Without any training, the remaining 8 blocks got 72.9% right. One of four combinations that we had picked by hand was slightly better (73.7%), so we took that one: blocks 1, 3, 4, 6, 7, 9, 10 and 12. The first 8 blocks only got 0.5%.

The classifier has 192 inputs instead of 384. With 384, the model needed 82% of the present memory and would have failed S5. With 192, it is 78%.

## How the student learns

The student sees the same random view of a bird as the teacher, and learns three things at once: the probabilities of the teacher (weight 3/4), the label of the photo (1/4), and the teacher's last layer of features (1). We didn't record the reason for these weights.

The present model is the teacher because we had nothing better. The much larger BioCLIP 2 had only identified 84.6% of the natural test photos, compared to 87.3% for the present model.

We tested some settings with MobileNetV4, in runs of 150,000 samples. The training photos were still being downloaded, so we trained on 42,625 validation photos and tested on 8,279 others by different photographers:

| Setting | Correct |
|---|---|
| Starting point | 57.3% |
| Without learning the features | 54.6% |
| Twice the learning rate | 46.6% |
| Lower learning rate for the pretrained layers | 57.6% |
| New layer starts with a linear fit | **61.2%** |

**The linear fit** is for networks that were pretrained on other data. They need a new layer that translates their features into those of the teacher. If it starts with random values, the first steps can destroy much of what the network has learned before, so we computed the best linear translation first. The pilots of MobileNetV4 and TinyViT started like this. The 8 blocks didn't need it, because they come from the teacher itself.

We also tried to show each view twice, which saves time for the teacher. In about the same time, this gave 84.0% with the 8 blocks instead of 84.2%, so we dropped it.

## The photos

The present model was trained with up to 130 photos per species. For the student, we raised the limit to 300 and added 646,916 photos.

There were two reasons. The teacher already knew the labels of 93% of its own training photos, so there is less to learn from its answers for them. In the other project, a student with twice as many different photos had been 0.4 points better after the same number of samples. We didn't record why we chose 300.

All new photos are by photographers of the training set, and none by people with photos in the validation or test set.

## How long

12 million samples are 62,500 steps with 192 photos each, or 8.3 passes through the photos. The plan estimated $1.00 for this on an RTX 4070 Ti, but we ended up with an RTX 5080 at twice the price. We didn't compare other lengths or record why it is 12 million. The rule predicted a small enough gap for it, and it fit into the budget. A batch of 256 had exceeded the 16 GB of memory in the first test, while another program was using the GPU, and we kept 192.

The script measures the accuracy on the validation photos 15 times during the training, but we didn't define when we would have stopped early.

## What gave us confidence, and what are the risks

The pilot gave us some confidence. The plan calls S1 "within reach, but not by much".

| Risk | What we did |
|---|---|
| The gap shrinks more slowly than predicted. The rule comes from another task and a network with convolutions | Stricter limit for the pilot |
| The weights have to be rounded coarsely to get below 13 MB, which costs another 0.3 to 0.4 points | Included in the limit |
| Memory is only just within S5 | The test measures the final file |
| The test photos have been used before, for the results of the present model | They weren't used for choices, and we open them once more, for all questions together |
| Some test photos are nearly identical to training photos | We leave out 36, chosen without looking at any answers for them |
| The rented machine fails | A copy of the weights every 10 minutes |

## What went wrong on the way

- **Machines.** It took half an hour to get a working one. On two of them, the GPU didn't work, and three couldn't be reached.
- **Memory.** Preparing the photos on the same machine used up its memory, so the pilot of MobileNetV4 was killed twice.
- **Unequal pilots.** MobileNetV4 only had 669,330 different photos, because the others were still being downloaded. TinyViT and the 8 blocks had all 1,439,112, and TinyViT saw each view twice. This probably doesn't explain several points, but the comparison isn't clean.
- **Less speed than hoped for.** With two threads, the chosen network is 2.3 times as fast as the present one, and MobileNetV4 would have been 7 times as fast. It needs 275 MB of memory instead of 200 MB.

## What we would do differently

- Prepare all photos before the pilots, and give every candidate the same photos and the same number of samples.
- Choose the blocks with training photos and keep the validation photos for the comparison.
- Check the rule for the gap on our own data before relying on it.

We don't know yet whether a network with convolutions would catch up in a much longer training.

## Result

The test hasn't been done yet.
