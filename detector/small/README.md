# Small detector

An experiment: can a 10 MB network replace the 31 MB detector of `beaker detect`, mainly so that beaker runs faster on phones and in
browsers? The [plan](../../evaluation/detector/PLAN-small.md) has the criteria. **The model trained here is 2.6 times as fast, but does not
meet them on the validation photos ("dev"), so beaker does not use it.** The sealed test sets were not opened.

| File | Purpose |
|---|---|
| `label.py` | Pack the photos, and label them with two larger detectors |
| `kinds.py`, `network.py` | The network and its loss |
| `train.py`, `dev.py` | Training, and evaluation on dev |
| `export.py` | Export to ONNX, with the inputs, outputs and metadata of the present detector |
| `candidates.py`, `speed.mjs`, `speed.py`, `webgpu.mjs` | Speed of possible networks, measured before the training |

## Network

[D-FINE-S](https://github.com/Peterande/D-FINE) (Apache 2.0) with 10.2 million weights, starting from its Objects365 and COCO weights. We added
the directions of head and body, and the pose for each query, and the habitat for the whole photo. Besides birds, heads, eyes and beaks, the
network detects people, other animals and things. These three classes only teach it what is not a bird. The ONNX file does not output them, but
lowers the score of a bird by half of its highest score in these classes, and maps the scores so that 0.5 and 0.7 mean roughly the same as in
the present detector.

The file has 9.8 MB: most weights have 8 bits, and 34 tensors that are least affected have about 5 (`tools/shrink.py --most 9.9`). On 100 dev
photos, the 32-bit file finds the same 176 birds as PyTorch. The small file finds 174 of them, with a mean IoU of 0.98, a mean difference of
0.015 in the score, and the same pose for 166.

## Data

| Source | Photos | Share of the samples |
|---|---|---|
| Training set of the present detector ([sources](../README.md#data)), without photographers of the collage evaluation | 113,650 | 75% |
| More iNaturalist photos of flocks | 11,992 | 15% |
| Open Images: photos in which people looked for a bird and found none, at most two per photographer | 28,404 | 10% |

- Birds: labels by people stay. In flocks and Open Images, we added birds with a mean score of 0.7 from the present detector and D-FINE-X. The
  loss ignores less certain ones.
- Heads, eyes, beaks and directions: by the present detector, in close-ups of 271,515 birds. Poses and habitats: by the present detector.
- People, animals and things: by D-FINE-X.
- No photographer of an Open Images photo in `evaluation/detector` is among those of the 28,404 new photos.

## Training

On an RTX 3090 with 130 photos per second (inputs of 512 to 768 pixels, 16-bit floats, compiled backbone and encoder). The GPU was the
limit, not reading the photos.

1. 600,000 samples without the three additional classes and the 28,404 photos. After 250,000 samples, the network found 80.5% of the birds at
   the present detector's rate of false boxes, more than the 78% that the plan requires to continue. After 500,000 it was 82.4%. Most false birds
   were people, other animals and things, so we stopped there and made one change: the classes and photos above.
2. 1.5 million samples with the change, starting from the weights of the first training. The result rose from 82.8% after 125,000 samples to
   85.1% after 375,000 and 86.1% at the end.

## Results on dev

Speed on an EPYC 9575F, median of 3 to 10 runs in turn with the present detector:

| | Present, 576 px | Small, 672 px | |
|---|---|---|---|
| File | 31.4 MB | 9.8 MB | |
| WebAssembly, 1 / 2 / 4 threads | 1956 / 1075 / 812 ms | 766 / 419 / 291 ms | 2.6 / 2.6 / 2.8 times as fast |
| WebAssembly memory | 444 MB | 217 MB | |
| Native, 4 threads | 196 ms | 92 ms | 2.1 times as fast |

At 704 pixels, the network is a little better, but only 2.46 times as fast; the plan requires 2.5. We could not measure WebGPU with the trained
file, because the browser found no graphics card on the rented machine. Before the training, D-FINE-S at 640 pixels took 21 ms and the present detector 30 ms.

`beaker detect` with both models, on 2,925 photos (`evaluation/detector/score.py`), with 95% intervals of the difference. We chose the input size, the
thresholds and the effect of the three classes on these photos, so the results of the small detector are, if anything, too good:

| | Criterion | Present | Small | Difference | |
|---|---|---|---|---|---|
| B1 | Birds found (%) | 88.7 | 85.8 | −3.0 [−4.0, −2.0] | fails (≥ −2, above −4) |
| | of these, 10% of the photo or larger | 95.9 | 92.8 | −3.1 [−4.1, −2.1] | |
| F1 | Photos without birds with a box (%) | 20.8 | 16.8 | −4.0 [−7.7, −0.3] | passes |
| F2 | False birds per 100 photos | 22.0 | 26.9 | +4.9 [−2.9, +15.4] | fails (≤ +1, below +4) |
| P1 | Birds with the right head (%) | 92.8 | 92.3 | −0.5 [−2.0, +1.0] | passes |
| P2 | Birds with a right eye (%) | 91.8 | 93.4 | +1.6 [−0.1, +3.3] | passes |
| P2 | Beaks found (%) | 90.7 | 93.1 | +2.4 [+0.6, +4.3] | passes |

- **Flocks**: the small detector finds 89.6% of the birds, the present one 85.7% (PyTorch weights, without beaker's rules and without intervals).
- **False birds**: 522 in 177 photos, instead of 427 in 190. One photo of a sumac, whose dark fruits look like birds in a bare tree, has 83 of them.
- **Directions** on CUB-200-2011: median errors of 3.3° for heads and 3.2° for bodies (present: 2.9° and 2.4°; the plan allows 4° and 3°).
- **Poses**: when both models report a pose, it is the same for 97% of the birds. Habitats: 93%.
- **Not measured**: `beaker detect` with tiles and close-ups (stopped to save money, as the result was clear), box sizes (P1), poses and habitats
  against labels by people (P4), and the effects on culling, collages, cutouts and identification (D1 to D4).

We looked at 60 photos in which the detectors differ. The small one misses birds behind branches, leaves or a fence, a bird on its nest, a chicken, and
distant birds in photos from camera traps. Sometimes it leaves out a long tail. It finds more of the birds that cover each other in flocks. Among its
false birds are a monkey, a sea slug, a reflection, statues and people swimming.

## What could help

The scores seem to be the limit, not the boxes: with a much lower threshold, the network finds as many large birds as the present detector, but also reports a
bird in 44% of the photos without one. The training set has many photos by naturalists, but few everyday photos of single birds (906 from COCO).
Open Images and COCO have more of these, with boxes by people. We would add them, and photos of groups of other animals, and train for another 0.9 to 1.5
million samples. We estimate three to four hours and $0.50 to $0.80 on the same GPU, and have not tested whether it is enough.
