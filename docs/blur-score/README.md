# Measuring blur

How beaker measures the sharpness of a bird, a head or a whole photo, and the evidence for it. The
code is [sharpness.rs](../../beaker/src/sharpness.rs). [regions.py](regions.py) holds the same method
in Python and prints the tables below. For each of the 1,032 birds compared in
the evaluation's second test part it gives the program's blur and verdict.

`blur` runs from 0, sharp, to 100, no fine detail left. `beaker detect` and `beaker cull` measure the
middle of the head: 60% of its box in width and height, because the corners show what is behind the bird.
If they find no head, they measure the whole bird and give no verdict. `beaker quality --json` has the
blur of the whole photo, background included.

In a head of more than 200 px, `blur` is what the same edges would have in a head of 200 px, because people let an edge be
wider there ([below](#the-size-of-the-head)).

How well this agrees with what people see is tested in
[evaluation/sharpness](../../evaluation/sharpness/RESULTS.md).

## Why a ratio

Blur the photo a little more and compare the energy of its edges before and after. A sharp photo
loses most of it, a blurred one has little to lose. The share `r` that survives depends on sharpness
and hardly on the scene: halving the contrast, which does not blur, leaves it unchanged. Comparing the
energy with a fixed threshold, as beaker did until 0.5, tells a photo blurred by 2 px from another,
sharp photo in 61% of cases; the ratio does in 99%. The
[note of version 0.6.1](https://github.com/ericphanson/beaker/blob/beaker-v0.6.1/docs/blur-score/README.md)
has these tests, on 400 photos. The idea is that of Crete et al. (2007).

## Method

1. Turn the photo grey at full size, blur it by 1 px to calm the pixels, and sum its squared Sobel
   gradients: the energy `E`.
2. Blur it by 2 px more and sum again: `E'`. The ratio is `r = E' / E`.

Three refinements make this work on birds in real photos.

1. **Only the region's own pixels count**, or those of a mask, whose extent is then the region. The filters read 10 px beyond it.
2. **The direction with the highest ratio counts.** Motion blurs edges in one direction and leaves the others sharp, so a sum over all directions hides it. The sums of `gx²`, `gy²` and `gx·gy` before and after the second blur give the ratio in every direction, and the highest one is an eigenvalue of a 2×2 matrix. Each direction also gets 2% of the total energy, so that one without edges cannot decide.
3. **Noise is averaged away, not subtracted.** It shows in the flattest tenth of the 8×8 blocks. Their mean energy, relative to that of all blocks, falls after the second blur if they hold noise, and hardly changes if they hold the texture of plumage. If it falls by more than 0.03, the region is measured again at half the size, and so on while its short side stays at 32 px or more. Noise only makes edges look narrower, so the widest estimate is kept. Blocks that are blown out or black are left out, because their noise is cut off.

If the flattest tenth holds more than 35% of the mean energy at every size, there is only noise and `blur` is 100.

An edge of width `w` gives `r = w / √(w² + 2²)`, so `w = 2r / √(1 − r²)` pixels, including the 1 px of the denoising blur. From the widest estimate, converted to full size, follow:

- `blur = 100 · (r − 0.15) / 0.85`, cut off at 0 and 100;
- `resolved = short side / w`, the number of edge widths that fit across the region.

The verdict compares `w` with two limits. They were [fitted](../../evaluation/sharpness/limits.py) to what two AI judges said of 153 heads:

| Verdict | Edge width | Blur |
|---|---|---|
| Sharp | up to 1.2 px | up to 43 |
| Soft | between them | |
| Blurred | from 1.9 px | from 63 |
| Too small | the measured part is below 32 px, so the head below 54 px | any |

### The size of the head

The judges went mostly by a head's pixels, and a little by how much of the head an edge takes up. So in a head whose size, the root of its box's area, is more than 200 px, `w` is divided by (size / 200)^¼ before `blur` and the verdict are taken from it: edges may be 1.19 times as wide in a head of 400 px, 1.41 times in one of 800. `resolved` stays as it was, so `pixels / resolved` is the plain width.

On photos on which nobody had chosen anything, this was [nearer to the judges](../../evaluation/sharpness/RESULTS.md#limits-that-grow-with-the-head) in large heads. Stricter limits for smaller heads were not shown to be better, nor were limits that grow with the square root of the side.

## Evidence

All tables use 100 photos of CUB-200-2011, with boxes round the head from its keypoints, of which the middle is measured. The blur is synthetic. `blur` is that of the plain width here; the verdicts take the size of the head into account.

**It finds blur of every kind.** The first column is the triage of beaker 0.6, which compared the energy in a box's core with that in its rim. Cells are AUC, the chance that a blurred head scores blurrier than another, unblurred one; the last column is the median `blur`, which is 34 for the unblurred heads.

| Blur | Core / rim | All directions | sharpness.rs | Median blur |
|---|---|---|---|---|
| Gaussian 1 px | 0.51 | 0.75 | 0.75 | 46 |
| Gaussian 2 px | 0.52 | 0.96 | 0.96 | 65 |
| Gaussian 4 px | 0.56 | 1.00 | 1.00 | 85 |
| Gaussian 8 px | 0.60 | 1.00 | 1.00 | 95 |
| Defocus, radius 2 px | 0.51 | 0.78 | 0.78 | 48 |
| Defocus, radius 4 px | 0.52 | 0.98 | 0.98 | 68 |
| Motion, 6 px | 0.50 | 0.79 | 0.85 | 53 |
| Motion, 12 px | 0.50 | 0.90 | 0.97 | 67 |

**Noise hid strong blur.** Here each photo was enlarged 4 times, blurred, given sensor noise (standard deviation 0, 4 or 10 of 255) behind a colour filter, interpolated and saved as JPEG at quality 90. Cells are the median `blur` of the heads. Blur widths are those before enlarging.

| Blur | Full size only: 0 | 4 | 10 | sharpness.rs: 0 | 4 | 10 |
|---|---|---|---|---|---|---|
| none | 57 | 56 | 51 | 57 | 56 | 54 |
| Gaussian 1 px | 86 | 83 | 69 | 86 | 85 | 85 |
| Gaussian 2 px | 95 | 87 | 60 | 95 | 95 | 94 |
| Gaussian 4 px | 98 | 78 | 36 | 98 | 98 | 98 |
| Gaussian 8 px | 97 | 48 | 9 | 98 | 99 | 99 |
| motion 12 px | 90 | 77 | 55 | 90 | 92 | 93 |

Subtracting the noise that the finest diagonal differences show (their median over 0.6745) corrects white noise exactly. On these photos it does next to nothing: the colour interpolation and the JPEG remove those differences and keep the coarser noise.

**A plain background does not hide it either.** The same enlarged birds were cut out and put in front of a blown-out sky, or in the dark, where a photo has no noise. Cells are the median `blur`, and in brackets what it would be if blown-out and black blocks counted too.

| Background | Blur | Head, no noise | Head, noise 10 | Bird, no noise | Bird, noise 10 |
|---|---|---|---|---|---|
| white | none | 60 (60) | 59 (58) | 61 (61) | 67 (55) |
| white | 2 px | 96 (96) | 95 (95) | 95 (95) | 96 (75) |
| white | 4 px | 98 (98) | 99 (98) | 98 (98) | 99 (62) |
| white | 8 px | 99 (99) | 100 (100) | 98 (98) | 99 (42) |
| black | none | 56 (56) | 53 (53) | 55 (55) | 54 (51) |
| black | 2 px | 95 (95) | 94 (94) | 94 (94) | 95 (67) |
| black | 4 px | 98 (98) | 98 (98) | 97 (97) | 98 (49) |
| black | 8 px | 98 (98) | 99 (99) | 98 (98) | 99 (28) |

**The verdict at full, half and quarter size.** The same enlarged photos, at all three noise levels; cells are % sharp / soft / blurred.

| Blur | Full | Half | Quarter |
|---|---|---|---|
| none | 28 / 50 / 22 | 62 / 35 / 3 | 71 / 28 / 1 |
| Gaussian 1 px | 0 / 2 / 98 | 2 / 40 / 58 | 40 / 52 / 8 |
| Gaussian 2 px | 0 / 0 / 100 | 0 / 0 / 100 | 4 / 39 / 57 |
| Gaussian 4 px | 0 / 0 / 100 | 0 / 1 / 99 | 0 / 0 / 100 |
| Gaussian 8 px | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| motion 12 px | 0 / 4 / 96 | 0 / 11 / 89 | 3 / 32 / 65 |

The first row is a hard case, because an enlarged photo is softer than what a camera records.

**Cost.** A region of 2000×2000 px took 55 ms on one thread and 15 ms on four (medians 72 and 21 ms); the measure of beaker 0.6 took 119 ms on one. Best of 25 runs on a shared 12-core AMD EPYC (Rome).

## Limits

- The limits of the verdict were fitted to the words of two AI judges. No person has checked them yet.
- A region of heavy noise under 64 px, which is a head under 107 px, cannot be halved, so noise can still lower its blur.
- Texture that fills a region evenly counts as noise, faint or strong. The grass in focus of `example.jpg` (`--box 594 660 100 100`) has a blur of 100. It had 8 while a rule told strong texture from noise; the [evaluation](../../evaluation/sharpness/RESULTS.md#constants) removed that rule because no verdict on 1,047 birds needed it.
- The block edges of a JPEG count as detail. Down to quality 30 it hardly matters: of [98 heads saved again](../../evaluation/sharpness/results/after-test2.csv) at that quality, 3 changed their verdict and none went from sharp to blurred or back.
- The verdict is meant for the middle of a head. For a whole bird or photo the limits do not hold.
- It judges pixels. The same bird with more, softer pixels gets a harsher word, see the last table.

```bash
uv run regions.py path/to/CUB_200_2011      # the tables; needs segmentations/ beside it
uv run regions.py --photo photo.jpg --box 790 380 170 90   # one region: x, y, width, height
```
