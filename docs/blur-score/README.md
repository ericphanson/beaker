# Measuring blur

How beaker measures the sharpness of a bird, a head or a whole photo, and the evidence for it. The
code is [sharpness.rs](../../beaker/src/sharpness.rs). [regions.py](regions.py) holds the same method
in Python and prints the tables below; the two agree to within 0.001 points on 360 regions, half of
them with a mask.

`blur` runs from 0, sharp, to 100, no fine detail left. `beaker detect` and `beaker cull` measure the
middle of the head: 60% of its box in width and height, because the corners show what is behind the bird.
If they find no head, they measure the whole bird and give no verdict. `beaker quality --json` has the
blur of the whole photo, background included.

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

If the flattest tenth holds more than 35% of the mean energy at every size, there is only noise and `blur` is 100, unless the energy exceeds that of noise with a standard deviation of 30. Then it is texture, such as grass.

An edge of width `w` gives `r = w / √(w² + 2²)`, so `w = 2r / √(1 − r²)` pixels, including the 1 px of the denoising blur. From the widest estimate, converted to full size, follow:

- `blur = 100 · (r − 0.15) / 0.85`, cut off at 0 and 100;
- `resolved = short side / w`, the number of edge widths that fit across the region.

The verdict compares `w` with two limits that grow with the short side `s` of the measured part, because nobody looks at a large region pixel by pixel. They were [fitted](../../evaluation/sharpness/limits.py) to what two AI judges said of 153 heads:

| Verdict | Edge width | In a region up to 42 px |
|---|---|---|
| Sharp | up to 1.1 px, or 0.12·√s if larger | blur up to 39 |
| Blurred | from 1.3 px, or 0.20·√s if larger | blur from 46 |
| Soft | between them | |
| Too small | `s` below 32 px, so a head below 54 px | |

`beaker cull` keeps both of two shots whose blur differs by less than 5.

## Evidence

All tables use 100 photos of CUB-200-2011, with boxes round the head from its keypoints, of which the middle is measured. The blur is synthetic.

**It finds blur of every kind.** The first column is the triage of beaker 0.6, which compared the energy in a box's core with that in its rim. Cells are AUC, the chance that a blurred head scores blurrier than another, unblurred one; the last column is the median `blur`, which is 34 for the unblurred heads.

| Blur | Core / rim | All directions | sharpness.rs | Median blur |
|---|---|---|---|---|
| Gaussian 1 px | 0.51 | 0.81 | 0.81 | 47 |
| Gaussian 2 px | 0.52 | 0.99 | 0.99 | 66 |
| Gaussian 4 px | 0.56 | 1.00 | 1.00 | 85 |
| Gaussian 8 px | 0.60 | 1.00 | 1.00 | 95 |
| Defocus, radius 2 px | 0.51 | 0.85 | 0.85 | 49 |
| Defocus, radius 4 px | 0.52 | 0.99 | 0.99 | 69 |
| Motion, 6 px | 0.50 | 0.86 | 0.92 | 55 |
| Motion, 12 px | 0.50 | 0.95 | 0.99 | 71 |

**Noise hid strong blur.** Here each photo was enlarged 4 times, blurred, given sensor noise (standard deviation 0, 4 or 10 of 255) behind a colour filter, interpolated and saved as JPEG at quality 90. Cells are the median `blur` of the heads. Blur widths are those before enlarging.

| Blur | Full size only: 0 | 4 | 10 | sharpness.rs: 0 | 4 | 10 |
|---|---|---|---|---|---|---|
| none | 56 | 55 | 50 | 56 | 55 | 53 |
| Gaussian 1 px | 86 | 82 | 67 | 86 | 84 | 85 |
| Gaussian 2 px | 95 | 85 | 57 | 95 | 95 | 95 |
| Gaussian 4 px | 98 | 73 | 30 | 98 | 98 | 99 |
| Gaussian 8 px | 97 | 48 | 9 | 98 | 100 | 99 |
| motion 12 px | 90 | 75 | 54 | 90 | 94 | 94 |

Subtracting the noise that the finest diagonal differences show (their median over 0.6745) corrects white noise exactly. On these photos it does next to nothing: the colour interpolation and the JPEG remove those differences and keep the coarser noise.

**A white sky does not hide it either.** The same enlarged birds were cut out and put in front of a blown-out sky. Cells are % sharp / soft / blurred by sensor noise. Noise costs some sharp heads their verdict here, because few flat spots are left to tell it from detail.

| Blur | Head: 0 | 4 | 10 | Bird: 0 | 4 | 10 |
|---|---|---|---|---|---|---|
| none | 18 / 72 / 10 | 18 / 71 / 11 | 18 / 55 / 27 | 92 / 7 / 1 | 84 / 14 / 2 | 70 / 26 / 4 |
| Gaussian 2 px | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 8 / 92 | 0 / 1 / 99 | 0 / 3 / 97 |
| Gaussian 4 px | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| Gaussian 8 px | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |

**The verdict holds at full, half and quarter size.** The same enlarged photos, at all three noise levels; cells are % sharp / soft / blurred.

| Blur | Head, full | Half | Quarter | Bird, full | Half | Quarter |
|---|---|---|---|---|---|---|
| none | 40 / 51 / 9 | 70 / 28 / 1 | 88 / 11 / 1 | 93 / 6 / 0 | 96 / 4 / 0 | 99 / 1 / 0 |
| Gaussian 1 px | 0 / 16 / 84 | 1 / 50 / 49 | 40 / 54 / 6 | 12 / 84 / 5 | 47 / 52 / 1 | 76 / 24 / 0 |
| Gaussian 2 px | 0 / 0 / 100 | 0 / 1 / 99 | 0 / 27 / 73 | 0 / 14 / 86 | 0 / 67 / 33 | 5 / 89 / 6 |
| Gaussian 4 px | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 1 / 99 | 0 / 0 / 100 | 0 / 11 / 89 |
| motion 12 px | 0 / 7 / 93 | 0 / 7 / 93 | 2 / 13 / 85 | 4 / 46 / 50 | 5 / 68 / 27 | 3 / 77 / 20 |

The first row is a hard case, because an enlarged photo is softer than what a camera records. In three camera files of 30 and 32 megapixels, the birds in focus had a blur of 24, 38 and 40 at full size. Of 505 birds in iNaturalist photos, 92% came out sharp and 7 (1.4%) blurred; those seven look blurred to the eye.

**Cost.** A region of 2000×2000 px took 55 ms on one thread and 15 ms on four (medians 72 and 21 ms); the measure of beaker 0.6 took 119 ms on one. Best of 25 runs on a shared 12-core AMD EPYC (Rome).

## Limits

- The limits of the verdict were fitted to the words of two AI judges. No person has checked them yet.
- A region of heavy noise under 64 px, which is a head under 107 px, cannot be halved, so noise can still lower its blur.
- Faint texture that fills a region evenly counts as noise.
- The block edges of a JPEG count as detail. From quality 75 this hardly matters. At 30, half of the birds with a blur of 4 px came out soft, and at 10 most came out sharp (30 photos enlarged 3 times).
- The verdict is meant for heads and birds. For a whole photo the limits are too generous.

```bash
uv run regions.py path/to/CUB_200_2011      # the tables; needs segmentations/ beside it
uv run regions.py --photo photo.jpg --box 790 380 170 90   # one region: x, y, width, height
```
