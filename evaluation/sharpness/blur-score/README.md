# Blur score

This page describes how beaker measures the sharpness of a bird's head or of a whole photo, and shows how well the method works on synthetic blur. How well the results agree with human perception is a different question, which is covered in [evaluation/sharpness](../../evaluation/sharpness/RESULTS.md).

The code is in [sharpness.rs](../../beaker/src/sharpness.rs). [regions.py](regions.py) is a Python implementation of the same method, which we used to create the tables below. It returned the same scores as beaker for all 1,032 birds that we compared.

`blur` goes from 0 (sharp) to 100 (no fine detail left). What is measured depends on the command:

- `beaker detect` and `beaker cull` measure the center of the head, which is 60% of the width and height of its bounding box. The corners of the box are left out because they often show the background. If no head was detected, beaker measures the whole bird, but doesn't label it as sharp or blurred.
- `beaker quality --json` includes the blur of the whole photo, including the background.

## Method

The idea, which goes back to Crete et al. (2007), is to blur the photo a little more and compare the strength of its edges before and after. A sharp photo loses most of its edge energy, while a photo that was already blurry hardly changes.

1. Convert the photo to grayscale at full resolution, and blur it with a sigma of 1 px to reduce noise. The sum of the squared Sobel gradients is the energy `E`.
2. Blur the result with a sigma of 2 px and compute the energy again, which gives `E'`. The ratio is `r = E' / E`.

The advantage of a ratio is that it depends on the sharpness, but hardly on the content of the photo. For example, halving the contrast doesn't change it. Up to version 0.5, beaker compared the energy with a fixed threshold instead. We tested both methods on pairs of different photos, one of them sharp and the other blurred by 2 px. The ratio identified the blurry one in 99% of the cases, and the energy in only 61%. The [documentation of version 0.6.1](https://github.com/ericphanson/beaker/blob/beaker-v0.6.1/docs/blur-score/README.md) describes these tests, which used 400 photos.

Three refinements are needed for birds in real photos:

1. **Only pixels inside the region count.** The filters read up to 10 px beyond its edge, but these pixels don't add to the energy.
2. **The direction with the highest ratio counts.** Motion blur affects edges in one direction and leaves the others sharp, so the sum over all directions would hide it. We compute the sums of `gx²`, `gy²` and `gx·gy` before and after the second blur. They determine the ratio in every direction, and the highest one is an eigenvalue of a 2×2 matrix. We add 2% of the total energy to each direction, so that a direction without any edges doesn't decide the result.
3. **Noisy photos are also measured at smaller sizes.** Noise looks like fine detail, so it makes a blurry photo seem sharper. Scaling the photo down averages the noise out.

   To detect noise, we split the region into blocks of 8×8 pixels, take the 10% of the blocks with the least energy, and divide their mean energy by the mean energy of all blocks. If these flat blocks contain noise, this ratio drops after the second blur. If they contain fine texture such as plumage, it hardly changes. If it drops by more than 0.03, we measure the region again at half the size, and repeat this as long as its shorter side is at least 32 px. Since noise can only make edges look narrower, the result is the largest edge width across all sizes.

   Blocks that are overexposed or almost black (with a mean brightness above 250 or below 5 out of 255) are ignored, because the noise in them is clipped.

If the flattest 10% of the blocks have more than 35% of the mean energy at every size, we assume that the region contains nothing but noise, and set `blur` to 100.

An edge of width `w` has the ratio `r = w / √(w² + 2²)`. Therefore the edge width in pixels is `w = 2r / √(1 − r²)`, which includes the 1 px from the first blur. The largest edge width, converted to full resolution, gives the two scores:

- `blur = 100 · (r − 0.15) / 0.85`, limited to the range from 0 to 100
- `resolved = shorter side / w`, which measures how much detail the region contains

### Labels

Beaker only calls a head sharp or blurred if this is clear. The label depends on the `detail` of the head, which is the square root of its size divided by the edge width `w`. The size is the square root of the area of the head's bounding box, in pixels.

| Label | Detail | Edge width in a head of 100 px | 400 px | 900 px |
|---|---|---|---|---|
| Sharp | 20 or more | up to 0.5 px | up to 1 px | up to 1.5 px |
| None (`uncertain` in the JSON output) | in between | | | |
| Blurred | 3 or less | 3.3 px or more | 6.7 px or more | 10 px or more |
| Too small | the measured region is smaller than 32 px, which means that the head is smaller than 54 px | | | |

We [chose](../../evaluation/sharpness/PLAN.md#third-round) the two limits on 978 labeled heads, so that each label is correct in at least 95% of the cases. In a [test](../../evaluation/sharpness/RESULTS.md#third-round-when-to-say-nothing) on other photos, it was 94% for "sharp" and 92% for "blurred".

In beaker 0.7, the labels depended on the blur score instead: up to 43 was "sharp", 63 or more was "blurred", and everything in between was "soft". Only 72% of the heads that were called sharp and 64% of those that were called blurred had the right label. Two shots that look the same could also get different labels, because one had a blur of 42 and the other one of 48.

### Large heads

The same edge width is less noticeable on a large head, and the judges took this into account to some extent. For heads larger than 200 px, we therefore divide `w` by (size / 200)^¼ before computing `blur`. As a result, edges can be 1.19 times as wide on a head of 400 px, and 1.41 times as wide on one of 800 px, for the same `blur`. This doesn't affect `resolved` or `detail`, so `pixels / resolved` is always the actual edge width.

In a test of the labels of beaker 0.7 on new photos, this rule agreed better with the judges on large heads, but the evidence is [limited](../../evaluation/sharpness/RESULTS.md#how-firm-that-is). We also tried stricter limits for smaller heads, and limits that grow with the square root of the side. Neither was shown to be better.

## Evidence

All tables in this section use 100 photos from CUB-200-2011 with synthetic blur. The bounding boxes of the heads are derived from the keypoints in the dataset. The `blur` in these tables is computed without the correction for large heads.

### Types of blur

The table compares three measures. "Core / rim" is the one that beaker 0.6 used, which compared the energy in the center of the bounding box with the energy at its edge. The values are AUCs: the probability that a blurred head gets a higher score than a different head that was not blurred. The last column is the median `blur`, which is 34 for the original heads.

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

### Noise

For this test, we enlarged each photo by a factor of 4, blurred it, and simulated a camera: we applied a color filter array, added sensor noise with a standard deviation of 0, 4 or 10 (out of 255), interpolated the colors (demosaicing), and saved the result as a JPEG with quality 90. The blur widths in the table refer to the original size.

The values are the median `blur` of the heads. If the heads are only measured at full size, strong noise can hide strong blur: with a blur of 8 px, the score drops from 97 to 9. The additional measurements at smaller sizes prevent this.

| Blur | Full size only, no noise | Full size only, noise 4 | Full size only, noise 10 | sharpness.rs, no noise | sharpness.rs, noise 4 | sharpness.rs, noise 10 |
|---|---|---|---|---|---|---|
| none | 57 | 56 | 51 | 57 | 56 | 54 |
| Gaussian 1 px | 86 | 83 | 69 | 86 | 85 | 85 |
| Gaussian 2 px | 95 | 87 | 60 | 95 | 95 | 94 |
| Gaussian 4 px | 98 | 78 | 36 | 98 | 98 | 98 |
| Gaussian 8 px | 97 | 48 | 9 | 98 | 99 | 99 |
| motion 12 px | 90 | 77 | 55 | 90 | 92 | 93 |

A common alternative is to estimate the noise from the finest diagonal differences (their median divided by 0.6745) and subtract it. This works perfectly for white noise. On these photos it has hardly any effect, because color interpolation and JPEG compression remove the finest differences and leave the coarser noise.

### Plain backgrounds

Overexposed and black areas of a photo have no visible noise, even if the rest of it does. For this test, we cut out the enlarged birds and placed them in front of a white or a black background. The table shows the median `blur`. The values in parentheses show what it would be if beaker didn't ignore overexposed and black blocks.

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

### Resolution

This table shows how the labels change if the enlarged photos are scaled down again. Each cell contains the percentages of heads that beaker calls sharp / neither / blurred, across all three noise levels.

| Blur | Full | Half | Quarter |
|---|---|---|---|
| none | 1 / 99 / 0 | 8 / 92 / 0 | 1 / 99 / 0 |
| Gaussian 1 px | 0 / 94 / 6 | 0 / 99 / 1 | 0 / 99 / 1 |
| Gaussian 2 px | 0 / 32 / 68 | 0 / 68 / 32 | 0 / 87 / 13 |
| Gaussian 4 px | 0 / 3 / 97 | 0 / 12 / 88 | 0 / 30 / 70 |
| Gaussian 8 px | 0 / 3 / 97 | 0 / 5 / 95 | 0 / 2 / 98 |
| motion 12 px | 0 / 62 / 38 | 0 / 75 / 25 | 0 / 83 / 17 |

Hardly any head is called sharp, because the photos of this dataset are small, and enlarging them doesn't add any detail. A blurred head is called blurred less often after the photo was scaled down, because this makes the edges narrower.

### Speed

Measuring a region of 2000×2000 px takes 55 ms on one thread and 15 ms on four (best of 25 runs; the medians are 72 and 21 ms). The measure used by beaker 0.6 took 119 ms on one thread. We measured this on a shared 12-core AMD EPYC (Rome).

## Limitations

- The limits for the labels are based on the judgments of AI judges. They have not been checked by a person yet.
- The labels are meant for the center of a head. The limits are not valid for whole birds or whole photos.
- The score measures sharpness at the level of pixels. If the same bird is photographed with more but softer pixels, its `blur` gets worse. The `detail` changes less, because it also increases with the size of the head.
- A region smaller than 64 px, which corresponds to a head smaller than 107 px, can't be measured at half the size, so strong noise can still make it look sharper than it is.
- Regions with a uniform texture are mistaken for noise. For example, the grass in `example.jpg` is in focus (`--box 594 660 100 100`), but has a `blur` of 100. We used to have an additional rule for strong textures, which resulted in a `blur` of 8 for this region, but [removed it](../../evaluation/sharpness/RESULTS.md#constants) because it didn't change a single label of beaker 0.7 on 1,047 birds.
- The edges of JPEG blocks count as detail, but this hardly matters down to quality 30. When we saved [98 heads](../../evaluation/sharpness/results/after-test2.csv) at that quality, the label of beaker 0.7 changed for 3 of them, and none changed from sharp to blurred or the other way around.

## Reproducing the results

```bash
uv run regions.py path/to/CUB_200_2011      # print the tables; also needs path/to/segmentations
uv run regions.py --photo photo.jpg --box 790 380 170 90   # measure one region: x, y, width, height
```
