# How fast is beaker on a Mac: results

**Not finished.** The final timings are still to come. [Plan](PLAN.md).

## Does it say the same?

Development photos, on a MacBook Pro with an M5 Max and macOS 26.6. The processor is ONNX Runtime
(`--device cpu`), the GPU is Core ML.

- **Repeats.** `detect` and `identify` on 2,925 photos, twice each on the GPU: the same to the last byte.
- **Cutouts**, 1,200 photos: the same 84 of 722 photos with birds are spoiled on both (difference 0.0
  percentage points, 95% interval -0.6 to +0.6).
- **Finding birds**, 2,925 photos: both miss the same 11.3% of 2,647 birds. In 4 photos the GPU reports 1 or 2 birds
  more, all with a confidence of 0.50 to 0.52, where 0.5 is the limit.

**It fails the plan's strict rule** (no score worse by more than 0.2 points or with an interval that
excludes zero on the bad side) in these places:

| Score | Processor | GPU | Difference, 95% interval |
|---|---|---|---|
| Photos without birds in which `cutout` shows something | 11 of 406 | 12 of 406 | +0.2 (0.0 to +0.7) |
| Birds, F1 | 81.8 | 81.7 | -0.1 (-0.2 to -0.0) |
| Birds, F1, with close-ups (`--crop`) | 81.8 | 81.5 | -0.3 (-0.5 to -0.1) |
| False birds per 100 photos, with close-ups | 22.0 | 22.4 | +0.4 (+0.1 to +0.7) |

The first two come from the 4 photos above. With close-ups the GPU also misses 4 birds more and none fewer. In
209 boxes from the same close-ups, the two models have no difference in one direction (mean confidence -0.00006,
standard error 0.0008). What differs is which boxes pass the limit, and the rule for close-ups then takes
any box that overlaps the bird, also a small wrong one. On the processor a close-up replaces a box by one that
overlaps it by less than half in 6 photos, on the GPU in the same 6 and 4 more. Whether that is chance is
open: 4 to 0 is not enough to tell.

**Names of birds**, the same 2,925 photos with 3,707 birds that both find; the place is known for 23 photos:

- 15 birds get another name. In each case one of the two names is a broader group that contains the other, such
  as *Sterna* and Laridae, or just "bird". No bird gets two names that exclude each other.
- For half of the birds, the probability of the likeliest species differs by less than 0.0003. For 227 birds it
  differs by more than 0.01, and for one by 0.41.

The large differences come from the crop, not from the GPU. The species model gets a square cut at whole
pixels. The GPU's box can be a few hundredths of a pixel elsewhere, which sometimes moves the square, or changes
its size, by one pixel. For the 17 birds in 10 of the photos that differed most:

| | Birds | Largest difference in the probability of the likeliest species |
|---|---|---|
| GPU and processor, given the same square | 17 | 0.004 |
| Processor alone, square of the one run and of the other, where they are not the same | 9 | 0.42 |

So the species model itself is sensitive to one pixel, for some birds that it is not sure of. The same happens
when a photo is cropped a little differently.
