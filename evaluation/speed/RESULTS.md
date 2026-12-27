# How fast is beaker on a Mac: results

**Not finished.** The final timings and the scores of the detector are still to come. [Plan](PLAN.md).

## Does it say the same?

Development photos, on a MacBook Pro with an M5 Max and macOS 26.6.

- **Repeats.** `detect` on 2,925 photos, three times on the GPU, two of them at the same time: the same to the
  last byte. `identify`, twice: the same.
- **Cutouts**, 1,200 photos, GPU against processor: the same 84 of 722 photos with birds are spoiled
  (difference 0.0 percentage points, 95% interval -0.6 to +0.6).
- **Photos without birds**: something is shown in 12 of 406 on the GPU and in 11 on the processor. That is
  0.25 points worse, and the plan allows 0.2, so **this check fails**. It is one photo, in which the detector
  finds a bird with a confidence of 0.502, just above the limit of 0.5.
