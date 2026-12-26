# Sealed parts opened

After the freeze (commit 3efa9bf) and before the opening, one thing changed in `score.py`: the test of colours
leaves out a photo whose bird is thinner than the soft edge drawn on it, so that nothing reaches half opacity.
Beaker saves nothing there. That is 1 photo of sealed-1, and none of dev.

| Part | Date | Commit | Question | Result |
|---|---|---|---|---|
| sealed-1 | 2026-12-26 | e4a56f3 | Do the rules of the cutout, as changed on dev, hold on photos that nobody saw? | after: 21.5% (19.1 to 24.0) spoiled of 1347; compared with base, after-unclipped, after-pieces, after-margin-0, after-whole, after-once, after-join-mean, after-levels, after-peak, after-visible, after-isnet, after-colour-photo, after-colour-nearest, after-colour-wide |
| sealed-1 | 2026-12-26 | 987ea07 | Afterwards: false detections, without the 6 photos that show birds after all | after: 21.5% (19.1 to 24.0) spoiled of 1347; compared with after-peak |
