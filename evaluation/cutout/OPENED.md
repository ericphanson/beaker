# Sealed parts opened

Before the next part is opened, two things remain to be done, found when the results were checked:

- Judge its photos of Open Images that are also tagged as food. In dev and sealed-1, 9 "birds" were roast or
  raw fowl ([fowl.txt](./fowl.txt)).
- Leave out of sealed-3 `coco-511088` and the clip `ovis-f3c0f0cf`. By their matching details they show what
  `coco-59865` and the clips `b4f876fb` and `25ef7d43` of dev show. Nobody has looked at them.

After the freeze (commit 3efa9bf) and before the opening, one thing changed in `score.py`: the test of colours
leaves out a photo whose bird is thinner than the soft edge drawn on it, so that nothing reaches half opacity.
Beaker saves nothing there. That is 1 photo of sealed-1, and none of dev.

| Part | Date | Commit | Question | Result |
|---|---|---|---|---|
| sealed-1 | 2026-12-26 | e4a56f3 | Do the rules of the cutout, as changed on dev, hold on photos that nobody saw? | after: 21.5% (19.1 to 24.0) spoiled of 1347; compared with base, after-unclipped, after-pieces, after-margin-0, after-whole, after-once, after-join-mean, after-levels, after-peak, after-visible, after-isnet, after-colour-photo, after-colour-nearest, after-colour-wide |
| sealed-1 | 2026-12-26 | 987ea07 | Afterwards: false detections, without the 6 photos that show birds after all | after: 21.5% (19.1 to 24.0) spoiled of 1347; compared with after-peak |

## A repair after sealed-1

The rule of the box leaves a strip out where the photo cuts a bird off, as boxes often end a few pixels before
the edge: 96 of 431 such photos of dev ([dev-strips.md](./reports/dev-strips.md)). Of the values tried on dev,
0.5, 1, 2 and 4% of the box's longer side, 1% was chosen (`AT_EDGE` in `cutout.rs`): 10 of 431 are left, and no
photo is newly spoiled.

It was then tried on sealed-1 with `strips.py`, with the value and this bar committed before (d549387): at
least half of the strips go, and it does not spoil more photos than it rescues. Sealed-1 was open already,
though nobody had looked at strips there. That is weaker than a part that nobody has opened; sealed-2 is kept
for a larger question.

**Passed:** 30 strips of 197 became 2, and no photo was newly spoiled or rescued, of 175 that changed
([sealed-1-strips.md](./reports/sealed-1-strips.md)).

## The program after the merge with the detector's rules

The numbers of sealed-1 were made with the detector's old rules, the weights in full precision, and without the
repair above. Since then the program has changed in all three. Sealed-1 is used again to measure the program that
people get (a359466), against the one that was published (`after`) and the one just before the merge with the
detector's rules (eeea560). It is a confirmation: no rule is chosen or changed on it.

Written before the results were seen: the published numbers hold if the program spoils at most 1 point more or
less than `after`, with the whole 95% interval. Whatever comes out, RESULTS.md and the README then state the
numbers of a359466.
