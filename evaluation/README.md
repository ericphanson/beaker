# Evaluating the rules

Beaker decides many things by rules and thresholds that nobody trained: when a head is "blurred",
which shots form a series, which head belongs to which bird, how much of a mask is haze. They are
evaluated like the models: on large, varied data that they were not chosen on, with numbers for the
alternatives.

| Folder | Rules |
|---|---|
| `sharpness/` | the blur measure and its verdicts: [results](sharpness/RESULTS.md) |
| `series/` | what forms a series, and which shot is kept: [results](series/RESULTS.md) |
| `cull/` | which shots are thrown out because the bird is not sharp, and by what a series is ordered: [plan](cull/PLAN.md) |
| `detector/` | thresholds, tiles, close-ups, joining boxes, which part belongs to which bird: [results](detector/RESULTS.md) |
| `pose/` | the pose of each bird and the habitat of the photo, from the detector's features: [results](pose/RESULTS.md) |
| `cutout/` | margins, levels, stray pieces, edge colours, "no bird here": [results](./cutout/RESULTS.md) |
| `speed/` | how long beaker takes on a Mac, and whether its GPU says the same as the processor: [results](speed/RESULTS.md) |

## Protocol

1. **Test the program, not a copy of it.** Results come from `beaker … --json` or its files.
2. **Write the plan first.** Before the test photos are opened, `PLAN.md` in the folder names the
   question, the metric, the simplest alternative to compare with, the subgroups, and the result that
   counts as failure.
3. **Development and test are apart.** They share no photo, photographer, series or place. Nothing in
   the test set was used to train a model or to choose a rule. The test set comes in three sealed
   parts of equal make-up.
4. **A sealed part is opened once.** If the rule fails, it is changed on development data only and
   tested on the next part. `OPENED.md` lists every opening with its date, commit and result,
   failures included.
5. **Large and varied.** At least 1,000 photos per question where such data exists, from more than one
   source, with small and large birds, phones and long lenses, good and bad light. Where less exists,
   the result says so.
6. **Uncertainty is shown.** 95% intervals from resampling whole photographers or series, not single
   photos. Subgroups are reported, not only the mean.
7. **Every constant earns its place.** On development data each rule is switched off, and each constant
   halved and doubled. What makes no measurable difference is removed.
8. **Labels are honest.** People's labels first. If an AI labels, it does so without seeing beaker's
   answer, twice and independently, and the agreement is reported as the ceiling.

What to do when a rule fails, in this order: remove it if the simple alternative is as good; repair it on
development data and open the next part; let beaker say that it does not know; drop the feature.
A failure is written down where users see it, under the rule's limits.

Photos are not in the repository. Each folder has a script that fetches them, and the list of files
with checksums.

## Candidates

Changes that came up in reviews and look right on a few photos. Each is adopted or dropped on the
evidence of its folder.

| Change | Because | Decided in |
|---|---|---|
| Measure only the inner 60% of a head box | twigs in the corners made a blurred head look sharp: 2 of 18 made photos | `sharpness/`: [adopted](sharpness/RESULTS.md#rule-by-rule) |
| Never say "sharp" of a bird without a visible head | in-focus branches in its box: 2 of 3 made photos | `sharpness/`: [adopted](sharpness/RESULTS.md#rule-by-rule) |
| Judge the eye where there is one | right in 14 of 14 pairs, against 18 of 19 for heads | `sharpness/`: [not adopted](sharpness/RESULTS.md#candidates); `series/` |
| Compare the detail across the head, not the width of edges in pixels | of two shots the closer one comes second, though it shows more: a burst of the author's | `series/`: not adopted, and [open](series/RESULTS.md#width-or-detail): two AI judges prefer it in 65%; the marked shots that stopped it were in part [one photo twice](series/RESULTS.md#one-photo-in-two-versions). Asked again in [`cull/`](cull/PLAN.md) |
| In a large head an edge may be wider | the limits were the same at any size; a burst of the author's raised the question | `sharpness/`: [adopted from 200 px, on narrow evidence; not for smaller heads](sharpness/RESULTS.md#how-firm-that-is) |
| A confident head is evidence for a bird just under the threshold | a large toucan was "no birds", its head at 0.73 | `detector/`: dropped, 9 birds more and 23 false ones |
| A larger input for a mask, or a check against the box | BiRefNet_lite missed a bird behind leaves and reported full confidence: 1 of 24 photos | `cutout/`: both dropped, [no better or too many false alarms](./cutout/RESULTS.md) |
