# Does the bird's outline help `cull`? Plan

`beaker cull` puts shots taken less than 2 seconds apart into one series, keeps the best one, and throws out shots whose
head has too little detail. It never looks at the pose, and it never uses the bird's outline (its mask), because BiRefNet
needs about 3 seconds per bird on a CPU. The author's other project, `whosthat`, uses the outline for both jobs. This
evaluation asks two questions:

- **A. Grouping.** If a series is also split where the pose changes, are fewer poses lost for the same number of photos to
  look at? The pose can come from the detector, which runs anyway, or from the outline.
- **B. Sharpness.** Does the blur measure catch more bad shots when it is applied to the bird's outline instead of the middle
  of its head?

The [protocol](../README.md) applies. This plan was committed before any rule was scored on either question. What the
development sequences say is added [below](#what-the-development-sequences-said) before the test sequences are scored.

## A. Grouping

### Data

`user-pose-sequences/v1` of the sibling project: birds cut from private photos by beaker's author, in 61 sequences of shots
taken close together. An AI model looked at sheets of each sequence, without times, outlines or rules, and wrote down which
shots show the same pose, and which poses are similar enough that one would do for the other ("alike").

| Part | Sequences | Judged shots | Poses |
|---|---|---|---|
| dev, the 34 that `whosthat` was tuned on | 34 | 434 | 179 |
| test, the other 27 | 27 | 196 | 108 |

The photos are private, so this folder has only counts and rates.

**What we already knew.** `whosthat`'s own report gives the results of two rules on both parts: outlines from macOS that overlap
by at least 0.60 hide 16 and 10 poses in lists of 216 and 112 places, and at least 0.75 hides 7 and 5 in 273 and 149. Its shots,
its order within a stack and its time window differ from ours, but the test part isn't fresh for those two rules. No rule
that uses time alone or the detector has been scored on either part, by anyone.

**Limits known beforehand.** All photos are by one photographer, so the intervals cover new sequences of his and not other
people. The sequences were chosen because `whosthat`'s stacks change with its threshold there, so the shares are not those of a
whole library. Some test sequences are from the same days as dev sequences.

### Measures

They are those of `whosthat`'s experiment. A rule puts the judged shots of a sequence into groups, and each group shows one shot, the
one that `cull` ranks first.

- **Poses hidden:** poses of which no shot is shown, neither one of its own nor one of a pose judged alike.
- **Places:** the number of shots shown, that is the length of the list.

`--min-detail` is off, because it hides poses whatever the grouping. Shots in which beaker finds no bird are left out for all
rules, since `cull` never keeps them, and we report how many there are. Series are formed from the times of all photos of the
sequence, including those that nobody judged.

### Rules

All rules start from the series that `cull` makes: a pause of more than *g* seconds, or a change of zoom by more than a factor of two,
starts a new one. Every rule but the first two then splits each series into groups in which every two shots are at least as similar as a
threshold *t*. Groups are merged greedily, the most similar pair first (complete linkage). If a measure is missing for a shot, for
example because no head was found, it can't be a reason to split.

| Rule | Two shots show the same pose if | Extra cost per photo |
|---|---|---|
| time | always. *g* = 2 s is today's rule | none |
| keep | always, but the best 2 or 3 shots of a series are shown | none |
| geometry | the detector's numbers are close: position of the head in the bird's box, direction of body and head, aspect ratio of the box | none |
| embedding | the detector's vectors for the bird, or for its head, or both, have a cosine of at least *t* | none, but the model file has to give them as an output |
| thumbnail | the brightness inside the bird's box, shrunk to 32 × 32, has a correlation of at least *t* | under a millisecond |
| outline, macOS | the outlines overlap by *t* (intersection over union, each scaled to its own bounding box, 96 × 96) | a Mac only |
| outline, BiRefNet | the same with beaker's own masks | about 3 s on a CPU |

"Thumbnail" wasn't asked for. It is there because it is the simplest way to compare two pictures of a bird. The outlines are reported at 0.60 and 0.75, too.

**Details that are fixed now:**

- *The detector sees the bird at its real size.* The files are cut-outs, three times as wide as the bird. Each is put back at its
  place in an empty frame of the photo's size, so that the bird covers as many pixels of the detector's input as in the whole photo.
  The other way, showing the detector the cut-out itself, needs a second pass per photo in practice. It is reported as "close-up".
- *Geometry* needs a common scale for its four numbers. We divide each by how much it typically (median) differs between those two
  looks at the same photo, which needs no labels. The distance is the root of the mean of the squares over the numbers that both
  shots have. Angles are compared around the circle.
- *Embedding* is the vector of 256 numbers from which the detector calculates the box and class of a query. We try the vector of the bird,
  the one of the head, and both, each as it is and after subtracting the mean over the dev shots.
- *Pauses:* *g* is 2, 5, 10, 30 or 60 s for the rules that look at the pose, and also 0, 0.5, 1, 3, 20 and 120 s for time alone.

### How a rule is chosen on dev

1. For each rule, take the setting of *g* and *t* that hides the fewest poses in a list no longer than today's. If several are
   equal, take the shortest list, then the shorter pause.
2. The candidate is the rule that hides the fewest poses this way. An outline is only a candidate if it hides at least a third
   fewer poses than the best rule that is free, because it costs seconds per photo.
3. All of these settings are frozen here before the test part is scored.

### The test, once

"At the same length" compares the candidate with *time alone at the pause that gives as many places*, interpolated
linearly between the pauses above. Today's rule is one point of that line.

| Result for the candidate on the 27 | Verdict |
|---|---|
| at least a third fewer poses hidden at the same length, and the 95% interval of the difference excludes zero | **worth building** |
| fewer hidden, but one of the two conditions fails | **not shown** |
| as many or more hidden | **fails** |

Intervals come from 10,000 draws of whole sequences. The other rules are scored in the same run and reported, but only the candidate has a
verdict. Dev and test together are reported, too, and decide nothing.

## B. Sharpness

### Data

All labels are development data that was already used for the measure on the head, so B has no test. If the outline wins here,
it still has to win on a sealed part before it is built. If it doesn't win even here, that settles it.

| Data | Labels | Question |
|---|---|---|
| `cull/`, dev: 298 photos with a bird by 263 people | two AI judges: 89 good shots, 126 duds, weighted | which shots are thrown out |
| `sharpness/`, dev, test1 and test2: pairs of photos of one bird | two AI judges: which one is sharper | the order |
| 35 shots of the author's (`user-similar-shots/v1`), two birds | the author: keep, unsure or delete | both. Counts only |

### Measures of blur

*e* is the width of the edges in pixels by beaker's measure, *S* the size: the root of the area.

| Name | *e* is measured on | Thrown out if the detail is too low |
|---|---|---|
| head | the middle 60% of the head's box, as today | √*S*/*e* with the area of the head's box |
| outline | the pixels of BiRefNet's mask, less a rim | √*S*/*e* with the area of the mask |
| head in the outline | the pixels of the whole head box that are in the mask, less a rim | as for the head |
| both | | the geometric mean of the details of head and outline |

- The mask is that of the bird that `cull` judges, at an opacity of at least 128. The rim is as wide as two cells of the model's
  output (768 across one and a half times the box), and at least 4 px. Half and twice the rim are reported.
- The measure is a copy of `sharpness.rs` that sums over a mask instead of a rectangle. With a rectangle it has to give the program's
  numbers for the heads.
- If fewer than 1,024 pixels are left, or the mask is empty, the measure of the head counts instead.

### What is compared

1. **Bad shots caught for good shots lost**, as in [`cull/`](../cull/PLAN.md): the share of the duds thrown out, averaged over all limits that
   lose at most 10% of the good shots, so that nothing depends on one limit. Also the share at 3% and 5% lost. Over photos and over
   photographers.
2. **Order:** the share of the pairs in which the measure puts the sharper photo first, by 1/*e* as in `cull` today.
3. **The author's shots:** how many of the 14 that he deletes are caught before the first of the 15 that he keeps is lost.
4. Photos in which no head is found, about which today's rule says nothing: how many of their duds the outline catches at the limit
   that loses 5% of the good shots with a head.

**Worth building** (then to be tested on a sealed part): the outline or both together catch at least 5 points more duds
than the head by comparison 1, over photos, with a 95% interval over photographers that excludes zero. For the order it is 5 points more
pairs, with the same condition. Anything else is not worth 3 seconds per photo.

## Cost

Reported for each rule: seconds per photo on this server's CPU with 4 threads, and on a Mac's GPU where
[`speed/`](../speed/RESULTS.md) has measured it.

## What the development sequences said

*To be added before the test sequences are scored.*
