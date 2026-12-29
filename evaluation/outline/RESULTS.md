# Does the bird's outline help `cull`? Results

Measured on 27 December 2026 by the [plan](PLAN.md).

- **The outline isn't needed to tell poses apart.** The detector already returns the position of the head and the direction of body and
  head. Comparing those hides fewer poses than comparing outlines does, and costs nothing.
- **On the author's own sequences, splitting by pose works.** In a list of the same length it hid 3 of 106 poses, where the pause between shots alone hides
  about 20 (test sequences, scored once).
- **It doesn't carry over to other people's photos as a default.** On 760 pairs of shots by 507 people, it separates too many pairs of which one
  shot would do for both. With today's pause of 2 seconds it does join fewer pairs wrongly: 5% instead of 14%.
- **Measuring blur on the outline doesn't help.** Together with the head it catches 8 points more of the bad shots, which passes the plan's bar, but all of that comes from
  photos without a visible head. The bird's box, which `cull` measures anyway, does the same for them.
- **Outlines aren't needed for cut-off birds, and barely help with hidden ones.** Whether the bird's box ends at the edge of the photo already finds most birds that are cut off. For birds behind a twig or a leaf, the outline passes the plan's bar, but it still finds only 18% of them.

So `cull` should get an [option that also splits a series by pose](#what-cull-should-do), off by default, and no outlines.

## A. Grouping

A rule puts the shots of a sequence into groups, and each group shows its best shot. *Poses hidden* are poses that no shown shot has. *Places* is the
number of shots shown, so the length of the list.

### The author's sequences

193 judged shots in 27 test sequences, with 106 poses, all scored once with settings frozen on the other 34 sequences. The 95% intervals come from drawing whole
sequences.

| Rule | Poses hidden | Places | Time alone, at the same length, hides | Fewer hidden |
|---|---|---|---|---|
| today: a pause of 2 s | 14 (5 to 24) | 122 (77 to 172) | 14.0 | |
| **geometry**, 30 s | 3 (0 to 6) | 107 (69 to 150) | 19.8 | 16.8, 97.5% interval 5.7 to 30.1 |
| **embedding**, 30 s | 2 (0 to 5) | 113 (77 to 152) | 17.5 | 15.5, 97.5% interval 5.2 to 31.1 |
| geometry, 2 s | 2 (0 to 5) | 148 (94 to 207) | 9.4 | 7.4 (1.6 to 14.2) |
| embedding, 2 s | 3 (0 to 7) | 148 (99 to 202) | 9.4 | 6.4 (1.3 to 12.4) |
| best 2 shots of each series, 10 s | 19 (6 to 36) | 111 (76 to 149) | 18.3 | -0.7 (-7.1 to 7.3) |
| thumbnail, 30 s | 11 (2 to 25) | 108 (69 to 154) | 19.4 | 8.4 (1.0 to 14.9) |
| outline from macOS, 0.50, 5 s | 9 (2 to 17) | 111 (72 to 155) | 18.3 | 9.3 (3.8 to 15.1) |
| outline from macOS, 0.60, 2 s | 6 (1 to 12) | 140 (90 to 195) | 10.8 | 4.8 (-1.0 to 12.4) |
| outline from macOS, 0.75, 2 s | 3 (0 to 8) | 162 (105 to 226) | 6.4 | 3.4 (-1.2 to 7.6) |
| outline from macOS, 0.60, 60 s | 9 (2 to 17) | 100 (68 to 134) | 22.4 | 13.4 (3.0 to 24.7) |
| outline from macOS, 0.75, 60 s | 5 (1 to 10) | 141 (94 to 193) | 10.6 | 5.6 (-0.5 to 12.7) |
| outline from BiRefNet, 0.50, 5 s | 13 (5 to 22) | 108 (70 to 151) | 19.4 | 6.4 (1.8 to 11.5) |
| outline from BiRefNet, 0.60, 2 s | 7 (2 to 13) | 145 (94 to 202) | 9.9 | 2.9 (-1.3 to 8.0) |
| outline from BiRefNet, 0.75, 2 s | 4 (0 to 9) | 163 (109 to 224) | 6.2 | 2.2 (-1.9 to 6.2) |
| outline from BiRefNet, 0.60, 60 s | 9 (3 to 16) | 107 (73 to 145) | 19.8 | 10.8 (3.6 to 20.7) |
| outline from BiRefNet, 0.75, 60 s | 4 (0 to 9) | 147 (101 to 199) | 9.6 | 5.6 (0.8 to 11.2) |

The two rules in bold were the candidates. Both pass the bar of the plan: at least a third fewer poses hidden at the same length, with an interval that excludes zero.
Nothing separates them (geometry hides 1 more, -2 to 4), so by the plan geometry is the one to build. It is much simpler, because the four numbers are
already in the output of `detect`, while the embedding would need a new model file.

For all 61 sequences together, geometry with a pause of 30 s hides 15 poses in 280 places, today's rule 44 in 302. The tables for dev, test and both are in
`results/grouping-*.csv`.

**BiRefNet's outlines** do about as well as those of macOS and worse than geometry. Their best setting on dev, an overlap of 0.50 and a pause of 5 s, hides 15 poses in 174 places,
against 12 in 173 for geometry. The plan asked for 6 or fewer before spending seconds per photo on it, so they got no verdict on the test sequences.

**Checks**

- Our count reproduces the numbers in the report of the author's other app for its own rules to within 1 pose and 2 places.
- If the geometry is shuffled between the shots of a sequence, it does no better than time alone on dev (29.9 poses hidden in 185 places, against 29.2). On test
  it does somewhat better (8.4 in 127, against 13.2), so some of the gain there comes from splitting at all, and not from splitting in the right place.
- `cull` is about to order shots by √S/e, the detail across the head, instead of the width of the edges, e. With that order geometry hides 2 poses on test instead of 3, and
  13 on dev instead of 12, so the result doesn't depend on it.

### Other people's photos

760 pairs of neighboring shots of birds by 507 people from [`series/`](../series/RESULTS.md). Two AI judges said whether one of the two would do for both.
*Wrongly joined*: of the pairs that a rule joins, the share for which one shot doesn't do. *Wrongly cut*: of the pairs for which one does, the share that the rule
separates.

| Rule | Wrongly joined | Less today's | Wrongly cut | Less today's |
|---|---|---|---|---|
| today: a pause of 2 s | 13.6% (10.2 to 17.4) | | 60.3% (54.2 to 65.8) | |
| geometry, 30 s | 30.5% (21.5 to 39.8) | +16.9 (7.4 to 26.5) | 70.1% (64.6 to 75.1) | +9.8 (2.6 to 16.9) |
| geometry, 2 s | 4.9% (2.1 to 8.3) | -8.7 (-12.9 to -4.7) | 86.7% (83.6 to 89.7) | +26.4 (22.3 to 31.0) |
| time alone, 1 s | 12.3% (8.4 to 16.6) | -1.3 (-4.0 to 1.2) | 74.3% (69.5 to 78.7) | +14.0 (11.2 to 17.1) |
| time alone, 5 s | 20.0% (16.6 to 23.5) | +6.4 (3.4 to 9.4) | 35.6% (28.2 to 42.2) | -24.8 (-29.1 to -20.9) |

- **With a pause of 30 s geometry fails.** The bar was to wrongly cut at least 5 points fewer pairs and to wrongly join at most 2 points more. It does worse in both.
- **With today's pause it passes** the weaker bar for an option: fewer pairs wrongly joined, with an interval below zero. A shorter pause doesn't achieve that.
- **The price is a longer list.** Of the pairs for which one shot would do, it now separates 87% instead of 60%.
- **Photos with several birds are the worst case.** There it separates 93% of those pairs (82% with one bird). `cull` judges a photo by its best bird, which can be another one in the next
  shot.
- `beaker cull` itself, given these pairs, gets the same as today (13.6% and 60.3%), 5.2% and 86.6% with `--by-pose`, and 30.5% and 69.7% with `--by-pose --gap 30`. It
  decides 34 pairs differently with the last one, all with several birds in a photo: `cull` now orders birds by the detail across the head, so it judges some
  photos by another bird.
- The embedding does the same as geometry on the 252 pairs of dev, the only ones whose photos we still have: 1.3% wrongly joined and 87.7% wrongly cut at 2 s, against 1.2% and 86.3%.

Why such a difference between the two sets? They ask different things. The author's sequences were judged by pose. The judges of the pairs were told that a head turned a little or a step to the
side doesn't matter. On pairs at most 5 s apart, the distance separates one pose from two very well (area under the curve 0.90 on dev and 0.94 on test), but on other people's
pairs it separates "one would do" from "I would miss one" only a little (0.62 to 0.72, depending on the pause).

**Afterwards** we tried other limits with a pause of 2 s (`grouping limits`). This decides nothing, since all the data had been seen by then.

| Limit of the sum | Poses hidden, all 61 sequences | Places | Wrongly joined | Wrongly cut |
|---|---|---|---|---|
| 1, as frozen | 7 | 401 | 4.9% | 86.7% |
| 2 | 12 | 372 | 4.9% | 82.2% |
| 4 | 14 | 360 | 5.6% | 77.9% |
| 9 | 21 | 344 | 11.0% | 72.1% |
| none: today | 44 | 302 | 13.6% | 60.3% |

A limit of about 4 may be the better compromise, but needs new sequences to show it.

## B. Sharpness

Development data only, so this can show that something is worth testing, not that it works. *Caught* is the share of duds thrown out, averaged over all limits that
lose at most 10% of the good shots.

89 good shots and 126 duds from [`cull/`](../cull/PLAN.md), intervals over photographers:

| Measure | Caught, all photos | More than the head | Caught, photos with a head | More than the head |
|---|---|---|---|---|
| head, as today | 82.1% (71.6 to 91.3) | | 95.6% (91.5 to 98.3) | |
| outline | 88.5% (81.7 to 94.6) | +6.4 (-0.3 to 14.3) | 94.0% (88.9 to 97.8) | -1.6 (-5.2 to 1.3) |
| head in the outline | 82.3% (71.7 to 91.5) | +0.2 (-1.1 to 1.7) | 95.8% (91.8 to 98.6) | +0.3 (-1.2 to 1.8) |
| both | 90.6% (84.2 to 96.4) | **+8.5 (2.5 to 15.9)** | 96.5% (92.9 to 99.0) | +0.9 (-0.5 to 2.5) |

**By the letter of the plan, "both" passes:** at least 5 points more, with an interval above zero. We still don't recommend it, because the outline isn't what helps. The whole
gain comes from 20 photos in which no head was found. All 20 are duds. Today's measure says nothing about a photo without a head, so it catches none of them, while "both" falls back on the
outline there. Afterwards we therefore compared two other ways of dealing with those photos (`blur afterwards`, not planned):

| Measure | Caught, all photos | Less than "both" |
|---|---|---|
| head, or the bird's box if there is no head | 90.3% (82.8 to 96.4) | 0.3 (-7.0 to 7.9) |
| head, and no photo without a head is kept | 96.2% (92.7 to 98.5) | -5.6 (-11.7 to -0.1) |

The box is what `cull` already measures in that case, and it does as well as the outline for nothing. None of the good shots in this data lacks a head, so the data can't
tell how many good shots either way would lose. That has to be known before `cull` treats a missing head as a fault.

**Order.** In 182 pairs of photos for which both judges say that the same one is sharper, no measure on the outline beats the head:

| Measure | In the right order | More than the head |
|---|---|---|
| head | 75.5% (69.1 to 82.0) | |
| outline | 74.2% (67.8 to 80.6) | -1.4 (-9.3 to 6.0) |
| head in the outline | 67.9% (61.1 to 74.7) | -7.7 (-13.9 to -1.9) |
| both | 72.8% (66.3 to 79.5) | -2.7 (-9.0 to 3.3) |

**The author's own shots** (34 with a bird that could be measured, 15 kept and 13 deleted). Before the first kept shot is lost, the head catches 8 of the 13, the outline 6, the head in the outline 9 and both
together 7. In pairs of a kept and a deleted shot, the kept one is ahead in 87 to 89% by every one of them.

The width of the rim matters little for the duds. For the order, half the rim is clearly worse (outline 65.7%), because the edge of the bird itself then counts as detail.
`results/blur.csv` has all numbers. On the 569 heads our copy of the measure gives the same width as the program.

## C. Cut-off and hidden birds

Development data only: 1,568 photos with one bird, by 1,022 photographers. *Found* is averaged over all limits that flag at most 10% of the other birds, with 97.5%
intervals over photographers. [results/hidden.md](results/hidden.md) has the full tables.

| Input | Cut-off birds found (306) | More than free | Hidden birds found (190) | More than free |
|---|---|---|---|---|
| numbers that the detector gives for free | 74.1% (68.8 to 79.3) | | 12.3% (8.6 to 16.5) | |
| the same and BiRefNet's outline | 77.3% (72.2 to 82.2) | +3.2 (0.8 to 5.5) | 18.1% (13.8 to 23.2) | +5.8 (1.0 to 10.6) |
| the same and the outline drawn by people | 76.9% (71.7 to 81.9) | +2.8 (0.1 to 5.3) | 14.8% (10.7 to 19.3) | +2.4 (-2.3 to 7.4) |

- **Cut-off birds: not worth building.** The gain is below the 5 points that the plan asks for. The simplest rule, that the bird's box ends at an edge of the photo,
  finds 92.5% of them and also flags 13.9% of the others, without any outline.
- **Hidden birds: worth building by the letter of the plan, but we don't recommend it.** With the outline 18 of 100 hidden birds are found at the price of up to 10 false alarms
  among 100 others. Outlines drawn by people do no better, so a better cutout model wouldn't change that. And a twig in front of the tail is no reason to delete a photo.

## Cost per photo

| Rule | This server, one thread | A MacBook Pro with an M5 Max |
|---|---|---|
| geometry | none: microseconds, from numbers that `cull` has | none |
| embedding | none, but a new model file and 512 numbers per bird | none |
| thumbnail | under a millisecond | under a millisecond |
| outline, macOS | not available | about 40 ms, as measured for the author's other app |
| outline, BiRefNet | 9.3 s of processor time per bird, about 3 s with four threads | 0.38 s on the processor, 29 to 41 ms on the GPU |

`cull` as a whole takes about 10 ms per photo on that Mac's GPU ([`speed/`](../speed/RESULTS.md)). An outline for every bird would make it four to
five times slower there, and on a computer without a GPU, a thousand photos would take most of an hour.

## What `cull` should do

Add an option `--by-pose`, off by default. Leave the default pause at 2 s. Don't compute masks in `cull`.

The option changes one thing: after `group` in `series.rs` has formed the series by time and zoom, each series is split into poses, and every
pose counts as a series of its own from then on (its number, `rank`, `of`, `--keep` and the web page).

1. For each shot take the bird that the shot is judged by (`best`), with its box, the box of its head, and both `angle_degrees`.
2. The distance of two shots is made of up to four terms. A term is left out if a shot lacks what it needs.

   | Term | Difference | Divided by |
   |---|---|---|
   | place of the head | center of the head's box less the top left corner of the bird's box, divided by the width and height of the bird's box; length of the difference of these two vectors | 0.2 |
   | direction of the bird | angle between the two, 0° to 180° | 28° |
   | direction of the head | angle between the two, 0° to 180° | 38° |
   | aspect ratio | difference of ln(width / height) of the birds' boxes, without its sign | ln 1.38 |

   The distance is 4 times the mean of the squares of the terms that are there. Two shots show **the same pose if it is at most 1**. If no term is there, because
   a shot has no bird, the distance is unknown.
3. Start with each shot as a group. Again and again join the two groups whose largest distance between a shot of one and a shot of the other is smallest, as long as that is at
   most 1 (complete linkage). Of equal ones join the earliest first. Unknown distances don't prevent a join, and groups between which all are unknown are
   joined last.
4. Order the shots within each group and apply `--keep` as before. A group need not be a run of neighboring shots: a bird that turns away and back gives one group for both
   looks forward.

To check an implementation, five birds (x1, y1, x2, y2):

| Shot | Bird | Head | Directions | Distance to 1 | to 2 | to 3 | to 4 |
|---|---|---|---|---|---|---|---|
| 1 | 100, 100, 500, 400 | 400, 100, 500, 180 | 0°, 0° | | | | |
| 2 | 300, 120, 710, 420 | 590, 120, 690, 200 | 10°, 340° | 0.463 | | | |
| 3 | 100, 100, 500, 400 | 150, 100, 250, 180 | 180°, 180° | 73.53 | 62.99 | | |
| 4 | 100, 100, 500, 400 | none | 350° | 0.255 | 1.032 | 73.72 | |
| 5 | 100, 100, 400, 400 | none | 0° | 1.596 | 2.136 | 84.25 | 1.851 |

They form the groups 1 and 4, 2, 3, and 5. Shot 2 is close enough to 1, but not to 4.

**What the help should say:** the option also separates shots in which the bird holds itself differently, which makes the list longer (by a third on the author's
sequences, 401 places instead of 302), and it works best with one bird per photo. Somebody who photographs like the author can add `--gap 30`: that hid a third as many
poses as today's rule in a slightly shorter list. On other people's photos 31% of the pairs that this setting joins are wrong, against 14% today, so it must not become the default.

**Before it becomes the default,** it would have to pass on whole sequences by many people, judged by pose, with several birds in some of the photos.

## Limits

- **One photographer.** All 61 sequences are by the author, some test sequences are from the same days as dev ones, and they were chosen because the stacks of the author's other app change with its
  threshold there. The intervals cover other sequences of this kind only.
- **One reader.** An AI model wrote down the poses, once. The pairs have two AI judges. Nobody has checked with people which poses they would miss.
- **Cut-outs, not photos.** The private data are pictures of the bird cut from the photo, which we put back into an empty frame of the photo's size. The detector doesn't see the
  surroundings there, and never a second bird.
- **The test sequences were not fresh for the outlines of macOS**, whose results had been published. They were for everything else.
- **5 of the 630 judged shots** have no bird by the detector and are left out for all rules.
