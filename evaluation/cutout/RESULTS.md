# Cutout: results

The cutout does fewer steps than before and spoils fewer photos: 21.8% instead of 24.9% of 1,347 photos that
had no part in any choice. One cutout in five is still spoiled, and beaker cannot tell which.

"Spoiled" means that over a tenth of the birds is missing, that over a tenth of their area is added, or that
a bird which matters is mostly missing. [PLAN.md](./PLAN.md) has the photos, the measures and the bars;
[reports/](./reports/) the full tables; [OPENED.md](./OPENED.md) what was opened. Differences are photos in a
hundred, with 95% intervals that resample photographers and series.

## Which program this is

Unless a line says otherwise, the numbers are of beaker at commit a359466 of 26 December 2026. This page used
to give those of an older program, called `after` here: with the detector's old rules, the model's weights in
full precision, and no repair at the edge of the photo. So sealed-1 and dev were measured again. No rule was
chosen or changed because of it.

**The old numbers hold**, by the bar set before the results were seen ([OPENED.md](./OPENED.md)): the whole
interval of the difference lies within 1 point.

| Spoiled photos | Dev, 2,450 | Sealed-1, 1,347 |
|---|---|---|
| before this evaluation (94b289a) | 14.4% (12.9 to 16.1) | 24.9% (22.4 to 27.5) |
| `after`, published until now | 12.9% (11.4 to 14.5) | 21.5% (19.1 to 24.0) |
| just before the detector's new rules (eeea560) | 12.8% (11.3 to 14.3) | 21.5% (19.2 to 24.0) |
| **now** (a359466) | 13.3% (11.8 to 15.0) | 21.8% (19.4 to 24.3) |
| now against `after`, in points | +0.4 (0.0 to 0.8) | +0.3 (-0.1 to 0.8) |
| now against just before, in points | +0.6 (0.2 to 0.9) | +0.2 (-0.1 to 0.6) |

**The detector's new rules make cutouts slightly worse**, for sure on dev only. They newly spoil 21 photos of
the two parts and rescue 4.

- In 20 of the 21 a bird, or part of one, is gone because the detector now starts at a confidence of 0.5
  instead of 0.46. In 15 it is small, hidden or behind others. In 5 it is plain to see: an ostrich's head, a
  finch, a frogmouth, a dead bird on the ground and a black and white one in a bare tree. In the last photo, the
  boxes of two hawks overlap by more than half and now count as one bird.
- In the 4 rescued photos the old rules also cut out something else, such as a lamp or a stone, with a
  confidence below 0.5.
- With two birds or more, dev has 1.8 points more spoiled photos (99% interval: 0.3 to 3.9), and in COCONut's
  photos 1.3 (0.2 to 2.5). For a rule of the cutout the plan calls that a failure in a subgroup. Sealed-1 does
  not confirm it: 0.3 (-0.9 to 1.7) and 0.3 (-0.5 to 1.2).
- In return, fewer photos without birds give a cutout: 18 instead of 22 of 1,120 on sealed-1, 42 instead of 50
  of 1,253 on dev.

**More photos lack a bird than before this evaluation**: 174 instead of 164 on sealed-1, 0.7 points more (0.3 to
1.2), and 200 instead of 169 on dev, 1.3 more (0.8 to 1.8). With `after` it was 166 and 182. The program is
better as a whole because it leaves less beside the birds.

Full tables: [sealed-1](./reports/sealed-1-merged.md), [dev](./reports/dev-merged.md). There `merged` is the
program now, `unmerged` the one just before the detector's new rules, and `base` the one before this evaluation.

## What changed, on dev

| | Before | After |
|---|---|---|
| What the model finds beside a bird | dropped if it is a separate piece, mostly outside the box | dropped if it lies outside the box |
| Opacity | stretched: 5% became 0, 95% became 100% | as the model gives it |
| Surest pixel below 50% | that look at a bird, or the photo, not shown | the photo not shown; no rule for single looks; field `peak` gone |
| `bounds` and `--trim` start at | 10% opacity | 50% |

Of the 52 false detections of `after` on dev 2 show nothing, but not because of the threshold for single looks:
nothing in those photos reaches 50%, so no variant shows anything.

Dev has 2,450 photos with birds. Spoiled fell from 14.4% (12.9 to 16.1) to 13.3% (11.8 to 15.0), by 1.1 points
(0.3 to 1.9). Trimming that leaves over a fifth too much fell from 1.6% to 0.7%.

## Rules

Dev and sealed-1 say by how many points **more** photos the alternative spoils, unless the row says otherwise.
For these rules sealed-1 was opened once, after the program and the bars were fixed; the second line in OPENED.md
only counts false detections again, after a judge had found 6 birds among them, and the third measures the program
now. Only the first row is of that program. The other rows compare `after` with variants of it, and what follows
the table was measured on `after` or on the program before this evaluation, all with the detector's old boxes.
None of it was repeated.

| Rule | Alternative | Dev | Sealed-1 | Verdict |
|---|---|---|---|---|
| The program now | the one before | 1.1 (0.3 to 1.9) | 3.1 (2.0 to 4.3) | still better |
| `after` as a whole | the one before | 1.5 (0.8 to 2.2) | 3.4 (2.4 to 4.5) | passed |
| Only what is in the box | everything the model finds | 1.9 (1.2 to 2.7) | 4.0 (3.0 to 5.2) | passed |
| | separate pieces dropped, as before | 1.6 (0.9 to 2.3) | 3.3 (2.3 to 4.4) | passed |
| The model sees 25% round the box | nothing round it | 1.9 (1.0 to 2.8) | 3.1 (1.7 to 4.6) | passed |
| | the whole photo, any subject | 8.6 (7.1 to 10.2) | 15.7 (13.4 to 18.3) | passed |
| One look per bird, 2 birds or more | one look at all | 17.1 (11.6 to 22.9) | 21.2 (15.9 to 26.9) | passed |
| Views joined by maximum, another bird near | the mean | 12.3 (7.3 to 17.6) | 15.2 (9.9 to 20.5) | passed |
| Opacity as it is | stretched; hazy photos | -0.1 (-0.3 to 0.0) | -0.2 (-0.5 to 0.0) | passed: stretching needed 5 points |
| `bounds` from 50% | from 10%; faults in trimming | 0.4 (0.2 to 0.7) | 0.2 (-0.2 to 0.6) | passed; 1 of 1,058 too tight |
| No threshold on the surest pixel of a look | 50%; false detections it stops | 0 of 52 | 0 of 22 | undecided: the plan asks for 30. It also spoiled nothing, so it stays out |
| BiRefNet_lite | ISNet | 12.5 (10.9 to 14.0) | 16.1 (13.7 to 18.5) | passed |
| Colours, edges 4, 8 and 16 pixels wide | the photo's; the error is lower by | 50, 46, 38% | 48, 44, 36% | passed, bar 25% |
| | the nearest solid pixel's | 25, 29, 30% | 29, 33, 34% | passed |
| Colours, edges 1 pixel wide | the photo's | 14% (12 to 17) | 13% (10 to 16) | **failed**, bar 25% |
| | the nearest solid pixel's | 18% (14 to 22) | 20% (16 to 24) | better |

**The colour estimate failed the bar it was first given**, on photos shrunk to a quarter. It stays, as it is
better than both alternatives there too. The wide edges were added after dev had shown the failure, and their
bar was set when dev's numbers were known; sealed-1 confirms them, but they are the weaker proof.

**Dropped on dev, never tested further:**

- BiRefNet_lite with an input of 1,024 pixels: 0.6 points more spoiled (-0.2 to 1.3), in 1.5 to 1.7 times the
  time.
- A warning where a detected box holds little opacity. It had to find half of the missing birds and warn in at
  most 1% of the good photos. A limit of 10% finds 38%; one of 15% finds 55%, but warns in 1.5%.

**Taken on dev, later: weights stored in 8 bits.** The same network with half the download spoils 0.1 points fewer
photos (-0.3 to 0.0; [table](./reports/dev-8-bit.md)). No sealed part was opened for it, as no rule changed;
the numbers of sealed-1 above now include it. The program run a second time with the same model differs by 0.0
(0.0 to 0.1), as a GPU does not round the same way twice.

**Constants** on dev, halved and doubled:

- The margin that the model sees may be 12% (0.2 points more spoiled; -0.4 to 0.7) or 50% (0.0; -0.6 to 0.7) as
  well as 25%, but not 0.
- Room round the box in which things are still shown does harm: 5% of its longer side spoils 0.7
  points more (0.3 to 1.1), 15% 1.7 (1.0 to 2.4).
- In the colour estimate, blocks of 4 or 16 pixels, or 2 or 10 of them in each direction, change the error by
  at most 4%. The second estimate looks 4 pixels away; with 2 the error is 9% lower on edges of 1 pixel, the
  same on 4, and 7 and 5% higher on 8 and 16. As most edges are 2 to 3 pixels wide, 2 may be the better value.
  That is for a next part to say.
- The levels and the threshold on the surest pixel spoiled or rescued no more than 1 photo at any value.

## Labels

Two AI judges looked at the outlines, apart and without beaker's answer. They gave the same verdict on 968 of
999 photos of dev and 966 of 987 of sealed-1 (kappa 0.89 and 0.91), and each repeated itself on 98 to 100% of
the photos shown twice. Of the controls with known answers they missed one or two of 16 good outlines, one of 6
forgotten birds and one of 8 without an outline, and nothing else. A photo was left out if either rejected it:
209 and 159.

Open Images calls roast and raw fowl birds, and its outlines were not judged. Beaker finds none of them, so
4 photos of dev and 5 of sealed-1 count as spoiled that should not be there
([fowl.txt](./fowl.txt)). Without them 288 of 1,342 photos of sealed-1 are spoiled (21.5%), and of the birds
that fill 60% of the photo or more 36 of 354 (10.2% instead of 11.4%). Only the comparison with the whole photo
changes, in favour of one look per bird: the other variants miss them all.

**One film is in two parts.** The clips 18ad3117 (dev) and 5d518b42 (sealed-1) of OVIS show the same herd of
zebras with a small bird above it, 4 frames each. All variants spoil the 4 frames of sealed-1; without them it
is 289 of 1,343 (21.5%). [OPENED.md](./OPENED.md) lists what to leave out of the next parts.

Afterwards one AI judge looked at 60 of the 289 photos of sealed-1 that `after` spoiled, by chance: in 3 the
label was at fault (5%; 1 to 14), in 57 beaker was.

## Limits

- **Spoiled photos**, on sealed-1:

  | | Photos | Spoiled |
  |---|---|---|
  | all | 1,347 | 21.8% (19.4 to 24.3) |
  | largest bird under a tenth of the photo's longer side | 190 | 50.0% (42.2 to 57.5) |
  | 10 to 30% | 382 | 24.6% (19.6 to 29.5) |
  | 30 to 60% | 416 | 15.1% (11.4 to 19.1) |
  | 60% or more | 359 | 11.4% (8.4 to 14.9) |
  | two birds or more | 345 | 36.5% (30.5 to 42.6) |
  | something in front of the bird | 163 | 35.6% (25.5 to 45.8) |

  Dev has more photos from Open Images, which are easier. By source the two are alike, but for Open Images
  itself: 3.4% on dev, 7.0% on sealed-1.
- **Missing birds** are mostly the detector's: in 127 of the 174 photos where a bird is missing, it had not
  found that bird. More photos lack over a tenth of their birds than before this evaluation: 0.6 points (0.1 to
  1.0), and 1.1 on dev (0.7 to 1.6).
- **What the bird touches** within its box stays: a branch, a cage, a face.
- **What reaches out of the box** is cut off straight: toes, a tail. With `after`, before the detector's new
  rules, photos that lack over a tenth of their birds had grown by 0.3 points (0.1 to 0.6).
- **Birds that the photo cuts off** lacked a strip at its edge in 96 of 431 photos of dev, as boxes often end a
  few pixels before it. A repair chosen on dev moves such boxes to the edge: 10 of 431 are left there, and 2 of
  197 on sealed-1 instead of 30. It spoils no photo in either. It came after sealed-1 was opened, so this is
  weaker proof ([OPENED.md](./OPENED.md)). The program now has it, `after` has not.
- **False detections:** 18 of 1,120 photos without birds (1.6%; 0.9 to 2.4) give a cutout. These photos show
  people, rooms and streets, not empty branches.
- **Not tested:** what the rule of the box does to `collage`, which takes a bird that ends in a straight line for
  one that the photo cuts off; photos taken at night and with phones, which have no outlines; the 5% that `--trim` leaves
  round the bird; the 10% at which `collage` crops its birds.
- The judges are the same kind of AI and may share errors. Outlines of VOC and Open Images were not judged.
- Colours were tested on made edges only. Where a bird is far larger than the model's 768 pixels, edges are
  8 to 11 pixels wide; there are 7 such photos in each part.
