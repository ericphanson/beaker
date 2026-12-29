# Cutout: plan for loose pieces

A cutout sometimes contains pieces that are separate from the bird. Some don't belong to it, such as a leaf, a twig or a bit of another
bird. Others do: if a branch crosses the bird, its tail or a foot is a separate piece. Up to version 0.7.0, `beaker cutout` kept all pieces
inside the bounding box, while collages removed every piece with less than 3% of the bird's area and also increased the contrast of the
mask. The constants of the rule for collages were chosen by eye.

This plan replaces both with one rule and sets the criteria for its test. It was committed before anybody opened the test photos. The
photos, labels and measures are those of [PLAN.md](./PLAN.md), unless stated otherwise.

An AI agent wrote this plan, and a second one checked it before the opening. The second agent measured the validation photos again with the
released version 0.7.0, a build of the new version and its own script, and found the same numbers. It made three changes, which are
described below: the criterion for looking at the cutouts is stricter, lost parts of at least 0.1% are reported as well, and one more test
photo was left out because it is a duplicate.

**Outcome:** the rule passed all criteria, so it stays ([RESULTS.md](./RESULTS.md#small-separate-pieces)).

## The question

Should beaker remove small separate pieces from a cutout, and is one small limit for all cutouts better than what version 0.7.0 does?

**The rule (`pieces`):** in the opacity map of each bird, at the resolution of the model, find the connected pieces with an opacity of at
least 50%. Remove those that have less than **0.5%** of the area of the largest piece, along with their soft edges. Haze that is not
connected to any piece is removed as well. This is `clear_specks` in `beaker/src/cutout.rs`. Since collages use the same function, their own
rule `tidy` with its four constants is gone.

**The simplest alternative (`before`):** remove nothing, as `beaker cutout` 0.7.0 does.

**The other alternative (`tidy`):** the rule for collages in 0.7.0.

## What the validation photos show

We measured 3,544 detected birds with an outline, in the 2,450 validation photos, with the cutout model of version 0.7.0.

**How big is the problem?** 1,272 birds (36%) have at least one separate piece, and 847 have one with at least 0.1% of the area of the
largest piece. If all pieces of background were removed and nothing else, this many birds would have a cleaner cutout:

| Size of a piece of background, compared to the bird | Birds |
|---|---|
| at least 0.1% | 373 (10.5%; 9.5 to 11.7) |
| at least 0.3% | 224 (6.3%; 5.5 to 7.2) |
| at least 1% | 101 (2.8%; 2.3 to 3.4) |
| at least 3% | 37 (1.0%; 0.7 to 1.5) |

**Can a rule tell the pieces apart?** Not well. We assigned each piece to what covers most of it according to the outlines. The rows below
the sizes only include pieces of at least 0.1%.

| Pieces | Number | The bird itself | Background | Another bird | Unclear |
|---|---|---|---|---|---|
| Size: 0.1 to 0.3% of the largest piece | 498 | 45% | 40% | 6% | 10% |
| 0.3 to 0.5% | 178 | 43% | 38% | 9% | 10% |
| 0.5 to 1% | 194 | 53% | 32% | 7% | 8% |
| 1 to 3% | 231 | 57% | 29% | 7% | 7% |
| 3 to 10% | 161 | 83% | 6% | 6% | 5% |
| over 10% | 222 | 87% | 5% | 5% | 2% |
| Distance from the largest piece: up to 2% of the box size | 426 | 58% | 26% | 5% | 10% |
| over 10% | 301 | 62% | 22% | 8% | 8% |
| Touches the edge of the box | 221 | 53% | 26% | 14% | 7% |
| Mean opacity: below 80% | 601 | 39% | 41% | 9% | 11% |
| 80 to 90% | 371 | 54% | 33% | 6% | 7% |
| over 90% | 512 | 83% | 10% | 4% | 4% |
| Photos with one bird | 1,039 | 62% | 30% | 0% | 8% |
| Photos with several birds | 445 | 48% | 24% | 21% | 7% |
| Camouflaged birds (COD10K) | 204 | 60% | 27% | 0% | 13% |

Size and opacity have some information, while distance and the edge of the box have none. A model with all of these features only reaches an
area under the ROC curve of 0.74, against 0.68 for the size and 0.71 for the opacity alone. A limit on the opacity for pieces of 0.5 to 3%
wouldn't help either: below an opacity of 80%, it would remove background from 52 birds and a part of the bird from 43. No simple rule can
get close to the best possible result, so the only question is up to which size a missing part of the bird matters less than the background
that goes with it.

**What should count as worse?** A lost tail or foot is worse than a leaf that stays. We looked at the pieces of the validation birds to find
where this starts. Pieces below 0.5% that belong to the bird are mostly claws on the far side of a branch or shreds of feathers between
blades of grass. In a cutout they look like dirt, just like the pieces of background. From about 1% on, they are feet, legs and the ends of
tails. The plan therefore has separate limits for lost parts of at least 1% and at least 0.3%, and looks at thin parts separately.

**Comparison of the rules.** The columns are explained [below](#measures). `pieces, half` and `pieces, double` have a limit of 0.25% and 1%.
The differences are against `before`, in percentage points with 95% intervals, for 3,305 birds in 2,296 photos. The thin parts are those of
1,001 birds, and hazy and failed cutouts are counted by photo (2,450).

| | Birds with loose background | Loose background of at least 1% | Lost at least 0.3% | Lost at least 1% | Lost a thin part | Hazy | Failure rate |
|---|---|---|---|---|---|---|---|
| `before` | 9.0% | 2.8% | – | – | 25.5% | 0.9% | 11.1% |
| `pieces, half` | -2.7 (-3.3 to -2.1) | 0 | 0.2 (0.1 to 0.4) | 0.0 (0.0 to 0.1) | +1.8 (1.0 to 2.6) | -0.3 (-0.5 to -0.1) | 0.0 (-0.2 to 0.2) |
| **`pieces`** | **-4.4 (-5.1 to -3.7)** | 0 | **1.5 (1.2 to 2.0)** | **0.2 (0.0 to 0.3)** | **+2.9 (1.9 to 4.0)** | -0.3 (-0.5 to -0.1) | 0.0 (-0.1 to 0.0) |
| `pieces, double` | -5.7 (-6.6 to -4.8) | 0 | 3.7 (3.1 to 4.4) | 0.2 (0.1 to 0.4) | +4.1 (2.9 to 5.3) | -0.3 (-0.5 to -0.1) | 0.0 (-0.2 to 0.1) |
| `tidy` | -4.7 (-5.5 to -3.9) | -1.1 (-1.5 to -0.7) | 7.7 (6.6 to 8.9) | 1.8 (1.4 to 2.3) | +4.2 (3.0 to 5.4) | -0.8 (-1.2 to -0.5) | 0.0 (-0.2 to 0.2) |

- **The old rule for collages does harm.** It removes background from about 5% of the birds, but a part of at least 0.3% of the bird from 8%
  of them, and the end of a tail, a foot or something similar from 2%. It also increases the error at the outline from 0.167 to 0.171 on the
  125 reduced photos (by 0.003 to 0.005). `pieces` doesn't change this error (0.0001 higher; -0.0001 to 0.0004).
- **A limit of 0.5% removes nearly as much background and keeps those parts.** The 5 birds (0.2%) that still lost at least 1% are in groups:
  in the view of one bird, the rule removed a bit of its neighbor, which the model had missed almost completely in any case.
- **The size of the limit matters.** With half of it, much more background stays. With twice as much, 123 birds instead of 51 lose a part of
  at least 0.3%. Of the 40 birds with the largest lost parts at a limit of 0.5%, about half lost claws, toes or shreds of a leg, mostly
  below a perch and already separate from the foot. About 10 are in groups, and the model had missed most of them in any case. The most
  visible loss is the second leg of a goose.
- **The numbers alone don't show that the rule helps.** Loose background counts from 0.1% of the bird, but lost parts only from 0.3%. With
  the same limit of 0.1%, `pieces` removes background from 4.4% of the birds, but also a part of the bird from 7.0%. These parts are bits of
  claws and feathers that look like dirt, so what matters is which cutout looks better.
- **The cutouts look better.** We compared 60 random birds for which `before` and `pieces` differ by at least 0.1% of the bird's area, in
  random order and without names ([compare.py](./compare.py)). `pieces` looked better for 38 birds and worse for 3, and 19 looked the same.
- **The price** is background between 0.5% and 3% of the bird, which `tidy` removes from about 1% of the birds.

**The parts of `tidy`.** We ran the function itself on 3,544 single birds and changed one constant at a time. Here, a piece of background of
any size counts as loose. The numbers are percentages of the birds, compared with no rule.

| | Loose background | Lost at least 1% |
|---|---|---|
| `tidy` as in version 0.7.0 | -3.9 (-4.6 to -3.3) | 2.5 (2.0 to 3.1) |
| without `SPECK` (3%) | -1.4 (-1.8 to -1.0) | 1.1 (0.7 to 1.6) |
| `SPECK` halved to 1.5% | -3.3 (-4.0 to -2.7) | 1.2 (0.8 to 1.7) |
| `SPECK` doubled to 6% | -4.0 (-4.6 to -3.3) | 3.6 (2.9 to 4.3) |
| without `LEVELS` (35% and 80%) | -2.5 (-3.1 to -2.0) | 1.1 (0.8 to 1.5) |
| lower level halved to 17.5% | -2.3 (-2.9 to -1.8) | 1.0 (0.7 to 1.4) |
| lower level doubled to 70% | -7.3 (-8.2 to -6.4) | 9.0 (7.5 to 10.6) |
| upper level raised to 90% | -4.7 (-5.4 to -4.0) | 3.8 (3.1 to 4.7) |
| upper level lowered to 60% | -2.3 (-2.9 to -1.7) | 1.0 (0.7 to 1.4) |
| `SOFT` (3 pixels) 0 or 1 | -4.2 (-4.9 to -3.5) | 2.7 (2.1 to 3.4) |
| `SOFT` doubled to 6 | -2.6 (-3.2 to -2.1) | 2.0 (1.5 to 2.5) |
| without `SOFT` (255) | -1.4 (-1.8 to -1.0) | 1.1 (0.7 to 1.6) |
| `OUTLINE` halved to 128 pixels | -2.0 (-2.5 to -1.6) | 1.5 (1.0 to 2.0) |
| `OUTLINE` doubled to 512 | -4.7 (-5.5 to -4.0) | 3.7 (3.0 to 4.4) |

`LEVELS` alone, without `SPECK`, clears haze, but only from 16 of 2,439 photos, and even in the haziest ones the difference is hardly
visible. In return, it cuts into soft edges and separates thin parts from the bird, which `SPECK` then removes. `SOFT` and `OUTLINE` only
trade one error for the other. So none of the four constants is worth keeping.

**One side effect:** without `LEVELS`, faint haze stays in the cutouts for collages, and it counts for the size of the bird there (from an
opacity of 10%). For 7% of the birds, this box is over 10% larger than the box at an opacity of 50%, compared to 1% with `tidy`. Such birds
are drawn slightly smaller. We haven't tested whether this matters.

## The test photos: `sealed-4`

The parts `sealed-1` to `sealed-3` have been used for other questions, so there is a new part from two new sources:

| Source | Photos | Birds with an outline | Outlines |
|---|---|---|---|
| [ImageNet-S](https://github.com/LUSSeg/ImageNet-S), validation photos of 59 kinds of birds | 747 | 799 | by people, for the kind of bird. If a photo has several birds, we use the bounding boxes of ImageNet to separate them, and leave out photos with overlapping boxes |
| [Objects365](https://www.objects365.org), one of its 51 archives, with the outlines of [COCONut-L](https://github.com/bytedance/coconut_cvpr2024) | 390 | 1,751 | by a model, checked and corrected by people, like those of COCONut in the other parts. We only use photos in which a bird covers at least 1% of the photo, since most of the others only show dots |

- **Training photos:** the cutout model wasn't trained on photos from these sources. Its encoder started with weights from ImageNet, but the
  validation photos aren't used for those. The network of the detector was pretrained on Objects365, probably including these photos, so the
  detector may find more birds there than elsewhere. Since all runs use the same boxes, this hardly affects the comparison.
- **Duplicates:** we left out 4 photos that look like a photo in an earlier part or among the 117,067 training photos of the detector
  (`fetch.py --add`), most of which the cutout model was trained on as well. We then compared the rest with all 28,173 training photos of
  Open Images in which a bird has an outline, which include those that only the cutout model was trained on, and left out one more.
- **Photographers:** neither source says who took a photo. Each photo counts as a group of its own, except for photos that look alike. This
  may make the intervals slightly too narrow.
- **Before the opening,** the labels are checked as those of `sealed-3` were: at least one AI judge looks at all photos and outlines without
  any cutout (`sheets.py make sealed-4 --birds`), following [INSTRUCTIONS.md](./INSTRUCTIONS.md), and the answers go to
  `labels/sealed-4.csv` and `checks/sealed-4.csv`, which are committed first. Rejected photos don't count.

When this plan was committed, nobody had looked at these photos, and no program had been run on them other than `fetch.py`, which checks the
files.

## Runs

| Name | Program |
|---|---|
| `before` | `beaker cutout` of the released beaker 0.7.0 |
| `pieces` | `beaker cutout`, built from the commit with this plan or a later one with the same `clear_specks` |
| `tidy` | commit 4f6fc9b with `pieces.patch`, which applies the rule for collages of 0.7.0 to each bird, as the desktop and web apps do |
| `specks,0.0025` and `specks,0.01` | the same build with half and twice the limit, only for the report |

All runs use the boxes of `beaker detect` 0.7.0; the detector has not changed since. On 320 random validation photos, the masks of the
patched build are identical to those of `before` and `pieces`, pixel by pixel.

    beaker detect --json DATA/sealed-4/photos/* >detected.jsonl
    cargo run --profile fast --example pieces -- detected.jsonl DATA/runs sealed-4 tidy specks,0.0025 specks,0.01
    score.py run before sealed-4 --beaker RELEASED
    score.py run pieces sealed-4 --beaker NEW
    score.py measure before sealed-4
    score.py measure pieces sealed-4
    score.py report sealed-4 pieces before --open "Should cutouts lose their small separate pieces?"
    pieces.py measure --data DATA --part sealed-4 --boxes DATA/runs/boxes/sealed-4.jsonl before pieces tidy specks,0.0025 specks,0.01
    pieces.py report --data DATA --part sealed-4 --pairs --kinds before pieces tidy specks,0.0025 specks,0.01

`thin.py` takes the same arguments as `pieces.py`, except for `--pairs` and `--kinds`.

## Measures

The unit is a bird with an outline that is at least 32 pixels long and was detected. [pieces.py](./pieces.py) measures, at an opacity of
50%:

- **Birds with loose background:** a separate piece of the cutout is mostly background, lies farther than 2% of the bird's length from every
  outline, and covers at least 0.1% of the area of the nearest bird.
- **Birds that lost at least 0.3% or 1%:** a connected part of the bird of this size is in the cutout of `before`, but not in the other one.

[thin.py](./thin.py) measures the birds that lost a **thin part**, such as a leg or a beak, and score.py measures the **failure rate**.

## Criteria

Differences are in percentage points on the same birds or photos, with 95% intervals that resample whole groups.

| # | Question | Comparison | Measure | Passes if | Validation photos |
|---|---|---|---|---|---|
| 1 | Does the rule remove enough background to be worth having? | `pieces` against `before` | birds with loose background | the whole interval is below -1 | 9.0% → 4.6%: -4.4 (-5.1 to -3.7) |
| 2 | Does it keep feet and tails? | `pieces` against `before` | birds that lost at least 1% | the upper end is at most 0.75 | 0.2 (0.0 to 0.3) |
| 3 | Does it rarely remove smaller parts? | `pieces` against `before` | birds that lost at least 0.3% | the upper end is at most 2.5 | 1.5 (1.2 to 2.0) |
| 4 | Does it keep legs and beaks? | `pieces` against `before` | birds that lost a thin part | the upper end is at most 5 | 25.5% → 28.4%: +2.9 (1.9 to 4.0) |
| 5 | Does it cause no failures? | `pieces` against `before` | failure rate | the upper end is at most 0.5 | 11.1% → 11.1%: 0.0 (-0.1 to 0.0) |
| 6 | Do collages keep more of the birds? | `pieces` against `tidy` | birds that lost at least 1% | the whole interval is below 0 | 1.8% → 0.2%: -1.7 (-2.2 to -1.3) |
| 7 | Do collages stay about as clean? | `pieces` against `tidy` | birds with loose background | the upper end is at most 2 | 4.3% → 4.6%: +0.3 (-0.4 to 1.0) |

- **The limit in question 1** is the smallest gain for which a rule is worth its code: one bird in 100. It is higher than the limit in
  question 2, because a lost tail is worse than a leaf that stays.
- **The limit in question 2** allows for bits of neighbors, as described above. Of the 390 test photos from Objects365, 252 show several
  birds.
- **The limits in questions 3 and 4** are higher than the validation photos suggest, because the intervals will be wider. They are
  acceptable because the pieces are so small. We looked at 16 of the 29 validation birds that `pieces` counts as having lost a thin part. In
  most of them, it is a claw below a perch that was already separate from its foot, and the cutout looks better without it. In one, it is
  the leg of a goose, and in one the tip of a beak.

**If 1 to 5 pass,** `clear_specks` stays, for `beaker cutout` and for collages. **If any of them fails or is undecided,** it is removed from
both, and nothing is removed from cutouts. The old rule doesn't come back in either case, since it did more harm on the validation photos.

Questions 6 and 7 tell whether collages got better or worse compared to version 0.7.0. If 7 fails, the results say so and collages need a
rule of their own.

**Looking at the cutouts.** Before anybody sees the numbers, an AI judge compares `before` and `pieces` for 60 random birds, as for the
validation photos above. The birds are at least 200 pixels long, and the cutouts differ by at least 0.1% of the bird's area. The answers go
to `labels/sealed-4-look.csv`. Unless `pieces` looks better for more birds than it looks worse, with a 95% interval that excludes a tie, the
rule fails, whatever the numbers say. The judge compares `tidy` and `pieces` for 30 birds in the same way, which is only reported.

    compare.py make --data DATA --part sealed-4 --out LOOK before pieces
    compare.py make --data DATA --part sealed-4 --out LOOK-TIDY --count 30 tidy pieces

**Subgroups.** If the failure rate of `pieces` is higher than that of `before` in one of the subgroups of `score.py` with at least 100
photos, with a 99% interval that excludes 0, the rule fails. `pieces.py report --kinds` shows its measures by source, by the length of the
bird (up to 100, 101 to 300 and over 300 pixels), for photos with one bird and with several, and by surroundings. These are only reported.
ImageNet-S has no information about the surroundings.

We also report, without a criterion: all measures with half and twice the limit, loose background of at least 1%, lost parts of at least
0.1% and 3%, legs, and hazy photos.

`sealed-4` can be used once for these questions, and `OPENED.md` will list the use.
