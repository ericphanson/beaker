# Detector: plan

Does each rule in `beaker/src/detector.rs` beat its plain alternative on real photos? The rules start
where the network ends: thresholds, joining boxes, tiles, close-ups, and which part belongs to which bird.

Written before beaker saw any of these photos, and corrected before a sealed part was opened (see the end).
The detector is the released one, bird-orientation-detector-v2.0.0. "Rules" below lists those of beaker 0.7,
[Frozen](#frozen-before-the-first-opening) what became of them on dev and what the first sealed part must show.
Changes after an opening go in [OPENED.md](OPENED.md), results in [RESULTS.md](RESULTS.md).

| File | What it does |
|---|---|
| `fetch.py`, `files.parquet`, `labels.parquet` | the photos and the labels that people made |
| `score.py` | runs beaker on a part, and compares it with the labels |
| `variants.patch`, `variants.txt` | a beaker whose rules can be changed, and the changes to try |
| `sheets.py`, `INSTRUCTIONS.md`, `judged.csv` | sheets for judges, what they are told, and what they said |

## Photos

`fetch.py` gets them; `files.parquet` lists them with checksums and split, `labels.parquet` their labels.

| Source | Dev | Sealed parts | Labels, by people | Good for | Bias |
|---|---|---|---|---|---|
| PASCAL VOC 2007 and 2012 (`voc07`, `voc12`) | 567 | 281, 272, 273 | every bird boxed; heads, eyes and beaks of each in 665 photos (PASCAL-Part) | thresholds, joining, owners | Flickr before 2012; 500 pixels, so never tiled |
| Open Images | 443 | 230, 227, 231 | the only bird boxed | thresholds, doubles | 1,024 pixels, never tiled |
| Open Images without birds (`oi-no-bird`) | 608 | 285, 293, 301 | a machine said "bird", people said no | false birds | harder than a user's empty photos |
| Birdsnap | 607 | 301, 294, 295 | one bird boxed; points on its eyes and beak | close-ups, part thresholds, pieces | North American portraits; other birds not boxed |
| Doñana camera traps | 315 | 164, 143, 137 | every bird boxed | tiles, night | one park, 62 places |
| IBERBIRDS | 156 | 81, 76, 76 | every bird boxed | tiles | ten large species against the sky |
| Wikimedia Commons | 229 | 120, 119, 121 | the number of birds only | owners, joining, tiles, once labelled | chosen by the photographer or a visitor as a good photo |

No photographer, outing or place is in two parts, as far as it can be known: Open Images and VOC 2007 name
the Flickr user, Commons the author, IBERBIRDS the outing, Doñana the place. VOC 2012 names nobody, and
Birdsnap only what is in the photo's EXIF data. Left out: photos that look like one in beaker's training or
test pack, and Open Images' photographers who are in it. Visual Genome is not used, since many of its birds
are boxed twice: in 9 of 9 development photos where a head lay in two birds' boxes, both were the same bird.

What 20 development photos of each source showed:

- **PASCAL**: boxes and parts are good. One photo has a bird without a box.
- **Open Images**: one "bird" is a toy; in one photo a second bird has no box.
- **Without birds**: no living bird; two show drawn ones.
- **Birdsnap**: all good. Points lie on the eye and the beak; the head's box is drawn round the points.
- **IBERBIRDS**: all good but easy: one bird, 18 times in an empty sky.
- **Doñana**: all boxes fit. Many birds are far, half hidden or blurred; in one night photo none can be seen.
- **Commons**: several birds in every photo. In three, more birds than counted stand in the background. By eye,
  a head lies in a neighbour's box in about 8.

Five photos that were seen while the split was being written, and then fell into sealed parts, were removed
(`OPENED` in `fetch.py`).

The photos keep their own licences and are not passed on. Birdsnap names no licence. IBERBIRDS calls itself
CC BY, but its photos used here come from the Macaulay Library, and whether its authors could license them is
unclear.

`labels.parquet` does pass on labels: a selection, with boxes converted to pixels. They are not under the
licence of this repository but under the terms of those who made them:

| Labels of | Made by | Terms |
|---|---|---|
| [PASCAL VOC 2007 and 2012](http://host.robots.ox.ac.uk/pascal/VOC/), [PASCAL-Part](https://roozbehm.info/pascal-parts/pascal-parts.html) | M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman; X. Chen and others | none named |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | Google LLC | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Birdsnap](https://thomasberg.org/) | T. Berg, J. Liu, S. W. Lee, M. L. Alexander, D. W. Jacobs, P. N. Belhumeur | none named |
| [Doñana National Park Dataset](https://doi.org/10.5281/zenodo.23917216) | J. Calzada Samperio, S. Gutiérrez-Zapata, S. Santoro, M. E. Gegundez-Arias, I. Fernández de Viana, L. Straková, A. Kaczówka | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): no commercial use |
| [IBERBIRDS](https://doi.org/10.5281/zenodo.15090760) | P. Rodríguez, R. Parte Pombo, G. A. González Morales, O. D. Pedrayes, R. Usamentiaga, A. Gacho, D. Santos Lois | CC BY 4.0 |

## Labels still to make, before a part is opened

`sheets.py` draws at most 130 sheets for a part. Judges choose between boxes that are there, for they cannot draw
exact ones. They see neither source nor part nor beaker's answer; outlines and sheets are in random order.

| Question | Asked of | Sheets |
|---|---|---|
| 1. Whose is this head, eye or beak? | parts at least half in the boxes of two birds: two heads for each eye or beak, at most three of a photo; Commons, VOC 2007, Open Images, Birdsnap, Doñana | 40 of 4 |
| 2. Two overlapping boxes: one bird twice, a bird and a piece of it, a group and one of it, or two birds? | pairs that some variant reports together, with an IoU above 0.3 or one half inside the other; one in seven is reported only without the rule for cut boxes; all sources | 24 of 4 |
| 3. Is this a living bird, a likeness or neither, and how many others are there? | photos without birds, and Open Images' with one: four in five show a bird too many in some variant, the others are drawn from the rest | 28 of 6 |
| 4. Which boxes are on no bird or superfluous, and how many birds have none? | whole photos of Commons with at most 30 boxes | 38 of 1 |

- The boxes in questions 1 and 4 come from the network's raw answers, in the whole photo, its tiles and close-ups:
  birds from half the threshold (0.23), parts from their thresholds, one of two that overlap by more than 0.7.
  In question 4 they become the labels of the photo, so it tests which birds are found, not how well boxes fit.
- Where a part has more to ask than the sheets hold, a random sample is asked. Photos that were not asked keep the
  labels they have.
- **Controls**, about 50 in a part, whose answers follow from people's labels: contested and other parts from
  PASCAL-Part, frames on nothing, a bird's box moved or halved, neighbours, boxes on background, and photos with
  one bird unmarked. A tenth of all items is asked twice.
- Two judges work apart. A third decides where they differ; if all three differ, the answer is `unsure`.
  `sheets.py collect` reports how often they agree with each other, with the controls and with themselves.

What the answers do: a likeness is counted apart, for a box on a painted goose is no error that a user must fix. A
photo "without birds" that has one is left out. In a photo of Open Images with a second bird, false birds do not
count. A box that is a second bird is no double.

## Measures

Reported and labelled birds are paired one to one, at an IoU of 0.5 or more. Labels marked `skip` are neither
missed nor wrong.

- **Missed**, **false**: birds left over on either side. False birds count only where `birds_complete`.
- **Double**: a false bird at IoU 0.5 or more with a labelled bird that is already paired. **Piece**: a false
  bird that lies at least half in a labelled bird.
- **Head right**: each centre lies in the other's box. **Eye right**: the labelled centre lies in the reported
  box, or within a tenth of the head's longer side of its centre. **Beak right**: the same, within a quarter.
- **Owner right**: a right head, eye or beak was given to the reported bird that is paired with its owner.
- A pair that judges call the same bird, a piece or a group is an error if both boxes are reported.
- Parts are judged only on birds with a labelled head and `parts_complete`. PASCAL-Part labels none on 78 of
  its 974 birds, mostly small ones.
- **Contested**: a labelled part that lies at least half in the boxes of two birds.

"Points" are per hundred. Size means the square root of the box's share of the photo.

## Rules

A variant is beaker with `variants.patch`, which reads changed rules from the environment and can keep the
network's answers, so that a variant costs minutes. The network is the same for all. With no rule changed it
must say the same as the program without the patch; `score.py same` compares them. On dev they differ in at most 7
of 2,925 photos, and a processor and a graphics card in at most 3 of 200: rounding. The numbers for the program as
it is come from the program without the patch. `--small-birds` and `--crop=all` (now `--close-ups`) switch tiles
and close-ups on. All rules are judged in one opening, by the output of `beaker detect --json`. Differences are
paired by photo.

```sh
git archive 12114b3 | tar x -C SRC && patch -d SRC -p1 < models/detector/evaluation/variants.patch    # then build SRC
uv run models/detector/evaluation/score.py run --data DIR --part dev --program BUILT --answers DIR/answers all
uv run models/detector/evaluation/sheets.py make --data DIR --part dev
uv run models/detector/evaluation/sheets.py collect --data DIR --part dev FIRST.csv SECOND.csv THIRD.csv
uv run models/detector/evaluation/score.py show --data DIR --part dev all --subgroups each --csv FILE
```

| Rule | Plain alternative | Judged by | Fails if | If it fails |
|---|---|---|---|---|
| **Bird threshold** of the model file, 0.46 | 0.5 | missed and false birds; photos without birds that get one | more than 1 in 20 birds of size 10% or more is missed, or 1 in 20 photos without birds gets one: the user must then check every photo. Or F1 is no better than at 0.5, or 2 points below the best threshold for these photos | 0.5 if as good; else choose again on dev; else print doubtful birds as doubtful |
| **Part thresholds**: heads 0.42, eyes 0.36, beaks 0.42 | 0.5 | heads, eyes and beaks, right and wrong | more than 1 in 20 reported heads is wrong, because sharpness is judged there; or F1 as above | the same; a doubtful head is not reported, and the body is judged |
| **One look, birds and heads: IoU 0.7** | 0.5 | neighbours kept that 0.5 loses; doubles that 0.7 adds | it adds more doubles than it keeps neighbours, or more than 1 in 100 birds is double | 0.5 |
| **Eyes and beaks: IoU 0.1** | 0.5 | birds with one visible eye that get two; birds with two that lose one | it loses more second eyes than it removes doubles | 0.5 |
| **Between looks: IoU 0.5; cut boxes give way to whole ones**, and to surer cut ones from another tile | IoU 0.5 alone | doubles and pieces of birds of size 20% or more, with `--small-birds` | more than 1 in 100 such birds has a double or piece, or the rule for cut boxes removes no more pieces than it loses birds | drop the rule for cut boxes; else ignore every box cut by a tile's edge |
| **Tiles**, at most 3 | none | missed birds below size 5%; false birds | fewer than 10 points more are found: a photo takes 7 to 10 looks instead of one. Or there is more than one more false bird in 10 photos | 2 tiles if as good; else drop `--small-birds` |
| **Tiles overlap by 20%** | 0 | missed birds, and pieces | no fewer missed or in pieces than at 0 | 0, which saves looks |
| **Close-up** of birds that gain 1.3 times | none | right eyes gained and lost, where a close-up is made | fewer than 5 points more birds get a right eye, or more than 1 in 100 loses a right head | only for birds with enough pixels, if dev shows such a limit; else none |
| **Owner of a head**: best total score, by share inside and direction | the nearest bird; the same without direction; one after the other, best first | contested heads with the right owner | more than 1 in 20 has the wrong owner, or it is less than 3 points better than the nearest | the simplest of the alternatives that is as good; if all are over 1 in 20, a contested head is not reported |
| **Owner of eyes and beaks**: by the head | the nearest head | contested eyes and beaks with the right owner | the same | the same |
| **A head found by two close-ups** stays with the surer bird | both keep it | heads reported twice, and right heads lost | it loses more right heads than it removes copies | both keep it |

One candidate for a new rule, from the reviews ([README](../../../evaluation/README.md)):

| Rule | Plain alternative | Judged by | Adopted if |
|---|---|---|---|
| **A head that no bird has** makes a bird of half the threshold (0.23) count, if at least half the head is in it | the threshold alone | missed and false birds, doubles and pieces; photos without birds that get one | F1 of birds is better, and it adds no more false birds than it finds birds |

"Better" means that the 95% interval of the difference also excludes 0. If the interval holds both 0 and the
bar, the result is "undecided", which is not a pass: the rule goes to the next part unchanged, and the parts
are pooled. A rule also fails where a subgroup of 100 birds or more is worse with a 99% interval that
excludes 0. It is then repaired for that subgroup on dev, or switched off there.

**Dev, before the first opening.** Each rule off, each constant halved and doubled: thresholds; IoU 0.35 and
off in one look, 0.25 and off between looks, 0.05 and 0.2 for parts; share of a cut box that is covered 0.25
and off; how near a tile's edge a box counts as cut, 0.5% and 2%; tiles 2 and 6; overlap 0.1 and 0.4; margin 0.125
and 0.5; gain 1 and 2.6; agreement 0.25 and off; birds that get a close-up 4 and 16; share of a part that must lie
in its bird 0.25 and 0.75; an unseen head's trust 0.25 and 1; the weight of the direction 0.5 and 2. A constant
without a measurable effect goes. `variants.txt` lists them all.

## Frozen before the first opening

Written on 26 December 2026, with dev evaluated (2,925 photos, 2,647 labelled birds) and every sealed part shut.
`base` in `variants.txt` is beaker 0.7, `new` the repaired rules, which are now those of the program. The first
part is opened with one command, which compares `new` with `base`, and both with each of their alternatives:

```sh
uv run models/detector/evaluation/score.py show --data DIR --part test1 all --subgroups each --csv FILE --open
```

Dev numbers are changes in points with 95% intervals. "Better" and "worse" ask for an interval without 0, and
"at most" for an interval below the bar; an interval that holds the bar is "undecided". Only the measures named
here decide.

| Rule now | Compared with | On dev | Passes if |
|---|---|---|---|
| **All repaired rules** | those of 0.7 | F1 of birds +0.8 [0.2, 1.5], of beaks +3.4 [2.3, 4.5]; heads and eyes the same | F1 of beaks is better; F1 of birds, heads and eyes is not worse, in any look |
| **Bird threshold 0.5** | 0.46 | F1 +0.8 [0.2, 1.5]. 4.2% [3.1, 5.2] of birds of size 10% or more are missed, and 20.8% [17.5, 24.0] of photos without birds get one: no threshold keeps both below 5%. In Doñana's photos F1 is 1.9 points lower [99%: 0.5, 4.8], unless tiles are searched | not worse than 0.46 in F1. The two bars of 5% stay, and it will fail the second |
| **"Doubtful"**: confidence below 0.7 | | in photos with birds, 2.2% [1.4, 3.1] of the sure birds are wrong and 35% [24, 46] of the doubtful | at most 5% of the sure are wrong, and more than 20% of the doubtful |
| **Heads 0.42, eyes 0.36** | 0.5 | 1.2% [0.6, 2.0] of heads are wrong; right eyes for 3.4 points [2.2, 4.8] more birds than at 0.5 | at most 5% of heads are wrong; more birds get a right eye than at 0.5 |
| **Beaks 0.25** | 0.42 | F1 +3.4 [2.3, 4.5]; 3.4% [1.9, 5.1] are wrong | F1 is better, and at most 5% are wrong |
| **One bird or head: IoU 0.5** in all looks | 0.7 in one look | 0.7 finds no bird more and reports 2 of 1,463 twice | 0.7 finds no more birds than it reports twice |
| **One eye or beak: IoU 0.1** | 0.5 | with tiles, 0.5 gives a second eye to 1.9 points [1.0, 2.9] more of the birds with one | 0.5 gives more of them a second eye |
| **Boxes cut by a tile's edge do not count** | they count as whole; they give way to whole ones, as in 0.7 | as whole, F1 of birds is 5.4 [3.9, 7.0] lower; giving way, the same, and F1 of eyes 0.7 [0.3, 1.2] lower | F1 of birds is better than as whole, and that of birds and eyes not worse than giving way |
| **A bird is reported once** | | of birds of size 20% or more, 0.6% [0.3, 1.0] are reported twice, with tiles 1.0% [0.5, 1.5] | at most 1% |
| **3 tiles** | none; 2 | 19 points [11, 27] more of the birds below size 5% are found, and 9 [3, 15] more than with 2. On photos that get tiles, 12 more false birds [6, 20] per 100 photos; 1 [0, 2] without the doubtful | at least 10 points more are found than without; at most 10 more false birds per 100 such photos |
| **Tiles overlap by 20%** | 0 | F1 of birds +0.6 [0.0, 1.1] | F1 of birds is better |
| **Close-ups** with a margin of 1/8 | none | where one is made, 5.4 points [3.1, 8.0] more birds get a right eye; 6 of 559 lose their right head, and 9 gain one | at least 5 points more get a right eye, and right heads are not fewer |
| **A close-up without a head** leaves the bird its parts | it takes them away | 5 of 947 birds keep their right head | not fewer right heads |
| **Owner of a head**, best fit first | the nearest bird; without direction; best total score, as in 0.7 | right in 59% [49, 69] of 96 contested heads, against 45% and 53%; best total score: the same. Wrong in 12% [5, 21] of those found | better than the nearest, and not worse than the other two. More than 5% wrong counts as failed |
| **Owner of eyes and beaks**, by the head | the nearest head | the same; nearest for heads too: 14 points [6, 25] fewer right | not worse than the nearest |
| **A head found by two close-ups** stays with the surer bird | both keep it | 13 heads fewer are reported twice, and no right one is lost | fewer are reported twice, and no more right heads are lost than that |

What went, for want of a measurable effect: an IoU of its own for one look; the share of a cut box that is covered;
the best total assignment, which differed in 1 photo of 2,925; the share of a part that must lie in its bird; the
overlap that a bird in a close-up must have with itself. What did not come: the candidate rule. A head that no
bird has found 7 birds more and 22 false ones.

Added to the measures, before the opening: sure and doubtful birds; birds of size 20% or more that are found and
reported again, because half of the "pieces" on dev were a second bird or a loose label; birds that get their right
head; photos that get tiles; photos with birds; how many birds or parts each rule gains and loses. In IBERBIRDS false
birds no longer count: some development photos show flocks of which one bird is boxed.

The numbers come from beaker 0.7 with `variants.patch` and the rules `new`, because it can reuse the network's
answers. The program itself must say the same on 200 development photos; if not, its own answers are the ones to judge.

**Labels.** Two judges answered the sheets of dev and of the first part. On dev they agreed on 94 to 97% of the items
(kappa 0.83 to 0.98), gave the same answer to all repeats, and were each right on 51 of 57 controls. Both failed on the same
ones, and both are the same model, so their agreement shows that the answers can be repeated, and the controls that
they are right. The third judge, who decides where they differ, is again this model, and evaluated dev. It answers the
sheets of the first part before it sees the other answers, the key, or any result.

After the opening the program changes only like this: a rule that failed gets the simpler alternative measured in the
same opening, or its claim leaves the documentation.

## Subgroups and the intervals to expect

Subgroups: source; size below 5, 5 to 10, 10 to 20, 20 to 40 and over 40%; the bird's longer side in real
pixels, below 200, 400 and above; one, 2 to 4, and more birds; light below 60; no colour (`grey`, mostly
infrared). For close-ups the pixels matter most: a bird with fewer pixels than the network's input is only
enlarged.

Half-widths of 95% intervals, in points, from the photos and groups of the sealed parts. The outcomes are
simulated with the rates given, correlated by 0.1 within a group.

| Question | Assumed | Birds or photos per part | One part | All three |
|---|---|---|---|---|
| birds of size 10% or more that are missed: PASCAL, Open Images | 10% | 559, 522, 567 | 2.7 | 1.5 |
| the same, Doñana | 10% | 56, 60, 59 | 8.6 | 5.6 |
| two bird thresholds | 3 gained, 1 lost | 915, 911, 840 | 1.9 | 1.1 |
| photos without birds that get one | 5% | 285, 293, 301 | 2.5 | 1.4 |
| one bird reported twice | 1% | 532, 521, 526 | 0.8 | 0.5 |
| heads that are wrong: Birdsnap, PASCAL-Part | 5% | 474, 459, 486 | 2.0 | 1.2 |
| tiles, birds below size 5% | 20 gained, 2 lost | 138, 175, 76 | 13 | 8.5 |
| tiles, size 5 to 10% | 5 gained, 2 lost | 100, 84, 75 | 6.2 | 3.9 |
| pieces of birds of size 20% or more | 1% | 210, 215, 202 | 1.2 | 0.8 |
| eyes, with or without a close-up | 8 gained, 2 lost | 181, 149, 186 | 4.9 | 2.6 |
| owners of contested heads, against the nearest bird: PASCAL-Part | 10 gained, 3 lost | 10, 10, 18 | 15 | 11 |
| the same with Commons, if 48 of its photos in a part have such heads | 10 gained, 3 lost | about 76 | 7.7 | |

One part can therefore settle the thresholds, doubles, pieces and part errors. For tiles and close-ups it can
only show an effect well above the bar; a smaller one needs the parts pooled. The owner rule cannot be judged
before Commons is labelled, and then only a large difference shows.

## What this cannot show

- **Neighbours that overlap by more than an IoU of 0.5**, the birds that 0.7 is meant to save. The sealed
  parts hold 10 labelled pairs, 2 of them above 0.7. Open Images' flocks, which beaker was trained on, have
  310 pairs among 57,280 birds. The test can show whether 0.7 adds doubles, not whether it saves birds. That
  takes photos chosen for overlapping birds, labelled by people. Without them the protocol asks for 0.5.
- **Small birds in ordinary large photos.** Those below size 5% are nearly all Doñana's: one park, seen by
  camera traps. Until Commons is labelled, the result for tiles holds only there. Drone photos (SOD4SB) have
  birds of 16 pixels in 3,840, and Google Drive refused the download: too many users.
- **Phones and long lenses.** Only Birdsnap's photos still name their camera; four are from phones.
- **Night**: 79 photos without colour from Doñana in the sealed parts together.
- **Two visible eyes**: 13, 11 and 16 birds in Birdsnap.
- **That no photo was used in training.** RF-DETR began with weights from COCO and Objects365.
  COCO is not used here; Objects365 lists no photographers and was not compared. Crops of a training photo are
  not recognised as copies either.
- **Which photographer** took a photo of VOC 2012 or Birdsnap. A few may be in two parts.

Better data exists behind forms or accounts: NABirds (parts, single birds), Animal Kingdom, and CHIRP (1,176
birds in 879 frames with 13 points each), whose server refuses scripts. CHIRP would help the owner rule most:
a person can download it.

## Changes made before the first opening

On 26 December 2026, with every sealed part shut. Programs had looked at the first part to draw its sheets; nobody
had seen its photos, answers or results.

- The detector is named: v2, released since. Its file has a threshold for each class.
- A cut box now also gives way to a surer cut box from another tile, which beaker learnt after the plan was written.
- Judges choose between numbered boxes instead of drawing birds and parts on Commons, and say which boxes are
  wrong and how many birds have none. New are the pairs of boxes, because only they tell a double from a second
  bird where not all birds are labelled.
- Contested parts are also taken from the other sources, not from Commons alone.
- Variants are switches of one patch instead of dozens of builds.
- Three constants were missing: how near the edge a box counts as cut, the number of close-ups, and the share of a
  part that must lie in its bird.
- One candidate rule was added.
- After dev: the section "Frozen" with all it lists.
