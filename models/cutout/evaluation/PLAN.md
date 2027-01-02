# Cutout: plan

Does each rule in `beaker/src/cutout.rs` and `commands/cutout.rs` beat its plain alternative on real photos,
and is BiRefNet_lite at 768 pixels the right model beyond the 200 CUB photos that chose it?

Written before beaker saw any of these photos, and corrected after its first run on dev, before a sealed
part was opened: see "Corrected before the first opening". Dev then changed the rules; the last section says
what sealed-1 compares. Changes after the first opening go in `OPENED.md`.

## Photos

`fetch.py` gets them; `files.parquet` lists them with checksums, labels and split.

| Source | Dev | Each sealed part | Outlines | Good for | Bias |
|---|---|---|---|---|---|
| COCONut-B on COCO's unlabeled photos | 739 | 728-739 | models, corrected and checked by people | several, small and overlapping birds; whatever people photograph | 640 pixels; outlines a few pixels off; not every "bird" is one |
| Open Images V7 | 1,446 | 309-327 | people | one bird, flight, water, branches, small and large | one outlined bird per photo; none under about 40 by 80 pixels |
| PASCAL VOC 2012, SBD, and 20 redrawn | 201 | 198-199 | people | a second source of ordinary photos | 500 pixels; outlines a few pixels off |
| COD10K | 145 | 144-145 | people, with care | hidden birds, twigs in front, fine edges | chosen to be hard |
| OVIS, 4 frames of each of 79 videos | 84 | 76-80 | people | birds in front of birds, large pictures | poultry and parrots; few scenes |
| EntitySeg and BIG | 22 | 20-21 | people, with care | tiny birds in photos of up to 6,000 pixels; fine edges | few; mostly landscapes |
| No bird: COCO, Open Images | 1,278 | 1,133-1,136 | people, or checked by them | "no bird here" | mostly people, rooms and streets, not empty branches |
| iNaturalist, birds of the night after dusk | 100 | 98 | **none**, not used | night | owls and nightjars; a third by day |
| iNaturalist's phone app | 150 | 149-150 | **none**, not used | phones | birds near people; camera not recorded |

A photographer, video or series is in one part only, as far as it can be known: Open Images and iNaturalist
name the photographer, COCO only the Flickr number (photos closer than 2,000 count as a series), VOC and
COD10K nothing. Photographers and series that beaker's detector (version 2) was trained or tested on are in
dev, and copies of its photos are left out. BiRefNet was trained on DUTS, HRSOD and UHRSD, of which no copy
was found here; its sets DIS5K, HRS10K and people were not compared. ISNet's "general use" training photos
are not published, so a comparison may favour ISNet.

What a look at dev photos showed:

- COCONut: in 19 of 90 photos the largest "bird" is a toy, statue, sign or kite, or no bird.
- COCO without objects: 1 of 40 shows a flock. Without birds: 0 of 40.
- iNaturalist: 7 of 24 "night" photos were taken by day; 2 of 24 phone photos show a feather.
- COD10K: birds that touch share one label.
- VOC: in 167 photos that two teams outlined, their outlines differ enough in 13 to call one of them
  "spoiled" as defined below. A share near 8% cannot be told from the labels' own error.

## Labels still to make, before a part is opened

**Is it a bird, and is the outline right?** Two judges, apart, look at sheets (`sheets.py`) and follow
`INSTRUCTIONS.md`, which says nothing about beaker. In dev and in the part to be opened they see:

- all photos of COCONut and EntitySeg, with their outlines;
- 240 of those without birds: all from Open Images, where dev showed some birds, and a random sample of
  COCO's;
- 60 controls whose answers are known (`controls.csv`): good outlines, and moved, cut, misplaced and
  forgotten ones, birds without outlines, photos without birds, toys and pictures. All are photos of dev;
- a tenth of the photos twice, at least five sheets apart.

A photo is left out if one judge rejects it (not a bird, a wrong outline, a bird without one, or a bird
where there should be none), or if both are unsure. `sheets.py grade` reports the controls, the repeats and
the judges' agreement, which is the ceiling. If one in five of COCONut goes, about 1,330 photos with birds
remain in each part. `score.py` does not open a sealed part before this is done.

Afterwards two judges look, without beaker's answer, at the other photos without birds in which the
unchanged program or a variant shows something. Only those without a bird count as false detections.

## Measures

The photo and the label are compared at full size, by `score.py`. Ignored: a band on both sides of each
outline, 2% of the bird's longer side wide and at least 2 pixels; open borders and birds with only a box
(labels 254 and 255). In photos where some bird has no outline (`complete` is false), stray pixels and haze
are not counted.

- **Spoiled**, the main number, by photo: more than 10% of the birds' area has an opacity below 0.5; or the
  area beyond the birds with 0.5 or more is over 10% of theirs; or a bird at least a third as long as the
  largest is mostly (over half) missing. Such a cutout must be done again by hand. Birds under 32 pixels are
  only found or missing, and what is within half their length of them is ignored: their outlines are too
  coarse. Dev also reports 5% and 20%.
- **Hazy**: over 1% of the background has an opacity from 0.02 to 0.5, which shows on a plain colour.
- **Edge error**: mean difference in opacity within 2 pixels of the outline. **Colour error**: mean
  difference in RGB times opacity, 0 to 255, over pixels with an opacity from 0.02 to 0.98.
- **Trimmed too tight**: `--trim` cuts off more than 1% of the bird's area that the cutout shows. **Too
  long**: `bounds` are longer than the birds by over a fifth. Both only where the cutout is not spoiled.
- Seconds per photo with 1, 2 to 4, and 5 or more detected birds, from the first result to the last of 100
  photos, with nothing else running.

Edge and colour need a truth that no set of birds has. It is made: photos with fine outlines (COD10K,
EntitySeg, BIG; birds of 200 pixels or more; 116-122 per sealed part, 125 in dev) are shrunk to a quarter in
linear light. A small pixel's opacity is the share of bird in its 16 pixels. An opacity between those for
the outline moved in and out by one large pixel is no error. A small pixel's colour is the mean of what lies
a large pixel or more inside the outline. For the colour alone, beaker gets the true opacity through
`--any-subject --model-path` with a model file that returns it.

## Rules

The variants are one build of the same commit with `variants.patch`, which is never merged; `BEAKER_TRY`
then changes one rule, such as `margin=0`. With nothing changed it gives the same masks as the program. The
commit is the head of the branch to be merged. All rules are judged in one opening. Differences are paired
by photo. "Points" are photos in a hundred: a rule that rescues fewer than one is not worth its code.

| Rule | Plain alternative | Judged by | Fails unless | If it fails |
|---|---|---|---|---|
| 25% margin round each bird | no margin (`margin=0`); the whole photo (`--any-subject`) | spoiled | 1 point better than each | the better alternative |
| One look per bird | one look round all birds (`look=once`) | spoiled, 2 or more birds | 3 points better, as each bird costs a run of the model | one look |
| Joined by maximum | the mean where views overlap (`join=mean`) | spoiled, another bird within the margin | not worse | the mean |
| Pieces mostly outside the region are dropped | nothing dropped (`outside=1`) | spoiled, all photos | it rescues two photos for each that it spoils | keep all; else drop only what lies in another bird's box (`strangers=boxes`) |
| Levels (p - 0.05) / 0.9 | none (`low=0,high=1`) | hazy; edge error; spoiled | 5 points fewer hazy, edge error at most a tenth higher, no more spoiled | none; else cut only the low end (`high=1`) |
| Nothing is shown of a view, or a photo, with a peak below 0.5 | always show (`peak=0`) | refusals of detected birds; false detections stopped | it refuses at most 1 in 200 photos that would not be spoiled, and stops a quarter of the false detections | always show |
| Colour estimate along soft edges | the photo's colours (`color=photo`); the colour of the nearest pixel with an opacity over 0.95 (`color=nearest`) | colour error | a quarter lower than the photo's, lower than the nearest pixel's, and higher than the photo's in under a quarter of the photos | the better alternative |
| `bounds` and `--trim` start at an opacity of 10% | 50% (`visible=128`) | trimmed too tight, or too long | at most 1 in 200 too tight, and fewer faults than at 50% | 50% |
| BiRefNet_lite at 768 | ISNet, same rules | spoiled | 1 point better | ISNet |
| *Candidate:* input of 1,024 (`export_birefnet.py --size 1024`) | 768 | spoiled; seconds | 1 point better in at most twice the time | keep 768 |
| *Candidate:* warn when a detected box holds little opacity; the limit is chosen on dev | no warning | detected birds that are missing | it finds half of them and warns in at most 1 in 100 good photos | no warning |

"Better" means that the 95% interval of the difference also excludes 0. An interval that holds both 0 and
the bar is "undecided", which is not a pass: the rule goes to the next part unchanged, and the parts are
pooled. Fewer than 30 false detections in a part decide nothing about stopping them; then refusals alone
count.

The levels variant still finds pieces at 0.05, so that it changes one rule only. `collage` uses the 10% as
well; its own rules are not tested here.

If all photos agree, drawing them again says nothing: the interval is then the exact one for as many groups.
Two runs on a GPU are not quite the same. A detected box moves by a hundredth of a pixel, now and then the
view by a whole one, and the mask with it: 40 of 2,562 masks of dev differed (`same.py`), and no verdict
did.

A rule also fails where a subgroup of 100 photos or more is worse with a 99% interval that excludes 0. It is
then repaired for that subgroup on dev, or switched off there.

Whatever the comparisons say, the README's limits name the share of spoiled photos if it is above one in ten
overall or one in four in a subgroup. Two judges look at spoiled photos afterwards, and the share that is
the label's fault is reported beside it. Birds that the detector missed are counted, and also shown apart:
they belong to `models/detector/evaluation/`.

**Dev, before the first opening.** Each constant off, halved and doubled: margin 0, 12.5, 50%; levels 0,
0.025, 0.1; peak 0, 0.25, 0.75; share of a piece outside the region 25, 50, 75%; `BLOCK`, `REACH` and
`NEAR`, and without the second estimate (`color=wide`); `VISIBLE` 5, 20%. A constant without a measurable
effect goes. The 5% that `--trim` leaves round the bird is taste: there is no truth to test it with.

## Subgroups and the intervals to expect

Intervals come from drawing whole groups (`group`) again. With 1,487-1,498 photos with birds in a part,
reduced to about 1,330 by the label check, 15% spoiled gives ±1.9 points, and a difference between two
variants that disagree on 10% of photos ±1.7.

| Subgroup | Column | Photos per sealed part | Same difference, ± points |
|---|---|---|---|
| Largest bird under 10% of the photo's long side | `largest` | 274-288 | 4 |
| 10 to 30% |  | 387-435 | 3 |
| 30 to 60% |  | 429-464 | 3 |
| 60% or more |  | 348-360 | 3 |
| 2 birds or more | `birds` | 413-414 | 3 |
| 5 birds or more |  | 149-174 | 5 |
| Another bird within the 25% margin | `neighbour` | 274-280 | 4 |
| Something in front of a bird | `occluded` | 155-163 | 5 |
| Hidden (COD10K) | `source` | 144-145 | 5 |
| Among plants | `branches` | 240-252 | 4 |
| On water | `water` | 150-170 | 5 |
| In flight | `flight` | 74-98 | 7 |
| Spread wings, long legs | `solidity` | 284-324 | 4 |

Before the label check; `flight`, `water` and `branches` are known for Open Images and COCONut only, and
come from captions, tags and what surrounds the bird, not from a look at each photo. Spread wings are
`solidity` below 0.6, which long legs share.

## What this cannot show

- **Night and phones.** No set with outlines was found, and nobody has drawn them, so the 394 night and 599
  phone photos are not used and nothing is claimed. With two outlines for each, drawn apart, a part would
  give ±6 and ±5 points for the same difference. "Phone" means posted with iNaturalist's phone app: the
  photos carry no camera data. Better: SA-FARI (night cameras) and SACo-Silver (iNaturalist) have people's
  outlines, but Hugging Face asks for an account and approval.
- **Dark photos**: 14-19 per part have a mean brightness below 0.2.
- **True feather edges.** No set with an opacity or a true colour for birds was found. Shrunk photos have
  neither blur from focus or motion nor translucent feathers, and 116-122 photos per part are far from
  1,000. It would take birds photographed before two or more known backgrounds.
- **"Nothing stands out" with `--any-subject`.** COCO photos without objects still show signs and food, so
  they serve only as photos without birds.
- **Which photographer** took a photo from VOC or COD10K, so a few may span two parts.

## Corrected before the first opening

Beaker has run on dev only, and no bar was moved.

- **Night and phones** were to get outlines. They did not, and are now a limit.
- **Labels.** All photos without birds were to be checked. That is over a thousand per part, so a sample is,
  and afterwards every one in which beaker shows something. Controls, repeats and the rule for `unsure` are
  new.
- **Edge and colour.** Pixels whose truth changes when the outline moves by a pixel were not to be counted.
  That is every pixel along an outline.
- **Trimming** was judged by whether a bird reaches beyond the trimmed picture. On dev this found feet and
  tails that the mask lacks, which no threshold brings back.
- **Said more exactly**: the band lies on both sides; "mostly missing" is over half; haze needs complete
  outlines.
- The detector is now version 2, trained on the same photos as the one this plan was written for.

## After dev: what the first opening compares

Dev judged every rule and constant above (`RESULTS.md`). The program changed, and these comparisons, fixed
before sealed-1 is opened, take the place of the table under "Rules". `after` is the changed program;
`variants.txt` lists the others, each with one rule changed.

What changed: a new rule leaves out all that lies outside a bird's detected box, in place of the rule about
stray pieces; the levels and the threshold on the peak are gone; `bounds` start at an opacity of 50%. No
limit for a warning met its bar, and an input of 1,024 pixels was not better than 768: both are dropped, and
not tested further.

Colours got a second kind of truth, as shrunk photos have only the hardest edges, one pixel wide. The soft
edge of beaker's masks is 2 to 3 pixels wide on most photos of dev, and 11 in the median of the 7 whose birds
are so large that three or more photo pixels go into one that the model sees. So the birds with fine outlines
are also put before another photo, in linear light, with edges 4, 8 and 16 pixels wide. The edge lies inside
the outline, where the photo itself is the bird's true colour.

| Question | Compared with | Passes if |
|---|---|---|
| The program as a whole | the one before, `base` | fewer photos are spoiled |
| Only what is in the box | nothing left out, `after-unclipped`; the old rule, `after-pieces` | 1 point fewer are spoiled than with each |
| 25% margin, now only for the model to see | `after-margin-0`; the whole photo, `after-whole` | 1 point fewer than with each |
| One look per bird | `after-once` | 3 points fewer of the photos with 2 birds or more |
| Joined by maximum | `after-join-mean` | not more photos where another bird is within the margin |
| No levels | `after-levels` | the levels do not pass their old bar: 5 points fewer hazy |
| No threshold on the peak | `after-peak` | the threshold does not pass its old bar: a quarter of the false detections stopped |
| `bounds` at 50% | 10%, `after-visible` | at most 1 in 200 trimmed too tight, and not more faults |
| BiRefNet_lite | ISNet, `after-isnet` | 1 point fewer |
| Colour estimate | the photo's colours; the nearest solid pixel's | the error is lower than with both on each kind of edge, and a quarter lower than the photo's on edges of 4, 8 and 16 pixels |

- **Fewer** or **lower**: the 95% interval of the difference excludes 0, and the difference itself reaches the
  bar. **Not more**: the interval does not lie wholly on the wrong side of 0.
- **Failed**: the interval excludes the bar, or lies on the wrong side of 0. **Undecided**: all else.
- **Weaker than before**: on shrunk photos the colour estimate had to be a quarter better than the photo's
  colours. On dev it was 14% better, so that it failed there; it was also better than both alternatives. This
  is reported as a failure, whatever sealed-1 says.
- The mean is a poor rival now: what one view leaves out counts as empty in it.
- Subgroups as before: 100 photos or more, 99% intervals.
- The README's limits take their shares from sealed-1.
- Afterwards one judge, not two, looks at the photos without birds in which beaker detects one, among as many
  others (`sheets.py make-empty`), and at 60 spoiled photos by chance, for faults of the label.

If a rule fails, the better of its alternatives measured in this opening takes its place, or its claim leaves
the documentation. Nothing else changes afterwards.

The one opening, after all runs are there:

    score.py report sealed-1 after base after-unclipped after-pieces after-margin-0 after-whole after-once \
        after-join-mean after-levels after-peak after-visible after-isnet \
        after-colour-photo after-colour-nearest after-colour-wide --open "QUESTION"

Photos in which a judge finds the outline wrong are left out, as on dev.
