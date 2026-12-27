# Detector: results

26 December 2026. [PLAN.md](PLAN.md) says what was asked and what counts as passing, [OPENED.md](OPENED.md) when a sealed
part was opened. Development: 2,925 photos with 2,647 labelled birds. Test: the first sealed part, 1,462 photos with
1,401. The other two stay shut.

- **The rules are simpler and no worse.** Beaks are found more often, eyes are doubled less often, and `detector.rs`
  lost a tenth of its code.
- **The detector still sees birds where none are.** Of the photos without birds that had fooled another program, 1 in 5
  gets one. No threshold cures this without losing real birds, so beaker now calls birds below 0.7 "doubtful".
- **`--small-birds` is a trade**, not a gain for all: it finds more of the tiny birds, and more that are none. In photos by
  camera traps without a bird it sees one in 18%, against 4% without it.
- On the sealed part 7 of 16 rules passed, 1 failed, and 8 are undecided: the interval holds the bar.

## What changed

"Before" are the rules of beaker 0.7. Changes are in points, with 95% intervals.

| | Dev before | after | change | Test before | after | change |
|---|---|---|---|---|---|---|
| F1 of birds | 80.9 | 81.7 | +0.8 [0.2, 1.5] | 84.7 | 85.0 | +0.3 [−0.3, 1.2] |
| – with `--small-birds` | 82.0 | 83.2 | +1.2 [0.6, 1.8] | 84.0 | 85.1 | +1.1 [0.2, 2.2] |
| F1 of heads | 96.4 | 96.5 | the same | 95.7 | 95.8 | +0.1 [0.0, 0.4] |
| F1 of eyes, with `--small-birds` | 92.2 | 93.0 | +0.8 [0.3, 1.3] | 91.8 | 93.0 | +1.2 [0.5, 1.9] |
| F1 of beaks | 90.2 | 93.6 | +3.4 [2.3, 4.5] | 90.1 | 92.8 | +2.6 [1.0, 4.3] |
| false birds in 100 photos | 25.5 | 22.1 | −3.3 [−5.3, −1.9] | 18.3 | 16.1 | −2.3 [−4.1, −0.9] |
| birds missed, % | 10.6 | 11.3 | +0.7 [0.4, 1.0] | 10.6 | 11.3 | +0.7 [0.3, 1.2] |
| beaks missed, % | 16.3 | 9.3 | −7.1 [−8.8, −5.4] | 17.2 | 10.3 | −6.9 [−9.4, −4.4] |
| reported beaks that are wrong, % | 2.1 | 3.4 | +1.3 [0.3, 2.3] | 1.1 | 3.9 | +2.8 [1.3, 4.6] |

Not all is gain.

- The rules miss 7 in 1,000 birds more: 28 in both parts, 12 of them below size 5%. In Doñana's photos F1 fell by 1.9 points
  on dev without `--small-birds` [99%: 0.5, 4.8]. By the plan that is a failure for a subgroup. The test part does not
  confirm it: +0.1 [−1.6, 3.5].
- F1 of birds gains only because fewer of the photos without birds get one, and their share is our choice. In photos with
  birds it changes by 0.0 [−0.4, 0.6] on dev and +0.2 [−0.5, 1.1] on the test part; with `--small-birds` by +0.4 [0.0, 1.0]
  and +1.0 [0.1, 2.2].
- Real neighbours are lost: of 40 pairs of boxes that the judges called two birds, `--small-birds` reported both in 39, and
  now in 34 of the test part.
- With close-ups, contested heads went to the right bird 8 points more often on dev [2, 15], but 6 points less often on the
  test part [1, 12]: 10 won and 2 lost, then none won and 5 lost.

Gone from the program: a second overlap for boxes from one look, the rule by which boxes cut by a tile's edge gave
way to whole ones, the best total assignment of parts to birds, and the share of a part that must lie in its bird.
Each had no measurable effect, or a simpler rule did at least as well.

## Rule by rule

"Passed" and "failed" as frozen in the plan; "undecided" if the interval holds the bar. Test numbers unless they say dev.

| Rule | Against | Dev | Test | Verdict | Done |
|---|---|---|---|---|---|
| All repaired rules | those of 0.7 | see above | F1 of beaks better in every look; of birds, heads and eyes surely worse in none | passed | adopted |
| Birds from 0.5 | 0.46 | F1 +0.8 [0.2, 1.5]. Missed of size 10% or more: 4.2% [3.1, 5.2] of 1,978. Photos without birds that get one: 20.8% [17.5, 24.0] of 597 | +0.4 [−0.2, 1.2]. 3.2% [2.2, 4.2] of 1,049. 20.6% [15.9, 25.5] of 281, bar 5% | **failed** | 0.5 kept: better on dev, as good here. Doubtful birds are named, the limit is in the README |
| "Doubtful" below 0.7 | | in photos with birds, 2.2% [1.4, 3.1] of 1,490 sure birds are wrong and 35% [24, 46] of 205 doubtful ones | 2.2% [0.9, 4.1] of 802, bar 5%; 29% [16, 42] of 110, bar 20% | undecided | kept. The first half passed |
| Heads from 0.42, eyes from 0.36 | 0.5 | 1.2% [0.6, 2.0] of 904 heads wrong; at 0.5, 3.4 points [2.2, 4.8] fewer birds get a right eye | 2.8% [1.1, 5.2] of 460, bar 5%; 4.1 points [2.2, 6.2] fewer | undecided | kept |
| Beaks from 0.25 | 0.42 | F1 +3.4 [2.3, 4.5]; 3.4% [1.9, 5.1] of 822 wrong | +2.6 [1.0, 4.3]; 3.9% [2.0, 6.2] of 407, bar 5%. In VOC 2012 7.0% [2.3, 12.1] of 128, against 2.0% at 0.42, though F1 is 6.3 [2.1, 10.7] higher | undecided | kept. F1 passed |
| Birds and heads are one above IoU 0.5 | 0.7 | 0.7 finds no bird more and reports 2 of 1,463 twice | 0.7 finds 1 bird more of 1,401 [0, 3] and reports none twice | undecided: by the count it fails, by one bird | kept: one rule less |
| Eyes and beaks are one above IoU 0.1 | 0.5 | with tiles, 0.5 gives 1.9 points [1.0, 2.9] more of 746 birds with one eye a second | 2.1 [0.8, 3.8] of 376 | passed | kept |
| Boxes cut by a tile's edge do not count | they count; they give way to whole ones | F1 of birds −5.4 [−7.0, −3.9]; F1 of eyes −0.7 [−1.2, −0.3] | −7.9 [−9.9, −6.0]; −1.2 [−1.9, −0.5] | passed | adopted: simpler and better |
| A bird is reported once (size 20% or more) | | twice: 0.6% [0.3, 1.0] of 1,463, with tiles 1.0% [0.5, 1.5] | none of 737, bar 1% | passed | |
| 3 tiles | none | birds below size 5%: 19 points [11, 27] of 305 more found; 12 more false birds [6, 20] in 100 photos that get tiles | 11 points [6, 23] of 170, bar 10; 16 more [7, 30] in 100, bar 10. Without the doubtful, 3 [0, 7] | undecided | kept; the price is in the README |
| | 2 tiles | 9 points [3, 15] more found | 2 [−2, 7] | | |
| Tiles overlap by 20% | 0 | F1 of birds +0.6 [0.0, 1.1] | +0.2 [−1.4, 1.5] | undecided | kept: without it 5 of 83 contested heads are lost, and it costs no more looks in a 3:2 or 4:3 photo |
| Close-ups with a margin of 1/8 | none | where one is made, right eyes for 5.4 points [3.1, 8.0] more of 446 birds; of 559 right heads 6 lost, 9 won | 5.5 [2.1, 9.4] of 237, bar 5; 4 lost, 4 won | undecided | kept, better than none for sure |
| A close-up without a head leaves the bird its parts | it takes them | 5 of 947 heads kept | 2 of 473 | passed | new; it repaired a loss of 11 heads |
| Owner of a head, best fit first | the nearest bird | right in 59% [49, 69] of 96 contested heads; nearest 45%. Wrong in 12% [5, 21] of 65 found | 70% [60, 79] of 83; nearest 39%. 4.9% [0, 11] of 61, bar 5% | undecided | kept: beats the nearest by 31 points [19, 44]. Dev alone would fail the bar |
| | without direction | 6 points [1, 12] fewer right | 4 [−3, 11]; with close-ups 13 [4, 23] | | direction kept |
| | best total score | the same | 2 of 83 more right [0, 6 points] | | 45 lines saved |
| Owner of eyes and beaks, by the head | the nearest head | the same | the same | passed | kept |
| A head in two close-ups stays with the surer bird | both keep it | 14 heads fewer twice, in 13 photos; no right one lost | 6 fewer, 1 lost | passed | kept |
| Candidate: a head makes a faint bird count | | 9 birds more, 23 false ones more; one in 60 photos without birds gets one more | not opened | | dropped |

**Constants**, halved, doubled or switched off on dev only.

- No effect: how near its edge a box counts as cut (0.5 to 2% of the tile), the overlap at which eyes and beaks are one
  (0.05 to 0.2), the weight of the direction (0.5 to 2), and making close-ups that enlarge less than 1.3 times, which costs
  time. 4 or 16 close-ups instead of 8 hardly differ. Birds and heads need joining only between tiles: without it F1 falls
  by 9.7 points [6.4, 13.1] there, and hardly in a single look.
- Worse: thresholds for birds of 0.23 and 0.92 (F1 −14 and −36), joining from an overlap of 0.25 (13 birds lost), 6 tiles
  (F1 −0.8 [−1.4, −0.2]), tiles that overlap by 40% (−5.7 [−8.1, −3.5]), close-ups only from a gain of 2.6 (right eyes
  −1.6 [−2.5, −0.8]), a margin of 0 (8 right heads lost, 1 won), and full trust in eyes and beaks without a head
  (4 of 70 contested ones lost). A margin of 1/4 is as good on dev, but gives 7 right eyes less and 1 more on the test part.
- Which threshold for birds is best depends on the share of photos without birds. With all photos F1 is highest at 0.7: 84.0,
  against 81.7 at 0.5 (+2.4 [−1.4, 8.0]). In photos with birds nothing is gained above 0.5: 0.54 loses 21 birds, and 0.7
  loses 138.
- Perhaps better: a threshold for heads of 0.21. It finds 1.6 points more right heads [0.8, 2.4], but F1 is not surely higher
  (+0.4 [−0.2, 1.0]). It was not in the frozen plan, so beaker keeps 0.42 until another sealed part has judged it.

**From which size on.** `--small-birds` does nothing in photos of up to 1,035 pixels. 75 of the 78 birds that it won on
dev, and all 26 on the test part, stand in Doñana's photos of 2,400 pixels; so where it pays between these sizes is not
known. Of both parts' 475 birds below size 5% it finds 60% instead of 43%. Above size 10% it finds hardly any more.
Close-ups help in photos of 500 pixels too (VOC 2012: 4.6 points more right eyes [1.7, 7.8], then 4.8 [0.8, 9.5]), so they
have no lower limit.

**Tiles where there is no bird.** The photos without birds above have at most 1,024 pixels and never get tiles, so this was
measured after the opening, at Doñana's places of dev: 240 photos of 2,400 pixels, half with another animal, half with
nothing (`empty.py`, `empty.csv`). Beaker sees a bird in 3.8% [2.0, 5.5] of them, and with `--small-birds` in 18.3%
[11.2, 28.7]: 27 false birds in 100 photos instead of 4. 3.3% [0.8, 6.7] have a sure one, against none. By eye 1 of these
44 photos does show a bird, which people had missed; the others show logs, stones, boars and badgers. No verdict rests
on this, but it speaks against `--small-birds` for sorting such photos.

## Labels

Two AI judges settled what people's labels leave open: owners of contested parts, pairs of boxes, photos without birds.

| | Dev | Test |
|---|---|---|
| Owners: judges agree, kappa | 94%, 0.83 of 160 | 99%, 0.91 of 160 |
| Pairs | 95%, 0.93 of 96 | 93%, 0.89 of 96 |
| Photos | 97%, 0.98 of 168 | 98%, 0.98 of 168 |
| Whole photos | 95% of 38 | 89% of 38 |
| Controls right, each judge | 51 of 57 | 50 of 51 |
| Same answer to a repeat | 37 of 37 | 37 of 37 |
| Items for a third judge | 16 | 15 |

`sheets.py collect` makes these numbers. The answers are fit for these questions. But all judges are the same model, and
noticed repeats: agreement shows that an answer can be repeated, and only the controls that it is right. The third judge
evaluated these rules too. For dev it had seen the other two answers, for the test part none. It had also read the first
two judges' written doubts about single sheets of the test part, without key or results. A later reviewer, the same model
again, found none of 30 random answers for dev clearly wrong, and 3 debatable.

**Corrected after the opening.** The judges found birds in 15 photos "without birds". The plan leaves such photos out, but
`score.py` had counted those birds as false. Without them F1 of birds is up to 0.2 points higher for all rules, and there are
up to 0.4 false birds fewer in 100 photos. No verdict changed.

## Limits

- **Night, phones and long lenses are not tested.** 95 photos of the test part have no colour, half of them from Doñana's
  camera traps: F1 of birds is 87 there, anywhere from 74 to 95. Two photos are known to be from phones, and the 75 known
  to be from lenses of 300 mm or more show Birdsnap's single, large birds.
- **Tiny birds are one park's.** Nearly all those below size 5% were seen by Doñana's camera traps, so `--small-birds` is
  not tested on flocks or on large photos by people.
- **Neighbours that overlap by more than 0.5** are too few: 23 crowded birds in the test part, of which the old rule would
  have saved one.
- **The photos without birds are hard ones.** The detector's own test counts 0.5% with a bird of ordinary ones, and 1.8%
  of photos of other animals ([detector](../../detector/README.md)).
- Of the 81 birds with two visible eyes in both parts, 1 in 4 gets fewer than two.
- About half the doubles and pieces that dev counts are loose labels or second birds without one.
- With a close-up a bird gets the surer of two confidences. This names more right birds sure, and more wrong ones: 3.3%
  [2.2, 4.5] of the sure are wrong on dev, 3.0% [1.5, 5.0] on the test part.
- **Training data.** Photos were compared with the detector's by looks, and by photographer where known, but not with
  Objects365. 14 photos of dev and 4 of the test part, all from Wikimedia Commons, are by photographers whose other photos
  are in the training data; that came out after the opening. Without them no verdict changes. The shut parts lost theirs.
- **A close-up named another bird.** Its bird replaced the first box as soon as the two overlapped at all. In 9 of dev's
  2,925 photos they shared less than 0.3 (IoU), and by eye about 6 of these boxes were worse: a tail, a wing, a neighbour.
  Now they must share more than 0.5. The labels hardly show it: F1 changes by +0.1 [−0.1, 0.2] on dev and by +0.2
  [0.0, 0.5] on the test part. The rule rests on these numbers, which were seen before it was chosen. The shut parts have
  not judged it, and the tables above are from before it.

## Next

Pooled with this part, the next would make the intervals about 30% narrower. That may settle the threshold for heads and
"doubtful", and it can judge the lower threshold for heads, and the overlap that a close-up's bird must have.
Beaks, tiles, close-ups and the owner of heads lie so near their bars that all three parts may not do it, and for tiles
they speak only of Doñana. Of more use would be the author's own photos with every bird boxed: night, phone, long lens,
flocks and birds that overlap.

`results-dev.parquet` and `results-test1.parquet` hold all measures and intervals: for the repaired rules in every
subgroup, for comparisons in those of 100 or more where a difference is sure at 99%. `score.py show … all --subgroups
each` makes them, and prints every subgroup. The variants reuse the network's answers, so the program itself was run on
200 photos of dev in each look: always the same number of birds, with another part in one photo of two looks and another
box in one. On 260 others, without tiles or close-ups, it differed by one bird, of confidence 0.50.
