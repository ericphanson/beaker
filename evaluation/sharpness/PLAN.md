# Sharpness: plan

Written before any test photo was opened and before beaker's answers were compared with any label.
[Changes](#changes) are listed after the plan, followed by the [second round](#second-round), on test2, and the [third](#third-round), about when to say nothing. The
[protocol](../README.md) applies. The rules are in [sharpness.rs](../../beaker/src/sharpness.rs) and explained
in [docs/blur-score](../../docs/blur-score/README.md).

A rule **passes** if its whole 95% interval is on the good side of the limit and **fails** if the
estimate is on the bad side. Between the two it is **not shown**, and beaker's documentation says so.
A subgroup fails only if its whole interval is on the bad side.

| File | What it does |
|---|---|
| `score.py`, `answers.py` | run the program, keep its answers, and make every number below |
| `label.py`, `INSTRUCTIONS.md` | make the sheets for the labellers, and read what they answer |
| `second.py` | the same for the second round |
| `test_score.py` | tests all on made-up answers whose result is known |

## Data

`files.parquet` lists 7,896 photos with checksums, labels and part; `fetch.py` downloads them and
`select_photos.py` shows how they were chosen. The list is the split: running the choice again keeps it.

| Source | Label, and by whom | Bias | dev / test1 / test2 / test3 |
|---|---|---|---|
| `commons`: birds at Wikimedia's quality review | one reviewer's words: not sharp; noisy; promoted without complaint | strict, at 100%; only photos good enough to nominate | 257 / 248 / 250 / 250 photos |
| `inat`: birds on iNaturalist | the photographer calls the photo blurry; another of theirs without such a word | lenient; "not said" is not "sharp" | 500 / 502 / 505 / 500 photos |
| `inat` pairs: the two most alike of a series | none yet | often the same bird, not always | 275 / 267 / 268 / 236 pairs |
| `dpdd`: wide and narrow aperture | physics: out of focus | no birds; few places | 37 / 37 / 38 / 38 pairs |
| `realblur`: shaken and still, telephoto | physics: motion | no birds; few places | 104 / 96 / 96 / 96 pairs |
| `bid` | 10 or more people grade 0–5; kind of blur | whole photo | 158 / 137 / 140 / 149 photos |
| `spaq`: phones | people rate sharpness 0–100 | whole photo | 82 / 81 / 80 / 82 photos |
| `vizwiz`: phones of blind people | 5 people vote on blur | whole photo | 200 / 200 / 199 / 200 photos |

A photographer or scene is in one part only. `bid` and `spaq` name neither, so there ten neighbouring
photos stay together; in `vizwiz` each photo stands alone. Copies of each other and of beaker's training
photos are removed.

**No public source has people judging the crop of a bird or its head**, which is what beaker judges. So
`label.py` prepares a blind job: sheets of crops without source, label or beaker's answer; two labellers
who work alone; a tenth asked twice; controls whose answer is known, unmarked. A crop shows what beaker
judges, the largest bird's head or, where beaker finds none, the bird, with a tenth of its length round
it. It is enlarged up to three times by repeating pixels, never smoothed; a crop over 384 px is shown
whole at a smaller size, and in part at full size.

A part gets at most 130 sheets, which are not enough for all, so a hash draws the sample:

| | dev | test1 |
|---|---|---|
| Single crops, in turn from each source and label | 211 of 491 | 228 of 462 |
| Pairs with exactly one bird in each photo | 120 of 206 | 120 of 206 |
| Added because they are rare, and used only for the question about them: crops of 24–48 px | 28 | 23 |
| … birds without a head | 23 | 30 |
| … pairs with one head | 7 | 8 |
| Asked twice | 39 | 41 |
| Controls: made sharp, made blurred, blurred beside itself, twice the same, `dpdd`, `realblur` | 10, 10, 8, 4, 8, 8 | the same |

| To know | with 95% interval | takes, if each has another photographer |
|---|---|---|
| an error of 5% | ± 2.5 points | 292 crops that people call sharp |
| an error of 20% | ± 5 | 246 |
| an error of 10% | ± 5 | 139 crops that people call blurred |
| 85% of pairs | ± 5 | 196 pairs in which people see a difference |
| 20% in a subgroup | ± 10 | 62 |

One part may not reach these numbers. Dev and test1 are labelled first. If an AI labels, a person labels
150 dev crops and 100 dev pairs in the same blind way, and their agreement is reported as the ceiling.

## 1. Of two photos of one scene, which is sharper?

`cull` keeps the head with the lower blur. A wrong choice costs the user the better shot.

- **Metric.** Share of pairs in the right order, that of `cull`. Birds: pairs in which both labellers see
  the same difference. `dpdd` and `realblur`: squares of 256 px on a fixed grid, given to `beaker
  quality`; the truth is the Gaussian blur that turns the sharp square into the other one, after a shift
  and a change of exposure. Squares in which blur explains less than half of the difference are flat or
  something moved in them; they are reported apart.
- **Fails** below 85% of bird pairs, below 95% of squares that differ by 2 px or more, or below 80% at 1 to
  2 px. Also if blur differs by more than 15 points in more than 10% of the bird pairs where both
  labellers see no difference: `cull` then chooses by chance while showing a reason.
- **Interval.** Birds ± 9 points if labellers see a difference in half of the pairs, ± 11 if in a third.
  `dpdd` ± 9, `realblur` ± 8.
- **Subgroups.** Focus and motion; both heads found or not; head under 64, 64–200, over 200 px.
- **On failure.** `cull` calls differences below the size that dev shows to be reliable a tie, and keeps both.

## 2. Do the verdicts say what people see?

A wrong "blurred" makes someone discard a good photo. A wrong "sharp" costs one look.

- **Metric.** Verdict against the labels on which both labellers agree. Linearly weighted kappa over all
  three verdicts: beaker's with each labeller, averaged, against that between the labellers, on the same
  crops. "Too small" withholds a verdict: it counts as neither right nor wrong, and its share is reported.
- **Fails** if, of the crops people call sharp, more than 5% are "blurred" or more than 20% not "sharp";
  if more than 10% of those they call blurred are "sharp"; or if kappa is more than 0.15 below that between
  the labellers.
- **Compare** with limits that do not grow with the region (1.26 and 1.76 px at any size), and with the best
  measure of question 3 with two limits fitted on dev.
- **Interval.** With 120 sharp crops, only one error or none clears the limit of 5%.
- **"Too small"**, under 32 px: fails if labellers agree as well at 24–32 px as at 48–64 px, or no better at
  32–48 px than by chance. For this alone, up to 20 more crops of 24–32 px and 10 of 32–48 px are labelled.
- **Subgroups.** Short side; ISO 1600 and up; focal length 200 mm and up; JPEG quality under 90; blur kind;
  visible noise; plain or patterned plumage; something else in the crop, such as a twig, sharper than the
  bird.
- **On failure.** New limits from labelled dev crops. If blur orders the crops well but no limit fits, show
  the number without a verdict; if a subgroup fails, answer "cannot tell" there.

`commons` and `inat` labels are too strict and too lenient to test a limit. They test the order.

## 3. Is it better than something simple?

- **Metric.** AUC, the chance that a photo with a complaint scores blurrier than one without, by its
  largest bird: `commons` (not sharp against the rest), `inat` (blurry against not said), and the labelled
  crops (blurred against sharp).
- **Alternatives**, in the same box: variance of the Laplacian; Tenengrad; Tenengrad divided by the variance;
  the plain ratio at full size, all directions, without the noise rules; PaQ-2-PiQ of the crop; blur of the
  whole photo. The best is chosen on dev and compared on the test part.
- **Fails** if the best alternative comes within 2 points or beats it on the labelled crops.
- **Interval.** ± 5 points on `commons` once all its photos are there, ± 3 on `inat`; smaller for the
  difference between two measures.
- **On failure.** Use the simpler one.

## 4. Head or whole bird?

- **Metric.** The same AUC and pair order, with blur of the head's box and of the bird's box, on birds that
  have both. A cut-out bird goes through `beaker quality`.
- **Fails** if the bird's box is as good within 2 points on `commons` and on the labels: then measure the bird.
- **No head found.** The verdict limits of question 2 apply to these crops alone, of which up to 30 more are
  labelled, as are all pairs with one head. `cull` puts every head before any whole bird: fails if
  labellers prefer the headless photo in more than 20% of such pairs.
- **On failure.** Say "no head to judge" instead of a verdict on the bird.

## 5. Does noise pass for detail, or for blur?

- **Metric.** On `commons`: AUC of "not sharp" against "noisy" and against "good, high ISO". Verdicts on
  labelled crops by ISO and by visible noise. And on photos whose bird both labellers call sharp, or both
  blurred, made worse on purpose: sensor noise of 4 and 10, JPEG quality 75, 50 and 30, half size. `beaker
  detect` runs on the whole changed photo. This is synthetic and is reported apart.
- **Fails** if AUC at ISO 1600 and up is more than 10 points below that under 800, or if noise or JPEG quality
  75 moves more than 10% of the crops by a whole verdict, from sharp to blurred or back.
- **Interval.** Each part has 7 to 9 "not sharp" photos from ISO 1600 up: enough for a large effect only.
- **On failure.** Above the noise at which dev shows errors, answer "cannot tell".

## 6. Blur of a whole photo

`beaker quality` prints it without a verdict.

- **Metric.** Rank correlation with the grades of `bid` and `spaq`; AUC on `vizwiz`, 4–5 votes against 0–1.
- **Fails** if PaQ-2-PiQ, already printed beside it, or variance of the Laplacian is as good within 0.02
  in two of the three sources.
- **Interval.** About ± 0.1 on `bid`, ± 0.15 on `spaq`, ± 0.08 on `vizwiz`.
- **On failure.** Stop printing it.

## 7. Candidates

Changes that came up in reviews ([list](../README.md#candidates)). Each is judged on the labelled dev crops
and pairs and, if adopted, tested as a program on the next sealed part.

| Variant | Adopted if |
|---|---|
| `box=inner60`: only the inner 60% of the head's box | AUC on the labels or the order of pairs gains 2 points or more, the interval of the gain excludes 0, and the other loses less than 1 |
| `box=eye`, `box=eye3`: the eye, or three times its box, where one is found | the same |
| never "sharp" for a bird without a visible head | more than 20% of the crops without a head that beaker calls sharp are not sharp to the labellers |

## Constants

On dev, each is switched off, halved and doubled in [regions.py](../../docs/blur-score/regions.py), which
gives the same numbers as the program (`score.py check`): denoising 1 px; second blur 2 px; worst
direction and its 2%; blocks of 8 px; the flattest tenth; `NOISY`; `EVEN`; `STRONGEST_NOISE`; `SMALLEST`;
blown-out and black blocks; the four numbers of the verdict. One that changes no metric above by a point,
with an interval of the difference that includes 0, is removed. `EVEN` and `STRONGEST_NOISE` are for
regions of nothing but noise or grass: if no dev crop changes its verdict without them, they go.

## Frozen for test1

Written on 26 December 2026, when dev was known ([results](results/dev.csv)) and before test1 was
opened. One opening compares three programs:

- `now`: beaker 0.6.1, before this evaluation;
- `repaired`: this commit;
- `box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76`: the repaired region with the old limits, to tell what each
  of the two changes does.

| Rule in `repaired` | Passes if | If not |
|---|---|---|
| `cull` keeps both of two shots whose blur differs by less than 5 | the visibly sharper photo of a pair is dropped less often than by `now`, with an interval of the difference that excludes 0 | one shot is kept, as before |
| … and otherwise takes the lower blur | at least 85% of the pairs that `cull` decides are in the right order | documentation gives the measured share |
| Blur orders squares of known blur | at least 95% from 2 px, 80% from 1 to 2 px | documentation says from which difference |
| Verdicts by the middle 60% of the head, with new limits | the four limits of question 2: 5%, 20%, 10%, kappa 0.15 | whichever of the three programs has the highest kappa on the same crops stays, and documentation says how often each word is wrong |
| Limits that grow with the head | kappa is higher than with 1.2 and 1.9 px at any size | the same limits at any size |
| No verdict under 32 px in the middle, 54 px of head | labellers agree better at 48–64 px than at 24–32 px | documentation calls it a choice |
| No verdict without a visible head | more than 20% of those that `now` calls sharp are not sharp to people | the verdict comes back |
| Every bird with a head before any without in `cull` | people prefer the headless photo in at most 20% of the pairs | stays, since no alternative was better on dev, and documentation says so |
| Blur instead of a simple measure | no simple measure is 2 points better both among the `inat` crops and on pairs with two heads | the simple measure is a candidate for test2 |
| Head instead of the whole bird | the head's AUC is more than 2 points higher | documentation makes no claim |
| Noise 4 and 10, JPEG quality 75 | at most 10% of the crops go from sharp to blurred or back | documentation names the noise |
| Blur of a whole photo is no longer printed | PaQ-2-PiQ or the Laplacian is as good within 0.02 in two of three sources | it is printed again |

The command is

```bash
uv run score.py report FOLDER --part test1 --open \
    --variants repaired now box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76
```

"Passes" needs the whole interval, as above; an estimate on the good side alone is "not shown". The plan's
own limits are reported beside these, also where they are missed.

Test1 has 3 of its 248 `commons` photos, so it says nothing about ISO, focal length or the reviewers'
words. It is opened without them.

## What this data cannot show

- **Phones against long lenses, for birds.** 5 of 1,005 `commons` photos come from a phone, and `inat` comes
  without camera data. Phones appear in `spaq` and `vizwiz`, without birds.
- **Poor JPEGs.** 25 of 4,099 `inat` photos are below quality 75, hence the synthetic test.
- **Blurred birds in heavy noise**: 31 photos in all four parts.
- **Raw files and real bursts.** All bird photos are finished JPEGs, and the pairs are those that people
  chose to upload, so the failures of a real burst are rarer in them.
- **Kind of blur and plumage** are known only after labelling.

## Changes

Made on 26 December 2026, before anything was labelled for this evaluation and before any sealed part was
opened. While `score.py` was tried on dev, its results on squares, on `inat`'s own labels and on whole
photos were seen; no limit was changed after that.

| Change | Why |
|---|---|
| Beaker now uses its second detector | The measure and the verdicts are the same, but it finds more birds and heads. The photos it was trained on had been left out already: `select_photos.py` compared with its training and test packs, all 136,205 photos. |
| Most photos of `commons` are missing: when the sheets were made, 45 of 257 were there for dev and 3 of 248 for test1 | Wikimedia hands out originals slowly; the download goes on. More `inat` crops take their place. Until more arrive, ISO, focal length and the reviewers' words can be looked at on dev only. `label.py sheets --more` puts what comes later on up to 30 more sheets. |
| At most 130 sheets a part, and so a sample; sheets instead of a page with buttons | Two labellers look at every sheet, one by one. The intervals of question 1 are wider for it. |
| Labellers also say whether a head is visible, how much noise there is, whether something else is sharper, and which photo of a pair they would keep | For the candidates, and because without `commons` no photo comes with its ISO. |
| Beaker's kappa is taken with each labeller, not with what they agree on | They agree on the easy crops, which would flatter beaker. |
| Photos of blurred birds are made worse too | Noise that passes for detail makes a blurred bird "sharp"; on sharp ones it would not show. |
| The interval of a share is at least Clopper and Pearson's | Resampling gives an empty interval when there are no errors. |
| Question 7 | The candidates were named after this plan was written. |

Made on 26 December 2026 after dev was labelled and scored, before test1 was opened:

| Change | Why |
|---|---|
| Visible noise and cause of blur are not used as subgroups | The two judges agree on them too little: kappa 0.31 and 0.52. |
| The control "made sharp" does not count | It is a crop at a third of its size or less, whatever its blur. A look at the ten shows that about half are still not sharp. The judges are not wrong there, the control is. |
| The middle 60% of the head is measured although it failed question 7 | The order of pairs lost one pair of 50. But it is the repair of question 2: "sharp" for a blurred head came from what is behind the head. |
| The limits of the verdict were fitted on dev (`limits.py`) | Question 2 failed. |
| Question 3 is decided among the crops of one source and on pairs | All blurred crops are from `inat`, most sharp ones from `commons`. A measure that tells the sources apart, as PaQ-2-PiQ does, seems to tell sharp from blurred. The limit of the plan is reported all the same. |
| `STRONGEST_NOISE` is removed; `EVEN`, `BLACK` and `BLOWN_OUT` stay, although none of them changes a metric by a point | Without `STRONGEST_NOISE`, no verdict changes in 1,047 dev birds and 768 made worse. `EVEN` decides one bird, a shapeless one in noise, and rightly. The other two matter in the synthetic test before a plain background ([tables](../../docs/blur-score/README.md#evidence)): without them a bird blurred by 8 px, in noise of 10, gets a blur of 28 or 42 instead of 99. |
| Shares count only crops with a verdict from the variant itself | Variants withhold verdicts on different crops. |
| Of pairs, three more numbers: those that `cull` decides, the sharper photo dropped, only one kept | Ties. |
| Four of test1's 996 label lines were seen, without photo or key | A command that showed the format of the answers printed them. They changed nothing. The judges' remarks on test1, which name no verdict, were read too. |

Made after test1 was opened, as the table under "Frozen for test1" says:

| Change | Why |
|---|---|
| `cull` keeps one shot again when two are nearly as blurred | Keeping both did not lose fewer of the sharper photos by an interval that excludes 0. |
| The verdict has the same limits at any size, 1.2 and 1.9 px | Limits that grow with the head had a kappa of 0.613, these 0.615. The row on verdicts names the old limits instead, with 0.6145 the highest of the three programs; the simpler ones were taken. |

Made when the evaluation was checked, also after test1 was opened:

| Change | Why |
|---|---|
| In `cull`, a head too small to judge comes before a bird without a visible head | "Every bird with a head before any without" is what this plan says and tests, but the program did the opposite for small heads, and since it measures the middle of the head, for all under 54 px. The answers of test1 on such pairs were known by then and did not decide it; [RESULTS.md](RESULTS.md#what-the-check-changed) has them. |
| `after.py` | Compares the verdicts before and after on the same heads. |

## Second round

Written on 26 December 2026, before anybody had looked at a photo of test2 or at beaker's answers about it, and
before anything in it was labelled. The rules for the detector, for sharpness and for series, evaluated apart so
far, are now one program: beaker 0.7.0, run at commit 0910d7c. (The commits since then, up to 3dea33e, change only the
device that models run on: 40 of 40 dev photos get the same answer.) This round measures it on test2.
[second.py](second.py) draws the sample, makes every number and applies the tables below. It was tried on dev and
test1 only.

The scripts' copy of the rules is the program's: on dev, `score.py check` finds the same blur and word for all
1,230 birds, and the same photo kept in all 275 pairs. Since the first round neither the measure nor the words have
changed. The detector finds some other birds and heads, and `cull` ranks small heads by their blur, like the others.

### 1. What are the words worth?

The first round had only 33 heads that both judges call sharp.

- **Metric.** Of the heads that both judges call sharp, the share that beaker calls soft or blurred, and the share
  it calls blurred. Of those that both call blurred, the share it calls sharp. Kappa. Of all birds that both call
  sharp, and of those both call blurred, the share without a word, because the head is small or not found.
- **Limits**, as before: 20%, 5%, 10%, and a kappa at most 0.15 below that between the judges.

| On unseen photos | then the README |
|---|---|
| all four pass | says how often each word is right, and no longer calls them a hint |
| one fails or is not shown | gives the shares, and "a hint" stays |
| a third or more of the sharp birds get no word | says that too |

Only question 2 can change the words themselves.

### 2. Should the size of the head count?

The main question, raised by a burst of the author's. The words go by the width of the edges in pixels, whatever the
size of the head.

Dev and test1 have 285 heads with a word from beaker and from both judges
([before-test2.csv](results/before-test2.csv), made by `second.py choose`). *Size* is the root of width times height
of the head's box. If the width is divided by a power of the size, how well does it tell the heads apart (AUC, 246
heads on which the judges agree)?

| Width divided by | 1 (now) | size^¼ | size^½ | size^¾ | size |
|---|---|---|---|---|---|
| sharp against the rest | 0.924 | **0.950** | 0.944 | 0.930 | 0.914 |
| blurred against the rest | 0.925 | 0.947 | **0.950** | 0.936 | 0.913 |
| sharp against the rest, `inat` alone | 0.918 | **0.935** | 0.924 | 0.903 | 0.879 |
| blurred against the rest, `inat` alone | 0.911 | 0.935 | **0.937** | 0.918 | 0.888 |

The exponent that fits the judges' words best is 0.33 (0.24 to 0.43), among `inat` alone 0.30 (0.20 to 0.40). The
candidate takes the round number in that range, **¼**. What it says about people: they judge a head mostly by its
pixels, and a little by how much of the head an edge takes up. In a head twice as large, edges may be a fifth wider.

| | sharp up to | blurred from | in a head of 100 px | of 400 px | of 800 px |
|---|---|---|---|---|---|
| `now` | 1.2 px | 1.9 px | 1.2, 1.9 | 1.2, 1.9 | 1.2, 1.9 |
| `by size` | 1.2 px · (size / 200 px)^¼ | 1.9 px · (size / 200 px)^¼ | 1.0, 1.6 | 1.4, 2.3 | 1.7, 2.7 |

At 200 px the limits are those of now; among 100, 150, 200, 250 and 300 px, this size gives the highest kappa. Nothing
else is fitted, and no other form will be tried on test2.

**The rule has two halves, judged apart.** From 200 px up it is more lenient, and its mistakes cost a look at a
blurred photo. Below, it is stricter, and its mistakes cost a good photo that is called soft. On dev and test1:

| | large heads, from 200 px: `now` | `by size` | smaller heads: `now` | `by size` |
|---|---|---|---|---|
| kappa with the judges | 0.65 | 0.76 | 0.60 | 0.62 |
| sharp to both, not to beaker | 25% of 53 | 11% | 25% of 40 | 38% |
| blurred to both, sharp to beaker | 0 of 17 | 0 | 3% of 63 | 0 |
| nearer to the judges where the two differ, in words | | +0.71 (0.33 to 1.00), 14 heads | | +0.11 (−0.14 to 0.35), 44 heads |

- **Metric.** The last row: on heads where the two rules differ, by how much `by size` is nearer to the judges, on
  average. "Sharp" is two words from "blurred". Where the rules agree, no judge can tell them apart.
- **The trap.** Most large heads in dev and test1 are sharp ones from `commons`, and any more lenient rule wins on
  those. Only 5 of the 14 are from `inat`. So `inat` is counted apart too, and more of its large heads are drawn.

| On unseen photos | then |
|---|---|
| **Large heads**: nearer to the judges, by an interval above 0; nearer in `inat` alone, by the estimate; and at most 10% of those that both call blurred are "sharp", by the estimate | the size counts in heads from 200 px |
| … and **smaller heads**: nearer by an interval above 0, and not more of the sharp ones called soft by an interval above 0 | the size counts in all heads |
| the first line does not hold | the limits stay as they are and the question is closed: limits that grow with the head will have failed twice. The README says how often sharp large heads are called soft or blurred |

The second line is only read if the first holds, so two tests do not double the chance of a false alarm. The stricter
half is not taken alone. Kappa and the shares of question 1 are given for `now` and both outcomes, for all heads and
for large ones.

**If the size counts**, a photographer must still be able to read the number. So `blur` changes with the words: it
becomes the blur that the edges would have in a head of 200 px, and the limits stay at 43 and 63. The README will say: "In
a large head an edge may be a little wider before people call it soft. So blur is given as if the head were 200
pixels large." `--json` keeps the plain width, `pixels` divided by `resolved`. A bird without a head and a whole
photo keep the plain blur. `cull` keeps its order, by the plain width, until the evaluation of series decides
about it. The program must then give the words of `second.py` on all of test2.

### 3. By what should two shots be ordered?

By the width of the edges, as now, or by the detail across the head, size / width? The evaluation of series asks, and
decides. Right on dev and test1, of pairs with two heads:

| | pairs | by width, as now | size / width | `by size` |
|---|---|---|---|---|
| `sharper` | 95 | 77% | 76% | 82% |
| … heads of different size | 42 | 64% | 69% | 79% |
| `keep` | 181 | 66% | 75% | 71% |
| … heads of different size | 71 | 58% | 80% | 69% |

- **Metric.** Of the pairs in which both judges find the same photo sharper, or would keep the same one, the share in
  which the order puts it first; the difference between the orders; the same for heads that differ in size by over a
  quarter, and for pairs that the orders put differently.
- `cull` chooses the shot to keep, so `keep` counts more. `sharper` tells whether the order still goes by sharpness.

| Size / width against width, on unseen photos | what the evaluation of series is told |
|---|---|
| `keep`: right more often, by an interval above 0 | the evidence is for size / width |
| … but `sharper`: less often, by an interval below 0 | it chooses the larger bird, not the sharper one |
| `keep`: less often, by an interval below 0 | the order by width is better |
| `keep`: the interval includes 0 | not shown; no reason from here to change the order |

Of all pairs, with heads or without, the order as now should be right in 85% (`sharper`), as in the first round, where
it was not. The README gives the share.

### 4. When is the order a coin toss?

The share of pairs in the right order, by how far their blur, their size and their detail are apart, with the share in
which both judges see no difference. A step whose interval includes 50% is called a coin toss. Only reported: the first
round showed that keeping both of two similar shots does not save more of the better ones.

### Photos

"Unseen photos" are three kinds:

- **Test2.** Of its 250 `commons` photos 53 are here; Wikimedia hands out no more. The rest is complete.
- **36 `commons` photos of test1** that arrived after it was opened. No program ran on them before this round, and
  nobody has seen them. They bring large heads.
- **Pairs of test1 about which no judge was asked.** Nothing was chosen by them.

They lack phones, raw files and most of `commons`, so ISO and focal length cannot be told apart here either.

**What is pooled.** All decisions go by the unseen photos alone. Beside question 1 stands the result with test1 added, for
a narrower interval. That is nearly fair: questions, crops and kind of judge are the same, but the limits of 1.2 and
1.9 px were taken after test1 was opened, from three candidates that did about as well there. For question 2 it would
not be fair, since dev and test1 chose the candidate. For question 4, which decides nothing, both are added.

### Sample

Two judges who work alone, with the [questions](INSTRUCTIONS.md) of the first round, and two sets of 130 sheets: single
heads, and pairs. A single head is the largest bird of a photo; of a pair, one photo is taken. A hash draws them, blind to
everything but the group. The groups come from beaker's answers and, where the rules agree, from a simple measure: the
variance of the Laplacian in the head's box, crisp from 250, smooth below 75.

| Single heads | drawn | of | each stands for |
|---|---|---|---|
| the rules give different words | 118 | 118 | 1 |
| … large ones from the other photos of pairs, for question 2 alone | 11 | 11 | 1 |
| crisp | 181 | 181 | 1 |
| between | 111 | 116 | 1.05 |
| smooth | 60 | 136 | 2.27 |
| too small for a word | 40 | 153 | 3.83 |
| no head found | 40 | 104 | 2.60 |

| Pairs | drawn | of | each stands for |
|---|---|---|---|
| width and size / width order them differently | 58 | 58 | 1 |
| else, heads that differ in size by over a quarter | 56 | 56 | 1 |
| else, two heads | 137 | 137 | 1 |
| fewer than two heads | 17 | 37 | 2.18 |

Of the 481 heads with a word, 181 are large, 104 of them from `inat`. Of the 251 pairs with two heads, 94 have heads of
different size. That is not half, but there are no more. Shares are weighted, and their intervals go by the number of
heads that would tell as much without weights.

A tenth is asked twice, half a set apart and now mirrored, because the judges of the first round remembered them.
Unmarked among them are controls of known truth: 24 single heads and 34 pairs. "Made sharp" is now made of heads that
both judges of the first round called sharp, so that it counts. New are six large heads beside themselves with a blur of
2 px, which only the piece at full size shows: whoever misses them did not look at it, and cannot judge question 2.

If the judges answer as in the first round (`second.py expect`):

| | expected |
|---|---|
| 1, both say sharp | tells as much as 169 heads: 25% would get 19% to 32%; with test1, 19% to 31% |
| 1, both say blurred | as much as 100: 5% would get 2% to 11% |
| 2, large heads | the rules differ in 33, 20 of them from `inat`: ±0.20 words |
| 2, smaller heads | in 96: ±0.18 words, so a gain as small as on dev and test1 will not be shown |
| 3, `keep` | 222 pairs, 49 of which the orders put differently: 70% of those would get 55% to 82% |
| 3, `sharper` | 118 pairs, 29 put differently: 49% to 85% |

The sheets were drawn before this was committed, and drawing them again gives the same files. The SHA-256 of their
key is `be36295d590af4e7500e63e678d10e72df861acce9e84e6c704b29def0ea3ff9`.

Not asked again: noise, whole photos, simple measures, head against bird, small heads. Squares of known blur need no judge
and are counted again, with the limits of the first round. The third part stays closed.

```bash
uv run label.py read FOLDER --part test2 labels/test2-A labels/test2-B
uv run second.py report FOLDER --open
```

### After the opening

| Change | Why |
|---|---|
| The size counts in heads from 200 px, not in smaller ones | The table of question 2 says so: all three conditions for large heads are met, neither of those for smaller ones. |
| So `blur` is as if a head had *at most* 200 px; in smaller heads it stays the plain one | The plan's sentence for the README was written for the rule in all heads. |
| `score.py` ranks shots by the width of their edges instead of by `blur` | The same order as before, now that `blur` depends on the size. |
| Found by the check: 65 of the 73 pairs from test1, and 4 of the 33 heads that decide about large ones, are by photographers whose other photos were judged in the first round | "Nothing was chosen by them", above, is true of the photos, not of their photographers. No decision was taken anew. [RESULTS.md](RESULTS.md#how-firm-that-is) has the numbers without them. |
| `second.py after` and `check` | The tables of [RESULTS.md](RESULTS.md) on the program as it is now, and the comparison of that program with this rule. They decide nothing. `score.py check` now also runs on a part that was opened. |

## Third round

Written on 30 December 2026, before anybody looked at a photo or an answer of the test described below. Sections 1 and 2 were
committed before the program ran on the test photos.

Beaker's author looked at two shots of a killdeer that seem equally sharp to them. Beaker had labeled one of them "sharp" and the other
one "soft", because their blur scores are 42.6 and 48.3, and the limit is 43. The author wants beaker to say that a head is sharp or
blurred only if this is clear, and to say nothing in between. So "soft" goes away, and both limits have to be chosen again, for
another goal: a word has to be right almost every time it is used, and it doesn't matter how often beaker says nothing.

[words.py](words.py) has the rule and makes all numbers of this round. The program is beaker's main branch at commit 7bfdb6a, which has a
newer detector than the first two rounds.

### 1. The rule

**Validation photos.** These are all heads that were labeled so far, except those in the test photos of [`cull/`](../cull/PLAN.md):

- *words*: the 753 single heads of dev, test1 and test2 that the judges of the first two rounds labeled as sharp, soft or blurred. They
  were asked to make allowance for small pictures.
- *keep or delete*: the 225 heads that the judges of `cull/` labeled on its validation photos. They were asked whether to keep the photo,
  by the stricter standard of beaker's author, and also for the word. Of these heads, 81 are also among the 753.

A word is *right* if both judges use it, among the heads for which both use the same word.

**What the words of beaker 0.7 are worth by this measure:**

| | words | keep or delete |
|---|---|---|
| "sharp" is right | 71% (65 to 77) | 52% (43 to 61) |
| "blurred" is right | 74% (66 to 82) | 87% (46 to 100) |

Nearly all of the wrong ones are heads that both judges call soft.

**The measure.** Limits on the blur score can't reach 95% for both words without falling silent almost everywhere. The detail of a head,
√size / edge width, does better: it is what the bars of a series show in the GUI, and what `cull --min-detail` goes by. The size of the
head matters, as in the second round, where the exponent that fitted best was 0.33 for both limits together. On its own, it is 0.29 for
"sharp" and 0.54 for "blurred" now, and 0.83 for "sharp" by the stricter labels. The detail has ½, and no other exponent was considered for
the rule, because beaker already has this number.

**The limits.** The shares jump from limit to limit, because a few heads decide. So we fit a logistic curve to the chance that a word is
right, and take the first limit beyond which the mean of this curve is at least 95%, in whole numbers for "sharp" and in halves for
"blurred". The stricter of the results for the two sets of labels counts.

| | By the words | By keep or delete | **Limit** |
|---|---|---|---|
| sharp, from a detail of | 19 | 20 | **20** |
| blurred, up to a detail of | 3 | 4 | **3** |
| for comparison: sharp, up to a blur of | 22 | none | |
| for comparison: blurred, from a blur of | 89 | 70 | |

| Limits 20 and 3 on the validation photos | words | keep or delete |
|---|---|---|
| "sharp" is right | 95% (88 to 99), n = 97 | 91% (78 to 98), n = 43 |
| "blurred" is right | 98% (83 to 100), n = 31 | 1 head |
| beaker says "sharp" | 12% of the heads | 13% |
| beaker says "blurred" | 5% | 0.2% |
| both judges say sharp, and beaker says so | 37% | 51% |
| both judges say blurred, and beaker says so | 20% | 1% |

So beaker will say nothing about five of six heads in these photos, a quarter of which are from photos that their photographers call
blurry. "Sharp" hardly occurs for heads under 200 pixels, which can't have enough detail. We accept this: silence is not a mistake, the
numbers are still shown, and in a series the bars compare the shots.

Heads under 54 pixels remain "too small to judge", and birds without a visible head get no word, as before.

### 2. The test

**Is there a test set?** All four parts have been opened. Dev, test1 and test2 are the validation photos now. Test3 and the Flickr photos
of `shoots-test` were opened by `cull/`, for another question: whether a limit of 11.5 on the detail tells photos that people would delete
from those that they would keep. Nobody compared their labels with the words, except that "blurred" by the limit of beaker 0.7 was tested as a
rule for deleting. But the shares of deleted and kept photos at limits from 8 to 14 have been published. So this is a test of the new
limits on photos and photographers that did not choose them, but not on photos about which nothing was known. Other sealed sets stay
closed, since their plans are for other questions.

**Labels.** There are two sets:

- *old*: the words that the two judges of `cull/` gave to its test photos. They exist, and nobody has looked at them for this question.
- *new*: heads in photos of test3 that no judge has seen, labeled for this round with the [questions](INSTRUCTIONS.md) of the first two
  rounds, `shows` and `sharpness` only. One AI model labels them twice, in another order and mirrored the second time, without seeing
  beaker's answers. The two answers count like those of two judges, although they are not independent. Heads whose labels are known from
  the first two rounds are mixed in, to compare the judge with the earlier ones.

**Metric.** The share of heads for which a word is right, as above, over both sets of labels together. Each head counts the same.
We report each set on its own, too, and also how often beaker says something.

| Result for a word | then |
|---|---|
| **passes**: right in at least 95% by the estimate, and at least 85% by the lower end of the interval | the README says how often it is right |
| **undecided**: anything else | the word stays, and the README gives its share and the interval |
| **fails**: right in less than 90% by the estimate | the word stays only if it is right more often than the same word of beaker 0.7 on the same photos, by an interval above 0. The README gives its share |
| **fails**, and is not clearly better than before | beaker no longer says this word, and shows only the numbers |

The limits are not changed after the test, whatever it says.

**What does not change.** `cull`, the series in the GUI and the collages go by the numbers and not by the words, so they choose the same
shots and birds as before.

**Before the judge began**, the program had run on 910 photos, and the sheets were drawn: 87 new heads, of which 45 get no word, and 24
known ones. There are fewer than planned, because only so many of the unseen photos show a head that gets a word. The keys are not in the
repository. Their SHA-256 are `7d8db4b365d9129e02f347f27bed0115ce68e1ed52fe0a05e659692739ffa4f6` and
`5a83079078b035beba09f431c4eafd8d790d30ae32083152f3d1cdfe62c20d9a`.
