# Sharpness: plan

Written before any test photo was opened and before beaker's answers were compared with any label.
[Changes](#changes) are listed at the end. The [protocol](../README.md) applies. The rules are in
[sharpness.rs](../../beaker/src/sharpness.rs) and explained in
[docs/blur-score](../../docs/blur-score/README.md).

A rule **passes** if its whole 95% interval is on the good side of the limit and **fails** if the
estimate is on the bad side. Between the two it is **not shown**, and beaker's documentation says so.
A subgroup fails only if its whole interval is on the bad side.

| File | What it does |
|---|---|
| `score.py`, `answers.py` | run the program, keep its answers, and make every number below |
| `label.py`, `INSTRUCTIONS.md` | make the sheets for the labellers, and read what they answer |
| `test_score.py` | tests both on made-up answers whose result is known |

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
