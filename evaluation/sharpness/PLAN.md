# Sharpness: plan

Written before any test photo was opened and before beaker's answers were compared with any label.
The [protocol](../README.md) applies. The rules are in [sharpness.rs](../../beaker/src/sharpness.rs)
and explained in [docs/blur-score](../../docs/blur-score/README.md).

A rule **passes** if its whole 95% interval is on the good side of the limit and **fails** if the
estimate is on the bad side. Between the two it is **not shown**, and beaker's documentation says so.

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
`label.py` prepares a blind job: crops without source, label or beaker's answer; two labellers who work
alone; a tenth asked twice. In each part it takes up to 90 photos of each label (399 to 408), and all
pairs. A trial on 14 dev pairs left 9 with exactly one bird in each photo.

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

- **Metric.** Share of pairs in the right order. Birds: pairs in which both labellers see the same
  difference. `dpdd` and `realblur`: squares of 256 px on a fixed grid, given to `beaker quality`; the
  truth is the Gaussian blur that turns the sharp square into the other one.
- **Fails** below 85% of bird pairs, below 95% of squares that differ by 2 px or more, or below 80% at 1 to
  2 px. Also if blur differs by more than 15 points in more than 10% of the bird pairs where both
  labellers see no difference: `cull` then chooses by chance while showing a reason.
- **Interval.** Birds ± 6 points if half of all pairs count, ± 7 if a third. `dpdd` ± 9, `realblur` ± 8.
- **Subgroups.** Focus and motion; both heads found or not; head under 64, 64–200, over 200 px.
- **On failure.** `cull` calls differences below the size that dev shows to be reliable a tie, and keeps both.

## 2. Do the verdicts say what people see?

A wrong "blurred" makes someone discard a good photo. A wrong "sharp" costs one look.

- **Metric.** Verdict against the labels on which both labellers agree; weighted kappa over all three.
- **Fails** if, of the crops people call sharp, more than 5% are "blurred" or more than 20% not "sharp";
  if more than 10% of those they call blurred are "sharp"; or if kappa is more than 0.15 below that between
  the labellers.
- **Compare** with limits that do not grow with the region (1.26 and 1.76 px at any size), and with the best
  measure of question 3 with two limits fitted on dev.
- **Interval.** With 120 sharp crops, only one error or none clears the limit of 5%.
- **"Too small"**, under 32 px: fails if labellers agree as well at 24–32 px as at 48–64 px, or no better at
  32–48 px than by chance. How many heads are that small is known once beaker has cut the crops.
- **Subgroups.** Short side; ISO 1600 and up; focal length 200 mm and up; JPEG quality under 90; blur kind;
  plain or patterned plumage. A subgroup fails if its whole interval is on the bad side.
- **On failure.** New limits from labelled dev crops. If blur orders the crops well but no limit fits, show
  the number without a verdict; if a subgroup fails, answer "cannot tell" there.

`commons` and `inat` labels are too strict and too lenient to test a limit. They test the order.

## 3. Is it better than something simple?

- **Metric.** AUC, the chance that a photo with a complaint scores blurrier than one without: `commons` (not
  sharp against the rest), `inat` (blurry against not said), and the labelled crops (blurred against sharp).
- **Alternatives**, in the same box: variance of the Laplacian; Tenengrad; Tenengrad divided by the variance;
  the plain ratio at full size, all directions, without the noise rules; PaQ-2-PiQ of the crop; blur of the
  whole photo. The best is chosen on dev and compared on the test part.
- **Fails** if the best alternative comes within 2 points or beats it on the labelled crops.
- **Interval.** ± 5 points on `commons`, ± 3 on `inat`; smaller for the difference between two measures.
- **On failure.** Use the simpler one.

## 4. Head or whole bird?

- **Metric.** The same AUC and pair order, with blur of the head's box and of the bird's box, on birds that
  have both. A cut-out bird goes through `beaker quality`.
- **Fails** if the bird's box is as good within 2 points on `commons` and on the labels: then measure the bird.
- **No head found.** The verdict limits of question 2 apply to these crops alone. `cull` puts every head before
  any whole bird: fails if labellers prefer the headless photo in more than 20% of such pairs.
- **On failure.** Say "no head to judge" instead of a verdict on the bird.

## 5. Does noise pass for detail, or for blur?

- **Metric.** On `commons`: AUC of "not sharp" against "noisy" and against "good, high ISO". Verdicts on
  labelled crops by ISO. And on sharp dev and test crops, made worse on purpose: sensor noise of 4 and 10,
  JPEG quality 75, 50 and 30, half size. This is synthetic and is reported apart.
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

## Constants

On dev, each is switched off, halved and doubled in [regions.py](../../docs/blur-score/regions.py), which
gives the same numbers as the program: denoising 1 px; second blur 2 px; worst direction and its 2%;
blocks of 8 px; the flattest tenth; `NOISY`; `EVEN`; `STRONGEST_NOISE`; `SMALLEST`; blown-out and black
blocks; the four numbers of the verdict. One that changes no metric above by a point, with an interval of
the difference that includes 0, is removed. `EVEN` and `STRONGEST_NOISE` are for regions of nothing but
noise or grass: if no dev crop changes its verdict without them, they go.

## What this data cannot show

- **Phones against long lenses, for birds.** 5 of 1,005 `commons` photos come from a phone, and `inat` comes
  without camera data. Phones appear in `spaq` and `vizwiz`, without birds.
- **Poor JPEGs.** 25 of 4,099 `inat` photos are below quality 75, hence the synthetic test.
- **Blurred birds in heavy noise**: 31 photos in all four parts.
- **Raw files and real bursts.** All bird photos are finished JPEGs, and the pairs are those that people
  chose to upload, so the failures of a real burst are rarer in them.
- **Kind of blur and plumage** are known only after labelling.
