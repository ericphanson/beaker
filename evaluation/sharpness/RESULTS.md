# Sharpness: results

26 December 2026. [PLAN.md](PLAN.md) says what was asked, on which photos, and what counts as passing.
The rules were examined and repaired on dev, then test1 was opened once ([record](OPENED.md)). Brackets
hold 95% intervals, `n` counts crops, pairs or squares.

**The labels are by two AI judges** who worked alone and saw neither beaker's answer nor each other's.
No person has labelled anything yet, so every number is agreement with them.
[How a person can](#a-persons-labels).

## In short

- **The measure works.** Beaker puts photos of the same place, blurred by a known amount, in the right order
  in 98 to 100 of 100 cases, and noise or JPEG compression hardly ever turns "sharp" into "blurred".
- **On real birds it is less sure.** Of two photos in which both judges saw the same difference, `beaker cull`
  keeps the sharper one in about 7 of 10. No other measure did clearly better, and none did on both parts.
- **"Sharp", "soft" and "blurred" agree with people only roughly.** Heads that people call blurred are now
  rarely "sharp". But 3 in 10 that people call sharp are "soft" or, rarely, "blurred".
- **Two repairs did not survive the test** and were taken out again: limits that grow with the head, and
  keeping both of two shots with nearly the same blur.

## What changed in the program

| | Before | Now |
|---|---|---|
| Measured of a head | its box | the middle 60% of its width and height |
| Sharp up to an edge width of | 0.09·√side, at least 1.26 px | 1.2 px, a blur of 43 |
| Blurred from | 0.18·√side, at least 1.76 px | 1.9 px, a blur of 63 |
| A bird without a visible head | judged by its whole box | "no head to judge", with its blur |
| `beaker quality` | prints blur beside the score | prints the score; blur stays in the JSON |
| Regions as even as noise but stronger | called texture (`STRONGEST_NOISE`) | no such rule |

Before and after, with the same labels. "Now" on dev is the program as it is
([dev-final.csv](results/dev-final.csv)). On test1 it is read off the opening, in which these limits were
compared too; test1 was not looked at again.

| | Limit | dev, before | dev, now | test1, before | test1, now |
|---|---|---|---|---|---|
| Blurred to people, "sharp" to beaker | 10% | 12 of 57 | 0 of 38 | 4 of 67 | 2 of 44 |
| Sharp to people, "blurred" | 5% | 0 of 61 | 1 of 60 | 0 of 39 | 1 of 33 |
| Sharp to people, not "sharp" | 20% | 7 of 61 | 13 of 60 | 9 of 39 | 10 of 33 |
| Kappa with a judge, same heads | | 0.570 | 0.635 | 0.535 | 0.615 |
| Kappa between the judges, same heads | | 0.847 | 0.847 | 0.838 | 0.838 |
| No verdict | | 4% | 22% | 4% | 33% |

Fewer blurred heads pass for sharp, clearly on dev and hardly on test1. The price is that more sharp ones are
called soft, and that beaker says nothing about birds without a visible head and heads of 32 to 53 px. The
gain in kappa is not certain: 0.066 (−0.026 to 0.160) on dev, and on test1, for `repaired` below, 0.078
(−0.011 to 0.174).

## Rule by rule

`repaired` is the program that was frozen before the opening, `now` the one before this evaluation. Numbers
are from [dev.csv](results/dev.csv) and [test1.csv](results/test1.csv), made at commit 42208b9.

| Rule | Compared with | dev | test1 | Verdict | What was done |
|---|---|---|---|---|---|
| Less blur is sharper: squares that differ by 2 px or more, at least 95% right | | 98.5% (97.2–99.8), n = 687 | 99.9% (99.2–100), n = 727 | **passed** | kept |
| … by 1 to 2 px, at least 80% | | 100% (98.6–100), n = 262 | 97.7% (95.1–99.3), n = 263 | **passed** | kept |
| … pairs of birds, at least 85% | `now`: 78.0%, 75.0%. With two heads: PaQ-2-PiQ 71.7%, 77.6%; Laplacian 76.1%, 67.3%; `repaired` 81.5%, 75.5% | 79.0% (66.3–90.0), n = 50 | 71.4% (57.8–83.3), n = 56 | **failed** | kept, since nothing else did better on both parts; README gives the share |
| Judges see no difference: blur apart by over 15 in at most 10% | `now`: 10.3%, 6.7% | 15.4% (5.1–30.5), n = 39 | 3.3% (0–17.2), n = 30 | undecided | nothing |
| `cull` keeps both if blur differs by under 5 | one kept: the sharper photo is lost in 12.4%, 16.3% | lost in 4.5%; difference −7.9 points (−15.5 to −1.1), n = 89 | 12.8%; −3.5 (−11.5 to 4.7), n = 86 | undecided | removed: one is kept, as before |
| Middle 60% of a head: at most 10% of the blurred are "sharp" | whole box: 21.1% (10.9–33.9), 6.0% (1.5–14.6) | 0% (0–9.3), n = 38 | 0% (0–8.0), n = 44; with the limits that beaker has now 4.5% (0–15.5) | **passed**; undecided with the present limits | kept |
| At most 20% of the sharp are not "sharp" | `now`: 11.5%, 23.1% | 11.7% (4.3–22.6), n = 60 | 27.3% (12.9–45.5), n = 33 | **failed** | README gives the share |
| At most 5% of the sharp are "blurred" | `now`: 0%, 0% | 1.7% (0–8.9), n = 60 | 3.0% (0–15.8), n = 33 | undecided | |
| Kappa at most 0.15 below that between the judges | `now`: 0.277, 0.303 below | 0.100 below (0.019–0.193), n = 153 | 0.225 (0.132–0.324), n = 135 | **failed** | README: "a hint, not a judgement" |
| Limits that grow with the head, fitted on dev | two limits for any size: kappa 0.635, 0.615 | 0.747; difference 0.112 (0.035–0.189), n = 153 | 0.613; −0.002 (−0.095 to 0.087), n = 135 | **failed** | replaced by the two limits |
| "Too small" under 32 px, since people cannot tell there either | kappa between the judges at 48–64 px less that at 24–32 px | 0.084 (−0.220 to 0.401), n = 43 | 0.175 (−0.161 to 0.531), n = 52 | undecided | kept as a choice: beaker does worse there than the judges, see [Limits](#limits) |
| "No head to judge" instead of a verdict: right if over 20% of the headless birds that `now` calls sharp are not | | 77.3% (54.6–95.2), n = 22 | 52.9% (34.4–73.0), n = 34 | **passed** | kept |
| In `cull`, every head comes before any bird without: people prefer the headless photo in at most 20% | | 46.2% (19.2–74.9), n = 13 | 17.6% (0–43.4), n = 17 | undecided | kept; left to the evaluation of series |
| Head instead of the whole bird: AUC over 2 points higher | bird's box: AUC 0.880, 0.922 | 8.3 points (2.6–15.3), n = 105 | 4.5 (−0.2 to 10.0), n = 90 | undecided | kept, no claim |
| Blur instead of something simple: AUC over 2 points higher | PaQ-2-PiQ, the best on dev: 0.966, 0.933 | −2.6 points (−8.0 to 2.4), n = 122 | 2.5 (−3.8 to 9.6), n = 108 | undecided | kept, no claim |
| … among the crops of `inat` alone | the same | 1.4 (−6.0 to 10.8), n = 82 | 2.6 (−3.5 to 10.2), n = 107 | undecided | |
| Noise of 4: at most 10% go from sharp to blurred or back | | 1.0% (0–5.5), n = 99 | 0% (0–4.0), n = 90 | **passed** | kept |
| Noise of 10 | | 2.0% (0–7.1), n = 99 | 1.1% (0–6.2), n = 87 | **passed** | kept |
| JPEG quality 75 | | 0% (0–3.6), n = 100 | 0% (0–4.0), n = 90 | **passed** | kept |
| `beaker quality` prints the blur of a whole photo: must beat PaQ-2-PiQ by 0.02 in two of three sources | PaQ-2-PiQ: `bid` 0.50, 0.63; `spaq` 0.70, 0.60; `vizwiz` 0.91, 0.84 | 0.53; 0.53; 0.89, n = 158, 82, 144 | 0.37; 0.34; 0.85, n = 137, 81, 156 | **failed** | no longer printed |

Two numbers in the second column are those on dev and on test1.

**What the growing limits were good for** ([limits.py](limits.py)). On dev they gained on the large sharp
heads of `commons`: 36 of 40 right, against 30 with the same limits at any size. Test1 has one such head,
and there they called 15 of 39 soft heads blurred, against 6. So for large heads the question is open. The
plan says what happens then: the simpler rule stays until a part with large heads is opened.

## The three words

They are usable for people: the judges gave the same word in 84% of 262 dev crops and 85% of 281 in test1,
and never "sharp" against "blurred". The doubt is at the borders of "soft", where beaker has its errors too:
of the 77 heads in test1 that both judges called sharp or blurred, 3 are at the opposite end. So beaker keeps
the words, and the README calls them a hint.

## Labels

| Cohen's kappa between the judges | dev | test1 | |
|---|---|---|---|
| sharp, soft or blurred | 0.76 (0.69–0.82) | 0.78 (0.71–0.84) | used |
| which of two is sharper | 0.65 (0.53–0.75) | 0.57 (0.44–0.69) | used where both see the same difference |
| which of two to keep | 0.79 (0.69–0.87) | 0.79 (0.68–0.88) | used |
| is a head visible | 0.71 (0.63–0.78) | 0.72 (0.64–0.80) | used |
| something else is sharper | 0.83 (0.67–0.95) | 0.82 (0.67–0.94) | too few crops for a verdict |
| plumage | 0.70 (0.61–0.78) | 0.69 (0.61–0.77) | too few |
| cause of the blur | 0.52 (0.44–0.59) | 0.67 (0.60–0.74) | not used |
| visible noise | 0.31 (0.21–0.42) | 0.63 (0.51–0.74) | not used |

- **Controls of known truth.** Blurred on purpose, wide aperture (`dpdd`), camera shake (`realblur`) and "made
  blurred": 68 of 68 right on dev and on test1. The same picture twice: 5 of 8 and 4 of 8 said "same", so the
  judges sometimes see a difference where there is none. "Made sharp" is not counted, because half of those
  crops are not sharp (see the plan).
- **Asked twice**, the judges answered the same in 98 to 100%. They say that they remembered, so this does not
  show how steady they are.
- Two judges of the same kind may share a mistake. Their agreement is not proof that people agree.

### A person's labels

`uv run label.py person FOLDER --part dev` writes `data/dev-person.html`: 150 crops and 100 pairs that the
judges had too, in one file that works offline. Click or press a key; the page remembers where you were and
saves `dev-person.csv`. Put that into `labels/`, run `label.py read` again, and `score.py report` adds how far
the judges and beaker agree with the person.

## Constants

Each was switched off, halved and doubled on dev, in the `repaired` program
([constants.csv](results/constants.csv), made at commit 048e868). The numbers say by how much its kappa with
the judges, 0.747, changes.

| Constant | Off | Halved, doubled | Done |
|---|---|---|---|
| Denoising 1 px | −0.054 (−0.120 to 0.009), and noise of 10 changes 23 points more of the verdicts | −0.041, −0.152 | kept |
| Second blur 2 px | – | −0.003, −0.110 | kept, although 1 px has a better AUC on the labels, by 1.8 points (0.4–3.7): to take it would be tuning |
| Worst direction | −0.070 (−0.131 to −0.013) | – | kept |
| … and its 2% | −0.006; 8 of 1,047 verdicts change | 0, 0 | kept: a direction without edges has no ratio |
| Noise check: `NOISY` | −0.018 (−0.048 to 0.010); 7 of 1,047 birds go from sharp to blurred or back | −0.013, −0.008 | kept: without it, heads blurred by 8 px in noise of 10 have a blur of 9 instead of 99 ([synthetic](../../docs/blur-score/README.md#evidence)) |
| … blocks of 8 px, flattest tenth | – | −0.025, −0.021; −0.008, −0.014 | kept |
| `EVEN` | 0; one bird changes, and wrongly | 0, 0 | kept |
| `STRONGEST_NOISE` | nothing changes in 1,047 birds and 768 copies made worse | nothing | **removed** |
| `BLOWN_OUT`, `BLACK` | 0; none and one bird change | 0, 0 | kept: a bird blurred by 8 px before a plain background, in noise of 10, would have a blur of 42 or 28 instead of 99 (synthetic) |
| Smallest side 32 px | – | 0, +0.030 (−0.043 to 0.102); 8 points fewer and 27 points more of the crops without a verdict | kept |
| Middle of 60% | −0.175 (−0.269 to −0.078) | −0.138 at 30%, −0.096 at 80% | kept |

The four numbers of the growing limits each mattered there, but the test did not bear them out.

## Candidates

Question 7, on dev only ([dev-candidates.csv](results/dev-candidates.csv)), with the old limits, against the
whole head box:

| Measured | AUC on the labels | Pairs in order | Adopted by the plan's rule? |
|---|---|---|---|
| inner 60% | +0.025 (−0.005 to 0.067) | −0.020 (−0.104 to 0.064) | no; taken up as the repair of question 2 instead, where `repaired` passed on test1 |
| the eye | +0.020 (−0.017 to 0.064) | −0.080 (−0.220 to 0.059) | no |
| three times the eye | −0.001 (−0.010 to 0.007) | −0.100 (−0.185 to −0.020) | no |
| never "sharp" without a head | | | yes, and passed on test1 |

## Limits

- **The labels are by AI judges.**
- **Large, sharp heads are nearly missing from test1**, because 245 of its 248 `commons` photos had not been
  handed out by Wikimedia when it was opened. For the same reason ISO, focal length and the reviewers' words
  were looked at on dev only. There blur told "not sharp" from the rest at ISO 1600 and up (AUC
  0.87, 0.63–1.00) no worse than under 800 (0.71, 0.61–0.80).
- **Few crops per question.** The labels cover 135 heads with a verdict and 56 pairs in test1. Ten errors in
  33 mean 16 to 49%.
- **Heads of 32 to 53 px get no word**, although the judges agree on them. It is beaker that cannot tell: on
  heads of 27 to 53 px its limits would have a kappa with the judges of 0.35 in test1 (29 heads) and −0.18 on
  dev (16), against 0.73 and 0.71 between the judges ([limits.py](limits.py)).
- **A bird with a visible head always comes before one without** in `cull`. In 3 of 17 pairs in test1, and 6
  of 13 on dev, the judges would have kept the other one.
- **All bird photos are finished JPEGs from the web**, hardly any from a phone. Raw files and real bursts, where
  shots differ less, are not in the data.
- **What people see is not only blur.** A dark, smooth head has few edges to measure, and a photo of a screen
  has too many.

## What is still open

- A person's labels for 150 dev crops and 100 pairs, to know whether the judges see what people see.
- Test2, once its `commons` photos are there: whether limits should grow for large heads after all, and
  everything by ISO and focal length. It is also where any new idea for the order of pairs must be tested;
  71% leaves room.
- Test2 and test3 are closed. Nothing in them has been looked at.
