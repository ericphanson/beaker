# Sharpness: results

26 December 2026. [PLAN.md](PLAN.md) says what was asked, on which photos, and what counts as passing. The rules were
examined and repaired on dev, then test1 was opened, once; what that left open was asked of test2, also once, with
the rules of the detector, of sharpness and of series in one program ([record](OPENED.md)). Test3 was
used a day later by the [evaluation of culling](../cull/RESULTS.md), which also changed the order in `cull`.

Brackets hold 95% intervals, `n` counts heads, birds, pairs or squares. The sheets for test2 had more of what is rare,
and its shares are weighted accordingly. As planned, "test2" also has photos of test1 that no judge had seen: 34 single
birds, 6 more large heads, and 73 of the 268 pairs.

**The labels are by two AI judges** who worked alone and saw neither beaker's answer nor each other's. No person has
labelled anything for this evaluation, so its numbers are agreement with them. [How a person can](#a-persons-labels).
Two sources bring words of people with them, which say less ([below](#words-of-people)).

**The words changed on 30 December 2026.** Beaker now calls a head "sharp" or "blurred" only if this is clear, and says nothing about the
rest. The [third round](#third-round-when-to-say-nothing) chose and tested the limits. Everything else on this page is about the words of
beaker 0.7, "sharp", "soft" and "blurred", and about the measure, which is the same as before.

## In short

- **The measure works.** Beaker puts photos of the same place, blurred by a known amount, in the right order in 95 to
  100 of 100 cases on each part, and noise or JPEG compression hardly ever turns "sharp" into "blurred".
- **The words are a hint, not a judgement.** The program that was opened missed two of the plan's four limits: of the
  heads that both judges call sharp, it called a quarter soft, and it agrees with the judges far less than they with
  each other. A sharp head is almost never "blurred" (1 of 186), a blurred one rarely "sharp" (1 in 30).
- **New: in a large head an edge may be wider.** This met the plan's condition, but [only just](#how-firm-that-is). Of
  the sharp heads from 200 pixels, 1 in 10 is now "soft", instead of 1 in 5. For smaller heads the same rule is not
  shown to be better. They keep their limits, and there 1 in 3 is "soft".
- **The width of the edges puts the sharper of two photos first in 78% of pairs**, under the limit of 85%, and the one
  that the judges would keep in 61%. With the detail across the head, size / width of the edges, that is 73%. `beaker
  cull` went by the width until 27 December, and [now goes by size / width](../cull/RESULTS.md#ranking-the-shots-of-a-series).

## Third round: when to say nothing

Beaker 0.7 labeled every head as "sharp", "soft" or "blurred", so two shots that look the same could get different labels if their blur was
close to a limit. Now a head is "sharp" if its [detail](../../docs/blur-score/README.md#labels) (√size / edge width) is at least 20, and
"blurred" if it is at most 3. The [plan](PLAN.md#third-round) says how we chose these limits on 978 labeled heads, so that each word would be
right in 95% of the cases. A word is right if both labels of the head are the same as this word. Heads with two different labels are not counted.

We tested the limits [once](OPENED.md), on photos by photographers who did not contribute to the choice:

| | "sharp" is right | "blurred" is right |
|---|---|---|
| **Now** | **94%** (87 to 99), n = 88 | **92%** (75 to 100), n = 26 |
| Beaker 0.7, same photos | 72% (64 to 79), n = 188 | 64% (50 to 76), n = 58 |
| Now, on the validation photos | 95% (88 to 99), n = 97 | 98% (83 to 100), n = 31 |
| Now, with the labels from `cull/` | 94% (85 to 99), n = 70 | 3 heads |
| Now, with the new labels | 100% (82 to 100), n = 18 | 91% (72 to 100), n = 23 |

By the plan's criteria, both words are **undecided**: the estimates are below 95%, but not below 90%, where a word would have failed. The
intervals are wide enough to include both. In this case, the plan keeps the words, and the README states how often they are right.

**How often beaker says something.** These shares are weighted, because the samples contain more of the rare heads than ordinary photos do:

| | Photos from `cull/` | New photos, mostly from iNaturalist |
|---|---|---|
| Heads called sharp | 18% (12 to 27) | 5% (1 to 15) |
| Heads called blurred | 5% (0 to 11) | 6% (2 to 17) |
| Heads without a word | 77% | 88% |
| Of the heads that are sharp to both judges, called sharp | 54% (45 to 63); beaker 0.7: 88% | 24% (6 to 55); beaker 0.7: 91% |
| Of the heads that are blurred to both judges, called blurred | 20% (0 to 51); beaker 0.7: 81% | 27% (8 to 56); beaker 0.7: 54% |

So beaker now misses most of the blurred heads and at least half of the sharp ones. This is the price of fewer mistakes. The detail is still
shown for each of them.

**The size of the head matters for "sharp".** All 67 heads of 400 pixels or more that beaker called sharp were sharp to the judges, too (95 to
100%). Of the 21 smaller ones, only 16 were. No head under 100 pixels was called sharp, and none of 400 pixels or more was called blurred.

**The mistakes.** Five heads were wrongly called sharp. Three of them look soft to the judges, one of which is strongly sharpened and another one
very noisy. The other two are blurred to the judges, and this is the worst kind of mistake: one shows a dark bird with so much noise that beaker
takes it for detail, and the other one a bird with motion blur in a grainy photo. The two heads that were wrongly called blurred have hardly
any edges in the middle: a white gull from behind, and a blackbird against the light.

**About this test**

- The photos are not entirely new. [`cull/`](../cull/OPENED.md) had opened them for another question, as the plan explains, and the labels for
  272 of the 357 heads come from there. We did not use them to choose the limits.
- A single AI model labeled the other 85 heads, twice, in a different order and mirrored the second time. It gave the same word to 81 of them.
  Mixed in were 24 heads that the judges of the first two rounds had labeled. It used the same word as they did in 39 of 48 cases, and in the
  other 9, it was one step away. No person has checked any of these labels.
- There were fewer new heads with a word than planned (18 sharp and 24 blurred ones, instead of 80 each), because the unseen photos don't have
  more. That is why the interval for "blurred" is wide.

`uv run words.py report` prints all numbers, and [words-test3.csv](results/words-test3.csv) and
[words-validation.csv](results/words-validation.csv) contain them by size and source.

## What beaker does

This table is about the first two rounds. The two limits for the words are [new](#third-round-when-to-say-nothing).

| | Beaker 0.6.1 | Since beaker 0.7 |
|---|---|---|
| Measured of a head | its box | the middle 60% of its width and height |
| Sharp up to an edge width of | 0.09·√side, at least 1.26 px | 1.2 px, a blur of 43 |
| Blurred from | 0.18·√side, at least 1.76 px | 1.9 px, a blur of 63 |
| In a head of over 200 px | | both widths times (size / 200 px)^¼: 1.4 and 2.3 px at 400 px. Size is the root of width times height of the head's box |
| `blur` of such a head | goes by the width in pixels | is what the edges would have in a head of 200 px, so that 43 and 63 hold for every head. `pixels` / `resolved` in the JSON is the plain width |
| Head under 32 px in the middle, 54 px in all | under 32 px in all | "too small to judge", with its blur |
| A bird without a visible head | judged by its whole box | "no head to judge", with its blur |
| Order in `cull` | by blur | heads before birds without one, then the narrower edges in pixels, whatever the size; since 27 December [by size / width](../cull/RESULTS.md#ranking-the-shots-of-a-series) |
| `beaker quality` | prints blur beside the score | prints the score; blur stays in the JSON |
| Regions as even as noise but stronger, such as grass in focus | texture (`STRONGEST_NOISE`) | taken for noise: a blur of 100 |

## The words

### What they are worth

The plan's limits are for all heads, and the program that was opened had 1.2 and 1.9 px for every size. Adding test1
is nearly fair, as the plan says: the two limits were taken after it was open, from three candidates that did about as
well there.

| When opened | Limit | test2 | with test1 | Verdict |
|---|---|---|---|---|
| Sharp to both judges, not "sharp" | 20% | 25.6% (18.4–33.2), n = 153 | 26.4% (20.2–33.3), n = 186 | **failed** |
| Sharp to both, "blurred" | 5% | 0% (0–2.4), n = 153 | 0.5% (0–3.0), n = 186 | **passed** |
| Blurred to both, "sharp" | 10% | 3.3% (0.5–10.5), n = 83 | 3.6% (1.0–9.1), n = 127 | undecided; passed with test1 |
| Kappa with a judge, below that between the judges | 0.15 | 0.337 (0.271–0.403), n = 460 | 0.312 (0.257–0.373), n = 594 | **failed** |

So the README calls the words a hint and gives the shares. With the words of now, which differ from 200 px up:

| Now | test2 | with test1 | … from 200 px | … smaller |
|---|---|---|---|---|
| Sharp to both, not "sharp" | 19.1% (12.7–26.2), n = 153 | 20.5% (14.9–27.0), n = 186 | 10.3% (5.3–17.7), n = 107 | 34.3% (23.9–45.9), n = 79 |
| Sharp to both, "blurred" | 0% (0–2.4), n = 153 | 0.5% (0–3.0), n = 186 | 0.9% (0–5.1), n = 107 | 0% (0–4.6), n = 79 |
| Blurred to both, "sharp" | 3.3% (0.5–10.5), n = 83 | 3.6% (1.0–9.1), n = 127 | 0% (0–18.5), n = 21 | 4.5% (1.3–11.0), n = 106 |
| Kappa with a judge, below that between the judges | 0.314 (0.249–0.381), n = 460 | 0.291 (0.235–0.350), n = 594 | | |

**This is not a second test.** The words of now were taken because test1 and test2 spoke for them, so these numbers may
flatter them. Even so the kappa misses its limit, and the first row does not meet its own: 19.1% is undecided, and
20.5% misses it. The README quotes the last three columns.

What a word means, among the heads of test2 that both judges call the same. It depends on how many sharp heads there are;
the photos of a careful photographer have more.

| Beaker says | sharp to both | soft to both | blurred to both | n |
|---|---|---|---|---|
| "sharp" | 66% (59–74) | 32% (25–39) | 2% (1–6) | 182 |
| "soft" | 17% (11–24) | 63% (54–71) | 20% (14–28) | 157 |
| "blurred" | 0% (0–6) | 28% (17–41) | 72% (59–83) | 70 |

**No word**, because the head is small or not found, get 6.7% (2.1–12.1) of 195 birds that both judges call sharp, 33%
(25–40) of 264 soft ones, and 39% (31–48) of 177 blurred ones, on test2 and test1.

The judges themselves can use the three words: they gave the same one in 84%, 85% and 87% of the crops of dev, test1 and
test2, and never said "sharp" against "blurred".

### Limits that grow with the head

The question came from a burst of the author's. The candidate was made on dev and test1 and frozen: limits times (size /
200 px)^¼, looser in larger heads, stricter in smaller ones. Each half was tested apart on the heads in which it gives
another word than the fixed limits. "Nearer" says by how many words on average it is closer to the judges.

| | Nearer to the judges | `inat` alone | Sharp to both, not "sharp" | Condition of the plan |
|---|---|---|---|---|
| Heads from 200 px | **+0.33 (0.03 to 0.62)**, n = 33: nearer in 19, farther in 8 | +0.35 (−0.05 to 0.68), n = 20 | −10.2 points (−16.7 to −4.8) | **met**: nearer by an interval above 0, by the estimate in `inat` too, and none of 13 blurred heads is "sharp" |
| Smaller heads | +0.18 (−0.02 to 0.37), n = 91: nearer in 49, farther in 33 | | +8.8 points (1.9 to 16.2) | **not met**: not shown to be nearer, and more sharp heads are called soft |

So the size counts from 200 px up, and smaller heads keep the fixed limits. For those the matter is undecided, not
refuted: kappa would gain 0.063 (0.008–0.121), because blurred and soft heads would be called more strictly.

Before and after, for all heads with a word. Dev and test1 chose the rule, so only test2 is a test.

| | dev | test1 | test2 | difference on test2 |
|---|---|---|---|---|
| Sharp to both, not "sharp" | 21.7 → 11.7%, n = 60 | 30.3 → 27.3%, n = 33 | 25.6 → 19.1%, n = 153 | −6.5 points (−10.6 to −2.8) |
| … heads from 200 px | 20.9 → 7.0%, n = 43 | 4 → 3 of 10 | 18.5 → 8.3%, n = 97 | −10.2 (−16.7 to −4.8) |
| Sharp to both, "blurred" | 1.7 → 0% | 3.0 → 3.0% | 0 → 0% | 0 |
| Blurred to both, "sharp" | 0 → 0%, n = 36 | 4.5 → 4.5%, n = 44 | 3.3 → 3.3%, n = 83 | 0 |
| Kappa with a judge | 0.628 → 0.686 | 0.617 → 0.635 | 0.532 → 0.555 | +0.023 (0.004 to 0.044) |

An earlier form, limits that grow with √side in all heads, was fitted on dev in the first round and failed on test1: a
kappa of 0.613 against 0.615 for fixed limits. It called 15 of 39 soft heads blurred, the fixed limits 6.

### How firm that is

The condition was met by a hair: the interval begins at 0.03 words, about what one head of 33 weighs. And the protocol
was broken: 4 of the 33 heads are by photographers whose other photos the judges saw in the first round, from which
the rule was made. The plan names test1 as the source of these heads, but does not mention the photographers.

| Heads from 200 px in which the rules differ | Nearer to the judges |
|---|---|
| All, as the plan counts | +0.33 (0.03 to 0.62), n = 33 |
| Without those 4 | +0.34 (0.00 to 0.65), n = 29 |
| Photos of test2 alone | +0.35 (−0.05 to 0.70), n = 23 |

The gain is about the same each time, but neither of the smaller samples alone would have met the condition. These numbers were
calculated after the opening, so they decide nothing: the rule stays, as the frozen plan says. What speaks for it beside
test2 is dev and test1, which chose it (+0.71). It is likely, not proven, and the first rule to test on new photos.

### The change of the first round

The middle of the head and the fixed limits, against beaker 0.6.1, on the heads that got a word from both
([after.py](after.py)):

| | dev, before | dev, after | difference | test1, before | test1, after | difference |
|---|---|---|---|---|---|---|
| Blurred, "sharp" to beaker | 6 of 38 | 0 | −16 points (−29 to −5) | 1 of 44 | 2 | +2 (−5 to 11) |
| Sharp, not "sharp" | 7 of 60 | 13 | +10 (2 to 18) | 9 of 33 | 10 | +3 (−10 to 17) |

On dev fewer blurred heads passed for sharp, and more sharp ones were called soft; the limits for large heads now undo
most of the latter. On test1 neither was shown.

## Which of two photos

### By what to order them

On test2, pairs in which both judges give the same answer. "Sharper" asks which head is sharper, "keep" which photo
they would keep.

| In the right order | n | by width, as then | size / width, as now | difference |
|---|---|---|---|---|
| Sharper, all pairs; limit 85% | 101 | 77.9% (68.2–86.3), **failed** | | |
| Sharper, both with a head | 93 | 78.5% (68.8–86.5) | 81.7% (72.4–89.0) | +3.2 points (−6.7 to 13.4) |
| Keep, both with a head | 213 | 60.6% (53.6–67.5) | 72.8% (66.0–79.0) | **+12.2 (6.5 to 18.0)** |
| … heads that differ in size by over a quarter | 86 | 54.7% (43.5–65.4) | 83.7% (74.2–91.0) | +29.1 (18.1 to 40.2) |
| … heads of about the same size | 127 | 64.6% (55.6–73.8) | 65.4% (56.4–73.6) | +0.8 (−5.5 to 6.4) |

**The evidence is for size / width.** It agrees more often with what the judges would keep, and nothing shows that it
agrees less with what they call sharper. The gain is all in pairs in which one head is larger. The [evaluation of
series](../series/RESULTS.md#width-or-detail) kept the width at first; that of [culling](../cull/RESULTS.md#ranking-the-shots-of-a-series)
replaced it with size / width. Limits that grow with the head are no better order than the width (78.5% and 62.4%).

Of the 73 pairs from test1, 65 are by photographers whose other photos the judges saw in the first round. Without them
the result is the same: the width puts the sharper one first in 78.1% (66.9–88.1) of 80 pairs, and size / width agrees
more often with "keep", by 10.7 points (3.9 to 18.1), n = 159.

On dev and test1 the width was right in 79.0% (66.3–90.0) of 50 pairs and 75% of 56 (42, after the [order of small
heads](#what-the-check-changed) was repaired), and missed the limit of 85% there too. PaQ-2-PiQ and the variance of
the Laplacian did no better on both.

### When the order is a coin toss

Two shots with a head each, all three parts, by how far they are apart. A share whose interval holds 50% is a coin
toss. This decides nothing.

| Difference in blur | sharper: right | keep: right | the judges see no difference |
|---|---|---|---|
| under 2.5 | 60% (43–75), n = 40, coin toss | 62% (50.3–72.5), n = 81 | 37% of 98 |
| 2.5 to 5 | 61% (36–83), n = 18, coin toss | 55% (42–68), n = 62, coin toss | 55% of 75 |
| 5 to 10 | 79% (64–92), n = 39 | 65% (54–74), n = 93 | 41% of 114 |
| 10 to 20 | 85% (72–96), n = 47 | 61% (51–71), n = 101 | 28% of 116 |
| 20 and up | 91% (78–98), n = 44 | 74% (60–85), n = 57 | 14% of 65 |

| Times the detail, by size / width | sharper: right | keep: right |
|---|---|---|
| under 1.1 | 50% (31–69), n = 28, coin toss | 51% (40–63), n = 76, coin toss |
| 1.1 to 1.25 | 71% (56–84), n = 45 | 67% (57–76), n = 106 |
| 1.25 to 1.5 | 88% (74–98), n = 42 | 81% (71–89), n = 83 |
| 1.5 to 2 | 86% (71–95), n = 42 | 84% (74–92), n = 77 |
| 2 and up | 94% (79–100), n = 31 | 92% (81–98), n = 52 |

Keeping both shots when their blur is close was tried in the first round and lost hardly fewer of the sharper ones.

## Rule by rule

What was not asked of test2 stands as test1 left it. `repaired` is the program that was frozen for test1, 0.6.1 the
one before this evaluation. Numbers are from [dev.csv](results/dev.csv), [test1.csv](results/test1.csv),
[test2.csv](results/test2.csv) and, for the words of now, [after-test2.csv](results/after-test2.csv).

| Rule | dev | test1 | test2 | Verdict | State |
|---|---|---|---|---|---|
| Less blur is sharper: squares that differ by 2 px or more, at least 95% right | 98.5% (97.2–99.8), n = 687 | 99.9% (99.2–100), n = 727 | 99.5% (98.8–100), n = 830 | **passed** twice | kept |
| … by 1 to 2 px, at least 80% | 100% (98.6–100), n = 262 | 97.7% (95.1–99.3), n = 263 | 95.0% (88.9–100), n = 179 | **passed** twice | kept |
| … pairs of birds, at least 85% | 79.0% (66.3–90.0), n = 50 | 71.4% (57.8–83.3), n = 56 | 77.9% (68.2–86.3), n = 101 | **failed** twice | kept, since nothing else did better in this; README gives the share |
| Edges may be wider in heads from 200 px: nearer to the judges | chose the rule | chose the rule | +0.33 words (0.03–0.62), n = 33 | **passed**, [only just](#how-firm-that-is) | new |
| … and narrower in smaller heads | | | +0.18 (−0.02 to 0.37), n = 91 | undecided | not adopted |
| At most 20% of the sharp are not "sharp" | 11.7% (4.6–22.6), n = 60 | 27.3% (12.9–45.5), n = 33 | 25.6% when opened; 19.1% (12.7–26.2) now, n = 153 | **failed**; undecided for the words of now | README gives the shares |
| At most 5% of the sharp are "blurred" | 0% (0–6.0), n = 60 | 3.0% (0–15.8), n = 33 | 0% (0–2.4), n = 153 | **passed** | |
| At most 10% of the blurred are "sharp" | 0% (0–9.7), n = 36 | 4.5% (0–15.5), n = 44 | 3.3% (0.5–10.5), n = 83 | undecided | |
| Kappa at most 0.15 below that between the judges | 0.158 (0.074–0.244), n = 151 | 0.210 (0.104–0.323), n = 134 | 0.337 when opened; 0.314 (0.249–0.381) now, n = 460 | **failed** twice | README: "a hint, not a judgement" |
| "Too small" under 32 px, since people cannot tell there either: kappa between the judges at 48–64 px less that at 24–32 px | 0.084 (−0.220 to 0.401), n = 43 | 0.175 (−0.161 to 0.531), n = 52 | | undecided | kept as a choice: beaker does worse there than the judges, see [Limits](#limits) |
| "No head to judge" instead of a word: right if over 20% of the headless birds that 0.6.1 calls sharp are not | 77.3% (54.6–95.2), n = 22 | 52.9% (34.4–73.0), n = 34 | | **passed** | kept |
| In `cull`, every head comes before any bird without: people prefer the headless photo in at most 20% | 46.2% (19.2–74.9), n = 13 | 17.6% (0–43.4), n = 17 | | undecided | kept |
| Judges see no difference: blur apart by over 15 in at most 10% | 15.4% (5.1–30.5), n = 39 | 3.3% (0–17.2), n = 30 | | undecided | |
| `cull` keeps both if blur differs by under 5: the sharper photo is lost less often | −7.9 points (−15.5 to −1.1), n = 89 | −3.5 (−11.5 to 4.7), n = 86 | | undecided | not adopted: one is kept |
| Head instead of the whole bird: AUC over 2 points higher | 8.3 points (2.6–15.3), n = 105 | 4.5 (−0.2 to 10.0), n = 90 | | undecided | kept, no claim |
| Blur instead of PaQ-2-PiQ, the best simple measure on dev: AUC over 2 points higher | −2.6 points (−8.0 to 2.4), n = 122 | 2.5 (−3.8 to 9.6), n = 108 | | undecided | kept, no claim |
| … among the crops of `inat` alone | 1.4 (−6.0 to 10.8), n = 82 | 2.6 (−3.5 to 10.2), n = 107 | | undecided | |
| Noise of 4: at most 10% go from sharp to blurred or back | 1.0% (0–5.5), n = 99 | 0% (0–4.0), n = 90 | | **passed** | kept |
| Noise of 10 | 3.0% (0–8.6), n = 99 | 2.3% (0–8.0), n = 88 | | **passed** | kept |
| JPEG quality 75 | 0% (0–3.6), n = 100 | 0% (0–4.0), n = 90 | | **passed** | kept |
| `beaker quality` prints the blur of a whole photo: must beat PaQ-2-PiQ by 0.02 in two of three sources | `bid` 0.53 against 0.50; `spaq` 0.53, 0.70; `vizwiz` 0.89, 0.91 | 0.37, 0.63; 0.34, 0.60; 0.85, 0.84 | | **failed** | no longer printed |

The rows on words, noise and JPEG are calculated with the limits of now, from what the programs measured at the time.
At the opening of test1 the words were judged with limits that grow with √side and noise of 10 stood at 1.1% (0–6.2);
the verdicts were the same, but for the blurred called sharp, which had passed with none of 44.

**Two rules that were frozen for test1 named different limits.** "Whichever of the three programs has the highest
kappa stays" named the middle of the head with the limits of 0.6.1 (0.6145, against 0.6129 for `repaired` and 0.5347
for 0.6.1). "The same limits at any size" had 0.6150 and was taken as the simpler.

## Words of people

Photographers on iNaturalist wrote "blurry" about some of their photos, and reviewers on Commons "not sharp". They
speak of the whole photo, and a photographer who says nothing may still find it blurred. The chance that blur puts
such a photo above one without the word (AUC), and the same for PaQ-2-PiQ:

| | dev | test1 |
|---|---|---|
| Photographers | 0.714; 0.696; difference 0.018 (−0.037 to 0.076), n = 447 | 0.772; 0.683; 0.089 (0.036–0.141), n = 461 |
| Reviewers | 0.754; 0.684; 0.070 (−0.033 to 0.158), n = 185 | too few photos |

## Labels

| Cohen's kappa between the judges | dev | test1 | test2 | |
|---|---|---|---|---|
| sharp, soft or blurred | 0.76 (0.69–0.82) | 0.78 (0.71–0.84) | 0.80 (0.76–0.85) | used |
| which of two is sharper | 0.65 (0.53–0.75) | 0.57 (0.44–0.69) | 0.65 (0.57–0.73) | used where both see the same difference |
| which of two to keep | 0.79 (0.69–0.87) | 0.79 (0.68–0.88) | 0.77 (0.70–0.84) | used |
| is a head visible | 0.71 (0.63–0.78) | 0.72 (0.64–0.80) | 0.78 (0.71–0.83) | used |
| something else is sharper | 0.83 (0.67–0.95) | 0.82 (0.67–0.94) | 0.81 (0.70–0.91) | too few crops for a verdict |
| plumage | 0.70 (0.61–0.78) | 0.69 (0.61–0.77) | 0.73 (0.65–0.80) | too few |
| cause of the blur | 0.52 (0.44–0.59) | 0.67 (0.60–0.74) | 0.61 (0.55–0.66) | not used |
| visible noise | 0.31 (0.21–0.42) | 0.63 (0.51–0.74) | 0.56 (0.48–0.63) | not used |

- **Controls of known truth.** Blurred on purpose, wide aperture (`dpdd`), camera shake (`realblur`) and "made
  blurred": 68 of 68 right on dev, 68 of 68 on test1, 72 of 72 on test2. There, 12 of 12 answers noticed a blur of 2
  px that only the piece at full size shows, and 23 of 24 called heads made sharp "sharp". The same picture twice: 5
  of 8, 4 of 8 and 7 of 8 said "same", so the judges sometimes see a difference where there is none.
- **Asked twice**, the judges answered the same in 96 to 100%. They say that they remembered, on test2 even though the
  second time was mirrored and half a set later. So this does not show how steady they are.
- **The judges of test2 opened nothing but their sheets and the questions**, by the logs of their work, and began
  after the plan was frozen.
- Two judges of the same kind may share a mistake. Their agreement is not proof that people agree.

### A person's labels

`uv run label.py person FOLDER --part dev` writes `data/dev-person.html`: 150 crops and 100 pairs that the
judges had too, in one file that works offline. Click or press a key; the page remembers where you were and
saves `dev-person.csv`. Put that into `labels/`, run `label.py read` again, and `score.py report` adds how far
the judges and beaker agree with the person.

## Constants

Each was switched off, halved and doubled on dev, in the `repaired` program ([constants.csv](results/constants.csv),
made at commit 048e868). The numbers say by how much its kappa with the judges, 0.747, changes.

| Constant | Off | Halved, doubled | Done |
|---|---|---|---|
| Denoising 1 px | −0.054 (−0.120 to 0.009), and noise of 10 changes 23 points more of the verdicts | −0.041, −0.152 | kept |
| Second blur 2 px | – | −0.003, −0.110 | kept, although 1 px has a better AUC on the labels, by 1.8 points (0.4–3.7): to take it would be tuning |
| Worst direction | −0.070 (−0.131 to −0.013) | – | kept |
| … and its 2% | −0.006; 8 of 1,047 verdicts change | 0, 0 | kept: a direction without edges has no ratio |
| Noise check: `NOISY` | −0.018 (−0.048 to 0.010); 7 of 1,047 birds go from sharp to blurred or back | −0.013, −0.008 | kept: without it, heads blurred by 8 px in noise of 10 have a blur of 9 instead of 99 ([synthetic](../../docs/blur-score/README.md#evidence)) |
| … blocks of 8 px, flattest tenth | – | −0.025, −0.021; −0.008, −0.014 | kept |
| `EVEN` | 0; one bird changes, and wrongly | 0, 0 | kept |
| `STRONGEST_NOISE` | no verdict changes in 1,047 birds and 768 copies made worse. But the blur of one bird without a head goes from 34 to 100, that of one sharp square from 40 ([after.py](after.py)), and that of the grass in `example.jpg` from 8 | nothing | **removed**, as the plan says, and with it the test on that grass |
| `BLOWN_OUT`, `BLACK` | 0; none and one bird change | 0, 0 | kept: a bird blurred by 8 px before a plain background, in noise of 10, would have a blur of 42 or 28 instead of 99 (synthetic) |
| Smallest side 32 px | – | 0, +0.030 (−0.043 to 0.102); 8 points fewer and 27 points more of the crops without a verdict | kept |
| Middle of 60% | −0.175 (−0.269 to −0.078) | −0.138 at 30%, −0.096 at 80% | kept |

The two constants for large heads, from [before-test2.csv](results/before-test2.csv) on dev and test1: the exponent
that fits the judges best is 0.33 (0.24–0.43), and ¼ is the round number in that range. Of 100, 150, 200, 250 and 300
px, 200 has the highest kappa. Test2 tested them only as they are.

## Candidates

Question 7, on dev only ([dev-candidates.csv](results/dev-candidates.csv)), with the limits of 0.6.1, against the
whole head box:

| Measured | AUC on the labels | Pairs in order | Adopted by the plan's rule? |
|---|---|---|---|
| inner 60% | +0.025 (−0.005 to 0.067) | −0.020 (−0.104 to 0.064) | no; taken up as the repair of question 2 instead, where `repaired` passed on test1 |
| the eye | +0.020 (−0.017 to 0.064) | −0.080 (−0.220 to 0.059) | no |
| three times the eye | −0.001 (−0.010 to 0.007) | −0.100 (−0.185 to −0.020) | no |
| never "sharp" without a head | | | yes, and passed on test1 |

Two limits for PaQ-2-PiQ, fitted on dev, make three words too. Their kappa is 0.695 on dev and 0.474 on test1, below
`repaired` by 0.139 (0.040–0.240).

## Limits

- **The labels are by AI judges.**
- **The words of now have no test of their own.** Test2 decided for them, [only just](#how-firm-that-is), and also gives
  their shares.
- **Smaller heads are judged too strictly**, and beaker has no better rule for them. The stricter limits tried on
  test2 would have made this worse.
- **Few large blurred heads.** Test2 has 13 that both judges call blurred. None was "sharp", but up to 27% could be.
  The wider limits rest on 33 heads in which they differ from the old ones.
- **Most photos of `commons` are missing**, 197 of 250 in test2, because Wikimedia does not hand them out. So ISO,
  focal length and the reviewers' words were looked at on dev only. There blur told "not sharp" from the rest at ISO
  1600 and up (AUC 0.87, 0.63–1.00) no worse than under 800 (0.71, 0.61–0.80). In test2, 36 `commons` photos of test1
  stand in that nobody had seen.
- **All bird photos are finished JPEGs from the web**, hardly any from a phone. Raw files and real bursts, where shots
  differ less, are not in the data.
- **The words depend on how many pixels the photo has.** At half the size, 16% of 73 dev heads and 40% of 43 in test1
  get another word.
- **Squares that blur explains badly were left out**: flat ones, and ones where something moved. Of those that differ
  by 2 px or more, 87% of 137 on dev, 90% of 100 in test1 and 95% of 151 in test2 are in the right order; by 1 to 2
  px, 94% of 72, 92% of 39 and 95% of 60. The squares come from about 20 places in each part.
- **Heads of 32 to 53 px get no word**, although the judges agree on them. It is beaker that cannot tell: on heads of
  27 to 53 px its limits would have a kappa with the judges of 0.35 in test1 (29 heads) and −0.18 on dev (16), against
  0.73 and 0.71 between the judges ([limits.py](limits.py)).
- **A bird with a visible head always comes before one without** in `cull`. In 3 of 17 pairs in test1, and 6 of 13 on
  dev, the judges would have kept the other one.
- **The order goes by another number than the words.** Of a photo with several heads, and of a series, the one with
  the most edge widths across the head comes first, though another may have a lower `blur`.
- **What people see is not only blur.** A dark, smooth head has few edges to measure, and a photo of a screen has too
  many.

## What the check changed

After test1 was open, its numbers were recomputed with separate code. No limit was chosen by it.

- **`cull` put small heads too far back**, after birds without a visible head, although the plan says that every head
  comes first. In the 5 dev pairs and 8 test1 pairs of this kind the judges kept the headless bird 2 and 2 times. With
  every head first, 42 of 56 pairs of test1 are in the right order instead of 40; dev stays the same. That is a
  repair, not a test. Since then the evaluation of series has also taken out that small heads go by their size: they
  go by the width of their edges, like the others.
- **The gain by the middle of the head was overstated**: it came in part from birds that no longer get a word. Hence
  the table of heads with a word from both programs.

After test2 was open, `second.py after` was written for the tables above. It decided nothing. `second.py check`
compares the program as it became with the one that was tested: it measures the same width on all
1,759 birds of test2, gives each the word of the plan's rule, another one than before to 27, and `cull` keeps the same
photo in all 268 pairs. That was before `cull` went by size / width.

The second round was recomputed with separate code too, from the judges' own files, and every number held. The check
found the photographers who occur in both rounds, and added to `second.py after` what is left without them. It changed
no rule.

## What is still open

- A person's labels for 150 dev crops and 100 pairs, to know whether the judges see what people see.
- Whether anything serves smaller heads better. Test3 has been opened for [culling](../cull/RESULTS.md), so this needs
  new photos.
