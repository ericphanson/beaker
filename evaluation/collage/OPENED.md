# When the test set was used

In the first test, the judges saw the birds of both parts mixed. Their answers about the test birds were kept outside the repository
until the limits, the program's verdicts and the script that scores them had been committed.

| Date | Birds | Program | Plan and script | Result |
|---|---|---|---|---|
| 2026-12-28, 08:18 UTC | test: 171 in ordinary photos, 136 in others | today's rules: 1cb0024, new limits: 8d613e3 | 1afcac5 | Today's rules passed questions 1 to 3. The new limits did not pass question 4: 2.5 fewer corrections in ordinary photos, but the interval, from 5.5 fewer to 0.4 more, includes 0. Today's limits stay. [Numbers](results/test.md) |
| 2026-12-28, 13:58 UTC | 265 birds in new photos by 213 people, for [choosing one bird of each species](PLAN.md#choosing-one-bird-of-each-species) | abafb65, which contains today's rules, the new ones, and the choice of f6ba460 | abafb65 | The new rules did not pass question 1: 2.8 points fewer species shown with a missing part, but the interval, from 6.6 fewer to 0.5 more, includes 0. Question 2 passed, question 3 did not. Today's rules stay. [Numbers](results/choice-test.md) |
| 2026-12-28, 20:27 UTC | the 107 birds of test in ordinary photos that a collage keeps, 75 with an eye, for [eyes in prints](PLAN.md#eyes-in-prints) | 510a860, compared to 5679f8a | 510a860 | The new eyes did not pass: the judges found them truer in 57% of the pairs, but both intervals include 50%, and liked them less. [Numbers](RESULTS.md#eyes-in-prints) |
| 2026-12-28, 20:45 UTC | the largest bird in the first photo of 130 people in `species.csv`, 67 pairs for each print, for the [second version](PLAN.md#the-second-version) of the eyes | 31f03e6, compared to 5679f8a | 31f03e6 | Engraving passed: truer in 76% of the pairs, nicer in 56%. "One line" did not: truer in 66%, nicer in 39%. [Numbers](RESULTS.md#eyes-in-prints) |
| 2026-12-28, 20:57 UTC | the same for the other 85 people, 34 pairs, for the [third version](PLAN.md#the-third-version-of-one-line) of "One line" | fda673f, compared to 5679f8a | fda673f | It did not pass: truer in 56% of the pairs, with an interval that includes 50%, and nicer in 22%. The author of beaker saw seven of the pairs and chose the new version anyway. [Numbers](RESULTS.md#eyes-in-prints) |

After the first opening, we added the table of the judges' reasons for today's rules to the output of `score.py`. Nothing else in it changed.

After the second opening, we found [two mistakes](RESULTS.md#two-mistakes-in-the-evaluation-program) in `choose.rs`, the program that
makes the choices. We corrected them, ran it again on the same photos, and scored its choices with the same answers. Question 1 did not
pass this time either. `choice.py` got the option `--unjudged` for two birds that no judge had seen. Apart from that, the scoring did not
change, and it still gives the numbers of the opening for the choices of that time.

For the eyes in prints, `eyes.rs` read `birds.csv` in the first test. Since then it takes the largest bird of any photo. `eyes.py` drew the
sheets of the third test in commit 8751e3b, which only added a way to compare one print. The scoring did not change.
