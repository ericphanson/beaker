# When the test set was used

In the first test, the judges saw the birds of both parts mixed. Their answers about the test birds were kept outside the repository
until the limits, the program's verdicts and the script that scores them had been committed.

| Date | Birds | Program | Plan and script | Result |
|---|---|---|---|---|
| 2026-12-28, 08:18 UTC | test: 171 in ordinary photos, 136 in others | today's rules: 1cb0024, new limits: 8d613e3 | 1afcac5 | Today's rules passed questions 1 to 3. The new limits did not pass question 4: 2.5 fewer corrections in ordinary photos, but the interval, from 5.5 fewer to 0.4 more, includes 0. Today's limits stay. [Numbers](results/test.md) |
| 2026-12-28, 13:58 UTC | 265 birds in new photos by 213 people, for [choosing one bird of each species](PLAN.md#choosing-one-bird-of-each-species) | abafb65, which contains today's rules, the new ones, and the choice of f6ba460 | abafb65 | The new rules did not pass question 1: 2.8 points fewer species shown with a missing part, but the interval, from 6.6 fewer to 0.5 more, includes 0. Question 2 passed, question 3 did not. Today's rules stay. [Numbers](results/choice-test.md) |
| 2026-12-28, 20:26 UTC | the 107 birds of test in ordinary photos that a collage keeps, 75 with an eye, for [eyes in prints](PLAN.md#eyes-in-prints) | 510a860, compared to 5679f8a | 510a860 | The new eyes did not pass: the judges found them truer in 57% of the pairs, but both intervals include 50%, and liked them less. [Numbers](RESULTS.md#eyes-in-prints) |

After the first opening, we added the table of the judges' reasons for today's rules to the output of `score.py`. Nothing else in it changed.

After the second opening, we found [two mistakes](RESULTS.md#two-mistakes-in-the-evaluation-program) in `choose.rs`, the program that
makes the choices. We corrected them, ran it again on the same photos, and scored its choices with the same answers. Question 1 did not
pass this time either. `choice.py` got the option `--unjudged` for two birds that no judge had seen. Apart from that, the scoring did not
change, and it still gives the numbers of the opening for the choices of that time.
