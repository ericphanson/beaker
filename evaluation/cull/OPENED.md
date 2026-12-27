# Openings of the sealed parts

A part is opened once, for all questions of [PLAN.md](PLAN.md) together. Failures are listed too.

| Date | Part | Commit of beaker | Commit of the plan | Rule | Result |
|---|---|---|---|---|---|
| 2026-12-27 | `../sharpness` test3 and `shoots-test` | 9326b41 | 3fb3079 | 1: a shot is thrown out if √s/e is below 11.5 for every head in it | **fails**: it loses 7.9% (3.4 to 14.8) of the good shots over photos and 7.8% (3.4 to 14.2) over photographers, where 5% were allowed. It catches 78% (63 to 89) and 75% (65 to 84) of the duds. Heads under 200 px fail by themselves, with 38% (13 to 65) lost; without them it catches 10% (3 to 22) and 14% (8 to 23), too few. `cull` throws nothing out unless asked, [other than planned](#deviation-from-the-plan). [Numbers](results/test.csv) |
| 2026-12-27 | `../series` test-3 | 825f66a, whose order is that of 9326b41 | 3fb3079 | 2: W, by s/e, in place of A, by 1/e | **W replaces A**: judges keep the shot of A in 35.5% (27 to 45) of 90 series; it is not spoilt less often, +2 points (−5 to 7); marked shots do not stand clearly lower with W without doubles, −1 point (−10 to 8) here and 2 (−3 to 7) in all four parts. [Numbers](results/order.csv) |

Both were opened at 14:21 UTC, after the judges' answers had been read in and committed as 9cdf703. Both judges count by the
plan: each deletes 6 of 6 strongly blurred controls and keeps 12 of 12 untouched ones, and they answer alike in 31
and 29 of 33 photos asked twice. The numbers of the first line were reckoned again from the judges' own files and the program's own
`lacks_detail`, and those of the second from its own boxes, with separate code. All held.

Of `shoots-test` the photos were downloaded and compared by hash with beaker's training photos. Of `../sharpness` test3,
two photos from Wikimedia Commons were there; of each photographer in the list the first two were downloaded on
2026-12-27, unseen.

**Run, but not opened.** On 2026-12-27, after the plan was committed as cda513d, the program that it names ran on all
three parts, and the sheets were drawn. Nobody has looked at a photo, a sheet, a key or a result. The output went to
files. Of these only the last line of a step that failed was read, and scripts that looked for the reason said how many
places differ, whether anything was found, and nothing about a single photo:

- `../series/score.py check` failed, and is no part of the plan. It orders by `blur`, which the program has given as that
  of a head of 200 px since 5803608, while the program orders by the width of edges. Order A is taken from the program's
  own answers, so this changes nothing.
- `sheets.py page` looked for the photos of the test in the key of dev and found none. It now reads the key of the test.
  The sheets were drawn before and are the same.

| Key, which the judges do not get | SHA-256 |
|---|---|
| question 1, `keys/test.csv` | `e59bfea62cff8e216e303aca5ce203d49f70f38fa468469a06dd031df8a6a04c` |
| question 2, `keys/order.csv` | `13d26cae002e056a3b65e13d1b8d392ffc127548cacfb8a873e18d8bd21f23bd` |
| shots in two versions, `doubles-test-3.csv` | `62941ef076183c9a10b78530882913e0e82cf22fdad482b8c9ae56dbcc665592` |

**The judges have answered**, on 2026-12-27 by 07:10 UTC, and nobody has read the answers yet. Their reports said how many of the
sheets of question 1 judge A keeps (168), deletes (153) and is unsure of (67), repeats and controls included, and which items were
hard to judge. The choice between the rules by the author's own shots ([plan](PLAN.md#before-the-opening-large-heads)) was still open then.

| Answers | SHA-256 |
|---|---|
| question 1, judge A | `ffb18f807d14f596a686a25032b9d28c2ad656f7637a1fbe5f67202badbdfb4b` |
| question 1, judge B | `0f61486eb4cf312c644cd7752aa19559e77e3534a90eaf86d591d6f40aedaa9f` |
| question 2, judge A | `ce2d35249837eff741fd2d323c742019c531bf04dde428f74d983e0bd3cf8bbf` |
| question 2, judge B | `67de75917de4d9a787fe8b289b69db29b5f27cfdcd085953f2c026bfe3965cd0` |

**The second freeze.** The author's own shots chose √s/e below 11.5 in place of s/e below 150. The program has it since
9326b41, and the plan that is tested since 3fb3079, both of 2026-12-27. Until then nobody had looked at a photo, a
sheet, a key, an answer or a result of the test, apart from what is listed here and in the plan. After that:

- On `shoots-test` and `../sharpness` test3 the new program answered from the stored lines of `detect`, unread:
  `rules.py check EVAL --part test --lines`. It first failed, and the last line of its output and a script that names
  kinds of errors alone showed why: test3 holds something that beaker cannot read as a photo. That is now left out, and
  the program and the script agree on all others, which is all that is known. In those stored lines `detail` is still
  s/e. No script reads it.
- The answers for question 2 stay, because the order has not changed: on the 8,103 photos of the open parts of
  `../series` the programs of both freezes put the same shots first, asked with stored lines.
- The author's page has the same photos. `sheets.py page` wrote the list anew, with what the new rule says of them, and
  a script told only that nothing else in it is different.
- On dev the program was asked with 707 more photos, 100 of them from each of the other three parts. Of all 1,307 it
  says the same as from stored lines.

Since W won question 2, `cull` has to order by s/e and not by its `detail`: on the open parts these two put another shot
first in 127 of 874 series (`order.py cases`), and nobody was asked about that.

## Deviation from the plan

The plan says of a failed rule that `--min-detail` goes. **It stays, as an option that is off unless given.** This was
decided on 2026-12-27, after the opening. The reason: beaker's author had asked for exactly this ability, to remove
blurry shots. The help and [RESULTS.md](RESULTS.md) say what the test measured for 11.5, and the JSON marks each shot that
the option rejects. The limit was not moved, and the failure stands as listed above. The plan allows an option only if the
result is open, or for a rule that leaves small heads alone; this one applies to all heads.

Everything else follows the plan. Commit 64fdc7a orders by s/e and has no limit of its own. With it, `rules.py check
--lines` finds the same choices, order and rejected shots as the scripts on 4,153 photos of dev and 1,464 of the test, and
`../series/score.py check` on 2,166 photos of its dev and on its test-3.

`order.py now`, `rules.py left`, `rules.py scaled` and `rules.py limits --part test` were run after the opening. They describe the results and
decide nothing.
