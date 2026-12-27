# Openings of the sealed parts

A part is opened once, for all questions of [PLAN.md](PLAN.md) together. Failures are listed too.

| Date | Part | Commit of beaker | Commit of the plan | Rule | Result |
|---|---|---|---|---|---|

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

If W wins question 2, `cull` has to order by s/e and not by its `detail`: on the open parts these two put another shot
first in 127 of 874 series (`order.py cases`), and nobody was asked about that.
