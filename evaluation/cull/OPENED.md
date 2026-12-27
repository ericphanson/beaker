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
