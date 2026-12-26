# Openings of the sealed parts

A part is opened once. Failures are listed too, and [RESULTS.md](RESULTS.md) says what followed from them.
The results are those of the first program in brackets. Before the opening, a command that showed the format
of the judges' answers printed four of test1's 996 lines, without photo or key.

Test2 was opened by `second.py`, with all questions of the second round at once; the last line is about its squares.
The line on question 2 has all heads together. The plan decides about large and smaller ones apart: 0.333 (0.031 to
0.618) passes, [only just](RESULTS.md#how-firm-that-is), and 0.176 (-0.022 to 0.367) is not shown.
The words were changed afterwards as the plan says for this outcome. The new program then ran on the open part, only
to check that it does so (`second.py check`).

| Date | Part | Question | Commit | Result |
|---|---|---|---|---|
| 2026-12-26 | test1 | labels | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | no limit; see results/ |
| 2026-12-26 | test1 | 1 | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | fails: bird pairs in the right order 0.714 (0.578 to 0.833, limit ≥ 0.85); fails: pairs that cull decides, in the right order 0.732 (0.571 to 0.864, limit ≥ 0.85); not shown: no difference seen, blur apart by over 15 0.033 (0.000 to 0.172, limit ≤ 0.1); passes: squares in the right order, 2 px and up 0.999 (0.992 to 1.000, limit ≥ 0.95); passes: squares in the right order, 1 to 2 px 0.977 (0.951 to 0.993, limit ≥ 0.8) |
| 2026-12-26 | test1 | 2 | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | fails: sharp to people, not sharp to beaker 0.273 (0.129 to 0.455, limit ≤ 0.2); fails: kappa between the labellers − with them 0.225 (0.132 to 0.324, limit ≤ 0.15); not shown: sharp to people, blurred to beaker 0.030 (0.000 to 0.158, limit ≤ 0.05); not shown: kappa between the labellers, 48 to 64 px − 24 to 32 px 0.175 (-0.161 to 0.531, limit ≥ 1e-09); passes: blurred to people, sharp to beaker 0.000 (0.000 to 0.080, limit ≤ 0.1) |
| 2026-12-26 | test1 | 2, alternatives | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | fails: sharp to people, blurred to beaker 0.061 (0.000 to 0.202, limit ≤ 0.05); fails: sharp to people, not sharp to beaker 0.273 (0.129 to 0.455, limit ≤ 0.2); fails: sharp to people, not sharp to beaker 0.303 (0.156 to 0.487, limit ≤ 0.2); fails: sharp to people, not sharp to beaker 0.424 (0.255 to 0.609, limit ≤ 0.2); not shown: sharp to people, blurred to beaker 0.030 (0.000 to 0.158, limit ≤ 0.05); not shown: sharp to people, blurred to beaker 0.030 (0.000 to 0.158, limit ≤ 0.05); not shown: blurred to people, sharp to beaker 0.045 (0.000 to 0.155, limit ≤ 0.1); passes: blurred to people, sharp to beaker 0.000 (0.000 to 0.080, limit ≤ 0.1); passes: blurred to people, sharp to beaker 0.000 (0.000 to 0.080, limit ≤ 0.1) |
| 2026-12-26 | test1 | 3 | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | not shown: AUC on labelled crops 0.025 (-0.038 to 0.096, limit ≥ 0.02) |
| 2026-12-26 | test1 | 4 | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | not shown: AUC on labelled crops, head or bird 0.045 (-0.002 to 0.100, limit ≥ 0.02); not shown: one head: the photo without it is preferred 0.176 (0.000 to 0.434, limit ≤ 0.2) |
| 2026-12-26 | test1 | 4, no head found | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | no limit; see results/ |
| 2026-12-26 | test1 | 5 | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | passes: noise 4: from sharp to blurred or back 0.000 (0.000 to 0.040, limit ≤ 0.1); passes: noise 10: from sharp to blurred or back 0.011 (0.000 to 0.062, limit ≤ 0.1); passes: quality 75: from sharp to blurred or back 0.000 (0.000 to 0.040, limit ≤ 0.1) |
| 2026-12-26 | test1 | 6 | 42208b9 (repaired, now, box=middle,SHARP=0.09/1.26,BLURRED=0.18/1.76) | no limit; see results/ |
| 2026-12-26 | test2 | labels | bfb8466 (now, by size, by size in large heads, size / width) | no limit; see results/ |
| 2026-12-26 | test2 | 1, unseen photos | bfb8466 (now, by size, by size in large heads, size / width) | fails: sharp to both, not sharp to beaker 0.256 (0.184 to 0.332, limit ≤ 0.2); fails: kappa between the judges − with them 0.337 (0.271 to 0.403, limit ≤ 0.15); not shown: blurred to both, sharp to beaker 0.033 (0.005 to 0.105, limit ≤ 0.1); passes: sharp to both, blurred to beaker 0.000 (0.000 to 0.024, limit ≤ 0.05) |
| 2026-12-26 | test2 | 1, with test1 | bfb8466 (now, by size, by size in large heads, size / width) | fails: sharp to both, not sharp to beaker 0.264 (0.202 to 0.333, limit ≤ 0.2); fails: kappa between the judges − with them 0.312 (0.257 to 0.373, limit ≤ 0.15); passes: sharp to both, blurred to beaker 0.005 (0.000 to 0.030, limit ≤ 0.05); passes: blurred to both, sharp to beaker 0.036 (0.010 to 0.091, limit ≤ 0.1) |
| 2026-12-26 | test2 | 2, unseen photos | bfb8466 (now, by size, by size in large heads, size / width) | fails: sharp to both, not sharp to beaker 0.256 (0.184 to 0.332, limit ≤ 0.2); not shown: blurred to both, sharp to beaker 0.033 (0.005 to 0.105, limit ≤ 0.1); passes: words nearer to the judges, where the two differ 0.212 (0.026 to 0.381, limit ≥ 1e-09); passes: sharp to both, blurred to beaker 0.000 (0.000 to 0.024, limit ≤ 0.05) |
| 2026-12-26 | test2 | 3, unseen photos | bfb8466 (now, by size, by size in large heads, size / width) | fails: sharper: all pairs 0.779 (0.682 to 0.863, limit ≥ 0.85) |
| 2026-12-26 | test2 | 4, unseen photos | bfb8466 (now, by size, by size in large heads, size / width) | no limit; see results/ |
| 2026-12-26 | test2 | 4, with dev and test1 | bfb8466 (now, by size, by size in large heads, size / width) | no limit; see results/ |
| 2026-12-26 | test2 | 1 | bfb8466 (now, by size, by size in large heads, size / width) | passes: squares in the right order, 2 px and up 0.995 (0.988 to 1.000, limit ≥ 0.95); passes: squares in the right order, 1 to 2 px 0.950 (0.889 to 1.000, limit ≥ 0.8) |
