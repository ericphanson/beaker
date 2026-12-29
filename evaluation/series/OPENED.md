# Openings of the sealed parts

A part is opened once, for all questions of [PLAN.md](PLAN.md) together. Failures are listed too.

| Date | Part | Commit of beaker | Commit of the plan | Programs | Result |
|---|---|---|---|---|---|
| 2026-12-26 | test-1 | bb6f172 | 2d522dc | frozen, now | pause of 5 s: fails; turned camera: undecided, goes; zoom of more than twice: undecided, stays; choice: passes; kept rejects: fails; one star: passes. [Numbers](labels/results-test-1-frozen.csv) |
| 2026-12-26 | test-2 | 17c501b | 85aef91 | merged | most detail across the head: preferred by the judges, stopped by the shots that people marked, so the least blur stays; small heads last: does not come back; a head first: stays; whole head, PaQ-2-PiQ: undecided, not adopted; first shot: no better; pause of 2 s: fails, of 1 s: undecided, so 2 s stays. [Numbers](labels/results-test-2-merged.csv) |
| 2026-12-27 | test-3 | 825f66a, whose order is that of 9326b41 | 3fb3079, the [plan of `cull/`](../cull/PLAN.md) | A and G, there called W | only the order was asked: the most detail across the head **replaces** the narrowest edges. Judges keep the shot of A in 35.5% (27 to 45) of 90 series. [Numbers](../cull/results/order.csv), [record](../cull/OPENED.md) |

`now` was built from commit 4815596. A pair was taken out of `test-2`, unseen, because the detector had
learned from one of its photos. The run of `test-2` notes commit 04e6eef, but its program is, byte for byte,
that of 17c501b, with which dev and test-1 were run. No part is closed any more.

After test-2 was open, all numbers that decided something were computed again from the judges' own files, with separate
code. Every one held. `second.py after` was then written, to show how firm the reason is for which detail was not
adopted. It decides nothing.

Later still, `doubles.py` found that 63 comparisons of a marked with an unmarked file, 19 of them in test-2, are of
[one photo in two versions](RESULTS.md#one-photo-in-two-versions). Without them, what stopped "most detail across the
head" is no longer clear. The entry above stays as it was decided. Test-3 was not touched for this. It was opened later, for the question that this left open.
