# Tests of the quality model

Each test runs once, for all questions of [the plan](../../smaller-files/PLAN-smaller-models.md#quality-model) together. Failures are listed too.

| Date | Photos | Commit of the plan | Models | Result |
|---|---|---|---|---|
| 2026-12-29 | validation photos of `detector/` (Q1) and `series/` (Q2), which had no part in the training or the choice of this model; photos of SPAQ (Q3) that nothing in beaker had used | 76ffa33 | `quality-model-v2.onnx` (MD5 `b32cb822362984afa60a2b42c072dc73`) and the released `quality-model-v1`, both with beaker 0.7.0 | Q1 to Q4 passed: rank correlation with the present score 0.978 [0.975, 0.980], mean difference 0.59 points; 95.5% [94.1, 96.6] of the pairs in series in the same order; rank correlation with people on SPAQ 0.005 higher [0.002, 0.007]. [All numbers](RESULTS.md) |

Two things happened during the test, neither of which changed a photo or a criterion: we stopped the run on SPAQ after about 300 photos to start it again with
more processes, and we ran the photos of `series/` on another machine, because copying them was slow.
