# Tests of the species models

Each test runs once, for all questions of [the plan](../PLAN-smaller-models.md#species-model) together. Failures are listed too.

| Date | Photos | Commit of the plan | Models | Result |
|---|---|---|---|---|
| 2026-12-29, 13:03 to 13:19 UTC | 19,365 `natural`, 63,391 `balanced` and 8,956 `unlisted` photos of [identify/](../../identify/README.md#data), without the 36 in [left-out.csv](left-out.csv). They had been used once before, for the results of the present model | bcf5ef5 | the present `bird-species-model-v1.0.0-web.onnx` (MD5 `5dc3c508016858c61633f890ac523579`), the small model `balanced-c4-web.onnx` (`ff106e5db84fa35fa48a44fc0b0be5a4`), and the present network with coarser weights `species-c2-336.onnx` (`0090b73996f482e16c26a05e0b7355bb`), with ONNX Runtime 1.32.0 on an RTX 5080 | The small model passed S1, S2, S3 and S5, and **failed S4**: 2.8 points more photos of species that it doesn't cover get a species name without location [2.3, 3.3], and 4.9 more with it [4.3, 5.5]. At most 2 were allowed. The coarser weights passed their test. [All numbers](RESULTS.md) |

**Afterwards, not a test:** on 2026-12-29 at 13:25 UTC, we applied the higher thresholds from commit 45bf417 once to the saved answers of the small model. The thresholds were chosen with the
validation photos and committed before, but we only raised them because S4 had failed. So S4 still counts as failed ([details](RESULTS.md#species-that-the-model-doesnt-cover)).
