# When the test sets were scored

Each set was scored once, with the heads and thresholds of commit 510687e and the labels that had been committed before (29a80d6 for the three smaller sets). The model was never run on them again to choose anything.

| Date | Set | Result |
|---|---|---|
| 2026-12-27, 14:18 UTC | Test half (2,082 photos) | All bars passed |
| 2026-12-27, 14:23 UTC | Several birds in a photo (336 birds) | No bar. 91.0% of the poses shown are right |
| 2026-12-27, 14:38 UTC | CC0 photos (150) | No bar. 91.0% of the poses and 93.2% of the habitats shown are right |
| 2026-12-27, 14:38 UTC | VOC 2012 and Wikimedia Commons (120) | No bar, but below the 85% at which the plan asks for a warning: 84.0% of the poses shown are right. For habitats it is 88.8% |
| 2026-12-29, between 16:55 and 17:35 UTC | Part R of the test half (1,525 photos), for version 3 of the detector | Pose shown and right: +0.5 [−0.9, +2.0] points, passed. Habitat: −3.4 [−5.4, −1.4], failed. [Criteria and results](../detector/PLAN-small.md) |
| 2026-12-29, 18:32 UTC | The same photos, a second look with new thresholds | No verdict. Pose shown and right: +2.7 [+1.2, +4.1] points, habitat: +2.5 [+0.7, +4.3]. [Results](../detector/PLAN-small.md#thresholds-for-poses-and-habitats) |

The habitats in this table include `sky`. Later on the same day, we changed the metadata of the ONNX file: it now contains the detection thresholds that beaker uses, new names for the classes, and a rule that hides `sky`, along with a new threshold for the habitat. The network in it is the same. We applied the new rule to the stored outputs of the model, so there is a second result for the habitat on each set. We also ran `beaker detect` on the photos of the test half to check that it reports the same answers.

All details are in [RESULTS.md](RESULTS.md).
