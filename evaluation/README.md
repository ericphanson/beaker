# Evaluation

Beaker combines its models with many hand-written rules and thresholds. For example, they decide when a head is labeled
"blurred", which shots belong to the same series, which bird a head belongs to, and which parts of a mask to remove. We
evaluate these rules the same way as the models: on large and varied datasets that we did not use to choose them, and in
comparison with simpler alternatives.

| Directory | What is evaluated | Report |
|---|---|---|
| `sharpness/` | the blur score, and when beaker calls a head "sharp" or "blurred" | [results](sharpness/RESULTS.md) |
| `series/` | which photos are grouped into a series, and which shot is kept | [results](series/RESULTS.md) |
| `cull/` | whether blurry shots can be rejected automatically, and how the shots in a series are ranked | [results](cull/RESULTS.md) |
| `collage/` | which birds a collage leaves out because they are cut off, hidden, blurred or too small, which of several birds of a species it shows, and where a bird without a visible eye or bill looks | [results](collage/RESULTS.md) |
| `outline/` | whether the outlines of birds help to tell poses apart, measure blur or find birds that are cut off | [results](outline/RESULTS.md) |
| `speed/` | how long beaker takes on a Mac and on Linux, and whether the GPU gives the same results as the CPU | [Mac](speed/RESULTS.md), [Linux](speed/LINUX.md) |
| `web/` | whether beaker gives the same results in a browser as natively, how long it takes, and what we tried there | [results](web/RESULTS.md), [speed of the website](web/SPEED.md) |

`looks/` has no results: `just look` draws all designs and backgrounds on a few sheets, always with the same birds, and
`just look OLD` shows only those that have changed since a commit. Use it after each change to collages or scenes, also to
see what you didn't mean to change.

The evaluations of a model, and of the rules around it, are in the directory of this model in [`models/`](../models/README.md):

| Directory | What is evaluated | Report |
|---|---|---|
| [`models/detector/evaluation/`](../models/detector/evaluation/) | confidence thresholds, duplicate removal, tiling, close-ups, and how heads, eyes and beaks are assigned to birds, with version 2 of the detector; and whether the smaller version 3 is as good | [rules](../models/detector/evaluation/RESULTS.md), [version 3](../models/detector/evaluation/PLAN-small.md) |
| [`models/detector/evaluation/pose/`](../models/detector/evaluation/pose/) | the pose of each bird and the habitat of the photo, which small classifiers predicted from the features of version 2 of the detector | [results](../models/detector/evaluation/pose/RESULTS.md), [version 3](../models/detector/evaluation/PLAN-small.md#thresholds-for-poses-and-habitats) |
| [`models/cutout/evaluation/`](../models/cutout/evaluation/) | the choice of segmentation model, the margin around each bird, what to remove from a mask, opacity, edge colors | [results](../models/cutout/evaluation/RESULTS.md) |
| [`models/quality/evaluation/`](../models/quality/evaluation/) | whether a small copy of the quality model gives the same scores and agrees as well with people | [results](../models/quality/evaluation/RESULTS.md) |
| [`models/species/evaluation/`](../models/species/evaluation/) | whether a smaller species model is as accurate as the one of beaker 0.7, and how it handles species that it doesn't cover | [results](../models/species/evaluation/RESULTS.md) |

## Protocol

1. **Test the actual program.** Results come from the output of `beaker … --json` or the files it writes, not from a
   reimplementation.
2. **Write the plan first.** Before anyone looks at the test photos, `PLAN.md` defines the question, the metric, the
   simplest alternative to compare with, the subgroups, and which result counts as a failure.
3. **Keep the validation and test sets separate.** They have no photo, photographer, series or place in common. Nothing
   in the test set was used to train a model or to choose a rule. The test set is split into three parts with a similar
   composition.
4. **Use each part of the test set once.** If a rule fails, we change it using the validation set only, and then test it
   on the next part. `OPENED.md` lists every use of the test set with its date, commit and result, including failures.
5. **Use large and varied data.** We aim for at least 1,000 photos per question, from more than one source, with small
   and large birds, phones and long lenses, and good and bad light. Reports state where we had less than that.
6. **Report the uncertainty.** 95% confidence intervals come from resampling whole photographers or series, not single
   photos. We report results for subgroups as well as the average.
7. **Justify every constant.** On the validation set, we switch off each rule, and halve and double each constant.
   Whatever makes no measurable difference is removed.
8. **Be honest about labels.** We prefer labels made by people. If an AI labels the data, two judges do so independently
   and without seeing beaker's answer, and we report their agreement as the upper limit for what beaker can achieve.

If a rule fails, we consider these options in order:

1. Remove the rule, if the simpler alternative is as good.
2. Improve it on the validation set, and test it on the next part of the test set.
3. Mark the result as uncertain, like the birds that beaker reports as "doubtful".
4. Drop the feature.

Failures are documented where users will see them, together with the other limitations of the feature.

### Terms

- The scripts and plans call the validation set `dev`. The parts of the test set are called `test1` to `test3` or
  `sealed-1` to `sealed-4`, and using one of them is called "opening" it.
- Each plan defines when exactly a rule *passes* or *fails*. If the confidence interval is too wide to tell, the result
  is *undecided*, which does not count as a pass.

### Data

The photos are not in this repository. Each directory has a list of the files with checksums and a script that downloads
them. `speed/` uses the validation photos of `models/detector/evaluation/` and
`models/cutout/evaluation/`.

## Candidates

These changes were suggested in reviews and looked promising on a few photos. The evaluation in the listed directory
decides whether we adopt them.

| Change | Reason | Outcome |
|---|---|---|
| Measure sharpness only in the inner 60% of the head box | Twigs in the corners of the box made a blurred head look sharp in 2 of 18 synthetic photos | `sharpness/`: [adopted](sharpness/RESULTS.md#rule-by-rule) |
| Never label a bird "sharp" if its head is not visible | Branches in the box were in focus in 2 of 3 synthetic photos | `sharpness/`: [adopted](sharpness/RESULTS.md#rule-by-rule) |
| Measure the eye instead of the head, if one is detected | The eye gave the correct order in 14 of 14 pairs, compared to 18 of 19 for the head | `sharpness/`: [not adopted](sharpness/RESULTS.md#candidates). `series/`: not adopted |
| Rank shots by the amount of detail across the head instead of the edge width in pixels | In a burst by beaker's author, the closer of two shots was ranked second, although it shows more detail | `series/`: not adopted at first, because the shots that people had marked as good [suggested the opposite](series/RESULTS.md#width-or-detail). Some of those pairs turned out to be [two versions of the same photo](series/RESULTS.md#one-photo-in-two-versions). `cull/`: [adopted](cull/RESULTS.md#ranking-the-shots-of-a-series) after another test, in which two AI judges preferred the shot with more detail in 64% of the cases |
| Reject shots if no head has enough detail, even the best shot of a series | The best shot of a series can still be blurry, and beaker's author wants to remove such shots | `cull/`: [failed](cull/RESULTS.md#rejecting-blurry-shots), since it also rejects 8% of the good shots. Available as `--min-detail`, but off by default |
| Split a series by pose, using the position of the head and the directions | Different poses of the same bird are hidden behind the best shot | `outline/`: [works for the author's sequences](outline/RESULTS.md), but separates too many shots of other people. It will be an option |
| Allow wider edges in large heads | The limits did not depend on the size of the head, and a burst by beaker's author raised the question whether they should | `sharpness/`: [adopted for heads from 200 pixels, based on limited evidence](sharpness/RESULTS.md#how-firm-that-is). Not adopted for smaller heads |
| Accept a bird just below the threshold if its head was detected with high confidence | A large toucan was reported as "no birds", although its head had a confidence of 0.73 | `models/detector/evaluation/`: [rejected](../models/detector/evaluation/RESULTS.md#a-rule-we-rejected), since it adds more than twice as many false positives as real birds |
| Use a larger input for the cutout model, or check the mask against the box | BiRefNet_lite missed a bird behind leaves and reported full confidence in 1 of 24 photos | `models/cutout/evaluation/`: [both rejected](../models/cutout/evaluation/RESULTS.md#alternatives-we-rejected). The larger input was no better, and the check gave too many false alarms |
| Leave fewer small birds, swimming birds and birds without the end of their tail out of collages, and more blurry and hidden ones | On the validation birds, today's limits left out too many of the former, and kept too many of the latter | `collage/`: [not adopted](collage/RESULTS.md#the-new-limits). It needed fewer corrections in the test, but not significantly fewer in ordinary photos |
| Try up to four birds of a species until one has no missing part, by stricter rules than today's | Beaker's author does not want birds with missing parts in a collage if beaker chooses the birds | `collage/`: [not adopted](collage/RESULTS.md#choosing-one-bird-of-each-species). It lost fewer species, but did not show significantly fewer birds with a missing part |
| In collages, treat birds as background if their box has less than a fifth of the largest area instead of a quarter | With version 3 of the detector, the second bird of an example photo was left out | `collage/`: [adopted, based on limited evidence](collage/RESULTS.md#birds-in-the-background). No limit was clearly better than the old one, but this one loses fewer birds |
| In collages, let birds look at the pointer even if neither an eye nor a bill was found | Beaker's author noticed that small and partly hidden birds didn't move, although the page of the photo shows the right direction | `collage/`: [adopted](collage/RESULTS.md#birds-that-show-neither-eye-nor-bill) |
