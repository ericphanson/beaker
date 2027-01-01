# View, contact, activity and light

**We didn't train this model, because the scenes don't need it.** Animated scenes let birds walk, swim, sit on a wire or circle in the air. The idea was a small addition to the detector, next to the [joints](joints.md), that describes each bird further:

- **View:** whether the bird points toward the camera or away from it, and whether we see it from above or from below
- **Contact:** whether it swims, wades or stands, and the line where it meets the water, the ground or the branch
- **Activity:** for example resting, walking, eating, singing or sleeping
- **Light:** where it comes from, and how hard the shadows are

We answered these questions by hand first, and compared scenes with and without the answers. The joints and the cutouts already contain most of what the scenes use.

The scenes are still being developed on a branch of their own, so none of this is in beaker yet.

## What the answers change in a scene

Claude answered the questions by eye for the 101 birds that we use to develop the scenes. Another agent added answers for more birds in the water. It then rendered pairs of scenes, only one of which used the answer, and judged them in random order without knowing which was which. Birds are only included if the answer makes a difference, for example if the ground slopes by more than 4 degrees. Without it, the feet come from the joints, and the water line is at a fixed fraction of the height.

| | Pairs | Better with the answer | Better without | No difference |
|---|---|---|---|---|
| Height of the feet | 16 | 3 | 10 | 3 |
| Slope of the ground or branch | 23 | 3 | 4 | 16 |
| Water line | 35 | 4 | 2 | 29 |
| View | 18 | 5 | 0 | 13 |
| Activity | 4 | 2 | 1 | 1 |
| Light | 8 | 0 | 0 | 8 |

Only the view helped. Three of the five birds that gained point toward the camera, and would otherwise slide sideways when they walk. The other two are flying, and a rule without a model is enough for them.

## Whether people would agree on the answers

Two agents (Claude Sonnet) labeled the same 60 birds independently, with the instructions in [LABELS.md](../../detector_model/details/LABELS.md). 24 were training birds of the joints, and 36 came from a search for photos whose description mentions a rare activity. We set the limits before the labels were made. One bird was too blurred for one of them, which leaves 59.

| | Agreement | Limit | |
|---|---|---|---|
| Toward the camera, from above: correlation | 0.93 and 0.93 | 0.7 | Passed |
| Kind of contact: the same answer | 100% | 90% | Passed |
| Line of contact: distance between the middles, median | 1.8% of the bird's longer side | 5% | Passed |
| Hardness of the light: kappa | 0.29 | 0.6 | Failed |
| Light from the camera's side, from behind, or between: kappa | 0.56 | 0.6 | Failed |
| Direction of the light: within 45 degrees | 87% of 23 birds | 75% | Passed |

A kappa of 0 is the agreement expected by chance, and 1 is perfect agreement. The direction of the light passed, but means little: "from the top" is within 45 degrees of 62% to 78% of the answers.

For the activity, the labelers agreed on birds that fly, swim, walk, eat or do nothing. The others are too rare. None of the 22 birds that we searched for because of singing, sleeping, preening or landing did what we searched for. Enough training examples would have meant looking through thousands of photos.

## What helps instead

**Water:** the cutout model already removes the water. We cut out 54 birds that the detector found in or at the water. Of the 32 that swim, 30 have a cutout that ends where the body meets the water. The other two include a foot below the surface or a bit of the reflection. Whether the joints model finds a leg tells swimming from standing birds in 43 of 47 cases. The other 7 birds were neither, or couldn't be judged.

![Five birds on the water, and their cutouts, which end at the water line](details.jpg)

**Feet:** in the pilot, the joints model found a foot for 16 of the 22 standing birds that weren't in its training data and have a line of contact. The height of their feet differs from the line by 2.2% of the bird's longer side at the median, and by more than 10% for one bird.

**View:** a bird that points at the camera or away from it is short from left to right. We tried nine such measures on 73 birds with answers by hand, and chose the horizontal distance from the bill to the tip of the tail. Then we checked it once on the 46 pilot birds that don't fly, 8 of which point at least halfway toward the camera or away from it:

| | Result | Limit, set before the check | |
|---|---|---|---|
| AUC | 0.96 (0.88 to 1.00) | 0.9 | Passed |
| Found, with the threshold from the 73 birds | 8 of 8 | 75% | Passed |
| False positives | 7 of 38 (18%) | 10% | Failed |

So the joints are good enough to rank birds, but a fixed threshold also catches some that are only turned a little. A scene can use it for a cautious rule, such as not letting these birds walk sideways. The joints don't tell front from back: the best of six measures reached an AUC of 0.69.

## Limitations

- All judgments are by agents, and mostly on still frames. The two labelers are the same model, so they may share errors, and their agreement says nothing about those.
- Activity was compared in only four pairs, so we can't say whether it would help. We dropped it because examples are hard to find.
- Nobody checked the answers by hand a second time. Six of the 101 birds are second copies of the same photos.
- We judged the cutouts of water birds on small pictures, where an error of 1% or 2% of the bird's size can't be seen.
- Only 8 birds in the check of the view point toward the camera or away from it. If scenes with walking birds become important, a trained output for the view is the first thing to reconsider. The labelers agreed well on it.
- `detector_model/details/sheets.py` makes the pages for the labelers, and `answers.py` compares their answers.

The five photos are from iNaturalist and in the public domain (CC0): [82357337](https://www.inaturalist.org/photos/82357337), [746739327](https://www.inaturalist.org/photos/746739327), [547220272](https://www.inaturalist.org/photos/547220272), [369333928](https://www.inaturalist.org/photos/369333928) and [634996145](https://www.inaturalist.org/photos/634996145).
