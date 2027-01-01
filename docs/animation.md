# Animation

The branch `eph/animation` is an experiment and may never be merged: cutouts of birds that move, in collages and GIFs. The crate `beaker-animation` finds the joints of a bird, bends its picture, and writes animated GIFs. It has no models, opens no files, and only moves pixels of the photo. The page "Animation" of the GUI and `beaker animate` let birds move through a scene, which [scenes.md](scenes.md) describes, or in their places in a collage ("Collage" on the page, and `--layout` in the command).

The joints come from the detector, with a small additional model that isn't part of beaker yet ([joints.md](training/joints.md)). Set `BEAKER_JOINTS_MODEL_PATH` to its file to use it for your own photos. Without it, beaker guesses the joints from the outline. The example photos of the GUI don't need it, because their joints are in `beaker-gui/examples/joints.json`.

```bash
# A GIF of a collage in which the birds move
beaker animate photos/ -o out.gif --layout ring --size 720x550
```

## How it works

| File in `beaker-animation/src/` | Task |
|---|---|
| `rig.rs` | `Rig::of` chooses the joints, and `Rig::corrected` also applies what a person has corrected (`Fix`). Head, eyes and directions come from the detector (`About`), and so do the other joints, if `About::joints` has them. A rig is only a few points in units of the bird |
| `limbs.rs` | Decides which of the detector's joints are used |
| `wings.rs` | How spread wings beat, and wings that are only known from the outline |
| `walk.rs` | How a bird walks |
| `grid.rs`, `skin.rs` | `Skin` is a mesh over the picture, in which each vertex has weights for the head, the tail, the legs and the wings. `Skin::bent` returns where the vertices are in a `Pose` |
| `act.rs` | `Act` is a loop of poses: quick turns of the head with pauses, blinks, flicks of the tail, breaths, hops, and wing beats. A seed always gives the same loop |
| `draw.rs` | Draws the mesh without a GPU, for files. The GUI paints the same triangles as a textured mesh |
| `gif.rs`, `clip.rs` | Animated GIFs with one palette, in which each frame only has the pixels that changed. `Clip` makes them in small steps, so that the GUI can show how far it is, and stop |

**Joints from the outline.** This is what beaker uses without the joints of the detector. The body is the largest circle that fits into the outline outside of the head. The neck is on the shortest path from the head to the body that stays inside the outline, so it also works for herons. The bill and the crest are whatever is only connected to the body through the head. Thin parts that point down are legs, unless a single long one points exactly away from the head, which is a tail. If in doubt, we choose legs, because a tail that stays still looks fine, but a bird that swings its legs does not.

**Weights** are harmonic: 1 on the head, 0 on the body, and as smooth as possible in between, computed only inside the outline, so that the bill of a heron does not pull at its chest. What is outside gets the weight of the nearest part of the bird, so that the border and the shadow of a sticker move along. In a cutout in several pieces, each small piece moves as a whole.

**No torn birds.** Where a bill lies on the breast, the mesh has the head right beside the body, and a nod would tear them apart. So `Skin::new` tries the largest motions of the head, the tail, the wings and the ankles, and if neighbors in the mesh would move more than 0.05 units apart, this bird makes smaller ones. A unit is about half the length of the bird. Without this, and before the box of the bill limited what counts as bill, the picture was torn (more than 0.08 units) in 6 of the 31 example birds, 2 of the 30 dev birds, and 5 of the 40 test birds. Now it is torn in none of them, with or without the joints of the detector. Of the 545 birds with which the joints were trained, one is torn by 0.08 units when it crouches, which only happens in hops. The limit uses nearly the same measure as this count, so the count doesn't show whether a motion looks right. `animate -- tears` counts torn birds.

**Turning the head toward the viewer** treats the skull as a ball. The middle of the face moves against the direction of the bill, and the bill gets shorter. This works for up to about 25 degrees, because the other side of the face is not in the photo.

**Blinking** squeezes the eye to a line and stretches the skin above and below it. Eyes at the very edge of the head stay open, because closing them would dent the head.

**Legs** bend at the ankle when the body moves down, and the foot stays where it is. The ankle goes where both parts of the leg keep their length, on the side on which it is in the photo. The toes belong to the foot.

**Walking** needs two known legs that don't touch each other. Each leg swings by 20 degrees to the front and to the back, and the ankle bends while the leg goes forward. `Skin::walk` returns the pose and how far the bird has come, so that the foot that carries it stays exactly where it is. The body goes up and down a little as a result. Each leg has triangles of its own, so that the legs can pass each other, and the one that ends lower in the photo is in front.

`Skin::stride` is 0 for birds that can't walk. Only 46 of the 344 standing training birds (13%) and 7 of the 61 dev birds can: often a leg is hidden or isn't found, and in photos from the side, the legs or the toes often touch. The mesh is too coarse to cut them apart. The page doesn't use walking yet. `animate -- walk` makes a GIF.

**Wing beats** turn each wing around the long axis of the bird, first the inner part up to the wrist, and the outer part a little later. A photo doesn't show how far a wing points toward the camera, so we estimate it: the shorter a wing looks compared with the other one, the more its tip goes up and down, and if the body looks short, the bird flies toward the camera or away from it. The wings beat by up to 32 degrees to each side, but by less if a wing would lose more than 40% of its area, because its feathers would only be squeezed.

If the joints of a wing aren't known, everything beside the body turns, as far as the outline shows it.

`Pose::flap` takes the number of beats so far and their strength, which can both change over time. With a strength of 0, the bird glides with the wings of the photo. The page always beats the wings evenly.

## Joints from the detector

A small model, which we call the head, reads the inner maps of the detector and finds 16 joints of each bird: bill, neck, base and tip of the tail, and for each side the leg, ankle, foot, shoulder, wrist and wing tip. How it was trained and tested is in [joints.md](training/joints.md). `beaker/src/joints.rs` runs it.

**The detector's file doesn't change.** The head needs five values that the detector computes, but doesn't return. An ONNX file is a protobuf message, and readers merge a message that comes twice, so beaker appends 37 bytes with the names of these outputs to the bytes in memory. In ONNX Runtime on the CPU, the five normal outputs stay the same bit for bit:

| Detector (2 threads, 10 photos, median of 3 runs) | Time per photo | Peak memory |
|---|---|---|
| As released | 206 ms (197 to 222) | 412 MB |
| With additional outputs that nobody asks for | 224 ms (209 to 234) | 417 MB |
| With all additional outputs | 208 ms (207 to 231) | 409 MB |

The differences are within the noise. In beaker, the head runs right after the detection, so nothing has to be kept. On 90 photos, everything else that the detector found was exactly the same, and the median time per photo went from 287 to 298 ms, about 5 ms for each bird. If the variable isn't set, beaker loads the detector as before.

**Agreement with the training code.** Rust and Python both find 698 joints in 90 dev birds. They differ by 0.07% of the length of the bird at the median. The goal was that 99% are within 0.5%, and we missed it:

| Difference | All 698 joints | 678 joints with a likely place (`sure` of at least 0.5) |
|---|---|---|
| Below 0.5% | 96.6% | 97.3% |
| Below 1% | 98.1% | 99.0% |
| Below 2% | 99.3% | 99.9% |

Two wrists and one base of a tail are more than 20% apart, but their places were so uncertain that the animation usually wouldn't use them. Among the likely ones, the largest difference is 3.1%. Of all 1,440 joints, 8 are visible in one and hidden in the other. All of this comes from the resizing of the photo. With the same pixels, the joints are the same, and two resizing methods in Python differ just as much (97.0% below 0.5%). It doesn't make the joints less accurate: compared with the labels, the median error is 2.8% in both, and 92.0% (Rust) and 91.7% (Python) of the joints are within 10%.

### Which joints are used

About 40% of the birds have at least one joint in a wrong place, so a limb is left out if its joints can't all be right. Lengths are fractions of the longer side of the bird, and `sure` is how much of the probability is near the chosen place.

| Limb | Used if | Otherwise |
|---|---|---|
| All | Each joint is at most 0.05 outside of the outline | |
| Neck | `sure` is at least 0.5. The head's visibility isn't used for the neck and the tail | The outline |
| Tail | `sure` is at least 0.6 for the base and the tip | It stays still. The outline is wrong too often |
| Leg | Hip and foot are visible with a `sure` of at least 0.5, 0.05 to 0.6 apart, and the foot is lower. If both legs are in one place, the more certain one counts | A leg from the outline, if it ends at a visible foot |
| Ankle | It is visible, not near the ends of the leg, and no large detour | The leg turns at the hip |
| Wing | Shoulder, wrist and tip are visible, the wing isn't folded back, its parts aren't longer than 0.4 and 0.6, and its tip isn't at the tip of the tail. If one wing passes, a visible tip and a `sure` of 0.35 are enough for the other one | A second wing from the outline: what is on neither the head, the body, the tail nor the first wing |

A bird with a spread wing counts as flying even if the detector says otherwise, and a bird that seems to fly but has no visible shoulder doesn't beat its wings.

We chose these limits on the 545 birds with which the head was trained, using joints from a cross-validation, and confirmed them on 86 dev birds. The birds have labeled joints, and a joint is right if it is within 12% of the longer side from the label (neck and base of the tail: 15%). The test birds of the head were not used.

| Right | Training: outline | Training: detector | Dev: outline | Dev: detector |
|---|---|---|---|---|
| Neck | 439 of 499 (88%) | 484 of 499 (97%) | 70 of 84 (83%) | 82 of 84 (98%) |
| Tip of the tail | 286 of 478 (60%) | 383 of 440 (87%) | 45 of 78 (58%) | 67 of 71 (94%) |
| Base and tip of the tail | 266 of 478 (56%) | 376 of 440 (85%) | 42 of 78 (54%) | 66 of 71 (93%) |
| Foot | 177 of 350 (51%) | 215 of 242 (89%) | 27 of 49 (55%) | 33 of 34 (97%) |
| Hip and foot | 152 of 350 (43%) | 187 of 242 (77%) | 22 of 49 (45%) | 26 of 34 (76%) |
| Ankle | - | 63 of 83 (76%) | - | 5 of 8 |
| Wing tip | - | 282 of 289 (98%) | - | 40 of 40 |
| Shoulder, wrist and tip | - | 247 of 289 (85%) | - | 36 of 40 (90%) |
| Tip of a second wing from the outline | - | 39 of 52 (75%) | - | 5 of 5 |

The rows count what the rig uses, so they don't show what is missing: in the dev birds, 34 labeled feet weren't used (35 with the outline) and 10 tails (7). A tail that is hidden in the photo moved in 3 dev birds (7 with the outline). Of the 25 dev birds with spread wings, both wings beat in 21, one in 3, and none in 1. In the training birds, it was 154, 33 and 19 of 206.

The dev set is small. For example, the 95% confidence interval for tips of the tail is 86% to 98%. Two of the rules for wings were found by looking at two dev birds and then checked on the training birds, where they changed little. The lower limit for a second wing was chosen on the training birds, after a bird of the table below had shown the problem.

### How it looks

One AI agent compared still frames of extreme poses with the old and the new joints, so this is a rough judgment:

| Birds | Better | Same | Worse |
|---|---|---|---|
| 30 dev birds from CC0 photos | 16 | 12 | 2 |
| 31 examples of the GUI | 12 | 18 | 1 |
| 40 other CC0 birds | 18 | 22 | 0 |

We looked at the 40 birds only once, after everything else was finished. One was worse at first, a magpie that only beat one of its wings. That led to the lower limit for a second wing, and now it is better, so the last row is slightly optimistic. Three of the 40 are also among the examples. They are the test birds of the [next section](#which-motions-look-good), where three of the four remaining errors are now fixed: the tail and the legs of a pitta and of a wood-quail, and a landing gull whose wing was taken for the tail.

- **Better:** both wings beat, and the body stays still. Necks of a cormorant and an egret bend at the right place, a leg isn't taken for a tail or a tail for a leg, and legs bend at the ankles.
- **Worse:** in all three birds, a leg isn't found any more. In a hop, its foot slides along with the body.
- **New flaw:** where a raised wing begins behind the back, its edge can be stretched to a light spot, as in a booby among the dev birds.

## The page "Animation" of the GUI

Scenes are described in [scenes.md](scenes.md#in-the-gui). With "Collage", the page shows the collage of the page Collages, with the same birds, places, design and background. Both pages share one `Collages` with one `Choice`, so every change on one of them shows on the other, and "Undo" works across both. There are two exceptions. A print is a single picture, so the birds move without it. Patterns such as the kaleidoscope have no separate birds, and the page says that they do not move.

| File in `beaker-gui/src/` | Task |
|---|---|
| `view/animation.rs` | The page: the clock, the meshes, the joints under a finger, and the buttons. It is a module of `view/collages.rs`, because it uses the same private state |
| `collage/animation.rs` | What can be chosen (`Motion`, a part of the `Recipe`, so it is kept in the settings) |
| `collage/studio/animation.rs` | What takes time: finding the joints, computing the weights, and drawing a GIF frame by frame, on a thread or in a web worker |
| `app/tests/animation.rs` | The tests |

- **Drawing.** The studio sends a `Skin` for each bird. The page bends it 30 times per second and paints it with the texture that the page Collages uses. Until the mesh of a bird is there, it stands still. If the animation is paused or all motions are off, nothing is drawn any more.
- **Loop.** Each bird has its own loop of 6 seconds, which depends on its number, so a GIF shows what was on the screen.
- **Less motion.** If the system asks for less motion, the animation starts paused, and all birds are as in their photos.
- **Joints.** Touching a bird shows its joints. Each one can be dragged or moved with the arrow keys, and there is a switch between "Sitting" and "Flying". Corrections are kept in `Choice::fixes`, so they can be undone. They belong to the number of the bird and not to its seat, because another photo in the same seat has other joints, and the first one gets its own back. The studio then finds the other joints again: once the tail is where it should be, the leg beside it is a leg.
- **GIF.** It is 800 pixels wide or high, with 20 frames per second. It has a background even if the collage has none, because a GIF has no half-transparent pixels. A change to the collage or its motion stops it.

**Time per frame.** With 20 birds, a frame kept the page's thread busy for 3.1 ms (median; 95% took less than 4.5 ms) on a page of 390 x 844 points with two pixels per point, and for 3.3 ms (9.6 ms) on one of 1280 x 800 points. This was Chromium on a busy server without a GPU, where the drawing itself only managed 10 to 13 frames per second. We haven't measured it on a real phone or computer yet. While the animation is paused, no frames are drawn.

## Ways to bend a cutout

We compared three ways on the example photos, with the same joints and weights (`ways.rs` in commit 4e23bb7, since removed):

| | Hinged parts | Parts of the angle (chosen) | As rigid as possible |
|---|---|---|---|
| Idea | Each vertex belongs to one part, as in a paper puppet | Each vertex turns by its weight times the angle of the joint | The parts are fixed, and the neck between them deforms as little as possible ([Igarashi et al. 2005](https://doi.org/10.1145/1073204.1073323), [Sorkine and Alexa 2007](https://doi.org/10.2312/SGP/SGP07/109-116)) |
| Result | Steps in the outline at the throat and the nape | Smooth necks. Bills and heads keep their shape | Looks the same up to at least 18 degrees |
| Cost | None | None | A solver with hundreds of steps for each frame |

The usual linear blend skinning averages positions instead of angles, which makes joints thinner. With one joint at a time, averaging angles is just as simple and avoids that. [Bounded biharmonic weights](https://doi.org/10.1145/2010324.1964973) (Jacobson et al. 2011) are smoother than harmonic ones where parts meet, but they need a solver for quadratic programs. We only pass our weights through a smooth step function. Meta's [Animated Drawings](https://github.com/facebookresearch/AnimatedDrawings) (MIT License, archived in 2025) also uses a mesh from a mask, joints, and as-rigid-as-possible deformation, but for drawings of people.

Generative models that turn a photo into a video were not an option, because beaker shows nothing that is not in the photo.

## Which motions look good

This is about the joints from the outline. We chose the rules on the 31 example cutouts of the GUI and 30 birds from CC0 photos of iNaturalist, and then looked once at 40 other CC0 birds in extreme poses. They are by other photographers than the 30. Three are also among the examples, so we don't count them, and two are by photographers of examples. In 30 of the other 37 birds (81%, 95% confidence interval 65% to 92%), nothing moved that shouldn't. The judgment was made by eye by one AI agent on still frames, so it only shows roughly where the rules fail. We didn't count two small flaws, an odd blink in a dark mask and a kingfisher whose legs and tail are mixed up a little. With them, it would be 28 of 37. Afterwards, we changed the rules for tails and separate pieces with these birds in view, so they are no longer a clean test. That fixed three of the seven errors, and the other four remain.

| Motion | Verdict |
|---|---|
| Nodding and looking up | The best one. Quick turns with pauses in between look like a real bird, also for herons, cormorants and toucans |
| Turning the head to the viewer | Good in small steps. For owls and other birds that look at us, the face moves sideways |
| Wing beats | Good for birds with spread wings, seen from below or from the side. Weak if a wing points at the camera, because it is only squeezed. Half folded wings, such as those of a hummingbird, don't move |
| Tail flicks | Good if the tail was found |
| Blinking | Good enough, because it only takes 0.2 seconds. Single frames show stretched feathers |
| Breathing | Hardly visible, but a still bird looks less like a picture |
| Hops | Better if the ankles are known, because the legs push. Otherwise, they look like a sticker that jumps. They are off by default |

The seven errors:

| Bird | Error | With the outline | With the detector's joints |
|---|---|---|---|
| Pitta, wood-quail | The tail is taken for a leg and a leg for the tail, so the leg swings when the tail should | Remains | Fixed |
| Landing gull | Not recognized as flying, and a wing is taken for the tail | Remains | Fixed |
| Pitta behind a twig | The body rocks along when the head should move | Remains | Remains |
| Tanager in five pieces | A piece is distorted when the body crouches | Fixed | Fixed |
| Emu-wren | The tip of the very thin tail breaks off when the body crouches | Fixed | Fixed |
| Woodpecker | A corner of the tail stays behind | Fixed | Fixed |

A GIF with 12 birds, 800 x 600 pixels, 6 seconds and 20 frames per second has 2.9 MB. Choosing the joints takes 3 ms per bird on one core of the server, the mesh and its weights 6 to 8 ms, and a pose 0.03 ms. The joints of the detector make no difference to that.

## Models and data for joints of birds

The detector gives the head, the eyes, the bill, and the directions of head and body. It does not know the tail, the feet, or the wings. These sources do:

| Source | Points on birds | License |
|---|---|---|
| [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), 11,788 photos | 15: among them tail, both wings, both legs, nape, back, breast. No feet and no wing tips | Images for non-commercial research and education |
| [NABirds](https://dl.allaboutbirds.org/nabirds), about 48,000 photos | Not checked, because the terms rule it out | Non-commercial research, and [no products of any kind](https://dl.allaboutbirds.org/merlin-computer-vision-terms-of-use) without written permission, so we can't use it |
| [Animal Kingdom](https://github.com/sutdcv/Animal-Kingdom), frames of videos with many kinds of animals | 23 for all animals | On request with a form. The repository has no license |
| [APT-36K](https://github.com/pandorgan/APT-36K), [AP-10K](https://github.com/AlexTheBad/AP-10K) | Animals in general. We did not check whether birds are among them | MIT (APT-36K), CC BY 4.0 (AP-10K) |
| [SuperAnimal-Bird](https://huggingface.co/DeepLabCut/DeepLabCutModelZoo-SuperAnimal-Bird) of DeepLabCut, a ResNet-50 (about 100 MB) | 42: among them wrists, elbows and tips of the wings, both sides of the tail, tibia and feet | The model card has none. The [README of DeepLabCut](https://github.com/DeepLabCut/DeepLabCut#readme) says "SuperAnimal models are provided for research use only (non-commercial use)" |

**A first version works without any of these.** Head, blinks, breaths, and the wings of soaring birds only need what the detector gives already. The error that matters most, a leg taken for the tail, can be corrected by hand, and a cutout in pieces looks wrong with any joints. Better joints help with what the outline doesn't show: which thin part is a leg and which is the tail, where the feet of an upright bird are, and where the wings begin.

Instead, we labeled joints ourselves and trained a small head for beaker's detector. [joints.md](training/joints.md) describes the labels, the training and the test. SuperAnimal-Bird was not used as a teacher: in all photos of flying birds with spread wings, its wing tips were wrong, and for birds with long legs, it placed the feet at the top of the leg.

## Limitations

- About 9% of the birds with spread wings don't move them, and in 16%, only one wing moves (training birds). Often only one can be seen, but if there are two, it looks odd.
- Almost half of the visible feet aren't found. Such a foot isn't held in place, which shows when the bird hops.
- All birds beat their wings 2.2 times per second, although large birds are slower and small ones much faster.
- Sometimes, tail feathers or feet beside the body are taken for the second wing.
- The joints of the detector only work with ONNX Runtime on the CPU so far, so not on the website, and not with CoreML. On the website, only the birds of the examples have them.
- There is one joint for the neck. Long necks bend, but they don't stretch or fold.
- Folded wings never open, and birds don't take off. Most birds can't walk.
- Several birds that overlap in a photo are one cutout without a known head, so they only breathe and hop.
- Birds that turn with their place in a collage keep their shadow, which then turns as well, as in the GUI.
- GIFs have 255 colors for all birds together. Plumage with fine gradients shows a dot pattern.
- Neighbors in a tight layout can touch when a head or a wing moves, because `arrange` doesn't know how far they reach.

## How a series could drive the motion

This is a plan. Nothing of it has been built or tried.

In a series, the user has photographed how the same bird moves. beaker already knows which photos belong together and when they were taken, up to fractions of a second if the camera writes them. `Collection::best_bird_of_series` finds the same bird in each shot. From the simplest to the hardest:

1. **Borrow the poses.** We keep the best shot, and `Act` turns the head to where the bird looked in the other shots instead of to random angles. The detector already measures the directions of the head and the body in each shot, so this needs no other cutouts. Differences of more than 25 degrees would be left out, because the photo doesn't show the other side of the face. What moves is still a single photo, but the bird only looks where it really looked.
2. **Change the photo while the head turns.** Birds turn their heads within a tenth of a second and then hold still, so a cut to another shot can look like such a turn. Between the cuts, each shot moves a little as now. All shots need cutouts with the same size and position: scaled by the size of the head, as in the comparison of a series, and aligned at the feet, or at the body for birds in flight. Shots with another background or exposure would also need their colors matched.
3. **Wing beats from a burst.** With 8 or more photos per second, a slow wing beat has several real phases. Sorted by the angle of the wings, they could be a loop. This needs the tips of the wings, and therefore the joints from the detector.
4. **Bending one shot into the next** would fill the gaps. Where a wing or a foot is hidden in one of the shots, the mesh has nothing to show there, so we would only try it between similar poses.

We would start with the second one. It gives the largest gain, since all poses are real, and beaker has everything it needs except the alignment. The question for a test is in which fraction of series the cuts look like motion and not like a jump, judged on series by other photographers than those with which the rules were made. A bird that hops to another twig between two shots has to end the loop.

## Next steps

1. **The joints on every device.** The website and CoreML need the additional outputs, too, and the file of the head has to be small enough to be downloaded with the page "Animation". Results on all devices have to be compared.
2. **Other formats:** animated WebP has more colors and is smaller, and MP4 is what messengers expect. Neither has been tried.
3. **Series:** the first try, as described above.

## Keeping the branch easy to merge

New code is in new files. These are all places in existing files that the branch changes:


| File | Change |
|---|---|
| `Cargo.toml` | The crate is a member of the workspace |
| `beaker/src/session.rs`, `lib.rs` | `Model::with_inner` opens a model with additional outputs |
| `beaker/src/detector.rs` | `Bird::joints`, and the head reads the outputs if there is one |
| `beaker/src/collage.rs`, `beaker-collage/src/bird.rs`, `lib.rs` | `About::joints`, which move along when a picture is trimmed or reduced |
| `beaker-gui/Cargo.toml` | The crate as a dependency, `opt-level = 3` for it in the browser, and `gif` for the tests |
| `beaker-gui/src/app.rs` | The page is shown, and Ctrl+S makes a GIF there |
| `beaker-gui/src/nav.rs`, `frame.rs`, `widgets/icon.rs` | A fifth place with its title, address, key and icon, and tabs that are a little narrower |
| `beaker-gui/src/collage.rs` | `Recipe::motion`, `Choice::fixes` and `Make::Animate` |
| `beaker-gui/src/collage/cutouts.rs` | Joints are scaled with the picture |
| `beaker-gui/src/collage/studio.rs` | `Order::Animation`, `Answer::Animation`, and the work for them after everything else |
| `beaker-gui/src/examples.rs` | The examples have joints |
| `beaker-gui/src/view/collages.rs` | The field `animation`, and one line each where the page is shown, where answers arrive, and where a new collage begins. No prints while the birds move |
| `beaker-gui/src/view/collages/stage.rs` | `Wish::bend`, which returns a bent mesh for a bird. Without it, the bird is drawn as before |
| `beaker-gui/src/work/native.rs` | The detector is opened with the head if its path is set |
| `beaker-gui/src/sheets/collage.rs` | `can_share` is public |
| `beaker-gui/src/app/tests.rs` | The new page in the tests of all pages |

Merge `origin/main` before each larger step, and never rebase. Fixes that are useful without animation go to `main` in pull requests of their own.
