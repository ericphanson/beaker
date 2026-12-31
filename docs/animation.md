# Animation

The branch `eph/animation` is an experiment and may never be merged: cutouts of birds that move, in collages and GIFs. The crate `beaker-animation` finds the joints of a bird, bends its picture, and writes animated GIFs. It has no models, opens no files, and only moves pixels of the photo. The page "Animation" of the GUI shows the collage with birds that move. There is no command for it yet.

```bash
# A GIF of a collage in which the birds move. birds.json is described in the examples of both crates
cargo run --profile fast -p beaker-animation --example animate -- collage out.gif birds.json layout=ring size=720x550
```

## How it works

| File in `beaker-animation/src/` | Task |
|---|---|
| `rig.rs` | `Rig::of` finds the joints, and `Rig::corrected` also applies what a person has corrected (`Fix`). Head, eyes and directions come from the detector (`About`), and the neck, the tail and the legs from the outline. A rig is only a few points in units of the bird |
| `grid.rs`, `skin.rs` | `Skin` is a mesh over the picture, in which each vertex has weights for the head, the tail and the legs. `Skin::bent` returns where the vertices are in a `Pose` |
| `act.rs` | `Act` is a loop of poses: quick turns of the head with pauses, blinks, flicks of the tail, breaths, hops, and wing beats. A seed always gives the same loop |
| `draw.rs` | Draws the mesh without a GPU, for files. The GUI paints the same triangles as a textured mesh |
| `gif.rs`, `clip.rs` | Animated GIFs with one palette, in which each frame only has the pixels that changed. `Clip` makes them in small steps, so that the GUI can show how far it is, and stop |

**Joints.** The body is the largest circle that fits into the outline outside of the head. The neck is on the shortest path from the head to the body that stays inside the outline, so it also works for herons. The bill and the crest are whatever is only connected to the body through the head. Thin parts that point down are legs, unless a single long one points exactly away from the head, which is a tail. If in doubt, we choose legs, because a tail that stays still looks fine, but a bird that swings its legs does not.

**Weights** are harmonic: 1 on the head, 0 on the body, and as smooth as possible in between, computed only inside the outline, so that the bill of a heron does not pull at its chest. What is outside gets the weight of the nearest part of the bird, so that the border and the shadow of a sticker move along. In a cutout in several pieces, each small piece moves as a whole.

**No torn birds.** Where a bill lies on the breast, the mesh has the head right beside the body, and a nod would tear them apart. So `Skin::new` tries the largest motions of the head and the tail, and if neighbors in the mesh would move more than 0.05 units apart, this bird makes smaller ones. A unit is about half the length of the bird. Without this, and before the box of the bill limited what counts as bill, the picture was torn (more than 0.08 units) in 6 of the 31 example birds, 2 of the 30 dev birds, and 5 of the 40 test birds. Now it is torn in none of the dev and test birds. One example bird still has a gap of 0.09 units when it crouches, which only happens when it hops. `animate -- tears` counts them.

**Turning the head toward the viewer** treats the skull as a ball. The middle of the face moves against the direction of the bill, and the bill gets shorter. This works for up to about 25 degrees, because the other side of the face is not in the photo.

**Blinking** squeezes the eye to a line and stretches the skin above and below it. Eyes at the very edge of the head stay open, because closing them would dent the head.

**Wing beats** turn everything beside the body around the long axis of the bird. In the picture, wings get shorter, and their tips move up or down, a little later than the rest. A bird that was photographed with raised wings never lowers them below its body, because the photo does not show how that looks.

## The page "Animation" of the GUI

It shows the collage of the page Collages, with the same birds, places, design and background. Both pages share one `Collages` with one `Choice`, so every change on one of them shows on the other, and "Undo" works across both. There are two exceptions. A print is a single picture, so the birds move without it. Patterns such as the kaleidoscope have no separate birds, and the page says that they do not move.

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

We chose the rules on the 31 example cutouts of the GUI and 30 birds from CC0 photos of iNaturalist, and then looked once at 40 other CC0 birds in extreme poses. They are by other photographers than the 30. Three are also among the examples, so we don't count them, and two are by photographers of examples. In 30 of the other 37 birds (81%, 95% confidence interval 65% to 92%), nothing moved that shouldn't. The judgment was made by eye by one AI agent on still frames, so it only shows roughly where the rules fail. We didn't count two small flaws, an odd blink in a dark mask and a kingfisher whose legs and tail are mixed up a little. With them, it would be 28 of 37. Afterwards, we changed the rules for tails and separate pieces with these birds in view, so they are no longer a clean test. That fixed three of the seven errors, and the other four remain.

| Motion | Verdict |
|---|---|
| Nodding and looking up | The best one. Quick turns with pauses in between look like a real bird, also for herons, cormorants and toucans |
| Turning the head to the viewer | Good in small steps. For owls and other birds that look at us, the face moves sideways |
| Wing beats | Surprisingly good for birds with spread wings, seen from below or from the side. Weak if both wings point down or are half folded, because the wings are only squeezed |
| Tail flicks | Good if the tail was found |
| Blinking | Good enough, because it only takes 0.2 seconds. Single frames show stretched feathers |
| Breathing | Hardly visible, but a still bird looks less like a picture |
| Hops | They look like a sticker that jumps, because the legs do not push. They are off by default |

The seven errors:

| Bird | Error | Now |
|---|---|---|
| Pitta, wood-quail | The tail is taken for a leg and a leg for the tail, so the leg swings when the tail should | Remains |
| Landing gull | Not recognized as flying, and a wing is taken for the tail | Remains |
| Pitta behind a twig | The body rocks along when the head should move | Remains |
| Tanager in five pieces | A piece is distorted when the body crouches | Fixed |
| Emu-wren | The tip of the very thin tail breaks off when the body crouches | Fixed |
| Woodpecker | A corner of the tail stays behind | Fixed |

A GIF with 12 birds, 800 x 600 pixels, 6 seconds and 20 frames per second has 2.9 MB. Finding the joints and computing the weights takes 35 to 65 ms per bird on the server, once, and a pose 0.3 to 0.4 ms (measured while other programs were running).

## Models and data for joints of birds

The detector gives the head, the eyes, the bill, and the directions of head and body. It does not know the tail, the feet, or the wings. These sources do:

| Source | Points on birds | License |
|---|---|---|
| [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/), 11,788 photos | 15: among them tail, both wings, both legs, nape, back, breast. No feet and no wing tips | Images for non-commercial research and education |
| [NABirds](https://dl.allaboutbirds.org/nabirds), about 48,000 photos | Not checked, because the terms rule it out | Non-commercial research, and [no products of any kind](https://dl.allaboutbirds.org/merlin-computer-vision-terms-of-use) without written permission, so we can't use it |
| [Animal Kingdom](https://github.com/sutdcv/Animal-Kingdom), frames of videos with many kinds of animals | 23 for all animals | On request with a form. The repository has no license |
| [APT-36K](https://github.com/pandorgan/APT-36K), [AP-10K](https://github.com/AlexTheBad/AP-10K) | Animals in general. We did not check whether birds are among them | MIT (APT-36K), CC BY 4.0 (AP-10K) |
| [SuperAnimal-Bird](https://huggingface.co/DeepLabCut/DeepLabCutModelZoo-SuperAnimal-Bird) of DeepLabCut, a ResNet-50 (about 100 MB) | 42: among them wrists, elbows and tips of the wings, both sides of the tail, tibia and feet | The model card has none. The [README of DeepLabCut](https://github.com/DeepLabCut/DeepLabCut#readme) says "SuperAnimal models are provided for research use only (non-commercial use)" |

**A first version works without any of these.** Head, blinks, breaths, and the wings of soaring birds only need what the detector gives already. The error that matters most, a leg taken for the tail, can be corrected by hand, and a cutout in pieces looks wrong with any joints. Better joints would help with what the outline doesn't show: which thin part is a leg and which is the tail, where the feet of an upright bird are, and where the wings begin.

**Plan: more outputs of the detector.** The joints should come from beaker's detector, so that nobody has to download another model. `Rig::corrected` is the only place that finds joints, so it can read them from the detector later without changes elsewhere. Nothing has been trained yet.

- **First try:** a small head on the frozen detector. All of its other results then stay exactly the same.
- **Points:** base and tip of the tail, both feet, and the shoulder, wrist and tip of each wing, each with a flag for hidden points.
- **Teacher:** SuperAnimal-Bird can label photos for training. Its limit to non-commercial use is one that the detector already has. We ran it on the largest bird of 47 CC0 photos and judged the points by eye, without measuring them. The tail and the top of the legs are right for most sitting birds. In all photos of flying birds with spread wings, the wing tips are wrong. For birds with long legs, such as a lapwing, a stork and an egret, the feet are placed at the top of the leg.
- **Our own labels:** so wings and feet need labels by hand. Corrections that people make in the GUI stay on their devices, so they are not a source.
- **Evaluation:** a test set of its own with labels by hand, separated from the dev photos by photographer. We would measure the distance of each point in sizes of the bird, and most importantly, the fraction of birds in which something moves that shouldn't, compared with the rules above on the same birds.

## Limitations

- Wings of a bird only move if the detector is sure that the bird is flying. It missed 3 of the 12 flying birds in the test photos.
- If tail and legs are side by side, as in an upright bird seen from the front, the tail can be taken for a leg. Then it stays still, and in the worst case, a leg swings in its place.
- There is one joint for the neck. Long necks bend, but they don't stretch or fold.
- Folded wings never open, and birds don't walk or take off.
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

1. **Joints from the detector**, as described above.
2. **Other formats:** animated WebP has more colors and is smaller, and MP4 is what messengers expect. Neither has been tried.
3. **Series:** the first try, as described above.

## Keeping the branch easy to merge

New code is in new files. These are all places in existing files that the branch changes:


| File | Change |
|---|---|
| `Cargo.toml` | The crate is a member of the workspace |
| `beaker-gui/Cargo.toml` | The crate as a dependency, `opt-level = 3` for it in the browser, and `gif` for the tests |
| `beaker-gui/src/app.rs` | The page is shown, and Ctrl+S makes a GIF there |
| `beaker-gui/src/nav.rs`, `frame.rs`, `widgets/icon.rs` | A fifth place with its title, address, key and icon, and tabs that are a little narrower |
| `beaker-gui/src/collage.rs` | `Recipe::motion`, `Choice::fixes` and `Make::Animate` |
| `beaker-gui/src/collage/studio.rs` | `Order::Animation`, `Answer::Animation`, and the work for them after everything else |
| `beaker-gui/src/view/collages.rs` | The field `animation`, and one line each where the page is shown, where answers arrive, and where a new collage begins. No prints while the birds move |
| `beaker-gui/src/view/collages/stage.rs` | `Wish::bend`, which returns a bent mesh for a bird. Without it, the bird is drawn as before |
| `beaker-gui/src/sheets/collage.rs` | `can_share` is public |
| `beaker-gui/src/app/tests.rs` | The new page in the tests of all pages |

Merge `origin/main` before each larger step, and never rebase. Fixes that are useful without animation go to `main` in pull requests of their own.
