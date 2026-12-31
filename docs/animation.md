# Animation

The branch `eph/animation` is an experiment and may never be merged: cutouts of birds that move, in collages and GIFs. The crate `beaker-animation` finds the joints of a bird, bends its picture, and writes animated GIFs. It has no models, opens no files, and only moves pixels of the photo. There is no GUI and no command for it yet.

```bash
# A GIF of a collage in which the birds move. birds.json is described in the examples of both crates
cargo run --profile fast -p beaker-animation --example animate -- collage out.gif birds.json layout=ring size=720x550
```

## How it works

| File in `beaker-animation/src/` | Task |
|---|---|
| `rig.rs` | `Rig::of` finds the joints. Head, eyes and directions come from the detector (`About`), and the neck, the tail and the legs from the outline. A rig is only a few points in units of the bird, so it can be stored and corrected by hand |
| `grid.rs`, `skin.rs` | `Skin` is a mesh over the picture, in which each vertex has weights for the head, the tail and the legs. `Skin::bent` returns where the vertices are in a `Pose` |
| `act.rs` | `Act` is a loop of poses: quick turns of the head with pauses, blinks, flicks of the tail, breaths, hops, and wing beats. A seed always gives the same loop |
| `draw.rs` | Draws the mesh without a GPU, for files. A GUI can paint the same triangles as a textured mesh, as the page Collages already does with four corners per bird |
| `gif.rs` | Animated GIFs with one palette, in which each frame only has the pixels that changed |

**Joints.** The body is the largest circle that fits into the outline outside of the head. The neck is on the shortest path from the head to the body that stays inside the outline, so it also works for herons. The bill and the crest are whatever is only connected to the body through the head. Thin parts that point down are legs, unless a single long one points exactly away from the head, which is a tail. If in doubt, we choose legs, because a tail that stays still looks fine, but a bird that swings its legs does not.

**Weights** are harmonic: 1 on the head, 0 on the body, and as smooth as possible in between, computed only inside the outline, so that the bill of a heron does not pull at its chest. What is outside gets the weight of the nearest part of the bird, so that the border and the shadow of a sticker move along. In a cutout in several pieces, each small piece moves as a whole.

**Turning the head toward the viewer** treats the skull as a ball. The middle of the face moves against the direction of the bill, and the bill gets shorter. This works for up to about 25 degrees, because the other side of the face is not in the photo.

**Blinking** squeezes the eye to a line and stretches the skin above and below it. Eyes at the very edge of the head stay open, because closing them would dent the head.

**Wing beats** turn everything beside the body around the long axis of the bird. In the picture, wings get shorter, and their tips move up or down, a little later than the rest. A bird that was photographed with raised wings never lowers them below its body, because the photo does not show how that looks.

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

## Next steps

1. **GUI:** a page "Animations" next to "Collages", which takes over the birds and the design. The studio already sends each bird as a texture, and `Skin::uv` and `Skin::triangles` fit it, so the page only needs new positions for each frame. Computing the weights belongs in the studio, not in the page. Start with play and pause, a switch for each motion, and GIF.
2. **Correcting a rig:** drag the points of `Rig`, and a switch between "flying" and "sitting". This should fix three of the four remaining errors: the first pitta, the quail and the gull.
3. **Other formats:** animated WebP has more colors and is smaller, and MP4 is what messengers expect. Neither has been tried.
4. **Series:** going from the pose in one shot to that in the next.

## Keeping the branch easy to merge

New code is in new files. These are all places in existing files that the branch changes:

- `Cargo.toml`: `beaker-animation` in `members`
- `Cargo.lock`: `beaker-animation`, `gif` and `color_quant`

Merge `origin/main` before each larger step, and never rebase. Fixes that are useful without animation go to `main` in pull requests of their own.
