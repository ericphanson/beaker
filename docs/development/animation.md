# Animation

Cutouts of birds can move: they turn their heads, blink, beat their wings, and walk. The crate `beaker-animation` finds the joints of a bird, bends its picture, and writes animated GIFs. It has no models, opens no files, and only moves pixels of the photo. `beaker animate` and the [page Animation of the GUI](#the-page-animation-of-the-gui) let birds move through a scene, which [scenes.md](scenes.md) describes, or in their places in a collage:

```bash
# A GIF of a collage in which the birds move
beaker animate photos/ -o out.gif --layout ring --size 720x550
```

The joints come from an addition to the detector ([Joints of birds](../../models/detector/training/joints/README.md)), which is only downloaded (0.8 MB) when birds are to move, sit on a branch in a collage, or show their joints. Where it doesn't find them, beaker guesses them from the outline.

## How it works

| File in `beaker-animation/src/` | Task |
|---|---|
| `rig.rs` | `Rig::of` chooses the joints, and `Rig::corrected` also applies what a person has corrected (`Fix`). Head, eyes and directions come from the detector (`About`), and so do the other joints, if `About::joints` has them. A rig is only a few points in units of the bird |
| `limbs.rs` | Decides which of the detector's joints are used |
| `spread.rs` | Spread wings of which only the outline is known |
| `wings.rs`, `rhythm.rs` | How spread wings beat and how far, and rows of beats with glides in between |
| `walk.rs` | How a bird walks |
| `takeoff.rs` | How a bird leaves the ground, with two photos of it |
| `grid.rs`, `fill.rs`, `skin.rs` | `Skin` is a mesh over the picture, in which each vertex has weights for the head, the tail, the legs and the wings. `Skin::bent` returns where the vertices are in a `Pose` |
| `idle.rs`, `pace.rs` | What birds do in their places, and when, in collages and in scenes: turns of the head, blinks, flicks of the tail, shifts of weight, hops, and wing beats. See [Pace](scenes.md#pace) |
| `state.rs`, `manner.rs` | `State` says in plain numbers what a bird does at a moment, and `Manner` turns the small movements of it into a pose, and adds its breath. See [Scenes](scenes.md#overview) |
| `bones.rs`, `pins.rs`, `reason.rs` | What `--explain` and "Show why" show: the bones, which follow the mesh, and why the bird moves as it does. A `Reason` is recorded where the decision is made |
| `draw.rs` | Draws the mesh without a GPU, for files. The GUI paints the same triangles as a textured mesh |
| `gif.rs` | Animated GIFs with one palette, in which each frame only has the pixels that changed. The palette comes from a few frames and, to the same extent, from the birds alone, so that a red head stays red in front of a painting. |
| `scene/` | Birds that move through a picture ([scenes.md](scenes.md)). `scene/paper.rs` has [collages](#a-collage-is-a-scene-on-paper) |

### A collage is a scene on paper

`Scene::on_paper` makes a [scene](scenes.md) out of a collage. Its stage is a sheet of `Paper` with a size, a border and a shadow for the birds, and whatever is drawn above them. Each bird has a `Home`: the place that the design gave it. There, it does the same small things as a bird that sits in a scene. It never goes anywhere, because its route is `Route::Stays`, but it has a whole body like every bird of a scene, with legs that can walk.

Everything else works as in scenes: a moment of a bird is a `State`, whose `turn` says how far the design has turned the bird, `Scene::at` says what the birds look like, `Reel` makes a GIF, and `Staged` is for a website. These are the differences:

- **Depth.** The birds cover each other as the design wants it, and not by where their feet are. Plants are behind all of them.
- **Birds aren't planned.** None is left out, and none gets another size. Flowers and the moon stand still.
- **The wind** only moves plants and the birds on them. It is weaker than in a scene, see [On a branch](collage.md#on-a-branch).

A seed always gives the same loop. The same places at another scale give the same loop, too, so a GIF shows what was on the screen.

### Parts of a bird

**Joints from the outline.** This is what beaker uses without the joints of the detector. The body is the largest circle that fits into the outline outside of the head. The neck is on the shortest path from the head to the body that stays inside the outline, so it also works for herons. The bill and the crest are whatever is only connected to the body through the head. Thin parts that point down are legs, unless a single long one points exactly away from the head, which is a tail. If in doubt, we choose legs, because a tail that stays still looks fine, but a bird that swings its legs does not.

**Weights** are harmonic: 1 on the head, 0 on the body, and as smooth as possible in between, computed only inside the outline, so that the bill of a heron does not pull at its chest. What is outside gets the weight of the nearest part of the bird, so that the border and the shadow of a sticker move along. In a cutout in several pieces, each small piece moves as a whole.

**No torn birds.** Where a bill lies on the breast, the mesh has the head right beside the body, and a nod would tear them apart. So `Skin::new` tries the largest motions of the head, the tail, the wings and the ankles, and if neighbors in the mesh would move more than 0.05 units apart, this bird makes smaller ones. A unit is about half the length of the bird. Without this, and before the box of the bill limited what counts as bill, the picture was torn (more than 0.08 units) in 6 of the 31 example birds, 2 of the 30 dev birds, and 5 of the 40 test birds. Now it is torn in none of them, with or without the joints of the detector. Of the 545 birds with which the joints were trained, one is torn by 0.08 units when it crouches, which only happens in hops. The limit uses nearly the same measure as this count, so the count doesn't show whether a motion looks right. `animate -- tears` counts torn birds.

**Loose pieces.** A twig in front of a bird separates the end of its tail or a foot from the rest, and sometimes a leaf or a piece of the perch is in the cutout. In a moving picture, such a piece looks like a speck that follows the bird. `Bird::without_loose_pieces` drops pieces that are smaller than 15% of the largest one and not close to it (0.1 or more of the square root of its area), unless they are at the head or the bill. Collages keep these pieces. No head or bill is lost in 499 cutouts of random photos from CUB-200, and a bird without the end of its tail looks better than one whose tail hangs in the air.

Such a bird is no longer complete, though, so `Bird::has_lost_part` says whether a dropped piece was at the tail or at a foot. Without joints from the detector, beaker can't tell such a piece from background, so every dropped piece counts. In the 499 cutouts, 58 pieces of 43 birds are dropped. By eye, 38 of them are parts of the bird, 14 are background, and 6 are unclear:

| A piece counts as a part of the bird if it is | Parts found (of 38) | Background taken for a part (of 14) |
|---|---|---|
| within 0.05 of a foot or of the line from the base of the tail to its tip (used) | 32 | 3 |
| larger than 2% of the largest piece | 28 | 4 |
| larger than 1% of the largest piece | 34 | 7 |

We chose the rule with the same pieces, so these numbers are a little too good.

**Turning the head toward the viewer** treats the skull as a ball. The middle of the face moves against the direction of the bill, and the bill gets shorter. This works for up to about 25 degrees, because the other side of the face is not in the photo.

**Blinking** squeezes the eye to a line and stretches the skin above and below it. Eyes at the very edge of the head stay open, because closing them would dent the head.

**Legs** bend at the ankle when the body moves down, and the foot stays where it is. The ankle goes where both parts of the leg keep their length, on the side on which it is in the photo. The toes belong to the foot.

**Walking** needs two known legs that don't touch each other. Each leg swings by 20 degrees to the front and to the back, and the ankle bends while the leg goes forward. `Skin::walk` returns the pose and how far the bird has come, so that the foot that carries it stays exactly where it is. The body goes up and down a little as a result. Each leg has triangles of its own, so that the legs can pass each other, and the one that ends lower in the photo is in front.

`Skin::stride` is 0 for birds that can't walk. 52 training birds and 7 dev birds can, and both of their legs are in the right place in 47 and 7 of them. Most others stand with a leg that is hidden or not found, or with legs that touch. Better joints alone wouldn't change much: of 109 training birds with two labeled legs, 58 could walk if all joints were where the labels have them, and in 31 of the other 51, the legs touch.

**Legs that touch aren't cut apart.** We tried it with a minimum cut between the lines of the two legs, and wrote down first that at most 1 in 10 of the new walkers may look broken. In the first set for confirmation, 5 of 14 did. After a stricter rule for short and thick legs, it was 8 of 29 in a second set: toes of the far foot stayed with the near leg, or ground between the feet moved along with one of them. None of nine measures told these birds from the others, so we removed the cut.

**Wing beats** turn each wing around the long axis of the bird, first the inner part up to the wrist, and the outer part a little later. A photo doesn't show how far a wing points toward the camera, so we estimate it: the shorter a wing looks compared with the other one, the more its tip goes up and down, and if the body looks short, the bird flies toward the camera or away from it.

How far wings go depends on the bird, because feathers that are squeezed or stretched too much look broken. There are limits for calm beats, which go on for a long time, and for the strong ones of a bird that leaves the ground:

| Limit | Calm | Strong |
|---|---|---|
| Angle to each side | 32° | 45° |
| A wing keeps at least this part of its area | 40% | 40% |
| and at least this part of the length of the longer wing in the photo | 60% | 70% |
| Its parts get at most this many times as long | 1.3 | 1.6 |
| Neighbors in the mesh move at most this far apart | 0.12 units | 0.12 units |

If the tips would move by less than a quarter of the wing's length, the bird holds its wings still, which 12% of the birds do. So does a bird that another one overlaps in the photo, because it would pull a part of that one along. The others beat through 38° (calm) and 43° (strong) on average.

An AI model judged frames of birds from the training photos, and we chose the limits from its answers. With the first limits, 2 of 24 birds were broken in calm beats and 5 in strong ones. With the present ones, it is 3 and 5 of 59 training birds, and 0 of 14 dev birds, which were judged once. **14 birds are few.** Even with none broken among them, up to about 1 in 5 could be broken in general (95% confidence). Three of the training birds look broken at almost any angle.

**Rate.** Large birds beat their wings more slowly. If beaker knows the species, the rate follows from its mass (to the power of -1/6, from 2.1 beats per second at 15 g to 1.4 at 3 kg), and otherwise from the length of the wings compared with the head. All of these are slower than in nature, because faster beats look restless, and a GIF needs at least ten frames for each.

**Glides.** Wings that beat all the time look restless, too. So a bird beats them 3 to 5 times and then holds them still for a while (`Rhythm`). Fast wings have the longer rows and the shorter glides. In a scene, a glide takes 2 to 5 seconds on average, and no two rows or glides are equally long (`Rows`). The body doesn't bob with the beats, and the head moves by at most 0.4% of the bird's length from one frame to the next.

If the joints of a wing aren't known, everything beside the body turns, as far as the outline shows it. `Pose::flap` takes the number of beats so far and their strength, which can both change over time. With a strength of 0, the bird glides with the wings of the photo.

**In a collage**, a bird in the air stays in its place, and wings that beat again and again look restless there. So it beats them once to three times, a little more slowly, and then holds them as in its photo until its next turn. Only one bird beats its wings at a time. If its wings would cover the head of a bird behind it, they go less far or stay still. Closed wings never open.

**Take-offs** need two photos of a bird, one in which it sits and one in which it flies. The bird crouches, pushes itself off with its legs and leaps, and when it is in the air, the second photo takes the place of the first. At this moment, the bird has the same direction, size and angle in both. The size comes from whatever can be compared best: the distance from the eye to the tip of the bill, else the length of the back, else the size of the head. We don't blend the photos, because a blend of two poses has four wings, and a cut during a fast movement is hardly visible. `Takeoff::is_from_side` is false if the second photo shows the bird from the front or from behind. Then it seems to slide, and another photo is better.

Photos that fit are rare, but exist. We searched iNaturalist for CC0 observations whose text mentions flight or landing. Of 1,673, 102 have a sitting and a flying bird, and both are large enough in 29. We prepared 23 of these pairs, and 22 of them give a take-off.

## Joints from the detector

A small addition to the detector, which we call the head, finds 16 joints of each bird: bill, neck, base and tip of the tail, and for each side the leg, ankle, foot, shoulder, wrist and wing tip. How it was trained and tested is in [Joints of birds](../../models/detector/training/joints/README.md). `beaker/src/joints.rs` runs it.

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

Birds in the air need two more rules. Their legs can point anywhere, so feet don't have to be lower than the body. And the head is too careful about them, so they count from a lower visibility on. With these rules, 21 training birds have legs in the air, and they are right in 20. In the dev birds, all 6 are right.

We chose the limits on the 545 birds with which the head was trained, using joints from a cross-validation, and confirmed them on 86 dev birds. The birds have labeled joints, and a joint is right if it is within 12% of the longer side from the label (neck and base of the tail: 15%). The test birds of the head were not used. These are the results with the [second head](../../models/detector/training/joints/README.md):

| Right | Training: outline | Training: detector | Dev: outline | Dev: detector |
|---|---|---|---|---|
| Neck | 439 of 499 (88%) | 482 of 499 (97%) | 70 of 84 (83%) | 82 of 84 (98%) |
| Tip of the tail | 286 of 478 (60%) | 415 of 467 (89%) | 45 of 78 (58%) | 68 of 73 (93%) |
| Base and tip of the tail | 266 of 478 (56%) | 406 of 467 (87%) | 42 of 78 (54%) | 66 of 73 (90%) |
| Foot | 178 of 352 (51%) | 237 of 262 (90%) | 27 of 50 (54%) | 33 of 34 (97%) |
| Hip and foot | 152 of 352 (43%) | 209 of 262 (80%) | 22 of 50 (44%) | 28 of 34 (82%) |
| Ankle | - | 70 of 80 (88%) | - | 7 of 9 |
| Wing tip | - | 285 of 297 (96%) | - | 35 of 35 |
| Shoulder, wrist and tip | - | 246 of 297 (83%) | - | 33 of 35 (94%) |
| Tip of a second wing from the outline | - | 36 of 44 (82%) | - | 5 of 5 |

The rows count what the rig uses, so they don't show what is missing: 169 labeled feet of the training birds and 34 of the dev birds aren't used, and 47 and 9 tails. Of the 25 dev birds with spread wings, both wings beat in 18, one in 4, and none in 3. In the training birds, it is 155, 31 and 20 of 206.

The dev set is small. For example, the 95% confidence interval for tips of the tail is 85% to 97%. Two of the rules for wings were found by looking at two dev birds and then checked on the training birds, where they changed little.

### How it looks

**The second head compared with the first.** Of 100 birds, 52 can walk or beat their wings, and 49 could before. Better: a booby, the tails of gulls, both wings of a vulture, an albatross, an ibis, a magpie that is no longer torn, a lapwing that walks. Worse: a gull that flies toward us has its "tail" at the tip of a wing, a black bird has a shoulder at its tail, and an egret and a booby lost their far wing.

**The first head compared with the outline.** One AI agent compared still frames of extreme poses with the old and the new joints, so this is a rough judgment:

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

Two settings decide what the page shows. The first one says where the birds are: in a scene, which [scenes.md](scenes.md#in-the-gui) describes, or in the collage of the page Collages, with the same birds, places, design and background (`Recipe::shows_scene`). The second one says how much they move (`Pace`), and it stays when the first one changes:

| | In a scene | In a collage |
|---|---|---|
| Still | Not offered yet | Nobody moves, and there is nothing to play |
| Quiet | The birds stay in their places (`Plot::Rest`) | They do something half as often as usual |
| Natural, the default | They walk, swim and fly around (`Plot::Natural`) | What is usual for the library |
| Lively | They do something three times as often | The same |

The knobs count relative to the pace, so "How often" at 2 means twice as often as is usual for it. What a design can do is asked of the design: `Kind::paces`, `Kind::can_move` and `Kind::has_ground`.

Both pages share one `Collages` with one `Choice`, so every change on one of them shows on the other, and "Undo" works across both. There are two exceptions. A print is a single picture, so the page leaves it out and says so. Patterns such as the kaleidoscope have no separate birds, and the page says that they don't move.

| File in `beaker-gui/src/` | Task |
|---|---|
| `view/animation.rs` | The page: the pictures on their meshes, the joints under a finger, and the tabs. It is a module of `view/collages.rs`, because it uses the same private state |
| `collage/animation.rs` | What can be chosen (`Motion`, a part of the `Recipe`, so it is kept in the settings) |
| `view/frames.rs` | The clock: which frames are there, which ones to order, and what is between two of them. Scenes use it, too |
| `collage/studio/animation.rs` | Everything else for the screen, in a thread or in a web worker: choosing the joints, computing the weights, and bending the birds |
| `collage/studio/film.rs` | GIFs and files for a website, of collages and of scenes, made in steps |
| `why.rs` | The reasons of "Show why" as sentences |
| `app/tests/animation.rs` | The tests |

**Tabs.** On a phone, no tab is so high that it has to be scrolled, because a finger that scrolls would turn the knobs. A computer shows all of them beside the picture, and those of a scene fit into a window of 1280 x 800, so nobody has to scroll past the knobs. A test checks both.

| Tab | Scenes | Collage |
|---|---|---|
| Design | "Scene" or "Collage", the pace, [a few backgrounds](scenes.md#in-the-gui), the light of the place, "Show why" | "Scene" or "Collage", the pace, a button to change the design, "Show why" |
| Plants | The plants on which birds sit | No such tab, because they belong to the design |
| Motion | "How often", "Speed" and "How much", and "Wind" if it moves something | The first three, and which motions there are. Not there with "Still" |
| Birds | "How many", and a picture of each bird, also of those that are left out, with the reason | The birds of the collage |

- **The first three knobs** are the `Lively` of the library: how often something happens, how far birds move, and how fast. Every default is calm, and the knobs make the picture livelier. Their scales aren't linear, so that the default and round values are easy to reach. While a knob is turned, the old motion goes on.
- **A bird that is touched** has tabs of its own: its joints, other photos of it, and why it does what it does. A hint says so once, for four seconds, unless somebody has touched a bird before.
- **Joints from the detector.** Once the birds are cut out and are to move, beaker looks for their joints (`Cut::with_joints`), and keeps them together with the cutouts. Until then, the birds move with the joints from their outlines, and then all of them change at once. The joints of the example photos are already known (`examples/joints.json`).

How a collage moves:

- **Drawing.** The studio bends the birds ahead of time, 30 times for each second of the animation, and the page moves everything evenly between two of these frames. It paints the meshes with the textures that the page Collages uses. So the page's program doesn't contain the rules for motion, and a slow computation doesn't hold up the page. About half a second of frames is there in advance. If none is left, the birds stop until there are 8 again.
  - **What the studio sends.** For each bird an `Actor`: its bones, its joints, and the mesh as it is in the photo. Each frame then has the points of all meshes and bones in units of the birds, in the same format as the frames of scenes (`scene::frame`). The page knows where each bird is in the collage, so a bird that is moved there needs no new frames.
  - **Versions.** Each mesh has its own version, which the frames name. If a bird gets a sharper picture, it keeps the old mesh until there is a frame for the new one. If a joint is corrected, the bird is as in its photo until then.
  - **Rounds.** If the motions or the birds change, the frames are made again from the present moment on (`Animation::order_frames`), and the studio drops what was ordered before. Until the new ones are there, the old ones are shown. The birds then go from the old motion to the new one in 0.6 seconds, so none of them jumps.
  - **Standing still.** Until the mesh of a bird is there, it stands still. If the animation is paused or all motions are off, nothing is drawn any more.
- **Loop.** After 36 seconds, everything begins again. The birds share one plan for this time, so that usually only one of them does something, and a GIF shows what was on the screen. Hops are off unless somebody switches them on.
- **Less motion.** If the system asks for less motion, the animation starts paused, and all birds are as in their photos.
- **Joints.** Touching a bird shows its joints. Each one can be dragged or moved with the arrow keys, and there is a switch between "Sitting" and "Flying". Corrections are kept in `Choice::fixes`, so they can be undone. They belong to the number of the bird and not to its seat, because another photo in the same seat has other joints, and the first one gets its own back. The studio then finds the other joints again: once the tail is where it should be, the leg beside it is a leg.
- **GIF.** It is 800 pixels wide or high, with 25 frames per second. It has a background even if the collage has none, because a GIF has no half-transparent pixels. A change to the collage or its motion stops it, but the pages can be left while it is made.
- **Script and web page.** "Save" also offers the two files for a website that [website.md](../guide/website.md) describes (`FileKind` in `collage/animation.rs`). The studio makes them in small steps like a GIF. They have the same 36 seconds, and no explanations if "Show why" is on. Collages in them are 1,200 pixels wide or high.

**Time per frame.** With 20 birds, a frame keeps the page's thread busy for 2.1 to 2.5 ms (median) on a page of 390 x 844 points with two pixels per point, and for 2.3 ms on one of 1280 x 800 points. If the browser slows the thread down four times, it takes 11 ms. This was Chromium on a busy server without a GPU, which only drew 16 to 27 frames per second, so small differences mean little. On one iPhone, the page showed 60 frames per second, and none was late. While the animation is paused, no frames are drawn.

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
| Nodding and looking up | The best one. Turns with pauses in between look like a real bird, also for herons, cormorants and toucans |
| Turning the head to the viewer | Good in small steps. For owls and other birds that look at us, the face moves sideways |
| Wing beats | Good for birds with spread wings, seen from below or from the side. Weak if a wing points at the camera, because it is only squeezed. Half folded wings, such as those of a hummingbird, don't move |
| Tail flicks | Good if the tail was found |
| Blinking | Good enough, because it only takes 0.2 seconds. Single frames show stretched feathers |
| Breathing, swaying over the feet, a head that never quite stays where it is | Small, but without them, a bird in front of moving grass looks like a paused film |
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

A GIF with 12 birds, 800 x 600 pixels, 36 seconds and 25 frames per second has 5.6 MB. Choosing the joints takes 3 ms per bird on one core of the server, the mesh and its weights 6 to 8 ms, and a pose 0.03 ms. The joints of the detector make no difference to that.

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

Instead, we labeled joints ourselves and trained a small head for beaker's detector. [Joints of birds](../../models/detector/training/joints/README.md) describes the labels, the training and the test. SuperAnimal-Bird was not used as a teacher: in all photos of flying birds with spread wings, its wing tips were wrong, and for birds with long legs, it placed the feet at the top of the leg.

## Limitations

- About 10% of the birds with spread wings don't move them, and in 15%, only one wing moves (training birds). Often only one can be seen, but if there are two, it looks odd.
- About 40% of the visible feet aren't used. Such a foot isn't held in place, which shows when the bird hops.
- Sometimes, tail feathers or feet beside the body are taken for the second wing.
- Wings beat more slowly than in nature.
- There is one joint for the neck. Long necks bend, but they don't stretch or fold.
- Folded wings never open. A take-off needs a second photo, and most birds can't walk.
- Several birds that overlap in a photo are one cutout without a known head, so they only breathe and hop.
- Birds that turn with their place in a collage keep their shadow, which then turns as well, as in the GUI.
- GIFs have 255 colors for all birds together. Plumage with fine gradients shows a dot pattern.
- Neighbors in a tight layout can touch when a head or a wing moves, because `arrange` doesn't know how far they reach.

## Several photos of one bird

A series shows how the same bird moves, so its photos could drive the animation. This is what came of our ideas:

| Idea | Result |
|---|---|
| Change the photo while the bird moves | Used for take-offs, with two photos (see [above](#how-it-works)) |
| Wing beats from a burst: the shots of a flying bird, sorted by the phase of the beat | Stopped. Only 2 to 4 of 51 series from our evaluation set for series have enough shots for it |
| Turn the head to where the bird looked in the other shots | Not tried. It needs no other cutouts, because the detector already measures the directions |
| Bend one shot into the next | Not tried. Where a wing or a foot is hidden in one of the shots, there is nothing to show |

## What better joints would bring

This is the wish list for another training of the head, the most important wish first. It is based on the birds whose rigs we looked at.

1. **Wings that aren't found.** 10% of the birds with spread wings have none, so these birds hang in the air without moving. A further 15% have only one, although both can often be seen. Flying birds are what people look at first.
2. **The far wing.** It is often narrow, or partly behind the body. The second head misses it in some birds in which the first one found it, such as an egret and a booby.
3. **The tail of a bird that flies toward the camera.** It is sometimes marked at the tip of a wing. No joint at all would be better, because then the tail stays still.
4. **Shoulders in the wrong place:** at the tail, or beside the head or the bill. One wrong joint makes a whole wing useless. In the training birds, 96% of the tips are in the right place, but only 83% of the wings have all three joints there.
5. **Tips of wings and tails that are mixed up.** Five rules that compare the two didn't help on 270 wings of training birds.
6. **Hidden feet that are reported as visible** in standing birds. Such a bird could walk with a leg that isn't there.
7. **Feet and tails of flying birds.** The head is too careful about them.
8. **Ankles.** Only 42% of the visible ones are found. Without them, legs turn at the hip, which looks stiff but not wrong.

More labels of the same kind would help little: after about 300 birds, they no longer made the feet better ([Joints of birds](../../models/detector/training/joints/README.md)). And whether a bird can walk depends more on legs that touch in the photo than on the joints.
