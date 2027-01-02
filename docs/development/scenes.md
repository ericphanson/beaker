# Scenes

In a scene, the birds of many photos move around in one picture: some circle in the sky or fly past, others swim in a pod, walk on a beach, or sit on a wire. `beaker animate photos/ -o birds.gif` makes one, and the [README](../../README.md#animations) describes its options. This page explains how scenes work and why. [animation.md](animation.md) describes how a single bird moves: its joints, the mesh over its picture, and the beats of its wings.

Three rules decided most of what follows:

- **A bird never does what its photo contradicts.** A bird that sits in its photo never flies around. If it leaves, this takes half a second, in which it is blurred, unless another photo shows the same species in flight. Only pixels of the photo move, and beaker draws no new parts of a bird. Shadows, ripples, reflections and wires are drawn, because they belong to the scene and not to the bird.
- **If in doubt, less motion.** A calm scene with a few pauses looks better than one in which everything moves all the time, and small mistakes in a cutout are harder to see.
- **The same photos, options and seed give the same scene,** on any computer. The places of all birds are functions of time, so a slow computer shows fewer frames of the same scene, and a program can jump to any moment.

## Overview

| File in `beaker-animation/src/scene/` | Task |
|---|---|
| `habit.rs` | `Role::of` decides what a bird does (fly, swim, wade, walk or perch), and `View::of` from which side the photo shows it. Both return their reasons |
| `able.rs` | `Able::of` decides what the body of a bird can do and how, for example whether it can go to a side, and how it picks something up. The planner, collages and the [world](world.md) all ask here, and only decide what suits the moment |
| `stage.rs` | `Stage` describes where the water, the ground and the sky are in a picture, and `Stage::choose` finds the one that suits the birds |
| `plan.rs` | `Scene::new` leaves out bad birds, sets their sizes, and finds a route for each bird |
| `plan/real.rs` | How large birds are in front of a photo whose scale is known |
| `plan/room.rs` | Which birds are left out if there is too little room for all of them, or how much smaller all of them get |
| `light.rs` | The light of a place, in which birds look darker in the evening |
| `tones.rs` | The lightness of each part of a background, so that birds are [where they can be seen](#where-birds-can-be-seen) |
| `plan/perch.rs` | Birds that sit, and on what: a place in the picture or a wire. Each is a `Perch` (`beaker-collage/src/perch.rs`), a line for the feet |
| `plan/join.rs` | Birds that come after the scene was planned, and find a place between the others |
| `../dice.rs` | The random numbers of each bird |
| `script.rs` | `Script`: everything that a bird does during the loop, and `Script::state` for what that is at a moment. It includes the trips of birds that fly away and come back |
| `leave.rs` | Birds that [fly away and come back](#birds-that-fly-away) without a photo in flight, in scenes and collages: which one, and who looks after it |
| `route.rs` | The routes of the script: where a bird is at a moment, how far away, and how it gets there |
| `../state.rs` | `State`: what a bird does at a moment, in plain numbers, and the `Camera` |
| `body.rs` | `Body::show`: what a bird looks like in a state |
| `../idle.rs`, `../pace.rs`, `../manner.rs` | What a bird does in its place, such as looking around or pecking, when, and how that looks. Collages use them, too |
| `paint.rs` | `Scene::layers` returns everything that is in front of the stage as textured meshes, from back to front. `Stickers` paints them without a GPU, for files |
| `explain.rs`, `text.rs` | The tags beside the birds, the marks on the stage, and their letters |
| `frame.rs` | `Scene::frame` returns everything that a program has to draw at a moment, and `write` and `read` turn it into bytes and back, for a program that computes frames in one place and draws them in another |
| `painter.rs` | A `Painter` draws moments of a scene for files, in any size |
| `still.rs` | `Scene::best` finds the moment that makes the best [picture](#a-scene-as-a-picture) |
| `reel.rs` | A GIF of a scene, made in steps, so that a program can show how far it is |
| `paper.rs` | `Scene::on_paper`: a collage whose birds move in their places is a [scene on paper](animation.md#a-collage-is-a-scene-on-paper) |
| `../live/` | A scene or a moving collage as a [script for a website](../guide/website.md), which draws it on a canvas |

`Scene::new` needs the cutouts (`Bird`), their meshes (`paint::skin`) and a `Choice` with the size, the length, the seed, the plot and optionally a stage. Everything that beaker knows about a bird comes from `Bird::about`: the pose, the habitat, the joints, the name and the traits of its species. Each of them can be missing, and each use has a default that moves less.

**What a bird does and how it looks** are separate. Its script only says what it does at a moment, as a `State` of plain numbers: its place, its distance, the side to which it looks, how many steps or wing beats it has done, and which small movements it has begun and when. Its body turns this into a pose, a turn and a place on the canvas (`Shown`), and doesn't know who has made the state. So a simulation such as the [world](world.md) can move the same birds: `Scene::states` returns the states of the script, and `Scene::show` shows any others. A state can be written as JSON.

Three rules keep the two apart:

- **Places are in lengths and not in pixels.** One length is the height of what the scene shows. Only the `Camera` of a scene knows how many pixels that is. Scenes are also planned in lengths, so a canvas with twice as many pixels shows the same birds in the same places. There are two exceptions. Birds from blurred or small photos are drawn smaller on a large canvas, because these photos don't have enough pixels for it. And birds that fly toward the viewer sway by 12 pixels on any canvas.
- **Whoever moves a bird counts its steps.** The place moves evenly by the length of a step with each of them, and the body moves a little ahead of its place or behind it, so that the foot on the ground stays where it is.
- **The wind isn't part of a state.** It belongs to the place and the moment, and bends the birds after their bodies have been shown.

**Birds that somebody puts somewhere** (`Choice::places`, `plan/place.rs`) can be anywhere in the picture, because what suits a scene is only beaker's taste. Nothing that beaker would object to counts for them, such as a missing ground, a part that is cut off, or too many birds. They get their places first, and the others find theirs around them. A point beside a branch or a wire means the branch (`Planner::go_onto`), because nobody hits it exactly with a finger. Where there is no ground, a bird stands there as in its photo, without a shadow. It is as large as in the middle of the ground then, because the distance below the horizon would make it a speck. A bird that flies circles around its place. `Where::mistake` says what is impossible, and `Where::remark` what may surprise somebody.

**Two ways to choose a size.** `scale` is relative to the usual size, which depends on how many birds there are. `height` is a fraction of the picture, so nothing else changes it. It also holds for birds whose place beaker chooses. Only a bird that circles in a small picture can be smaller, because the circle would not fit otherwise.

**Birds that come or go.** Each bird has its own random numbers, made from the seed, the name of its photo and its number there (`key`). A bird in a plan has a name, which counts instead of its photo, or a `seed`, which is the key itself. Keys have 32 bits, because jq and JavaScript round integers from 2^53 on. The scene is planned in the order of the keys, so the order of the list doesn't matter, and a saved scene comes back the same if its files have other names. But the best place for a bird does depend on the others, and there is less room for more birds. `Scene::new` would therefore move all birds if one is added. `Scene::fill` starts from a scene that exists already, and only decides what is open: it finds a place for a new bird between the others, and plans a bird again if its photo, its size or something else about it has changed. All others keep their places, their sizes, and what they do and when. If there is no room for a new bird, it is left out. If more birds are still to come, `Choice::expected` is how many there will be, and the first ones are only so large that the others have room beside them. `Scene::rearrange` gives all birds of a scene the best places again. If everybody moves more or the loop has another length, the birds stay in their places, and only the times change. With another background, other plants, another seed or another size of the picture, `fill` plans the whole scene, like `new`.

## What each bird does

| In the photo | In the scene |
|---|---|
| Flying | Circles, flies past, hovers, or comes closer, depending on the species, the view, and whether there are birds below |
| In the water | Swims in a pod, or wades if it stands in the water |
| On the ground | Walks, runs or hops a little, and pauses |
| In vegetation or on a structure | Sits on something in the picture, or else on a wire |
| Pose uncertain | Flies if its wings are spread, walks if legs can be seen, and otherwise sits |

**Swimming or standing.** The pose "in water" includes herons that stand in the water. A heron that glides over a lake like a duck looks wrong, so beaker checks three things: whether the body is high above the lower edge of the bird, whether the detector sees feet, and whether there are legs, unless the species lives on the water. On 32 birds in water that we labeled by hand and that weren't used to write the rule, it is right for 28 (88%) if the height of the water line is known. Without the joints of the detector, or with the pose that the model itself predicts, it is right for 23 (72%).

**Birds that overlap.** Birds that overlap in the photo are cut out together, and nobody knows where the head of each of them is. But they nearly always do the same. Of 4,762 such groups in our evaluation photos, the detector reported a single pose for 91%, none for 5%, and different ones for 5%, mostly "in water" and "on the ground" at the edge of a pond. So the pose with the most votes counts. Together, two birds are 1.5 times as large to the eye as one of them, and three are 1.9 times as large (`traits::together`). Without that, a pair of geese looks like goslings beside a single goose. A group swims like a single bird, but on the ground it stays in its place, because its legs can't move.

**Views.** A bird that is seen from the front or from behind would slide if it went to a side. It stands, drifts in one place on the water, or comes closer from far away in the air. Whether a photo shows a bird in profile is decided from its joints: if the bill is close to the tip of the tail from left to right (less than 0.74 of the longer side of the bird), *and* the neck is close to the base of the tail (less than 1.2 girths), it isn't in profile. The first limit is the one from [View, contact, activity and light](../../models/detector/training/details/README.md). Alone, it stopped 40 of our birds, of which 23 were in profile, for example ostriches, whose long legs make their trunk look short, and birds that feed. The second limit was chosen on our own set of birds and then checked on 45 other birds that aren't in the air: together, the two limits find 6 of the 8 birds that are not in profile, and wrongly stop 1 of the other 37. With the first limit alone, it would be all 8, but 6 of 37 wrongly. A wrongly stopped bird only moves less. For birds in the air, the limits don't work, and `is_from_side` in `takeoff.rs` decides which photo is good enough for a take-off.

**Missing parts.** In a collage, a bird that is cut off at the edge of the photo can hide its edge. In a scene, it would move through the picture with half a wing. Beaker therefore leaves out birds that are cut off or torn, those without a head if most others have one, and those that overlap another bird in the photo, unless no other bird is left. Two or three birds that overlap while they stand or swim aren't left out, because they look good together. If there are more birds than the scene may have (12 in the command), it keeps the clearest ones, of as many species as possible.

Beaker only knows that a head is missing if the detector doesn't report one. Sometimes it reports the head of a bird that hides it behind a leaf or its own back, with a confidence of about 0.5 and without eyes or a bill. We found no rule that leaves out such birds and keeps the others, because ostriches whose heads can be seen well look the same to the detector.

If a photo has a dark frame, the cutout ends where the frame begins, and not at the edge of the photo, so half a bird can look complete to beaker. The detector's box often still reaches the edge. We tried to count such birds as cut off, in 870 photos of birds whose boxes reach the edge (CUB-200 and our evaluation sets for cutouts and series). Of 1,266 cutouts, 4 were newly cut off: two rightly (the end of the tail is missing), one wrongly, and one is a group of pigeons with at most a foot missing. In the 618 birds that were judged for collages, it was one, which both judges called whole. So the rule is wrong about as often as it is right, and beaker doesn't use it.

A bird behind the straight edge of a feeder or a roof can also lack its feet or its tail without beaker noticing. Away from the edge of the photo, it only counts as cut off if at least 35% of one side of the cutout is straight, because the backs and bellies of complete birds can be almost straight too.

Such a bird is no longer complete, though. If a dropped piece was at the tail or at a foot, the bird counts as partly hidden: it is only in the scene if there are fewer than three complete birds, and the command says so. Dropping a piece of background changes nothing else. Without the model for the joints, beaker can't tell the two apart, so every dropped piece counts. In the 499 cutouts, 58 pieces of 43 birds are dropped. By eye, 38 of them are parts of the bird, 14 are background, and 6 are unclear:

| A piece counts as a part of the bird if it is | Parts found (of 38) | Background taken for a part (of 14) |
|---|---|---|
| within 0.05 of a foot or of the line from the base of the tail to its tip (used) | 32 | 3 |
| larger than 2% of the largest piece | 28 | 4 |
| larger than 1% of the largest piece | 34 | 7 |

We chose the rule with the same pieces, so these numbers are a little too good.

**Series.** A burst shows the same bird again and again, and three killdeers in the same pose look like a mistake. So a scene only uses one photo of each series, as `beaker cull` groups them: photos in the same directory that are at most two seconds apart. It is the clearest photo whose birds have a place in the scene. All birds in that photo stay, because they are different ones, and so do those in several crops of it. In a scene at rest, a bird can also have a photo from the same series in which it flies away. If your own photo is the background, the others of its series aren't used. The GUI chooses the birds itself and passes only one photo of each series, unless you add more.

**Chosen birds.** A program can pass birds that somebody has picked one by one (`Choice::wanted`). They come before clearer ones, also if something is wrong with them, and are only left out if the scene has no place for what they do, for example no water.

**Ways.** People can also choose what a single bird does, and on which side it is (`Wish::way` and `Wish::side`). Each bird only has the choices that its photo and its species allow (`Actor::ways`), so a program can offer exactly these, and ignores any other wish. The plot only decides what it does without a wish, which is the first one of these:

| The bird | Ways |
|---|---|
| Flies, seen from the side | Circle or pass, also above birds on the ground or on the water. Hover, if the species does that |
| Flies, seen from the front or from behind | Approach. Hover, if the species does that |
| Swims | Wander, which is to swim its own way, swim to one side and back with the others, or drift in its place |
| Stands on the ground or in shallow water | Wander, which is to go far with pauses, walk a few steps, or stay. Sit, if the stage has something that suits the species |
| Sits | Sit |

Every bird that doesn't fly in its photo can also leave, which is to [fly away and come back](#birds-that-fly-away). Birds that overlap in the photo can't, and neither can species that don't fly, such as penguins.

**Natural.** This is the usual plot. Every bird that can wander does so, at its own pace and with its own pauses. A swimmer paddles for a few seconds, glides until it is slow, and rests or turns around before it goes on. A bird on the ground goes a good part of the way through the picture with stops in between, and its legs are beside each other when it stands. A bird whose feet are hidden goes along behind the grass. Two birds whose feet are at nearly the same height avoid each other, and otherwise the nearer one passes in front.

Two kinds of birds move less. If the legs of a bird [can't be moved one by one](animation.md), it goes in small hops in the pose of its photo, so it goes less than half as long as others. A bird whose bill points back to its tail stays, because most of these sleep or look over their backs. We chose this rule with 67 CC0 birds on the ground or in water. It found six of them, of which five slept or looked back, and one was unclear. Among 160 other birds, it found three: one looked back, and two were seen almost from the front. Beaker can't tell yet whether a bird preens its breast. A rule for bills that point to the body only found birds that looked at the camera among the 160, so we left it out.

Birds on water or on the ground that are seen from the front only drift or stay, and so do all birds without a wish in a scene at rest. A bird that hardly walks only stays. Birds that stay, wander, walk, drift, hover or sit can be on the left or on the right, and the others need the whole width. In 800 scenes with 1 to 20 birds, half of the birds got a random wish. Of 3,014 wishes, one wasn't followed: in a loop of 12 seconds, a bird had no time left for a walk. Of 1,376 birds with a side, 4 were on the other one, all on a wire where most birds should be on the same side.

**Unclear birds.** Sometimes beaker knows neither the pose of a bird nor where its legs are. It would sit on a wire, which can contradict the photo: in one of our examples, this was a pelican that swims. It is left out if there are at least three others. Of 331 birds in our scenes, 105 would sit on a wire, and 15 of these were unclear. 13 of the 15 overlap another bird, and beaker didn't know a pose of such birds yet.

**Open wings.** A bird that holds its wings open in the photo would sit on its wire like that for the whole scene. It is left out if there are others. The feathers of a closed wing hide the shoulder, so beaker looks at how clearly the detector sees a shoulder. The detector is certain above 0, but it is often too careful, so the limit is -1. We chose it with the photos of our own scenes. Of 314 sitting birds from CUB-200, the rule finds four: a crow, a hummingbird and a warbler with open wings, and a woodpecker whose wings are closed.

## Motion

**Turning around.** A cutout has only one side. Mirrored, it shows the other one, which is correct for nearly all species. On the turn itself, a bird gets narrower, and then wider on the other side, like a paper figure that is turned over. At the narrowest point, it would be a line, which looks like a mistake, so it never gets narrower than 55% of its width and switches to the mirrored picture there. This moment is short, about a third of a second. Birds turn while they are slow: a circling bird at the left and right end of its circle, a swimmer at the end of its way, and a walking bird in a pause, with a small hop.

**In the air.** Two or three birds share one circle and are evenly distributed over it, so they circle each other. The circle is seen from a little below: it is 30 to 46% as high as it is wide, and a bird is 22% larger in front and 22% smaller behind. Speed, radius and height change slowly, and the bird leans into the curve. Its whole circle has to fit into the picture, with its wings. If a picture is narrow, the circle is flatter and the birds are smaller, because a head that is cut off in each lap looks worse. There are circles if the scene only has birds in the air, or birds on wires. Above birds on the ground or on the water, the others fly past one after the other, which is calmer. Birds that are seen from the front come closer from far away, and hummingbirds and kestrels hover.

How the wings beat depends on the species (`traits.flight`): eagles soar with few beats, gulls beat their wings and glide in turns, small songbirds close their wings between short rows of beats and bounce up and down with them, and ducks beat longer rows. In truth, ducks never pause, but that looks restless. Without a name, a bird beats its wings and glides in turns.

We tried to let birds that are seen from directly below turn freely, like a picture on a turntable. If the bird wasn't really seen from below, it flew upside down. The detector can't tell yet, so these birds also keep their upright side.

**On the water.** The pod swims to one side and back. Its birds keep their places, so they never swim into each other. They are in two rows, or three from seven birds on, and about half a bird is between two neighbors, except where one is clearly behind the other. Each has its own slow sway, and not all of them turn at the same moment. They rise and fall by 1.2% of their size four times in 17 seconds. Below the water line, a bird fades out, and a faint reflection and a few rings follow it, which stay behind if it swims.

The water line isn't the lower edge of the cutout, because photos show swimmers from a little above, and their lower edge is the side that is nearer to the camera. With the joints, the line is within 0.02 to 0.03 units of the one that we drew by hand, at the median.

**On the ground.** A walking bird takes a few steps, pauses, looks or pecks, goes on, and comes back by the same way. The ground moves below it by exactly the length of its steps, so its feet don't slide. Plovers and other runners run a little and stop, and sparrows hop. A bird whose legs can't be separated in the picture takes small hops instead of steps, and one that is known to walk badly, such as a loon, stays where it is. Each bird has a soft shadow at its feet.

**Picking something up.** A bird bends down around its hips until its bill is on the ground. Many photos don't allow that. If a bird looks toward the camera, its bill is above its feet, and its breast is in the ground before its bill. So beaker measures how deep the lowest part of the bird would be below its feet (`Skin::sinks`). The bird bows toward the viewer instead if that is more than 20% of its height, or more than 10% while its bill is still in the air: everything above its hips gets lower in the picture (`Pose::stoop`). Birds from the front also do so whenever their bill can't get to the ground. We also tried to move only the head, but it went down behind the breast, and the shoulders stayed up beside it. The view alone can't decide this. Some birds that count as seen from the front have their bill on one side and can bend down, and a dove that fell over counts as seen from the side.

We chose the 20% on half of our free photos, where the dove sinks in by 38% and the other birds on land by at most 20%. On the other half, 69 birds from the side bend as before. By eye, 28 of the 40 others look better than before, 2 look worse, and the rest neither. One of the two is a stork, whose bill is longer than the detector thinks. We added the 10% later, because the detector sometimes finds only one leg of the dove and sometimes both, and with both it sinks in by only 14%. This changed two more birds, which had also fallen over.

If the feet are hidden in the photo, for example by grass, a bird on bare sand would float. In the dunes, it stands behind the grass on the ridge, so beaker prefers this picture for such birds. In other pictures they are left out, unless the scene would otherwise be empty. At first, they stood in front of all others, and the lower edge of the picture hid their feet, but that looked like a mistake.

**Sitting.** Some pictures have something to sit on, such as the bridge in the picture "river" (`Stage::perches`). Birds that sit in their photos are there, and only if there is nothing, beaker strings wires. Birds that sit on a wall or a bridge are behind those on the ground and in the water, as far away as the place where it stands, and therefore smaller, but never smaller than 55% of the usual size. Their feet are a little below the line, by 4% of the height of the bird, because a bird that stands exactly on an edge seems to float.

**Plants.** `beaker animate --decorations auto` puts a [plant on which birds can sit](collage.md#on-a-branch) in front of everything else, and `--decorations ardisia,log` those that you choose (`Choice::plants`). `bough::suiting` picks one that holds many of the birds: birds from the ground get a rock, a log or a stump. `bough::stand` finds a place for each plant, and `bough::seats` finds one for each bird, both in the same way as in a collage, so nobody hides anybody and the birds have the same size there. Each twig is a `Perch` with a name such as `ardisia/low`.

One plant has room for up to four birds and two plants for seven, and a small one such as the stump for fewer (`bough::room`). The others sit on something in the picture, or aren't in the scene. Birds that swim, walk or fly are behind the plants, as in a photo that somebody took through a bush. Those on the water or the ground stay beside a plant that would hide them, or behind a log. Those in the air fly past instead of circling, so no leaf hides them for long. The plants get the light of the place, like the birds.

Nobody sees a plant without a bird, and `auto` has no plants in front of a photo. Unless somebody chooses a background, it is one of the calm paintings that a collage has behind a branch. In front of a painting, birds from the ground stand on the log or the rock, and not somewhere in the painting. Twigs hold four times the weight that they would in nature, because nobody minds a pigeon on a twig of an old print, but a goose looks odd there. If nobody could be in the scene otherwise, any bird sits on any plant.

Real birds don't sit in even rows. Two or three are close together, then there is a gap, and then one sits alone. So birds of the same species or from the same photo usually form a group, and others sometimes do. Within a group, the gaps are 2 to 32% of the width of a bird, and groups are at least 1.5 widths apart, unless the perch is full. The rest of the room is distributed very unevenly, and in 40% of the scenes, one end stays empty. Nothing forbids a strange neighborhood, and another seed gives another one.

A bird that stands on the ground in its photo can also be on such a place: always if the picture has no ground, if somebody chooses that, and otherwise now and then. It depends on the weight and the way of life of its species (`Player::can_go_up`): an egret on a bridge is fine, but not on a wire. Birds whose feet can't be seen stay on the ground.

**On a wire.** If there are more than six, or if they are too wide for it, they get more wires at other heights: up to four, or up to two above the horizon if there are other birds on the ground, on the water or in the air. Some birds turn around, so each has as much room on both sides of its feet as its longer side needs. The gaps between the birds are random. In a photo of your own, wires are in front of the sky if at least a fifth of the canvas is sky, because birds are seen best there. Otherwise, they are in front of whatever is above the water and the ground, such as hills, trees or houses, and if the water or the ground begins near the top, in the upper 40% of the canvas.

Until January 2027, birds that sit were left out if there was too little sky. With 12 birds, of which 5 sit in their photos, this was the case in 31% of the scenes in front of 60 landscapes, and now there is a wire in all but one of 480 scenes. On average, 5.8 instead of 4.8 birds are there. Most of the others are cut off or partly hidden in their photos, or need water or ground that isn't there. The birds on the wires are as easy to see as before, measured by how much they differ from the photo behind them. But 3 of 366 were dark birds in front of dark trees, where they were hard to find. This led to the rule in [Where birds can be seen](#where-birds-can-be-seen). In somebody's photo, wires that aren't in front of the sky have a light upper edge. Without it, they could hardly be seen in front of trees, and the birds seemed to hang in the air.

Herons, ducks and eagles don't sit on wires (`Player::suits_wire`): birds above 1.5 kg, and those that live on or beside the water above 300 g. They stand on the ground if the picture has some and their legs can be seen, and otherwise they are left out, unless nobody else is there.

If the feet of a bird that sits can't be seen, its body touches the wire or the bough. `foot` in `beaker-collage` finds the point, so it is the same as in a collage. At first, scenes only estimated how far below the middle of the body the feet are, and then a round pigeon floated above its wire. Among 53 CC0 birds without visible feet, three floated before, and none does now.

**Resting** (`Plot::Rest`) is the quiet kind of scene: all birds stay in their places. If another photo shows the same species in flight and from the side, one of the birds crouches, leaps, and flies away after about a third of the loop. A few of the others look up, one after the other, and it comes back before the loop ends, from the other side. So that it doesn't fly across the others, it sits on the highest wire, and it goes to the side and climbs at the angle with the fewest birds in its way. A small bird flies faster, so that it is outside of the picture before its way back begins. In loops shorter than 6 seconds, nobody flies away. The bird changes its photo during the leap, when the wings move most.

## Birds that fly away

A bird of which we only have a photo at rest can fly away, too, in scenes and in collages. It does so like the visitors of a [world](world.md): `Floor::way_out` and `Floor::way_back` plan a `Flight`, which is so quick and blurred that nobody sees that the wings don't move. So there is one piece of code for both, and `Trip` in `script.rs` only says when it happens. A bird comes back to the same place from behind, or from the nearer side if the other one is far away. Then it lands the other way around, and turns afterward.

This happens once in the loop if somebody chooses it (`Way::Leave`), at the times in a plan (`Journey` without `flying`), or by itself in lively pictures (`Lively::lets_leave`). If one of the birds has a photo in flight, this photo is used instead.

**Who leaves.** A small bird near the edge of the picture is best, and chance decides between similar ones (`Scene::cost`). Beaker never chooses the only bird, and none that the edge of its photo or of the picture cuts off, swims far away, or would be seen in the air for more than half a second. Since the rating of a bird doesn't depend on the others, the same one leaves if another bird changes. In a scene, it is also remembered.

**The others** do exactly the same as without it, which a test checks, except that one or two of them look after it. So the plan that a scene keeps (`Scene::fill`) doesn't include a bird that beaker has chosen. If that bird would go around, it stays in one place instead.

**In long loops**, a bird is away for at most 16 seconds. Otherwise, its place would be empty for a minute in an animation for a website.

## Pace

The animations should be like the films that people leave running while they work: something small happens, then nothing for a moment, and then something else. At first, every bird had a pace of its own. With 20 birds, a movement then began every 0.14 seconds, and the picture was restless, however calm each of them was. Now `pace.rs` sets the pace for the whole picture, and `idle.rs` decides which bird does something. All numbers of the pace are at the beginning of `pace.rs`. We chose them by comparing films, and haven't measured them in films by others.

- **Moments.** In a scene, something begins every 1.5 seconds on average (`GAP_IN_SCENE`), and in a collage every 1.1 seconds (`GAP_IN_COLLAGE`), no matter how many birds there are. A single bird moves half as often. Most of the gaps are short and a few are long, almost three times as long as the average, because people soon notice a regular pace.
- **Birds.** They get the moments in random order. Birds that are close together rarely move one right after the other, and some birds move more than others. All of them breathe, blink and sway in the meantime.
- **Neighbors.** Now and then, birds that are close together notice each other. When one of them looks up or down, its neighbor sometimes looks there, too, about a second later. In some scenes, one bird hops closer to its neighbor or makes some room for it, and hops back later. Nothing more happens in the scene because of that: another small movement is left out each time.
- **Quiet times.** If a bird flies away, a pod turns around or somebody flies past, nothing else begins for up to 2 seconds before and 3.5 seconds after that.
- **Movements** begin and end slowly, in the pose of the photo. A bird that looks somewhere keeps looking there for 4 to 16 seconds. A test compares the poses of loops with many lengths every 0.01 seconds, so nothing jumps, also where the loop begins again.
- **Length.** A loop has 36 seconds (`SECONDS`), because people notice the repetition of a shorter one.

| A movement begins every | 3 birds | 8 birds | 12 birds | 20 birds |
|---|---|---|---|---|
| In a scene at rest | 1.6 s | 1.1 s | 1.2 s | 1.0 s |
| In a scene on the move | 2.0 s | 1.3 s | 1.3 s | 1.0 s |
| In a collage | 1.5 s | 1.3 s | 1.2 s | 1.1 s |

We measured this with 217 CC0 birds (`pace.rs` in the examples), with the small movements that never stop switched off. The example counts those, too, so if you run it, you get shorter times. On the move, steps and turns of the swimmers count, too.

`Lively` makes everything livelier or calmer: how often something begins (`often`, from 0 to 10), how large the movements are (`much`, from 0 to 1.5) and how fast everything goes (`speed`, from 0.25 to 2). 1 is the usual value of each. Steps never get larger, and a bird that is faster also takes its steps faster, so its feet don't slide. A [`Wish`](#what-each-bird-does) has the first two for a single bird, on top of that. It gets moments of its own, so the others don't move more often because of it.

## Wind

In some of beaker's pictures, among them most photos of places, something always moves a little: grass and leaves sway, clouds drift, and water has low waves. `Choice.wind` and `--wind` make the wind stronger or weaker. 1 is the usual strength, and at 0 there is none.

**One wind for everything.** `wind.rs` says how strong the wind is at each moment and place of a scene, so whatever moves in a scene moves in the same air. In 36 seconds, six to nine gusts cross the picture at uneven times, each within 1.6 seconds, and the breeze between them never quite stops. Strong gusts come when the birds rest, if that is possible. The wind is a formula without a memory and is the same on every device, and the loop has no seam.

**A map for each picture** says what moves. `backgrounds/wind/` has one with 160 x 112 pixels for each background, and all of them together have about 32 KB. `just small` makes them from rules (`scripts/wind.py`), for example that only the thin blades of the grasses move and that their tips move farthest. In most photos, trunks, boughs, houses and the sun have to stay still, so we also drew outlines by hand, and the script keeps these maps. Each pixel says in which direction its place goes, how far, and whether it sways in the gusts, drifts all the time or is water. What isn't in a map stays still.

**Only single tufts of grass move.** At first, all grass on the dunes above a certain height moved as far as the tips. The tufts stand behind each other, so nearly the whole ridge went to and fro as one piece, and it looked as if the sand moved with it. Now the rule has a list of the tufts that stand out, with their tips and bases. Their tips go half as far as before, and their bases and everything between them stay still. The rushes in "marsh" and the tall grass in "farm" have such lists, too. There, the whole bed moved, and in "farm" even the straw on the ground.

**What moves is what would move there,** and only if the photo shows it. In "harbor", this is the water between the posts, in "ice" the plumes of the reeds and the clouds, and in "desert" the clouds and the tips of some bushes. Posts, boats, ice, sand and mountains stay still, and so does one cell of the mesh around them. In "window", there is nothing but a wall and a window, so nothing moves. If only flying birds are in front of "harbor" on a wide canvas, it shows the sky without the water, so there, too, only the birds move.

To try out another map without compiling anything, use `map=FILE` with the example `scene` of `beaker-animation`.

**A mesh moves the picture,** as with the birds (`scene/air.rs`). It has 72 points along the longer side. We compared it with 160 points: no place was more than 1.4 pixels off on a canvas of 840 x 560, and we saw no difference. A usual gust moves the tip of a blade by about half a percent of the height of the picture. Neighboring places have similar random swings, so a tuft moves together, and the movement gets smaller toward the edges of the canvas, because there is nothing behind them. However strong the wind is, the mesh never folds, which a test checks.

**Water** is moved by the same mesh. Eight slow waves, which take between 2.5 and 5 seconds, push the picture of the water up and down by a few pixels, so reflections waver and the light on the sea flickers. In a photo, a wave that is twice as far away looks a quarter as high. The mesh couldn't show such low waves, and a sea far away would stand still, so here they look half as high. Distances come from the [horizon](#the-stage). Where the water is far away, up to four rows of the mesh take the place of one. A wave that still has too few rows is left out. When a gust comes, the waves get up to twice as high a little later. Waves that are painted or can be seen in a photo go 60% as far as the smooth water of a pond would, because otherwise the sea looks as if it were made of rubber. Nothing is added to the picture, neither light nor foam, and there are no rings.

**Sharpness.** A picture that moves by half a pixel gets blurred: we measured a loss of up to 41% of the fine contrast, which comes and goes. With 1.5 times as many pixels as the canvas, it is always 14%. So the GIF is made from such a picture, unless the file has fewer pixels (`air::finer`). On a screen with two or more pixels per point, nobody sees the difference.

**Files get larger,** because a GIF has to store what has changed. So in a GIF, the wind, breathing and swaying go on in steps of 0.16 seconds (`gif::step`), and most frames only store what the birds do now and then. With 12 birds at rest, 36 seconds and 640 x 800 pixels, a GIF has 6.0 MB in front of the dunes, 20.1 MB in front of the common, and 2.6 MB in front of the woods, where nothing moves in the wind. We measured the effect of the steps when much more of the dunes moved: the GIF had 15.6 MB with them and 34.9 MB without them.

The grass on the dunes can also be in front of the birds. It is the same picture, so the same mesh moves it, and birds stand between blades that sway. A bird on a twig that moves goes to and fro with it. It follows the mesh between the three points around it, also after it has hopped along the twig (`Air::carry`).

**Something always moves, but not much.** People should see within a few seconds that it isn't a photo, and then look at the birds. On a phone that is 390 points wide, the tips of the grass on the dunes go about 1.5 points to and fro within five seconds if there is no gust, and about 6 if the scene is as high as the phone and the picture is larger. Clumps also go to and fro on their own when there is hardly any wind, because otherwise everything would stand still whenever the breeze turns.

**Plants in front** bend in the same wind (`sway.rs`), with the birds that sit on them. Each plant has 20 to 80 bones in `decorations.json`: its wood, its twigs, and each larger leaf, flower and fruit. We entered them by hand, because paths that we derived from the outline went through leaves and fruit. A bone turns around the end of the one from which it grows, so the turns add up from the trunk to the tips. Each one is a damped spring. Wood swings about once in two seconds, and a leaf once in less than one, overshoots when a gust ends and swings back. A fruit that `hangs` stays almost upright. No part turns by more than three degrees, and in the strongest gust, a typical tip turns by 1.6 to 2.5 degrees and the trunk by less than 0.2. The gust comes to each part a little later than to the one before it, and every part has small swings of its own. A bird goes where the twig at its feet goes, and doesn't turn with it.

A mesh with 48 cells along the longer side moves the picture of the plant. It follows the bones near each point, so nothing tears. But a picture doesn't say what is in front of what: if a leaf and a twig that cross each other move differently, both get a bump there. So a leaf that touches something else has `resting`, the name of the bone that it goes along with. A test bends every plant and looks for parts of the picture that get stretched.

## Size and depth

The true sizes of a swan and a wren differ by a factor of ten. With true sizes, the wren would be a dot, and with equal sizes, the scene looks wrong. So by default (`Sizes::Natural`), birds are drawn in proportion to the square root of their true size, and none is smaller than 0.45 or larger than 1.8 times the one in the middle. The size comes from the weight of the species, and for birds in the air also from the length of the wing. Both are [typical values of the species](../../models/species/training/README.md#size-and-way-of-life), so the result is an estimate. A bird without a name gets the middle size.

A few birds should be the main thing in the picture, and twenty shouldn't crowd it. A single bird has 36% of the shorter side of the canvas per unit (a unit is the size to the eye, about half the length of a bird), and more birds are smaller, with the power -0.46 of their number. No bird is wider than half of the canvas or higher than 62% of it. If all birds on the ground or on the water together would take up more than 85% of its width, or the circles more than 16% of the sky, they get smaller still, and so do birds that don't fit on their wires. This factor is the same for all birds of the scene, wherever they are, because people compare them: before, nine magpies that shared the beach were half as large as a pigeon on the wire above them. Only what shows the distance makes a further difference, such as the far end of the ground or a bridge behind the water. Birds in the air can be at any distance, so they can get even smaller.

A blurred bird gets up to 25% smaller, but only if its photo is clearly blurred. For a bird with an uncertain sharpness, such as an owl with soft feathers, this would be a wrong verdict. No bird is enlarged by more than a factor of 1.6.

On the ground and on the water, birds that are farther away are higher in the picture, smaller, and behind the others. Their size grows evenly with the distance below the horizon, as in a photo, but the nearest birds are at most twice as large as the farthest ones.

If the picture has birds of its own, such as the ducks on a photo of a pond, they show how large birds are there, and the others get the same scale. If beaker knows the species of both, a swan is larger than the ducks that are in the photo. If they are far away, the scale would make specks of the others, so these never get smaller than half of the usual size. We chose this limit by eye.

## Routes that don't collide

Birds get their routes one after the other. For each bird or group, beaker draws 80 random routes, compares 64 moments of the loop with the routes that are already there, and keeps the one on which birds cover each other least. A bird may be partly hidden for 4 seconds, but a covered head counts much more than a covered wing. In 1,200 scenes at rest with 6 to 20 birds, a head was covered for at least a quarter of the film in 49 scenes before the rule for heads, and in 7 with it. With the calmer motion and loops of 36 seconds, it was 4 of 1,200 scenes at rest and 2 of 1,200 on the move. On the move, something passes in front of the head of 1.7% of the birds at some moment.

A pod is slow, so a bird that stands in front of it would hide it for many seconds. If there are such birds, they get one side of the picture, and the pod gets the other. Birds that don't belong together also keep some distance, so that the scene doesn't look crowded.

All routes are loops. At the end, each bird is where it was at the beginning, in the same pose, so the film repeats without a jump. Birds that fly past are outside of the canvas at the seam or cross it in the middle of their way.

## Where birds can be seen

A small dark bird in front of dark trees is hard to find. So beaker compares the lightness of each bird with that of the background (`Planner::faint`). `Tones` is a grid of 20 x 20 cells with the mean lightness of the background in each cell and its standard deviation. For our own backgrounds, `just small` computes the grids and writes them to `tones.bin`. For your own photo, `Finder::find` computes the grid from the same input as the surfaces.

The result is part of the cost of a route, so beaker prefers places in which a bird stands out. It needs more contrast if it is small, or if the background is cluttered, like leaves and twigs. Birds that sit get their places together, so beaker compares 40 random arrangements of them. A bird that comes later chooses among the free places, and nobody else moves. If a bird is hard to see in all of them, it stays in the best one. Beaker never recolors a bird or adds an outline to it, and birds that you place yourself stay where they are. The same cost applies to places in front of birds that are in your photo.

To evaluate the rule, `visible.rs` in the examples measures how well each bird can be seen at 12 moments of a film: its size, times the difference in color from its surroundings, divided by how much the colors of the surroundings vary (the formula is in the file). We chose this formula among several with the help of 111 birds that we had judged by eye first. On these birds, it separates those that are hard to see from the others with an area under the ROC curve of 0.95, and the contrast at the outline of a bird alone only reaches 0.69. We chose the rule with one half of the birds and photos. This is the other half:

| | Before | Now |
|---|---|---|
| Our backgrounds, 162 scenes of 1200 x 800 pixels with 997 birds: hard to see | 15.8% | 12.8% |
| The same, without birds that are smaller than 5% of the height | 5.1% | 2.6% |
| The same, only birds in the air | 6.1% | 1.1% |
| Our backgrounds, 81 scenes of 800 x 1200 pixels with 493 birds: hard to see | 13.3% | 10.5% |
| 32 photos from Flickr and iNaturalist, 96 scenes with 543 birds: hard to see | 0.9% | 0.0% |
| The same: hard to see, or one has to look twice | 9.2% | 6.4% |
| Birds that are in these photos themselves and have another bird in front of them for more than half of the film. This is without a photo of a flock with 235 birds | 4 of 303 | 2 of 303 |

Of the remaining birds that are hard to see, 83% are smaller than 5% of the height, because the scale of the place is known and the perch or the ground is far away, as in "farm" and "quay". Another place in the same picture rarely helps them. We also tried to compare colors instead of lightness and a grid of 40 x 40 cells, and both made little difference. But it does matter that the rule considers how cluttered the background is: without that, more than half of the improvement is lost.

## The stage

Each picture that comes with beaker has one entry in `beaker-collage/backgrounds/backgrounds.json`. Its `stage` says where the sky, the water and the ground are, in the same format as the description of a photo of your own ([json.md](../guide/json.md#your-own-photo-as-the-background-of-a-scene)). `beaker pictures --json` prints it, so there are many examples for your own photos. A picture without a stage can only be behind a collage, including one whose birds move in their places (`--layout`).

Beaker chooses one of the 12 pictures in `CHOSEN` (`stage.rs`), for which `habitats` in the stage says which birds suit them. The other stages are photos of real places, and a painting of roofs, in which birds are as large as they would be there. They only appear if somebody asks for them. For a collage, beaker never chooses the photos that were taken for it (`Scenery::is_ours`). Nobody swims in "ice", because most of the lake is frozen.

**A new picture** needs an entry without `size` and `color`, which `just backgrounds FOLDER NAME` adds. It also makes the picture and everything that follows from it: two small ones, the previews, a map of what moves in the wind, and the lightness of its parts. All lists in the programs follow from the entries.

**Which one is chosen.** First, the stage needs a place for the birds: water if some swim, ground if some walk. Among those that have it, each gets a score, which is highest for the picture that looks most like the habitats in the photos. Water without swimmers and ground without walkers count against a picture, because they look empty, unless up to seven birds sit on something there. If birds hide their feet, each of them counts for the dunes, where they can stand behind the grass. If some birds are on the ground and others on the water, only the sea and the waves are left.

Several pictures often suit the birds, and people got the same one again and again when beaker always took the best. So each picture whose score is at most 30% lower can be chosen (`nearly_best` in `beaker-collage/src/backdrop.rs`, which also chooses the background of a collage), and the better ones more often. The seed and the bird with the lowest key decide, so "Shuffle" and other birds can bring another picture. A scene keeps its picture when more birds come, when its size or its plot changes, and with "Auto position" (`Scene::stage_for`). We measured this with `places.rs` in the examples:

| Random birds that weren't used for choosing the 30% | Before | Now |
|---|---|---|
| Sets of flying birds from the forest with the most frequent picture, in scenes | 100% (grasses) | 39% (sky) |
| The same in collages | 91% (woods) | 51% (woods) |
| All birds: how many are left out of their scenes | 33.6% | 34.2% |
| All birds: species that live in such a place, in scenes | 44.1% | 44.7% |
| The same in collages | 61.0% | 59.7% |

The first two rows are from 200 sets, and the others from 1,000. Birds from the forest that stand on the ground are still always in "woods", because no other picture has a forest and ground.

A picture that somebody chooses can lack a place for some birds. These are left out with a reason, such as "No water in this scene", because a duck on a meadow would contradict its photo.

**Your own photo.** A small addition to the detector sees sky, water and ground in the 40 x 40 cells of a photo (`beaker::surfaces`, [how it was trained and tested](../../models/detector/training/stages/README.md)). `Stage::of_photo` reads the end of the sky and the bands of water and ground from them, with the same rules as in the test. With `--stage`, beaker measures [lightness](#where-birds-can-be-seen) from the photo unless the file includes `tones`. The GUI keeps the measured lightness when you edit the bands. A cell only counts as water or ground if the model is at least 80% sure, so a good photo can have neither. But once there is a band of ground, it continues toward the camera as long as the model is at least 50% sure. Otherwise, a meadow that gets rougher toward a pond was only a strip in the distance, and nobody could walk there. That's why people can also add a band: on a page of the GUI, or with `--stage` and a file that describes the photo ([json.md](../guide/json.md#your-own-photo-as-the-background-of-a-scene)). The birds in the photo stay where they are, and the same birds aren't added again in front of it. The command also cuts them out, so that others can go behind them (`Stage::with_own`). A photo in which birds hang in the air isn't a good stage, because these birds never move.

**The part of the picture.** If birds swim or walk, beaker enlarges the part of its own picture with the water and the ground, so that there is enough room for them. Of an own photo, a scene shows as much as the shape of the canvas allows. Of a photo of a place, it shows less if the birds would be too small: down to 70% of that in a wide picture, and down to half in a tall one, which is mostly for a phone, where it is still sharp. In a wide picture of 1200 x 800 pixels, half of our smaller photos is a little soft, and one often doesn't see anymore what place it is. Birds on a roof and the sun stay in the picture, even if the birds on the ground are small because of that. In a narrow canvas, the middle is best if all birds sit on one wire, but the arched window has a ledge at each side, and neither was visible. Then the canvas moves to one of them: one whole ledge counts more than two halves.

**Places to sit** are the `perches` of a stage, measured in the picture. Each has a kind, a line for the feet, and the height at which it stands, or the length of a meter there. A thin twig also has the mass that it holds. Heavier birds stand on the ground instead, and so do birds that could hardly be seen, for example on a distant roof on a phone. Everything in one picture on which birds can sit has to be about equally far away. In "railing", a bird on the bench in the distance would be a sixth as large as on the iron rail in front, and on a phone, most of the birds sat there as dots while the rail was empty. So nobody sits on that bench. We also tried the fence in the picture "woods". It is so faint in the painting that half of the birds seemed to hang in the air, so it isn't used.

## Photos of places

In front of a painting, birds can have any size that looks good. A photo of a place is different. People know how large a bench or a leaf is, so a bird of the wrong size looks pasted on, and in the first trials, this was more important than everything else.

**Sizes.** `Stage::eye` is the height of the camera above the ground. It is 1.6 meters in most of our photos, 1.5 in "ice", 1.4 in "benches", 1.3 in "glade", 1.05 in "desert", and 0.9 in "quay". "Marsh" was taken from higher up: with 5.3 meters, the rushes at its near edge are about 70 cm high. Everything that is as high as the camera is at the height of the horizon, wherever it stands. The horizon is where level ground would end if nothing stood on it: a little above the far edge of a meadow, and not where the trees or the roofs behind it begin. So on the ground at the height `y`, one meter is `(y - horizon) / eye` of the height of the picture, and no other measurement is needed. `Perch::meter` is the same for a bough or a roof, measured with something whose size is known. Nothing beside the bare bough in "forest" has a known size, so its scale is an estimate. The roof in "farm" and the iron rail in "railing" come toward the camera, so they have one length for each end, and birds get larger along them. In "tower", the camera looks up, so the horizon is below the picture. For "window", we counted bricks. The scale of "quay" comes from its row of lamps, which are all of the same height and therefore show where the horizon is, and from a crowd barrier and a person, whose heights are known to about 10%.

**Where nobody stands.** The trunk of a large tree covers the left third of "benches". Nobody can walk behind it, because a scene has no layers of its background yet. So `Stage::across` ends the water and the ground beside it. In "glade", a trunk stands at the left edge and a larger one on the right, so the ground is between them. The ground in "quay" begins closer to the camera than the edge of the water and the lamps, so no bird stands on the water or has to walk behind a lamp.

**As many as have room.** In front of a painting, birds get smaller until all of them fit. In front of a photo of a place, that looked wrong: nine magpies on the two ledges of "window" shrank to a third of their true size, and twelve mixed birds on "railing" to a quarter. So birds only get up to 20% smaller there to make room for each other (`LEAST` in `plan/room.rs`), and those that still don't fit are left out with the reason "No room on the railing". Others can take their places, for example some that fly. Birds of one group are also closer together than usual, and only the feet have to be on the perch, not the tail. With `Choice::squeeze`, all birds are there and get smaller, as in front of a painting. The command and the GUI set it if somebody has chosen the number of birds. Birds that somebody has picked one by one are never left out for lack of room, unless there are only posts, which hold one bird each.

**Larger than in nature.** At true sizes, a robin on a lawn has 15 pixels on a laptop, and nobody finds it. So all birds are enlarged if the median bird would be small, up to 2.5 times (`SEEN` and `LARGER` in `plan/real.rs`). The factor is the same on the ground, on the water and on a bough, so that a bird doesn't change its size because of its place. The birds in front decide how large it is, because birds that stand on the ground look wrong if they are twice as large as they would be there. Small birds on distant lamps would have that effect, so birds that are at least twice as far away as the nearest one (`FAR_AWAY`) can only make the factor smaller. With this rule, the nearest bird was 1.3 instead of 1.7 times as large as in nature in 55 scenes with birds in front and far away (`sizes.rs` in the examples). The price is that birds on the lamps are smaller, too. Small birds on a bench had the same effect on a goose beside it, because there are often more of them. So birds that sit don't count more than the others, whatever their numbers are, if that makes the birds smaller. In 64 scenes in "benches" and "park" with other birds than those for choosing this rule, a large bird on the ground was at least 1.8 times as large as in nature in 5 instead of 14. The price is that the small birds there are 23 instead of 26 pixels large at the median. If birds come later and are in front of all others, they get their true size, because those that are there already keep theirs. Birds in the air can be at any distance, so they only have to match the others. They stay above the horizon, because below it they would fly lower than the eyes of a person. With `Sizes::True`, which somebody has to choose, nothing is enlarged, and only as many birds are there as have room. With `Sizes::Equal`, all species are as large as the median one.

**Near enough to be seen.** Somebody who wants to take a picture of a wagtail goes closer, and so does a scene, before it enlarges the birds. It shows a smaller part of the photo, and the birds on the ground stand nearer, until they have the size `CLEAR` (in `stage.rs`), which is about 15% of the height of a wide picture. So large birds can stand farther away than small ones, which are close to the near edge. Only the first bird has to be there: each one after it has more room behind, because groups stood in a row otherwise (`visible_from` in `plan/real.rs`). We measured this in 264 scenes with other birds than those for choosing the rule. Before, all birds on the ground were lower than 8% of the picture in 8% of the scenes at 1200 x 800 and in 16% on a phone, and now it is 5% and 8%. The birds are also a little closer to their true size. It doesn't help everywhere: in "farm" and "common", small birds at the near edge are still hard to find among the straw and the leaves.

**Light.** A heron from a photo at noon looks pasted into the evening. So `Stage::light` makes birds darker (`gain`) and puts a little air of the color near the horizon in front of them (`haze` and `air`). This is the same for the whole bird, so all of its colors stay in the same order and people still recognize the species. We started with the square root of the brightness of the ground, compared with a medium gray, and then compared several values by eye. "Farm" became darker than that, because the sun is behind the birds.

The values for "park", "farm" and "common" began at 1.06, 0.88 and 0.62, and became 0.97, 0.66 and 0.60. We chose the others by eye only. The birds in "marsh" and "glade" are near, and the air is clear. With a `haze` of 0.05 to 0.08, black birds looked transparent there. In "forest", the bough is in the mist, and so are the birds.

`Choice::light` is the part of it that birds get: 1 is all of it, and 0 leaves them as they are in their photos. Collages and prints never use it.

**What is missing.** Leaves and the glare of the sun should cover birds that are behind them.

## How beaker shows its decisions

With `--explain` (`Reel::explained`), a scene shows how it is made: the bones that bend each bird, its route as dots, the edges of the water and of the ground, the line on which birds sit, and a tag beside each bird with the most important reason and what follows from it, such as "In the water, 97% sure → swims". Up to six birds also have their names there.

**Reasons are recorded where the decision is made,** as a `Reason` in the same branch of the code: what is known, where that comes from (the photo, the outline, the species, the stage, a person or chance), how sure the model is, and what follows from it. They are never worked out again for the screen, because such an explanation could differ from what the program did. Whoever adds a rule also adds its reason. What was random says so, and the places of water and ground in beaker's own pictures were measured by hand, so nothing claims that a model found them. `beaker animate --json` prints all reasons, also for birds that were left out.

**People read sentences.** The first version listed the facts ("In vegetation, from the photo, 84% sure. Sits on a wire"), and it was unclear what they were about. Now a sentence begins with what one sees in the scene, and then says why: "**Walks around**, because it is on the ground in your photo (beaker is 95% sure of that)." These rules apply to all of them:

- "Your photo" is the photo of the bird, and "the background" is the picture of the scene. No sentence says "the picture".
- The beginning is something that one can see. Reasons without a visible effect, and those that were chance, have no sentence.
- If beaker guesses, it says so in a sentence of its own.
- A bird has at most three sentences, the most important ones first. The GUI and the command get them from the same function (`sentences`).

Nine readers who knew nothing about beaker said what they understood, six with the first draft and three with the second one. In the first draft, "(95% sure)" left open who is sure of what, "birds can only walk here" sounded like a rule of the beach, and "Beats its wings" followed by "Beats its wings slowly" looked like a mistake. The readers were language models and not people, so this only finds the worst sentences.

**Tags** stay on one side of their birds, follow them slowly, and fade when they would cover another bird or tag. They also fade while they are nearer to another bird than to their own, and a tag for which this is true most of the time is not shown at all. With twelve birds on a phone, 33% of the tags were nearer to another bird before this rule and 6% are now (60 scenes). In return, 64% instead of 72% of the birds have a tag at any one time. On a laptop, 94% do. The tag of a bird that flies away changes together with its picture, for example from "In a tree or bush, 84% sure → sits" to "Flying, 94% sure → flies away", because the other photo decides what it does there. In a collage whose birds move in their places (`--layout`), the tags have the two most important reasons, and either all birds have one or none, because there is often not enough room.

## In the GUI

"Scene" is the first design of the page Collages, which shows the scene while it is made. "Still", "Quiet", "Natural" and "Lively" say how much the birds move ([animation.md](animation.md#collages-that-move-in-the-gui)). With "Quiet", they stay in their places (`Plot::Rest`), and "Still" shows the best moment of the scene, as `beaker collage --layout scene` does. The scene has the birds that beaker has chosen for the collage, and its shape. It has at most 12 birds, or up to 20 with "How many". Birds that somebody has put in come first. A bird can be taken out or replaced with another photo, and it then does what that photo shows. The other birds stay where they are (`Scene::fill`). "Shuffle" changes the seed, so that everything is new, and "Auto position" finds the best places for the birds that are in the scene (`Scene::rearrange`).

| File in `beaker-gui/src/` | Task |
|---|---|
| `collage/studio/scene.rs` | Plans the scene, and computes its pictures and frames, in a thread or in a web worker. The step for each bird or frame is short, so that a new order never waits long |
| `collage/studio/film.rs` | GIFs and files for a website, a few frames at a time |
| `view/scene.rs` | Orders all of this and draws it |

- **The studio computes every frame, and the page only draws them.** The page gets 30 frames per second as triangles. Between two frames, every point moves in a straight line, so the motion is as smooth as the screen. The page doesn't need to contain the code that plans scenes and bends birds, which would make the website's first download 75 kB larger, and a slow phone can use a second processor core for it.
- **Frames are ordered ahead of time,** 16 at most, so nobody notices one that takes long. If there is none left, the scene stands still until 8 are there, and goes on from the same moment. It never skips anything.
- **The place comes first, and then the birds.** While photos are analyzed, the first scene is an empty place. Beaker chooses it once five birds are found, or fewer after a few seconds. It doesn't need cutouts for that, because the photos already show what the birds are doing and which habitat they need. Each bird joins when it is cut out, and the others keep their places and sizes (`Choice::coming` and `Scene::fill`). The sizes leave room for all birds that are still to come. The joints come last: a bird uses them if it then stays where it is, and otherwise keeps moving without them. Nothing else changes until somebody chooses another background or presses "Shuffle" or "Auto position". While birds are still to come, one in six places is kept for birds in the air (`IN_AIR`), because they would otherwise be missing whenever they are cut out late. The drawback is that the other places go to the first cutouts, and not to the sharpest birds. If the system asks for reduced motion, the scene stands still until somebody presses Play, and nothing fades.
- **What a person does to a bird** is a `Hand`, the same type as in a [collage](collage.md), in `Choice::hands`: its place, its size, the side to which it looks, and what it does. Everything that is not in there is left to beaker. The studio translates it into `Choice::places` and `Choice::wishes`, and `Scene::fill` only changes this bird. A finger that drags a bird moves its layers on the page (`Set::place_birds`), and the studio plans the next scene when it lets go. That scene has the bird where it was dropped, so nothing jumps: its `Hand` also has the point of its body that is there (`Where::held`), because a bird on a wire is measured at its feet and one on the ground at its lowest point, and the side to which it looked. Both scenes are drawn together while the new one fades in (`together` in `view/scene.rs`), so the other birds stay opaque. A bird that flies goes on along its way around another middle. One that only passes by circles around the place where it was dropped. `Look::Foot` comes before the layers of each bird, and says where the bird is and how many layers it has.
- **Back to beaker's place:** when somebody changes a bird for the first time, the plan keeps the bird as it was (`Planner::kept`). If nothing is left in its `Hand`, exactly that bird comes back. "Auto position" only takes the places out of all hands.
- **A bird is hit** if the point is within 8 points of it, as in a collage (`REACH`). The page decides that when the finger comes down, because a bird that walks may be gone when the finger comes up or begins to move.
- **Undo** brings back exactly the same scene. Each step remembers the number of its scene, and the studio keeps the plans of the last 50 (`BASES`) and goes on from that one.
- **Your own photo** can be the background (`view/background.rs`). The page that offers them begins with photos without birds or with small ones, which show the most landscape, and has one of each series. The worker that cuts out birds looks for water and ground in those on the screen, so that birds follow soon after a tap. "Places for birds" opens a page for changing what it has found. It opens by itself once if there is neither and birds are left out. What somebody has changed stays until the photos are closed. The photo belongs to the collage and not to the settings: the next session begins without it.
- **Backgrounds:** the panel has the seven that suit the birds best, in the order of `Stage::suiting`, which has all pictures from which beaker also chooses its own. "All" with their number opens the page with all of them, which the other designs have for their backgrounds, too (`view/collages/library.rs`). The seven only change if somebody comes back to the page with other birds. A background that was chosen from the page with all of them takes the place of the last one, and your own photos also count toward the seven.
- **Light and wind** are `--light` and `--wind` of the command. "Light" is only there in front of a place with a measured light, and "Wind" only if it moves something in the picture or a plant in front of it.
- **Plants** has the same choice as the [plants of a branch](collage.md#on-a-branch), and no plants at first. The picture of a plant is only downloaded when a scene has it, and the scene before stays until it is there.
- **Show why** is the same as `--explain`. Point at a bird or tap it to see all of its reasons, and the column beside the scene has those for the picture.
- **Frames per second:** with `?fps` in the address of the website, a small text shows how many pictures the screen gets, how many frames are ready, and how often one was late.

## Flocks in flight

```bash
beaker animate photos/ --flock heart --background harbor --seconds 15 -o heart.gif
beaker animate photos/ --flock text --text FLY --background sky.jpg --birds 1500 -o word.gif
```

With `--flock free`, the birds cross the sky together. With `heart`, `text` or `silhouette`, they also trace a shape from the collage layouts. A short word leaves more room for turns. Beaker turns the silhouette to face up if that lets it fill more of the sky. Each closed line, including the inside of a letter, gets a share of the birds in proportion to its length. Each group follows its own line in [beaker-world](world.md#flocks-in-flight), so the birds never trace a line from one letter to the next.

Use photos from below or the side that show the whole bird in flight with both wings spread. Beaker mixes copies of the birds that qualify. The output of `--json` explains each choice once per source bird. The default is 1,000 birds over the harbor. Choose a picture with open sky, or describe the sky in your own photo with `--stage`.

The command enables the `flock` feature of `beaker-animation`. In `scene/flock.rs`, `Fliers::add` bends the mesh around the detected joints and saves each wing position at several sizes. `Film::frame` advances the simulation and projects each bird onto two rectangles joined along the body. `Sky::paint` draws them from back to front and leaves the foreground alone. A player can draw the same pictures and rectangles on the GPU. The background stays still. The flock leaves the frame before the GIF begins again. The script player for websites needs a fixed picture for each moving mesh, so the command only writes GIFs for flocks.

## A scene as a picture

`beaker collage --layout scene` plans a scene like `beaker animate` and draws one moment of it. Both commands use the same code for that (`beaker-cli/src/commands/scene.rs`), so the same photos, background and seed give the same scene, except that a film has at most 12 birds by default and a picture up to 50.

- **Canvas.** The planner makes birds from small photos smaller if they would look blurred. On a canvas of 3000 x 2000 pixels, this would be true of more birds than in a film of 840 x 560, so the two scenes would differ. Therefore, `scene::canvas` gives a canvas with as many pixels as that film for the plan, and the `Painter` draws it larger. As in other collages, the picture is smaller than `--size` if a bird would have to be enlarged too much (`Scene::fitted`).
- **Cutouts.** A plan depends on the edges of the birds, and a tiny difference can send a bird another way. Therefore, both commands cut the birds out at the same size, whatever the size of the picture or the film (`SHARP`).
- **Moment.** `Scene::best` looks at ten moments per second of the film, so the result doesn't depend on the speed of the computer. Every bird that is on the canvas as a whole counts as 1, and less if another bird or the grass is in front of it, especially of its head, if another bird nearly touches it, if it is turning around, if its eyes are closed, if it hops, or if its wings are far from where they are in the photo. A bird that is cut off by the edge or mostly hidden counts as -1, because it looks worse than one that isn't there. For 20 birds, this takes about 0.07 seconds.
- **Missing birds.** Birds that fly past do so one after the other, so a picture doesn't always show all of them. With five of them among 20 birds, two or three were in the picture. The command lists the others as left out.

## Would more answers from the detector help?

We considered four more outputs for the detector: the view, the line of the water or the ground, the activity, and the direction of the light. Before training anything, we entered the answers for our birds by hand, and judged 104 pairs of scenes with and without them, without knowing which was which. Only the view helped visibly, and it follows from the joints well enough, so none of the four was trained. [View, contact, activity and light](../../models/detector/training/details/README.md) has the numbers.

The labels were useful in another way. Birds with hidden feet used to be placed by the lower edge of their picture, but the joints also have an estimate for feet that can't be seen. With it, the median error fell from 0.124 to 0.044 units on the 66 birds that we labeled, and from 0.062 to 0.033 on the 38 birds of the dev set of the joints.

## A scene as a script

[website.md](../guide/website.md) explains how to put an animation on a website. The file has each picture once, and how everything moves. A GIF of 36 seconds in front of the dunes has 17 MB, and the script for two minutes has 0.8 MB: 340 KB for the background, which is beaker's own WebP file, 150 KB for the birds, and 80 KB for everything that moves. Base64 adds a third to that.

**Movement as a sum of shapes.** In each frame, every vertex of a bird has a new place, which would be over 1,000 numbers per bird. But the vertices don't go their own ways. Where they all are at a moment is nearly a sum of a few shapes, each multiplied by a number that changes over time. `live/shapes.rs` finds these shapes with a principal component analysis of 300 moments. A constant and the two coordinates in the picture are always among them, so they cover wherever the bird is, and how it is turned and stretched. Head, tail, legs, eyes and wings need 2 to 13 more. The stage, which moves in the wind, needs about 40. If a frame is more than 0.6 pixels off, its moment is added, and the shapes are found again. A program doesn't have to know how birds or the wind move to draw this, so the script doesn't change if they move in a new way.

**Curves.** The number for each shape is a curve over time (`live/curves.rs`). It has as few points as are enough to stay within 0.08 pixels of the real curve, from 2.5 per second for a slow bird to 40 for wings. The script draws a smooth line through them, so the motion is as smooth as the screen. All numbers are whole ones, and an adaptive range coder (`live/numbers.rs`) stores each in as few bits as it is surprising.

**Pictures.** A cutout with transparency is large as a PNG. So its colors are a JPEG, in which the transparent part has the colors of the nearest plumage, and a PNG only has the opacity.

**Drawing.** `live/player.js` is the other half. It puts the shapes into the memory of the graphics card once. In each frame, it only computes one number per curve, and the vertex shader adds up the shapes. On our server, this takes 0.3 ms per frame, or 2 ms with a processor that is 6 times slower. Compared with the frames of a GIF before its colors are reduced, the mean difference is below 2.5 of 255 in Chromium and WebKit, mostly because the browser samples a larger picture of the background.

## Speed

Measured on a server without a GPU, with three threads and a canvas of 800 x 580 pixels:

| | Planning | Meshes of one frame | Painting one frame without a GPU |
|---|---|---|---|
| 4 birds in the sky | 9 ms | 0.2 ms | |
| 8 birds | | 0.2 ms | 2.4 ms |
| 20 birds that roam | 13 ms | 0.7 ms | 2.3 ms |
| 20 birds that rest | | 0.6 ms | 3.1 ms |

The GUI only needs the meshes. Making a mesh for a bird takes longer, and happens once. A GIF of 36 seconds is ready about 11 seconds after the birds are cut out, on three cores of our server. If the picture behind the birds moves, painting it takes another 14 ms for each step of the wind. We measured the meshes before birds breathed and swayed all the time, which takes about 20% longer.

## Limits

- Legs are a part of the picture. They can only step if they are apart in the photo, and the mesh is coarse, so the steps are small.
- Birds have no shadows on each other, and their light is that of their photos.
- The rule for swimming and standing fails for some birds that sit high on the water, such as coots, and for wading birds whose legs are under water.
- The pose of a bird can be wrong. Then it does the wrong thing, and with `--explain`, you can see why.
- No bird is too heavy for a wire. Of the 105 birds on wires, 4 weigh more than a kilogram and clearly perch in their photos, such as a cormorant and a vulture.
- GIFs have 256 colors, and a scene with much sky shows that. A film of 36 seconds has 3 to 20 MB. A [script for a website](../guide/website.md) is smaller and smoother.
- Nocturnal birds and birds that like company are known (`traits`), but scenes don't use that yet. Owls could prefer the night, and only social birds could fly in groups.
- All birds that don't sit on a plant are behind it. A plant doesn't notice when a bird lands or flies away. Scenes have none of the other decorations of a collage, such as reeds and the kite, because birds can't sit on them.
