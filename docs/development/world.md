# The world: birds that react

In an [animation](animation.md), birds follow a loop that is planned in advance. The crate `beaker-world` is for birds that react: somebody drops food into a scene, and birds come, eat, and go back to what they were doing. It is a small simulation that later games will build on.

```rust
let record = Record::on(Floor::lawn(2.0)) // twice as wide as it is high
    .bird(Bird::walks(1, [0.4, 0.5])) // its key, and where it lives
    .food(1.0, [1.3, 0.7]); // after one second
let world = record.after(20.0);
assert!(world.things.is_empty());
```

A `World` is a pure calculation. It advances in fixed steps of 1/30 s, `World::step(inputs, script)`, and has no clock, threads, files or drawing. A `Record` contains everything that a game depends on: the floor, the birds, the seed, and the inputs with their steps. Playing a record again gives exactly the same world on every computer. `clippy.toml` forbids the functions and types that would change this, such as `f32::sin` and `HashMap`.

| File in `beaker-world/src/` | Contents |
|---|---|
| `state.rs` | `State`: what a bird does at a moment, in the same numbers as in a [scene](scenes.md). The height of the picture is 1 |
| `floor.rs` | `Floor`: where birds can go, and how large they are there |
| `bird.rs` | `Bird`: its size and how it moves, and the trait `Script` for what birds do without any input |
| `world.rs` | `World`, and what happens in one step |
| `go.rs` | How birds walk, swim and turn around |
| `decide.rs` | What birds decide to do, and the `Reason` for it |
| `visit.rs`, `fly.rs` | What visitors do, and how they get there |
| `record.rs` | `Record` and `Input` |
| `kit.rs`, `kit/` | Random games with rules that must always be true |

## Pecking order

`cargo run -p beaker-world --example pecking -- 22` prints a bough, five birds with their wishes, a hint for each move and the solution. This puzzle needs no `World`.

Pass each bird's size in the picture and its optional traits to `pecking::Bird::new`. Call `Puzzle::make` with the birds, `Planted::perches()`, the canvas rectangle and a seed. Keep the plant to draw the result. Each `Place` gives the twig and the point where the feet go. Neighbors are consecutive places from left to right, even on different twigs. A bird can sit anywhere. A wish about food or feeding height uses only facts with a share of at least 30%. The wish itself is part of the game.

An arrangement is a slice with one entry per bird in input order, either `Some(perch_index)` or `None`. For each wish, `answer` checks the birds it mentions and `reason` gives a sentence to show. `Puzzle::hint` returns a forced move and the indices of the wishes that prove it. If the arrangement has no completion, it gives no hint. The hardest hint determines the difficulty. It uses at most one wish (`Single`), two (`Pair`) or more (`Chain`).

To count solutions for five birds and compare ten-bird puzzles and their difficulty across platforms, run the following commands. Both programs also time the ten-bird puzzles.

```bash
cargo build --profile fast -p beaker-world --example browser --target wasm32-unknown-unknown
cargo run --profile fast -p beaker-world --example pecking -- measure 20000 1000 |
    node beaker-world/examples/pecking/compare.mjs "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/fast/examples/browser.wasm"
```

## Scripts and scenes

Without any input, a bird follows its script: a function from the step to a `State`. In a scene or a moving collage, this is the loop that beaker has planned, so a film without inputs is the same as before, down to the pixel. `Scene::with_inputs` plays the world for the length of the film. Afterwards, `Scene::states` returns the states of the world instead of the loop, and everything that draws them stays as it is. The random games that have no scene use a simple `Habit` as the script: the bird rests at home and goes for a walk from time to time.

`Scene::record` derives the floor and the birds from the scene. On paper, the whole sheet is the floor, and birds have the same size everywhere. The photo decides what a bird can do:

| Bird | What it does when there is food |
|---|---|
| Stands on the ground or in shallow water, and its legs can be seen | Walks or hops there and eats |
| Swims | Swims there and eats |
| Flies | Passes over the food, lower than usual |
| Sits on something, is seen from the front, looks back, or its legs are hidden | Looks at it |

**A bird that has eaten always gets back into its loop**, whatever its script does, and without a jump:

- The bird goes to the first place where its script rests (`State::rests`) after the bird can be there, and waits for it. A rest of a single step is enough, so any script that rests at least once in its loop can be met. This usually takes as long as the way back, and at most one loop more. If the bird comes too late because others were in its way, it chooses a place again, but this time allows for more time than it can need.
- On the water, scripts also rest while they drift slowly without paddling, as a pod does. Then the bird swims along with its script, and the distance between them gets smaller.
- From then on, the bird is where its script says (`Doing::Joins`). If the script is in the middle of something, such as preening, the bird leaves that out until it is over, because it would have to begin in the middle. After that, it does exactly what the script says (`Doing::Script`).

**Feet don't slide** because the place of a bird only moves with its steps. `Goes::Walks` contains the number of steps, and the `stride`: where a step leads, compared with a normal one. The body draws the legs so that the foot on the ground stays where it is. This only works if the stride changes while one leg is directly below the body, and if the bird stops after a whole number of steps. To turn around, a bird makes a small hop. On paper, this hop also brings it upright, and far enough into the picture that nothing of it is cut off on its way.

**A bird that eats** bends down around its hips until its bill is on the ground. If its photo doesn't allow that, it [bows toward the viewer](scenes.md#motion). `Able::of` finds the pose for each photo, and the distance between the bill and the feet in this pose decides where the bird has to stand.

**The birds come one after the other.** Each bird notices food after a moment of its own, which is shorter if the food is near, and looks at it before it does anything else, unless there was food before. Then only the bird with the best wish sets off, and nobody else does for about a second. So it looks as if each of them had decided for itself. If the nearest bird is still busy, for example because it preens, the others leave the food to it for a few seconds. `Input::Handful` puts down food in three places near each other, so that several birds can come. Each place is for one bird, and a bird that has just eaten leaves the rest to others for a while.

## Visitors

After `Input::Open`, birds are visitors (`Mind::Visits`). `visit.rs` decides what they do, and has one rule for all of them: a bird goes to the place where its needs are met best. The needs are food that it likes, the height at which it usually looks for food, and enough distance from a bird to which it gives way. `Bird::taste` contains all this, and comes from the [table of traits](../../models/species/training/README.md#size-and-way-of-life). There are no exceptions for single species in the rules. If the table is clearly wrong for a common bird, correct its diet in `beaker/src/traits.rs`, and cite a source.

**Heavier birds go first**, unless they are of the same species. This is what observers of birds at feeders in North America found, too: the order is "largely predicted by body mass" ([Miller et al. 2017](https://doi.org/10.1093/beheco/arx108)). Warblers and orioles get their way more often than their mass suggests, and doves, buntings and grosbeaks less often. We don't model that.

**Food can be anywhere.** `Input::Put` puts it on a perch or on the floor. A perch of a plant can also offer something by itself: `offers` in `decorations.json` has the kind of food, and for how many visits it is enough. So a feeder is a decoration like any other, and there is no second kind of object for it.

**Arriving and leaving** (`fly.rs`) doesn't depend on food, or on a world: birds also [fly away and come back](scenes.md#birds-that-fly-away) like this in scenes and collages without one. A `Flight` leads from a place to another one, or from or to a point outside the picture, in about half a second. Since most photos show birds with closed wings, the scene turns the bird toward its way and blurs it, as a camera would at 1/30 s. `beaker-animation/src/sway.rs` lets the twig dip when a bird lands, and swing back when it leaves.

**Few birds move at the same time.** Only one sets off in a step, and the next one waits for one to three seconds, also at the end when all of them leave.

**The picture is rarely empty.** A bird that has eaten enough leaves, but the last one stays for five to eleven seconds more. If nobody is there, or if all that are there have eaten enough, the next bird comes sooner. The last bird can't wait forever, because others may only have room when it is gone.

**Birds should be easy to see.** A place is worth less if the bird would be hard to see there, or right in front of another one. A world knows nothing about the picture behind it, so it asks the scene (`Script::faint`), which uses the [same formula as the planner](scenes.md#where-birds-can-be-seen). Birds whose feet can't be seen in the photo only sit on something, because on open ground they would look as if they sank in.

`FEEDER` in `kit/feeder.rs` has random feeders with 16 species, and the rules for them, such as "Nobody appears or vanishes in the picture". When you change `visit.rs`, also look at how it changes the visits:

```bash
cargo run --profile fast -p beaker-world --example world -- feeders 1000
```

This prints how often each species came, how many visits it ate, how often it gave way, why it never came, and how many birds were there at the same time. If a species almost never comes, or if the place is often empty, the rules are wrong even if all tests pass.

## Flocks in flight

```rust
use beaker_world::flock::{Flock, Input};

let mut flock = Flock::new(1, [25., 0., 10.]); // seed and goal
flock.add(7, [0., 0., 10.], [1., 0., 0.]); // key, place and initial direction
let inputs = [(30, Input::Go([25., 0., 18.]))];
for _ in 0..90 {
    flock.step(&inputs);
}
```

A `Flock` runs on its own. Coordinates are meters across, toward the viewer and up. Draw each bird at `at` with its bill along `direction()` and its back toward `up`. Sort by `near()` to draw distant birds first. The wing phase goes from zero to one on each beat.

Each bird follows its seven nearest neighbors. A k-d tree finds them, breaking ties by key. `Avoid` adds a sphere to fly around. Birds close to a diving falcon turn away, and their neighbors pass on the warning. `Shape` takes a list of points in flight order and closes the outline. Birds join in batches over two seconds and follow moving points spaced evenly along it. Allow about ten seconds including the approach and departure.

After a dive, the test allows four seconds for a small flock with a fixed goal to gather. Birds belong to the same group if a chain of birds at most eight meters apart connects them.

`just world-same` compares small flocks at every step. After that, run `node beaker-world/examples/flock.mjs` to compare 600 steps with 300, 1,000 and 3,000 birds and print the median and slowest step in milliseconds on one thread. Four birds start far from the others.

## Rules that every change has to keep

- **Birds decide and move at the same time.** In each step, they only see the state before it. Only the best wish comes true, and if two are equally good, the smaller key wins. The order of the birds in the list never matters, so don't add up floating-point numbers in that order.
- **Everything that the next step depends on is in `World`.** A world can be saved at any step, and goes on in the same way after it is loaded.
- **Each bird has its own random numbers,** which follow from the seed, its key and its own past. So another bird or another input doesn't change them.
- **An impossible input is ignored.** It is never an error, so a record is still valid after you remove birds or inputs from it.
- **A bird that follows its script is exactly where the script says,** also after it has been somewhere else. Scripts have to rest somewhere in their loop, or the birds can't get back.
- **Birds can always get back.** On their way, they go around each other, but always get closer to their goal, even if they overlap for a moment. They only stop to eat, in a place that they have reserved, or for a moment if somebody taps them. This is why the time until everybody is back has an upper limit, which the tests check.

## Writing a test

If you know what should happen, add a test to `src/tests.rs`. It builds a record as above, and `end` plays it until nothing happens any more:

```rust
#[test]
fn a_bird_that_waits_gets_the_next_seed() {
    let record = lawn().bird(Bird::walks(1, [0.2, 0.5])).bird(Bird::walks(2, [1.5, 0.5]));
    let world = end(&record.food(1.0, [1.2, 0.5]).food(1.2, [1.3, 0.8]));
    assert_eq!([1, 2].map(|key| eaten(&world, key)), [1, 1]);
}
```

Mistakes that nobody thought of are found by random games. The test `random_games` plays many of them, always with the same seeds, so your change never fails because of an old mistake. After each step, it checks rules such as "Feet never slide" and "Each seed is eaten once". After the last input, the food that birds can certainly reach has to be eaten, and everybody has to follow their script again, within a time that follows from the distances. The kit also saves and loads the world every two seconds and repeats the steps, and plays each game a second time with the birds in another order.

All this is in the `Game` called `GARDEN` in `kit/garden.rs`:

- **A new rule of the world** needs a `Rule` if it promises something that is always true.
- **A new kind of bird, thing or input** belongs in `garden`, which makes up the random games. Each game leaves some kinds out, because extreme games find more mistakes than average ones.
- **A situation that is easy to get wrong**, such as a tap on a bird that is turning around, needs a `Situation`. The test fails if none of the games reaches it, because then they don't test it.

Another game can have its own `Game`, such as `FEEDER`, and uses the rest of the kit as it is. The tests in `beaker-animation/src/scene/tests/play.rs` play the same random games in scenes and collages, and check that feet stay in place in the picture as well.

## Playing a failure again

If a game breaks a rule, the kit leaves out inputs and birds as long as the same rule is broken, and prints what is left as one line of JSON. It also tries a few other seeds, because a failure that needs a coincidence may need fewer inputs with another one. Save it as a file in `beaker-world/failures/`. The test `saved_failures` plays all files there, so keep it after you have fixed the mistake. It only checks the rules and not the exact result, so a saved game stays useful when the birds behave differently later.

```bash
world="cargo run --profile fast -p beaker-world --example world --"
$world play beaker-world/failures/FILE.json   # what happens, and which rule is broken
$world play 17                                # the same for random game 17
$world random 10000                           # more random games than the test
$world measure                                # speed, and how long food lies there until somebody eats it
```

`play` prints one line for each decision, with its reason:

```
   7.5 s  step   226  bird 5 goes to food 1, which is the best for it, 0.7 s away
   7.5 s  step   226  bird 2 waits for food 1, because bird 5 has it or is in the way
```

## The same result everywhere

`just world-same`, which CI also runs, plays 200 random games natively and as WebAssembly, and compares a check number of each game. If they differ, `play SEED --numbers` and `same.mjs` print a number for each step, and `diff` finds the first step that differs. We don't store check numbers in the repository, because every change of the rules would change them.
