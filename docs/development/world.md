# The world: birds that react

In an [animation](animation.md), birds follow a loop that is planned in advance. The crate `beaker-world` is for birds that react instead: somebody drops food on a lawn, and birds come, eat and go home. It is a small simulation that later games will build on. So far it has no pictures, and no other crate uses it.

```rust
let record = Record::on(Floor::lawn(12.0, 6.0)) // 12 wide and 6 high
    .bird(Bird::walks(1, [2.0, 3.0])) // its key, and where it lives
    .food(1.0, [8.0, 4.0]); // after one second
let world = record.after(20.0);
assert!(world.things.is_empty());
```

A `World` is a pure calculation. It advances in fixed steps of 1/30 s, `World::step(inputs)`, and has no clock, threads, files or drawing. A `Record` contains everything that a game depends on: the floor, the birds, the seed, and the inputs with their steps. Playing a record again gives exactly the same world on every computer. `clippy.toml` forbids the functions and types that would change this, such as `f32::sin` and `HashMap`.

| File in `beaker-world/src/` | Contents |
|---|---|
| `floor.rs` | `Floor`: where birds can go, and how large they are there. Lengths are in a unit that the place chooses, not in pixels |
| `bird.rs` | `Bird`: its size and speed, how it moves, what decides for it, and its `Script`, the loop that it follows without any input |
| `world.rs` | `World`, the `State` of each bird, and what happens in one step |
| `decide.rs` | What birds decide to do, and the `Reason` for it |
| `record.rs` | `Record` and `Input` |
| `kit.rs`, `kit/` | Random games with rules that must always be true |

## Rules that every change has to keep

- **Birds decide and move at the same time.** In each step, they only see the state before it. If two wishes exclude each other, the better one wins, and if they are equally good, the smaller key wins. The order of the birds in the list never matters, so don't add up floating-point numbers in that order.
- **Everything that the next step depends on is in `World`.** A world can be saved at any step, and goes on in the same way after it is loaded.
- **Each bird has its own random numbers,** which follow from the seed, its key and its own past. So another bird or another input doesn't change them.
- **An impossible input is ignored.** It is never an error, so a record is still valid after you remove birds or inputs from it.
- **Birds can always get home.** On their way, they go around each other, but always get closer to their goal, even if they overlap for a moment. They only stop to eat, in a place that they have reserved, or for a moment if somebody taps them. This is why the time until everybody is home has an upper limit, which the tests check.

## Writing a test

If you know what should happen, add a test to `src/tests.rs`. It builds a record as above, and `end` plays it until nothing happens any more:

```rust
#[test]
fn a_bird_that_waits_gets_the_next_seed() {
    let record = lawn().bird(Bird::walks(1, [1.0, 3.0])).bird(Bird::walks(2, [9.0, 3.0]));
    let world = end(&record.food(1.0, [7.0, 3.0]).food(1.2, [8.0, 5.0]));
    assert_eq!([1, 2].map(|key| eaten(&world, key)), [1, 1]);
}
```

Mistakes that nobody thought of are found by random games. The test `random_games` plays many of them, always with the same seeds, so your change never fails because of an old mistake. After each step, it checks rules such as "Nobody jumps" and "Each seed is eaten once". After the last input, the food that birds can certainly reach has to be eaten, and everybody has to be home, within a time that follows from the distances. The kit also saves and loads the world every two seconds and repeats the steps, and plays each game a second time with the birds in another order.

All this is in the `Game` called `GARDEN` in `kit/garden.rs`:

- **A new rule of the world** needs a `Rule` if it promises something that is always true.
- **A new kind of bird, thing or input** belongs in `garden`, which makes up the random games. Each game leaves some kinds out, because extreme games find more mistakes than average ones.
- **A situation that is easy to get wrong**, such as a tap on a bird that is turning around, needs a `Situation`. The test fails if none of the games reaches it, because then they don't test it.

Another game can have its own `Game`, and uses the rest of the kit as it is.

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
