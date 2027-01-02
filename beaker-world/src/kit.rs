//! Tests the rules of a world with random games, and makes a failure small enough to understand it.
//!
//! A [`Game`] describes what to test: how to deal a random [`Record`], what must be true after each step and in the end, and which
//! situations the games have to reach. [`GARDEN`] is the game of this crate. Another game that is played in a [`World`] only needs
//! its own `Game`. `docs/development/world.md` has examples.

mod feeder;
mod garden;
mod tell;

use std::fmt;
use std::ops::Range;

use crate::{Input, Record, Script, World, STEPS};

pub use feeder::{feeder, FEEDER, KINDS};
pub use garden::{garden, inputs, GARDEN};
pub use tell::{tell, Event};

pub struct Game {
    /// Makes the record of a random game from a seed.
    pub deal: fn(u64) -> Record,
    /// [`World::step`], or a step with a mistake in a test of this kit.
    pub step: fn(&mut World, &[Input], &dyn Script),
    pub rules: &'static [Rule],
    /// What still has to happen after the last input until the game is over. `None` if it is over.
    pub unfinished: fn(&World) -> Option<String>,
    /// How many steps that may take at most, in a world just after the last input.
    pub patience: fn(&World) -> u32,
    pub situations: &'static [Situation],
}

/// Something that must be true after each step.
pub struct Rule {
    pub name: &'static str,
    /// Compares the worlds before and after a step, and describes what is wrong.
    pub broken: fn(&World, &World, &dyn Script) -> Option<String>,
}

/// Something that has to happen in some of the random games. Otherwise they don't test it.
pub struct Situation {
    pub name: &'static str,
    /// From the worlds before and after a step, and the inputs of this step.
    pub happens: fn(&World, &World, &[Input]) -> bool,
}

/// A rule that wasn't true after a step.
#[derive(Debug, Clone, PartialEq)]
pub struct Broken {
    pub rule: &'static str,
    pub step: u32,
    pub what: String,
}

/// The first random game that broke a rule.
#[derive(Debug)]
pub struct Found {
    pub seed: u64,
    /// As it was dealt.
    pub whole: Record,
    /// A smaller game that breaks the same rule.
    pub record: Record,
    pub broken: Broken,
}

pub const ENDS: &str = "Every game comes to an end";
pub const ORDER: &str = "The order of the birds changes nothing";
pub const AGAIN: &str = "A saved world goes on in the same way";

/// How often a world is saved, and the steps since the last time are repeated with the saved one.
const SAVED: u32 = 2 * STEPS;

/// Games without inputs are played for this time, too.
const LEAST: u32 = 10 * STEPS;

impl Game {
    /// Plays a game until it is over, and checks all rules. Returns how often each situation has happened. Without a scene, `script`
    /// is the record.
    pub fn play(&self, record: &Record, script: &dyn Script) -> Result<Vec<u32>, Broken> {
        let mut world = record.world(script);
        let mut other = record.clone();
        other.birds.reverse();
        let mut other = other.world(script);
        let mut saved = reloaded(&world);
        let mut reached = vec![0; self.situations.len()];
        let calm = record.end().max(LEAST);
        let mut latest = u32::MAX;
        loop {
            let inputs = record.at(world.step);
            let before = world.clone();
            (self.step)(&mut world, &inputs, script);
            (self.step)(&mut other, &inputs, script);
            let step = world.step;
            let broken = |rule, what| Broken { rule, step, what };
            for rule in self.rules {
                if let Some(what) = (rule.broken)(&before, &world, script) {
                    return Err(broken(rule.name, what));
                }
            }
            if !same(&world, &other) {
                return Err(broken(ORDER, difference(&world, &other)));
            }
            if step.is_multiple_of(SAVED) {
                while saved.step < step {
                    let inputs = record.at(saved.step);
                    (self.step)(&mut saved, &inputs, script);
                }
                if saved != world {
                    return Err(broken(AGAIN, difference(&world, &saved)));
                }
                saved = reloaded(&world);
            }
            for (count, situation) in reached.iter_mut().zip(self.situations) {
                *count += u32::from((situation.happens)(&before, &world, &inputs));
            }
            if step == calm {
                latest = step + (self.patience)(&world);
            }
            if step >= calm {
                match (self.unfinished)(&world) {
                    None => return Ok(reached),
                    Some(what) if step >= latest => return Err(broken(ENDS, what)),
                    Some(_) => {}
                }
            }
        }
    }

    /// Plays the random games with these seeds. Returns in how many of them each situation has happened, or the first failure.
    pub fn search(&self, seeds: Range<u64>) -> Result<Vec<u32>, Box<Found>> {
        let mut games = vec![0; self.situations.len()];
        for seed in seeds {
            let whole = (self.deal)(seed);
            let reached = self.check(seed, &whole, &whole)?;
            let reached = reached.iter().map(|count| u32::from(*count > 0));
            (games.iter_mut().zip(reached)).for_each(|(sum, one)| *sum += one);
        }
        Ok(games)
    }

    /// Plays one game, and makes it smaller if it breaks a rule. `seed` is only its name.
    pub fn check(
        &self,
        seed: u64,
        whole: &Record,
        script: &dyn Script,
    ) -> Result<Vec<u32>, Box<Found>> {
        self.play(whole, script).map_err(|broken| {
            let (record, broken) = self.smaller(whole, broken, script);
            Box::new(Found {
                seed,
                whole: whole.clone(),
                record,
                broken,
            })
        })
    }

    /// Leaves out inputs and birds, and lets the rest happen sooner, as long as the same rule is broken.
    fn smaller(&self, whole: &Record, broken: Broken, script: &dyn Script) -> (Record, Broken) {
        let mut best = (whole.clone(), broken);
        loop {
            let before = best.0.clone();
            fewer(&before.inputs, |inputs| {
                let (inputs, record) = (inputs.to_vec(), best.0.clone());
                self.fails(Record { inputs, ..record }, &mut best, script)
            });
            fewer(&before.birds, |birds| {
                let (birds, record) = (birds.to_vec(), best.0.clone());
                self.fails(Record { birds, ..record }, &mut best, script)
            });
            let mut sooner = best.0.clone();
            sooner.inputs.iter_mut().for_each(|(step, _)| *step /= 2);
            if sooner != best.0 {
                self.fails(sooner, &mut best, script);
            }
            if best.0 == before {
                return best;
            }
        }
    }

    /// Whether a game breaks the same rule as the best one so far, and then it becomes the best one. If it needs a coincidence, it
    /// may only do so with another seed.
    fn fails(&self, record: Record, best: &mut (Record, Broken), script: &dyn Script) -> bool {
        let seeds = [record.seed].into_iter().chain(0..20);
        let mut games = seeds.map(|seed| Record {
            seed,
            ..record.clone()
        });
        let found = games.find_map(|record| {
            let broken = self.play(&record, script).err()?;
            (broken.rule == best.1.rule).then_some((record, broken))
        });
        found.map(|found| *best = found).is_some()
    }
}

/// Leaves out parts of a list as long as it `fails`: first large ones, and then single entries.
fn fewer<T: Clone>(all: &[T], mut fails: impl FnMut(&[T]) -> bool) -> Vec<T> {
    let mut left = all.to_vec();
    let mut size = left.len();
    while size > 0 {
        let mut from = 0;
        while from < left.len() {
            let mut less = left.clone();
            less.drain(from..(from + size).min(left.len()));
            if fails(&less) {
                left = less;
            } else {
                from += size;
            }
        }
        size /= 2;
    }
    left
}

/// A world that was saved and loaded.
fn reloaded(world: &World) -> World {
    let text = serde_json::to_string(world).expect("a world is plain data");
    serde_json::from_str(&text).expect("a world can read what it has written")
}

/// Whether two worlds are the same, apart from the order of the birds.
fn same(a: &World, b: &World) -> bool {
    let all = a.birds.iter().all(|actor| b.birds.contains(actor));
    all && (a.step, a.put, a.calm, &a.things) == (b.step, b.put, b.calm, &b.things)
}

fn difference(a: &World, b: &World) -> String {
    let other = a.birds.iter().find_map(|one| {
        let mut birds = b.birds.iter();
        let other = birds.find(|other| other.bird.key == one.bird.key)?;
        (one != other).then(|| {
            let key = one.bird.key;
            format!("bird {key} is {one:?}, and then {other:?}")
        })
    });
    other.unwrap_or_else(|| format!("things are {:?}, and then {:?}", a.things, b.things))
}

/// A number for each step of a game until 20 s after its last input. It depends on the whole world and on all steps before, so two
/// programs that print the same number have calculated the same game.
pub fn numbers(record: &Record) -> Vec<u64> {
    let mut world = record.world(record);
    // FNV-1a
    let add = |sum: u64, byte: u8| (sum ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    let mut sum = 0xcbf2_9ce4_8422_2325;
    let steps = 0..record.end() + 20 * STEPS;
    let number = |step| {
        world.step(&record.at(step), record);
        let text = serde_json::to_vec(&world).expect("a world is plain data");
        sum = text.into_iter().fold(sum, add);
        sum
    };
    steps.map(number).collect()
}

impl fmt::Display for Broken {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let Self { rule, step, what } = self;
        write!(f, "\"{rule}\" isn't true after step {step}: {what}")
    }
}

impl fmt::Display for Found {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let Self {
            seed,
            whole,
            record,
            broken,
        } = self;
        let text = serde_json::to_string(record).expect("a record is plain data");
        writeln!(f, "{broken}")?;
        writeln!(
            f,
            "This is random game {seed}, with {} of its {} inputs and {} of its {} birds:",
            record.inputs.len(),
            whole.inputs.len(),
            record.birds.len(),
            whole.birds.len()
        )?;
        writeln!(f, "{text}")?;
        writeln!(
            f,
            "Save this line as FILE.json in beaker-world/failures, where every test run plays it, and see what happens with"
        )?;
        write!(
            f,
            "cargo run --profile fast -p beaker-world --example world -- play beaker-world/failures/FILE.json"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Doing, Goes, Reason};

    /// A tapped bird stops in the middle of a step.
    fn stumbles(world: &mut World, inputs: &[Input], script: &dyn Script) {
        world.step(inputs, script);
        for actor in &mut world.birds {
            let is_tapped = inputs.contains(&Input::Tap(actor.bird.key));
            if let (true, Some(state)) = (is_tapped, &mut actor.state) {
                if let Goes::Walks { steps, pace, .. } = &mut state.goes {
                    (*steps, *pace) = (0.0, 0.0);
                }
            }
        }
    }

    /// Birds stay where they have eaten.
    fn stays(world: &mut World, inputs: &[Input], script: &dyn Script) {
        let before = world.clone();
        world.step(inputs, script);
        for (actor, old) in world.birds.iter_mut().zip(before.birds) {
            if matches!(old.doing, Doing::Back(_)) {
                *actor = old;
            }
        }
    }

    /// Birds that wait for a seed eat it together with the bird that has it.
    fn eats_twice(world: &mut World, inputs: &[Input], script: &dyn Script) {
        let waits = Vec::from_iter(world.birds.iter().map(|actor| actor.why));
        world.step(inputs, script);
        for (actor, why) in world.birds.iter_mut().zip(waits) {
            if let Reason::Taken { thing, .. } = why {
                let gone = !world.things.iter().any(|other| other.key == thing);
                actor.eaten += u32::from(gone);
            }
        }
    }

    /// The first bird in the list eats faster.
    fn prefers(world: &mut World, inputs: &[Input], script: &dyn Script) {
        world.step(inputs, script);
        let first = world.birds.first_mut();
        if let Some(Doing::Eat { left, .. }) = first.map(|actor| &mut actor.doing) {
            *left = (*left).min(5);
        }
    }

    #[test]
    fn planted_mistakes_are_found_and_made_small() {
        type Step = fn(&mut World, &[Input], &dyn Script);
        let mistakes: [(Step, &str); 4] = [
            (stumbles, "Feet never slide"),
            (stays, ENDS),
            (eats_twice, "Each seed is eaten once"),
            (prefers, ORDER),
        ];
        for (step, rule) in mistakes {
            let game = Game { step, ..GARDEN };
            let found = game.search(0..1000).expect_err(rule);
            assert_eq!(found.broken.rule, rule, "{found}");
            let Record { birds, inputs, .. } = &found.record;
            assert!(birds.len() <= 3 && inputs.len() <= 4, "{found}");
            // What is left still fails in the same way
            assert_eq!(game.play(&found.record, &found.record), Err(found.broken));
        }
    }

    #[test]
    fn only_what_is_needed_is_left() {
        let needed = [3, 17, 18];
        let fails = |list: &[u32]| needed.iter().all(|one| list.contains(one));
        assert_eq!(fewer(&Vec::from_iter(0..40), fails), needed);
    }
}
