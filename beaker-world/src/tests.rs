//! Situations in which we know what should happen, and random games in which the rules of `kit` must be true.

use crate::kit::GARDEN;
use crate::{Bird, Doing, Floor, Mind, Reason, Record, World};

fn lawn() -> Record {
    Record::on(Floor::lawn(12.0, 6.0))
}

/// Ground on both sides, and water from 5 to 7.
fn brook() -> Record {
    Record::on(Floor::lawn(12.0, 6.0).brook(5.0, 7.0))
}

fn eaten(world: &World, key: u32) -> u32 {
    let mut birds = world.birds.iter();
    birds
        .find(|actor| actor.bird.key == key)
        .unwrap()
        .state
        .eaten
}

/// Plays a game until nothing happens any more, and checks the rules of all games.
fn end(record: &Record) -> World {
    GARDEN
        .play(record)
        .unwrap_or_else(|broken| panic!("{broken}"));
    let mut world = record.world();
    while world.step < record.end() || (GARDEN.unfinished)(&world).is_some() {
        world.step(&record.at(world.step));
    }
    world
}

#[test]
fn a_bird_eats_and_goes_home() {
    let world = end(&lawn()
        .bird(Bird::walks(1, [2.0, 3.0]))
        .food(1.0, [8.0, 4.0]));
    assert!(world.things.is_empty());
    assert_eq!(eaten(&world, 1), 1);
}

#[test]
fn the_nearer_bird_gets_the_only_seed_and_the_other_one_waits() {
    let record = lawn()
        .bird(Bird::walks(1, [1.0, 3.0]))
        .bird(Bird::walks(2, [9.0, 3.0]));
    let record = record.food(1.0, [7.0, 3.0]);
    let waits = Reason::Taken { thing: 0, by: 2 };
    assert!(record
        .after(1.5)
        .birds
        .iter()
        .any(|actor| actor.state.why == waits));
    assert_eq!(eaten(&end(&record), 2), 1);
}

#[test]
fn a_bird_that_waits_gets_the_next_seed() {
    let record = lawn()
        .bird(Bird::walks(1, [1.0, 3.0]))
        .bird(Bird::walks(2, [9.0, 3.0]));
    let world = end(&record.food(1.0, [7.0, 3.0]).food(1.2, [8.0, 5.0]));
    assert_eq!([1, 2].map(|key| eaten(&world, key)), [1, 1]);
}

#[test]
fn only_a_bird_that_flies_gets_food_beyond_the_water() {
    let record = brook()
        .bird(Bird::walks(1, [3.0, 3.0]))
        .food(0.0, [9.0, 3.0]);
    let world = end(&record);
    assert_eq!(world.things.len(), 1);
    assert_eq!(world.birds[0].state.why, Reason::OutOfReach);
    assert_eq!(eaten(&end(&record.bird(Bird::flies(2, [1.0, 5.0]))), 2), 1);
}

#[test]
fn birds_that_swim_get_food_from_the_water() {
    let record = brook()
        .bird(Bird::walks(1, [3.0, 3.0]))
        .bird(Bird::swims(2, [6.0, 1.0]));
    let world = end(&record.food(0.0, [6.0, 4.0]).food(0.0, [2.0, 5.0]));
    assert_eq!([1, 2].map(|key| eaten(&world, key)), [1, 1]);
}

#[test]
fn a_bird_that_only_follows_its_script_ignores_food() {
    let stroller = Bird::hops(1, [2.0, 3.0]).strolls([6.0, 4.0]);
    let bird = Bird {
        mind: Mind::Script,
        ..stroller.clone()
    };
    let record = lawn().bird(bird).food(0.0, [2.0, 5.0]);
    for seconds in 0..30 {
        let world = record.after(seconds as f32);
        assert_eq!(
            world.birds[0].state.pose,
            stroller.scripted(&world.floor, world.step)
        );
    }
}

#[test]
fn nobody_eats_what_lies_under_a_bird_that_never_leaves() {
    let record = lawn()
        .bird(Bird::looks(1, [6.0, 3.0]))
        .bird(Bird::walks(2, [2.0, 3.0]));
    let world = end(&record.food(0.0, [6.0, 3.0]));
    assert_eq!(world.things.len(), 1);
}

#[test]
fn a_tapped_bird_stops_and_then_goes_on() {
    let record = lawn()
        .bird(Bird::walks(1, [1.0, 3.0]))
        .food(0.0, [11.0, 3.0])
        .tap(2.0, 1);
    let at = |seconds| record.after(seconds).birds[0].state.pose.at;
    assert_ne!(at(1.9), at(2.0));
    assert_eq!(at(2.1), at(2.2));
    assert_eq!(eaten(&end(&record), 1), 1);
}

#[test]
fn a_bird_keeps_to_its_seed_when_a_nearer_one_falls() {
    let record = lawn()
        .bird(Bird::walks(1, [1.0, 3.0]))
        .food(0.0, [9.0, 3.0]);
    let world = record.food(2.0, [5.0, 3.0]).after(2.5);
    assert!(matches!(
        world.birds[0].state.doing,
        Doing::Eat { thing: 0, .. }
    ));
}

/// The seeds are always the same, so a change never fails because of a mistake that was there before.
#[test]
fn random_games() {
    match GARDEN.search(0..1000) {
        Err(found) => panic!("{found}"),
        Ok(games) => {
            for (situation, games) in GARDEN.situations.iter().zip(games) {
                assert!(games > 0, "no random game tests this: {}", situation.name);
            }
        }
    }
}

/// Games that once broke a rule.
#[test]
fn saved_failures() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/failures");
    for file in std::fs::read_dir(folder).unwrap() {
        let file = file.unwrap().path();
        let text = std::fs::read_to_string(&file).unwrap();
        let record: Record = serde_json::from_str(&text).unwrap();
        GARDEN
            .play(&record)
            .unwrap_or_else(|broken| panic!("{}: {broken}", file.display()));
    }
}
