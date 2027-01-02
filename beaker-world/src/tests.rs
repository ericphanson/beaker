//! Situations in which we know what should happen, and random games in which the rules of `kit` must be true.

use crate::kit::GARDEN;
use crate::{Bird, Doing, Floor, Input, Mind, Motion, Reason, Record, Script, World, STEPS};
use beaker_collage::geometry::Point;

/// Twice as wide as high.
fn lawn() -> Record {
    Record::on(Floor::lawn(2.0))
}

/// Ground on both sides, and water in the middle.
fn brook() -> Record {
    Record::on(Floor::lawn(2.0).brook(0.8, 1.2))
}

fn eaten(world: &World, key: u32) -> u32 {
    let mut birds = world.birds.iter();
    birds.find(|actor| actor.bird.key == key).unwrap().eaten
}

/// Plays a game until nothing happens any more, and checks the rules of all games.
fn end(record: &Record) -> World {
    GARDEN
        .play(record, record)
        .unwrap_or_else(|broken| panic!("{broken}"));
    let mut world = record.world(record);
    while world.step < record.end() || (GARDEN.unfinished)(&world).is_some() {
        world.step(&record.at(world.step), record);
    }
    world
}

#[test]
fn a_bird_eats_and_goes_home() {
    let world = end(&lawn()
        .bird(Bird::walks(1, [0.3, 0.5]))
        .food(1.0, [1.3, 0.7]));
    assert!(world.things.is_empty());
    assert_eq!(eaten(&world, 1), 1);
}

#[test]
fn the_nearer_bird_gets_the_only_seed_and_the_other_one_waits() {
    let record = lawn()
        .bird(Bird::walks(1, [0.2, 0.5]))
        .bird(Bird::walks(2, [1.5, 0.5]));
    let record = record.food(1.0, [1.2, 0.5]);
    let waits = Reason::Taken { thing: 0, by: 2 };
    let waits = |second: u32| record.after(second as f32).birds[0].why == waits;
    assert!((1..10).any(waits));
    assert_eq!(eaten(&end(&record), 2), 1);
}

#[test]
fn a_bird_that_waits_gets_the_next_seed() {
    let record = lawn()
        .bird(Bird::walks(1, [0.2, 0.5]))
        .bird(Bird::walks(2, [1.5, 0.5]));
    let world = end(&record.food(1.0, [1.2, 0.5]).food(1.2, [1.3, 0.8]));
    assert_eq!([1, 2].map(|key| eaten(&world, key)), [1, 1]);
}

#[test]
fn nobody_gets_food_beyond_the_water() {
    let record = brook()
        .bird(Bird::walks(1, [0.5, 0.5]))
        .bird(Bird::flies(2, [0.2, 0.1]))
        .food(0.0, [1.5, 0.5]);
    assert_eq!(end(&record).things.len(), 1);
    let only_looks = |second| record.after(second as f32).birds[0].why == Reason::OutOfReach;
    assert!((1..10).any(only_looks));
}

#[test]
fn birds_that_swim_get_food_from_the_water() {
    let record = brook()
        .bird(Bird::walks(1, [0.5, 0.5]))
        .bird(Bird::swims(2, [1.0, 0.2]));
    let world = end(&record.food(0.0, [1.0, 0.7]).food(0.0, [0.3, 0.8]));
    assert_eq!([1, 2].map(|key| eaten(&world, key)), [1, 1]);
}

#[test]
fn a_bird_that_only_follows_its_script_ignores_food() {
    let bird = Bird {
        mind: Mind::Script,
        ..Bird::walks(1, [0.3, 0.5])
    };
    let record = lawn().bird(bird).strolls([1.0, 0.7]);
    let record = record.food(0.0, [0.3, 0.8]);
    for seconds in 0..30 {
        let world = record.after(seconds as f32);
        assert_eq!(world.birds[0].state, record.state(1, world.step));
    }
}

#[test]
fn nobody_eats_what_lies_under_a_bird_that_never_leaves() {
    let record = lawn()
        .bird(Bird::stays(1, [1.0, 0.5]))
        .bird(Bird::walks(2, [0.3, 0.5]));
    let world = end(&record.food(0.0, [1.0, 0.5]));
    assert_eq!(world.things.len(), 1);
}

#[test]
fn a_tapped_bird_ends_its_step_stands_and_then_goes_on() {
    let record = lawn()
        .bird(Bird::walks(1, [0.2, 0.5]))
        .food(0.0, [1.8, 0.5]);
    // It is on its way
    let second = (1..).find(|second| {
        let world = record.after(*second as f32);
        matches!(world.birds[0].motion, Motion::Walks { .. })
    });
    let second = second.unwrap() as f32 + 1.0;
    let tapped = record.clone().tap(second, 1);
    let state = |seconds| tapped.after(seconds).birds[0].state.clone().unwrap();
    assert!(!state(second).rests());
    let stands = state(second + 1.5);
    assert!(stands.rests());
    assert_eq!(stands.at, state(second + 1.9).at);
    assert_eq!(eaten(&end(&tapped), 1), 1);
}

#[test]
fn a_bird_keeps_to_its_seed_when_a_nearer_one_falls() {
    let record = lawn()
        .bird(Bird::walks(1, [0.2, 0.5]))
        .food(0.0, [1.6, 0.5]);
    let goes = |second: &f32| record.after(*second).birds[0].doing.eats(0);
    let second = (1..).map(|second| second as f32).find(goes).unwrap();
    let world = record.clone().food(second, [0.9, 0.5]).after(second + 3.0);
    assert!(world.birds[0].doing.eats(0));
}

/// A handful is enough for several birds. They come one after the other, and eat beside each other.
#[test]
fn a_handful_feeds_several_birds() {
    let homes = (0..5).map(|key| Bird::walks(key, [0.3 + 0.3 * key as f32, 0.4]));
    let record = homes.fold(lawn(), Record::bird);
    let at = Point::new(1.0, 0.7);
    let world = end(&record.input(1.0, Input::Handful(at)));
    assert!(world.things.is_empty());
    let fed = world.birds.iter().filter(|actor| actor.eaten > 0);
    assert!(fed.count() > 1);
}

/// Many seeds at once don't pull all birds at the same time.
#[test]
fn birds_set_off_one_after_the_other() {
    let homes = (0..8).map(|key| Bird::walks(key, [0.2 + 0.2 * key as f32, 0.2]));
    let record = homes.fold(lawn(), Record::bird);
    let record = (0..8).fold(record, |record, k| {
        record.food(0.0, [0.2 + 0.2 * k as f32, 0.8])
    });
    let mut world = record.world(&record);
    for _ in 0..20 * STEPS {
        let before = world.clone();
        world.step(&record.at(world.step), &record);
        let eats = |actor: &crate::Actor| matches!(actor.doing, Doing::Eat { .. });
        let pairs = world.birds.iter().zip(&before.birds);
        let begin = pairs.filter(|(new, old)| eats(new) && !eats(old)).count();
        assert!(begin <= 1);
    }
    assert!(end(&record).things.is_empty());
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
            .play(&record, &record)
            .unwrap_or_else(|broken| panic!("{}: {broken}", file.display()));
    }
}
