//! Plays games in a world and prints what happens.

#![allow(clippy::disallowed_types, reason = "measuring the speed needs a clock")]

mod flock;
use std::collections::BTreeMap;
use std::time::Instant;

use beaker_world::kit::{FEEDER, GARDEN, KINDS};
use beaker_world::{kit, Bird, Doing, Floor, Input, Mind, Reason, Record, World, STEPS};

const USAGE: &str = "\
Usage: world COMMAND
  play FILE|SEED [--numbers]  print what happens in a saved game or in a random one, and check its rules
                              (--numbers: also a check number for each step, to find the first one that differs)
  random COUNT                play so many random games, and count the situations that they reach
  numbers COUNT               print a check number for each of so many random games, for same.mjs
  flock COUNT STEPS           print the time and check number of each step of a flock
  measure                     print the speed, and how long food lies there until somebody eats it
  feeders COUNT               print who comes to so many random feeders, who never does and why, and how full they are";

fn main() {
    let args = Vec::from_iter(std::env::args().skip(1));
    let args = Vec::from_iter(args.iter().map(String::as_str));
    match args[..] {
        ["play", game] => play(game, false),
        ["play", game, "--numbers"] => play(game, true),
        ["random", count] => random(number(count)),
        ["numbers", count] => {
            for seed in 0..number(count) {
                let numbers = kit::numbers(&kit::garden(seed));
                println!("{seed} {:016x}", numbers[numbers.len() - 1]);
            }
        }
        ["flock", count, steps] => {
            flock::gather(number(count) as u32);
            for _ in 0..number(steps) {
                let start = Instant::now();
                flock::fly();
                println!(
                    "{} {}",
                    start.elapsed().as_secs_f64() * 1000.,
                    flock::check_flock()
                );
            }
        }
        ["measure"] => measure(),
        ["feeders", count] => feeders(number(count)),
        _ => fail(USAGE),
    }
}

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("{message}");
    std::process::exit(1)
}

fn number(text: &str) -> u64 {
    let number = text.parse();
    number.unwrap_or_else(|_| fail(format!("{text} is not a number")))
}

fn read(game: &str) -> Record {
    if let Ok(seed) = game.parse() {
        return kit::garden(seed);
    }
    let text = std::fs::read_to_string(game);
    let text = text.unwrap_or_else(|error| fail(format!("cannot read {game}: {error}")));
    let record = serde_json::from_str(&text);
    record.unwrap_or_else(|error| fail(format!("{game} is not a saved game: {error}")))
}

fn play(game: &str, with_numbers: bool) {
    let record = read(game);
    if with_numbers {
        for (step, number) in kit::numbers(&record).iter().enumerate() {
            println!("{step} {number:016x}");
        }
        return;
    }
    let opens = record.inputs.iter().any(|(_, input)| *input == Input::Open);
    let game = if opens { FEEDER } else { GARDEN };
    let result = game.play(&record, &record);
    let mut world = record.world(&record);
    // Until the rule is broken, or until nothing has happened for a while
    let (mut last, broken) = (0, result.as_ref().err().map(|broken| broken.step));
    while broken.map_or(world.step < record.end().max(last) + 20 * STEPS, |end| {
        world.step < end
    }) {
        let before = world.clone();
        world.step(&record.at(world.step), &record);
        let name = |key: u32| format!("bird {key}");
        for event in kit::tell(&before, &world, name) {
            let bird = event.bird.map(|key| name(key) + " ").unwrap_or_default();
            let line = bird + &event.text;
            println!(
                "{:6.1} s  step {:5}  {line}",
                world.step as f32 / STEPS as f32,
                world.step
            );
            last = world.step;
        }
    }
    match result {
        Ok(_) => println!("All rules were true."),
        Err(broken) => fail(broken),
    }
}

fn random(count: u64) {
    let start = Instant::now();
    match GARDEN.search(0..count) {
        Ok(games) => {
            for (situation, games) in GARDEN.situations.iter().zip(games) {
                println!("{games:6} games  {}", situation.name);
            }
            println!("{count} games in {:.1} s", start.elapsed().as_secs_f32());
        }
        Err(found) => fail(found),
    }
}

fn measure() {
    for count in [10, 200] {
        println!("{count:4} birds: {:.0} steps per second", speed(count));
    }
    // In each garden with food that gets eaten: how long it lies there on average
    let mut waits = Vec::from_iter((0..200).filter_map(|seed| wait(&kit::garden(seed))));
    waits.sort_by(f32::total_cmp);
    let at = |part: f32| waits[((waits.len() - 1) as f32 * part) as usize];
    let (middle, slow) = (at(0.5), at(0.9));
    println!("Seconds until a seed is eaten: {middle:.1} in the median garden, {slow:.1} or more in the slowest tenth");
    println!(
        "({} of 200 random gardens have food that gets eaten)",
        waits.len()
    );
}

/// Steps per second on a lawn with small birds, where new food falls each second.
fn speed(count: u32) -> f32 {
    let side = (count as f32).sqrt().ceil();
    let mut record = Record::on(Floor::lawn(2.0));
    let size = 0.5 / side;
    for key in 0..count {
        let (column, row) = (key % side as u32, key / side as u32);
        let home = [2.0 * column as f32 + 1.0, row as f32 + 0.5].map(|at| at / side);
        let bird = Bird::walks(key, home);
        record = record.bird(Bird { size, ..bird });
    }
    let steps = 60 * STEPS;
    for second in 0..60 {
        let place = second * 7919 % 10_000;
        let at = [(place % 100) as f32 / 50.0, (place / 100) as f32 / 100.0];
        record = record.food(second as f32, at);
    }
    let inputs = Vec::from_iter((0..steps).map(|step| record.at(step)));
    let mut world = record.world(&record);
    let start = Instant::now();
    inputs.iter().for_each(|inputs| world.step(inputs, &record));
    steps as f32 / start.elapsed().as_secs_f32()
}

/// For how many seconds the food of a garden lies there on average. `None` if nobody eats.
fn wait(record: &Record) -> Option<f32> {
    let mut world = record.world(record);
    let (mut lying, mut eaten) = (0, 0);
    let mut since = Vec::new();
    while world.step < record.end() + 300 * STEPS {
        let before = world.clone();
        world.step(&record.at(world.step), record);
        since.resize(world.put as usize, world.step);
        let gone = before
            .things
            .iter()
            .filter(|thing| !world.things.contains(thing));
        for thing in gone {
            lying += world.step - since[thing.key as usize];
            eaten += 1;
        }
    }
    (eaten > 0).then_some(lying as f32 / eaten as f32 / STEPS as f32)
}

/// How the birds of one species get along with random feeders.
#[derive(Default)]
struct Visits {
    /// In how many feeders there was one of them, and in how many of these it came.
    invited: u32,
    came: u32,
    bites: u32,
    gave_way: u32,
    /// Why those that never came stayed away.
    missed: BTreeMap<String, u32>,
}

fn feeders(count: u64) {
    let mut all = BTreeMap::<u32, Visits>::new();
    let (mut firsts, mut nobody, mut steps, mut empty) = (Vec::new(), [0; 3], 0, 0);
    let mut together = BTreeMap::<usize, u32>::new();
    for seed in 0..count {
        let record = kit::feeder(seed);
        let opens = |(step, input): &(u32, Input)| (*input == Input::Open).then_some(*step);
        let open = record.inputs.iter().find_map(opens).expect("it opens");
        let close = record.end();
        let mut world = record.world(&record);
        let (mut came, mut first) = (BTreeMap::new(), None);
        while world.step < close {
            let before = world.clone();
            world.step(&record.at(world.step), &record);
            let there = |world: &World| {
                let visits = world
                    .birds
                    .iter()
                    .filter(|actor| actor.bird.mind == Mind::Visits);
                visits.filter(|actor| actor.state.is_some()).count()
            };
            for (new, old) in world.birds.iter().zip(&before.birds) {
                let visits = all.entry(new.bird.taste.kind).or_default();
                visits.bites += new.eaten - old.eaten;
                let gives_way = matches!(new.why, Reason::GivesWay { .. });
                visits.gave_way += u32::from(gives_way && new.why != old.why);
                let comes = old.state.is_none() && new.state.is_some();
                if comes && world.step > open + 1 {
                    came.insert(new.bird.key, ());
                    first = first.or(Some(world.step));
                }
            }
            // While there is something for them
            if first.is_some() && !world.things.is_empty() {
                steps += 1;
                empty += u32::from(there(&world) == 0);
                *together.entry(there(&world)).or_default() += 1;
            }
        }
        match first {
            Some(step) => firsts.push((step - open) as f32 / STEPS as f32),
            None => {
                let birds = || world.birds.iter().map(|actor| actor.why);
                let why = match () {
                    () if birds().all(|why| matches!(why, Reason::Misses(_))) => 0,
                    () if birds().any(|why| why == Reason::NoRoom) => 1,
                    () => 2,
                };
                nobody[why] += 1;
            }
        }
        for actor in &world.birds {
            let visits = all.entry(actor.bird.taste.kind).or_default();
            visits.invited += 1;
            if came.contains_key(&actor.bird.key) {
                visits.came += 1;
                continue;
            }
            let why = match (actor.doing, actor.why) {
                (Doing::Away(_), Reason::Misses(_)) => "nothing that it likes",
                (_, Reason::Waits { .. }) => "others have its food",
                (_, Reason::NoRoom) => "no place to sit there",
                (_, Reason::Crowded) => "enough others",
                _ => "it was late",
            };
            *visits.missed.entry(why.into()).or_default() += 1;
        }
    }
    println!("{count} random feeders, until they close\n");
    println!(
        "{:28}{:>8}{:>8}{:>8}{:>10}   why some never came",
        "", "could", "came", "bites", "gave way"
    );
    for (kind, visits) in &all {
        let Visits {
            invited,
            came,
            bites,
            gave_way,
            missed,
        } = visits;
        let share = |part: u32| 100.0 * part as f32 / *invited as f32;
        let mut missed = Vec::from_iter(missed);
        missed.sort_by_key(|(_, count)| std::cmp::Reverse(**count));
        let missed = missed
            .iter()
            .map(|(why, count)| format!("{why} {:.0}%", share(**count)));
        println!(
            "{:28}{invited:>8}{:>7.0}%{:>8.1}{:>9.0}%   {}",
            KINDS[*kind as usize].name,
            share(*came),
            *bites as f32 / (*came).max(1) as f32,
            100.0 * *gave_way as f32 / (*came).max(1) as f32,
            Vec::from_iter(missed).join(", "),
        );
    }
    firsts.sort_by(f32::total_cmp);
    let at = |part: f32| firsts[((firsts.len() - 1) as f32 * part) as usize];
    let part = |tables: u32| 100.0 * tables as f32 / count as f32;
    println!("\nThe first visitor comes after {:.1} s in the median, and after {:.1} s or more in the slowest tenth.", at(0.5), at(0.9));
    println!(
        "Nobody comes to {:.1}% because nobody likes what is there, to {:.1}% because there is no room, and to {:.1}% because those that like it were there from the beginning.",
        part(nobody[0]), part(nobody[1]), part(nobody[2])
    );
    println!(
        "After the first visitor and while there is food, nobody is there for {:.0}% of the time.",
        100.0 * empty as f32 / steps as f32
    );
    let shares = together
        .iter()
        .map(|(birds, count)| format!("{birds}: {:.0}%", 100.0 * *count as f32 / steps as f32));
    println!(
        "How many are there then: {}",
        Vec::from_iter(shares).join(", ")
    );
}
