//! Plays games in a world and prints what happens.

#![allow(clippy::disallowed_types, reason = "measuring the speed needs a clock")]

use std::time::Instant;

use beaker_world::{kit, kit::GARDEN, Bird, Floor, Record, STEPS};

const USAGE: &str = "\
Usage: world COMMAND
  play FILE|SEED [--numbers]  print what happens in a saved game or in a random one, and check its rules
                              (--numbers: also a check number for each step, to find the first one that differs)
  random COUNT                play so many random games, and count the situations that they reach
  numbers COUNT               print a check number for each of so many random games, for same.mjs
  measure                     print the speed, and how long food lies there until somebody eats it";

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
        ["measure"] => measure(),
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
    let result = GARDEN.play(&record, &record);
    let mut world = record.world(&record);
    // Until the rule is broken, or until nothing has happened for a while
    let (mut last, broken) = (0, result.as_ref().err().map(|broken| broken.step));
    while broken.map_or(world.step < record.end().max(last) + 20 * STEPS, |end| {
        world.step < end
    }) {
        let before = world.clone();
        world.step(&record.at(world.step), &record);
        for line in kit::tell(&before, &world) {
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
