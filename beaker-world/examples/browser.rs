//! The check numbers of random games for `same.mjs`, which runs this as WebAssembly.

mod flock;
use std::sync::Mutex;

use beaker_world::kit;

/// Of the last game.
static NUMBERS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Plays the random game with this seed, and returns how many steps it has.
#[no_mangle]
pub extern "C" fn play(seed: u32) -> u32 {
    let numbers = kit::numbers(&kit::garden(seed.into()));
    let steps = numbers.len() as u32;
    *NUMBERS.lock().unwrap() = numbers;
    steps
}

/// The check number after this step of the last game.
#[no_mangle]
pub extern "C" fn number(step: u32) -> u64 {
    NUMBERS.lock().unwrap()[step as usize]
}

#[path = "pecking/sample.rs"]
mod sample;

#[no_mangle]
pub extern "C" fn pecking(seed: u32) -> u64 {
    sample::check(seed.into())
}
