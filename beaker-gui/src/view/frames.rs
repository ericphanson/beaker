//! Frames of birds that move. The studio makes them ahead of time, so that the page only has to draw them. Between two frames,
//! everything moves evenly, so that it is as smooth as the screen.

use std::collections::BTreeMap;

use beaker_animation::scene::frame::between;
use beaker_animation::scene::paint::Layer;
use beaker_animation::Tap;

use crate::collage::studio::scene::{Taps, FRAMES};

/// So many frames are there before they are needed, and so many are ordered at a time. One that takes long is not seen.
const AHEAD: u32 = 16;
const BATCH: u32 = 4;
/// After a pause because a frame was missing, it goes on with so many.
const ENOUGH: u32 = 8;
/// A bird that is tapped begins to move in so many frames. The next ones are on their way already.
const SOON: u32 = 3;

/// The frames that are there, by their numbers since it began.
#[derive(Default)]
pub struct Frames {
    /// Each with its round.
    known: BTreeMap<u32, (u32, Vec<Layer>)>,
    round: u32,
    /// The next one to order.
    next: u32,
    /// Where it is now.
    at: f64,
    is_rolling: bool,
    /// Those of the last moments.
    taps: Taps,
}

impl Frames {
    /// The number of the frame that is shown.
    pub fn now(&self) -> u32 {
        self.at as u32
    }

    /// Goes to the same moment as these.
    pub fn follow(&mut self, other: &Self) {
        self.at = other.at;
    }

    pub fn put(&mut self, frame: u32, layers: Vec<Layer>) {
        self.known.insert(frame, (self.round, layers));
    }

    /// From now on, other frames are needed. Those that are there are shown until then.
    pub fn renew(&mut self) {
        self.next = self.now();
        self.round += 1;
    }

    /// Lets a bird notice that somebody has tapped it, unless people don't want motion.
    pub fn tap(&mut self, bird: u32) {
        if crate::is_calm() {
            return;
        }
        let now = self.now();
        let long = (Tap::TAKES * FRAMES) as u32;
        self.taps.retain(|(_, tapped)| tapped + long > now);
        self.taps.push((bird, now + SOON));
        self.renew();
    }

    /// How often other frames were needed before the one that is shown, if there is one.
    pub fn round(&self) -> Option<u32> {
        self.known.get(&self.now()).map(|(round, _)| *round)
    }

    /// Orders what is needed next: so many frames from a number on.
    pub fn order(&mut self, mut order: impl FnMut(u32, u32, &Taps)) {
        self.next = self.next.max(self.now());
        while self.next + BATCH <= self.now() + AHEAD {
            order(self.next, BATCH, &self.taps);
            self.next += BATCH;
        }
    }

    /// Whether the first one is there.
    pub fn is_ready(&self) -> bool {
        self.known.contains_key(&self.now())
    }

    /// How many frames are there after the one that is shown.
    pub fn ahead(&self) -> u32 {
        let next = self.now() + 1;
        let there = (next..).take_while(|frame| self.known.contains_key(frame));
        there.count() as u32
    }

    /// Goes on by some seconds, or as far as there are frames. Returns whether it had to stop.
    pub fn go_on(&mut self, seconds: f32) -> bool {
        let ahead = self.ahead();
        self.is_rolling |= ahead >= ENOUGH;
        if !self.is_rolling {
            return false;
        }
        let goal = self.at + f64::from(seconds * FRAMES);
        let last = f64::from(self.now() + ahead);
        self.at = goal.min(last);
        self.is_rolling = goal <= last;
        let now = self.now();
        self.known.retain(|frame, _| *frame >= now);
        !self.is_rolling
    }

    /// What has to be drawn now.
    pub fn layers(&self) -> Vec<Layer> {
        let now = self.now();
        let Some((round, first)) = self.known.get(&now) else {
            return Vec::new();
        };
        match self.known.get(&(now + 1)) {
            Some((same, next)) if same == round => between(first, next, self.at.fract() as f32),
            _ => first.clone(),
        }
    }

    /// Whether all frames are there that were ordered.
    #[cfg(test)]
    pub fn is_full(&self) -> bool {
        self.ahead() + BATCH >= AHEAD - 1
    }
    /// The one with which it begins.
    #[cfg(test)]
    pub fn first(&self) -> &[Layer] {
        &self.known[&0].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tap_changes_the_frames_that_come_and_is_forgotten_later() {
        let mut frames = Frames::default();
        let ordered = |frames: &mut Frames| {
            let mut all = Vec::new();
            frames.order(|_, count, taps| all.extend(vec![taps.len(); count as usize]));
            for frame in 0..200 {
                frames.put(frame, Vec::new());
            }
            all
        };
        assert_eq!(ordered(&mut frames), [0; AHEAD as usize]);
        frames.go_on(0.1);
        frames.tap(7);
        assert_eq!(ordered(&mut frames), [1; AHEAD as usize]);
        for _ in 0..20 {
            frames.go_on(0.1);
        }
        frames.tap(8);
        assert_eq!(frames.taps, [(8, frames.now() + SOON)]);
    }
}
