//! Frames of birds that move. The studio makes them ahead of time, so that the page only has to draw them. Between two frames,
//! everything moves evenly, so that it is as smooth as the screen.

use std::collections::BTreeMap;

use beaker_animation::scene::frame::between;
use beaker_animation::scene::paint::Layer;

use crate::collage::studio::scene::FRAMES;

/// So many frames are there before they are needed, and so many are ordered at a time. One that takes long is not seen.
const AHEAD: u32 = 16;
const BATCH: u32 = 4;
/// After a pause because a frame was missing, it goes on with so many.
const ENOUGH: u32 = 8;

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
}

impl Frames {
    /// Begins at a moment, in seconds.
    pub fn from(moment: f32) -> Self {
        Self {
            at: (moment * FRAMES).round().into(),
            ..Self::default()
        }
    }

    /// The number of the frame that is shown.
    pub fn now(&self) -> u32 {
        self.at as u32
    }

    /// Goes to the same moment as these.
    pub fn follow(&mut self, other: &Self) {
        self.at = other.at;
    }

    pub fn put(&mut self, round: u32, frame: u32, layers: Vec<Layer>) {
        if round == self.round && frame >= self.now() {
            self.known.insert(frame, (round, layers));
        }
    }

    /// Keep both frames of the interpolation on the screen. The next one can change.
    pub fn input(&mut self) -> u32 {
        let from = self.now() + 2;
        self.known.retain(|frame, _| *frame < from);
        let current = self.round;
        self.renew();
        for frame in self.now()..from {
            let Some((round, _)) = self.known.get_mut(&frame) else {
                break;
            };
            if *round != current {
                break;
            }
            *round = self.round;
            self.next += 1;
        }
        from
    }

    /// From now on, other frames are needed. Those that are there are shown until then.
    pub fn renew(&mut self) {
        self.next = self.now();
        self.round += 1;
    }

    /// Orders what is needed next: so many frames from a number on.
    pub fn order(&mut self, mut order: impl FnMut(u32, u32, u32, u32)) {
        self.next = self.next.max(self.now());
        while self.next + BATCH <= self.now() + AHEAD {
            order(self.round, self.now(), self.next, BATCH);
            self.next += BATCH;
        }
    }

    /// Whether the first one is there.
    pub fn is_ready(&self) -> bool {
        self.known.contains_key(&self.now())
    }

    /// Whether it can move from now on without a pause.
    pub fn can_go_on(&self) -> bool {
        self.ahead() >= ENOUGH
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
        self.is_rolling |= self.can_go_on();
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

    /// Whether the one that is shown is as they were needed last.
    pub fn is_new(&self) -> bool {
        let shown = self.known.get(&self.now());
        shown.is_some_and(|(round, _)| *round == self.round)
    }

    /// In frames since it began.
    #[cfg(test)]
    pub fn moment(&self) -> f64 {
        self.at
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
    use beaker::collage::Point;
    use beaker_animation::scene::paint::Look;

    #[test]
    fn late_answers_never_replace_frames_after_an_input() {
        let mut frames = Frames::default();
        let layers = |frame: u32, round: u32| {
            let mut bird = Layer::new(Look::Bird(0));
            bird.points.push(Point::new(frame as f32, round as f32));
            vec![bird]
        };
        let mut orders = Vec::new();
        frames
            .order(|round, _, from, count| orders.extend((from..from + count).map(|k| (round, k))));
        for &(round, frame) in &orders {
            frames.put(round, frame, layers(frame, round));
        }
        frames.go_on(0.5 / FRAMES);
        let before = frames.layers()[0].points.clone();
        let change = frames.input();
        frames
            .order(|round, _, from, count| orders.extend((from..from + count).map(|k| (round, k))));
        frames.input();
        frames
            .order(|round, _, from, count| orders.extend((from..from + count).map(|k| (round, k))));
        for (round, frame) in orders.into_iter().rev() {
            frames.put(round, frame, layers(frame, round));
            assert_eq!(frames.layers()[0].points, before);
        }
        assert!(frames.can_go_on());
        for frame in change..=frames.ahead() {
            assert_eq!(frames.known[&frame].1[0].points[0].y, frames.round as f32);
        }
    }
}
