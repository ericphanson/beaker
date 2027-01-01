//! How a bird flies on and on: it beats its wings a few times, and then it glides and holds them still. Wings that beat all
//! the time look restless, above all in a loop.

use beaker_collage::geometry::Dice;

use crate::pace::ahead;
use crate::rig::{Rig, FASTEST, SLOWEST};
use crate::skin::{smooth, Pose};

/// How many times slow and fast wings beat in a row, and how many seconds they are still then.
const ROW: [f32; 2] = [3.0, 5.0];
const GLIDE: [f32; 2] = [1.8, 0.8];
/// How many beats it takes to begin and to end.
const BEGINS: f32 = 0.25;
const ENDS: f32 = 0.45;

/// A row of beats and a glide, again and again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rhythm {
    /// Beats per second.
    pub beats: f32,
    /// How many of them are in a row.
    pub row: f32,
    /// How long the wings are still after that, in seconds. If it is 0, they beat all the time.
    pub glide: f32,
}

impl Rhythm {
    pub fn of(rig: &Rig) -> Self {
        let beats = rig.beats();
        let fast = (beats - SLOWEST) / (FASTEST - SLOWEST);
        let [row, glide] = [ROW, GLIDE].map(|[slow, quick]| slow + (quick - slow) * fast);
        Self {
            beats,
            row: row.round(),
            glide,
        }
    }

    /// How long a row and a glide take together, in beats.
    pub fn round(&self) -> f32 {
        self.row + self.glide * self.beats
    }

    /// Beats the wings in this pose. `count` is the time since a row began, in beats, also during the glides, and can grow
    /// faster or slower.
    pub fn flap(&self, count: f32, strength: f32, pose: &mut Pose) {
        let (turns, share) = self.at(count);
        pose.flap(turns, strength);
        pose.wings = pose.wings.map(|wave| wave * share);
    }

    /// Where in a row it is, and how much of a beat the wings make: nothing in a glide.
    pub(crate) fn at(&self, count: f32) -> (f32, f32) {
        if self.glide <= 0.0 {
            return (count, 1.0);
        }
        let since = count.rem_euclid(self.round());
        let share = smooth(since / BEGINS) * smooth((self.row - since) / ENDS);
        (since, share)
    }
}

/// Rows of beats in a loop, with glides in between. Neither the rows nor the glides are equally long, because a rhythm is
/// noticed after a while.
#[derive(Debug, Clone)]
pub(crate) struct Rows {
    long: f32,
    beats: f32,
    /// When each row begins, and how many beats it has.
    rows: Vec<[f32; 2]>,
}

impl Rows {
    pub fn new(usual: Rhythm, long: f32, dice: &mut Dice) -> Self {
        let count = (long * usual.beats / usual.round()).round().max(1.0) as usize;
        if usual.glide <= 0.0 {
            let all = (long * usual.beats).round().max(1.0);
            return Self {
                long,
                beats: all / long,
                rows: vec![[dice.roll() * long, all]],
            };
        }
        let mut beats = Vec::from_iter(
            (0..count).map(|_| (usual.row * dice.between(0.6, 1.4)).round().max(1.0)),
        );
        // In a loop of two seconds, a long row would not be over when it begins again.
        while beats.iter().sum::<f32>() > (long * usual.beats).max(count as f32) {
            let longest = beats.iter_mut().max_by(|a, b| a.total_cmp(b));
            *longest.expect("there is a row") -= 1.0;
        }
        let shares = Vec::from_iter((0..count).map(|_| dice.between(0.4, 1.6)));
        let glides = (long - beats.iter().sum::<f32>() / usual.beats).max(0.0);
        let scale = glides / shares.iter().sum::<f32>();
        let mut at = dice.roll() * long;
        let rows = beats.iter().zip(shares).map(|(beats, share)| {
            let from = at;
            at += beats / usual.beats + scale * share;
            [from, *beats]
        });
        Self {
            long,
            beats: usual.beats,
            rows: rows.collect(),
        }
    }

    /// Beats the wings in this pose, and returns how much of the time from one row to the next has passed, from 0 to 1.
    pub fn flap(&self, time: f32, pose: &mut Pose) -> f32 {
        let since = |row: &[f32; 2]| ahead(row[0], time, self.long);
        let now = (0..self.rows.len())
            .min_by(|a, b| since(&self.rows[*a]).total_cmp(&since(&self.rows[*b])));
        let now = now.unwrap_or_default();
        let [from, row] = self.rows[now];
        let [next, _] = self.rows[(now + 1) % self.rows.len()];
        let whole = match self.rows.len() {
            1 => self.long,
            _ => ahead(from, next, self.long),
        };
        let since = ahead(from, time, self.long);
        let rhythm = Rhythm {
            beats: self.beats,
            row,
            glide: whole - row / self.beats,
        };
        // Wings that never rest have only one row, which goes on after the end of the loop.
        let glide = if rhythm.glide < 0.02 {
            0.0
        } else {
            rhythm.glide
        };
        Rhythm { glide, ..rhythm }.flap(since * self.beats, 1.0, pose);
        since / whole
    }
}
