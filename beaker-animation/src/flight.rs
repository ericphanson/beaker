//! How a bird flies on and on: it beats its wings a few times, and then it glides and holds them still. Wings that beat all
//! the time look restless, above all in a loop.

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
pub struct Flight {
    /// Beats per second.
    pub beats: f32,
    /// How many of them are in a row.
    pub row: f32,
    /// How long the wings are still after that, in seconds. If it is 0, they beat all the time.
    pub glide: f32,
}

impl Flight {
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

    /// The same for a loop of this many seconds, so that it ends as it began.
    pub fn in_loop(self, seconds: f32) -> Self {
        let all = (self.beats * seconds).round().max(1.0);
        let beats = all / seconds;
        let usual = self.glide * beats;
        // Glides can be a little shorter than usual, but not much. If there is time left, the rows get longer.
        let rows = (all / (self.row + 0.7 * usual)).floor();
        if rows < 1.0 {
            return Self {
                beats,
                glide: 0.0,
                ..self
            };
        }
        let round = all / rows;
        let row = (round - usual).floor().max(self.row);
        Self {
            beats,
            row,
            glide: (round - row) / beats,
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
