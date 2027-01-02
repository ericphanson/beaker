//! When something happens in a picture, and how lively people want it. The picture sets the pace and not the birds: something
//! begins every second or two, no matter how many birds there are, at irregular moments. One bird gets each moment, and the others
//! only breathe, blink and sway a little. A picture in which every bird has its own pace is restless as soon as there are more than
//! a few.

use beaker_collage::geometry::Dice;
use serde::{Deserialize, Serialize};

// The numbers that set the pace are all here. None of them comes from a measurement of films by others. We chose them by eye in
// films of our own, and the pace of scenes has been approved in these. The pace of collages has not been yet.

/// The usual length of a loop in seconds. In a shorter one, people soon notice that everything happens again.
pub const SECONDS: f32 = 36.0;
/// The mean time between two moments at which something begins in a scene with many birds, in seconds.
pub(crate) const GAP_IN_SCENE: f32 = 1.5;
/// The same in a collage. It is shorter, because nobody goes anywhere, and people wanted more motion than the first films had.
pub(crate) const GAP_IN_COLLAGE: f32 = 1.1;

/// The shortest gap, compared with the mean one, and how many times the mean one the longest can be.
const SHORTEST: f32 = 0.2;
const LONGEST: f32 = 3.2;
/// How much closer together they can be, so that there is a quiet time elsewhere.
const CLOSER: f32 = 1.25;
/// The first thing happens after so many seconds at most.
const FIRST: f32 = 1.5;

/// How long a bird rests at least between two things, in seconds. Besides, only one bird of a picture beats its wings in its place
/// at a time.
pub(crate) const REST: f32 = 1.2;
/// How long a bird that looks somewhere keeps looking there, in seconds.
pub(crate) const STAYS: [f32; 2] = [3.5, 16.0];

/// Somebody flies past about this often in a scene, in seconds, or several together, one after the other.
pub(crate) const PASSES: f32 = 17.0;
/// The time before and after something that everybody looks at, in which nothing else begins, in seconds.
pub(crate) const QUIET: [f32; 2] = [2.0, 3.5];
/// Which part of the moments of a scene belongs to birds that walk somewhere, and to those that turn around.
pub(crate) const WALKS: f32 = 0.35;
pub(crate) const TURNS: f32 = 0.15;
/// How long a bird that has gone somewhere stays there, and one that has turned around, in seconds.
pub(crate) const AWAY: [f32; 2] = [4.0, 15.0];

/// How lively a picture is. 1 is the usual value of each.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Lively {
    /// How often a bird begins to do something. At 0, they only breathe, blink and sway a little, and go where they have to.
    pub often: f32,
    /// How large the movements of their bodies are. Steps, beats of the wings in a scene, and ways stay as they are.
    pub much: f32,
    /// How fast everything goes, including the birds on their ways.
    pub speed: f32,
}

impl Default for Lively {
    fn default() -> Self {
        Self {
            often: 1.0,
            much: 1.0,
            speed: 1.0,
        }
    }
}

impl Lively {
    /// The range of each of them.
    pub const LEAST: Self = Self {
        often: 0.0,
        much: 0.0,
        speed: 0.25,
    };
    pub const MOST: Self = Self {
        often: 10.0,
        much: 1.5,
        speed: 2.0,
    };

    /// Whether beaker lets a bird fly away by itself, also without a photo in which it flies.
    pub(crate) fn lets_leave(self) -> bool {
        const LEAST: f32 = 2.0;
        self.possible().often >= LEAST
    }

    /// The nearest values that are possible.
    pub(crate) fn possible(self) -> Self {
        let [least, most] = [Self::LEAST, Self::MOST];
        Self {
            often: self.often.clamp(least.often, most.often),
            much: self.much.clamp(least.much, most.much),
            speed: self.speed.clamp(least.speed, most.speed),
        }
    }

    /// The nearest wish that is possible. Together with what is true of all, it stays in the same range.
    pub(crate) fn allow(self, wish: Wish) -> Wish {
        let (all, most) = (self.possible(), Self::MOST);
        Wish {
            often: (wish.often).clamp(0.0, most.often / all.often.max(1.0)),
            much: (wish.much).clamp(0.0, most.much / all.much.max(1.0)),
            ..wish
        }
    }
}

/// What somebody wants of a single bird, on top of what is true of all. 1 is like the others. A bird that moves more often doesn't
/// take the moments of the others, and they don't move more often because of it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Wish {
    pub often: f32,
    pub much: f32,
    /// What it does in a scene, if that is one of its [`Actor::ways`](crate::scene::Actor::ways). `None` leaves it to the scene.
    /// In a collage, they can only stay or leave.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub way: Option<Way>,
    /// Where it is in a scene, if its way [has a side](Way::has_side).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side: Option<Side>,
}

impl Default for Wish {
    fn default() -> Self {
        Self {
            often: 1.0,
            much: 1.0,
            way: None,
            side: None,
        }
    }
}

/// What a bird does in a scene, as people can choose it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Way {
    /// It circles in the sky, alone or with others.
    Circle,
    /// It flies past from one side to the other.
    Pass,
    /// It stays in one place in the air.
    Hover,
    /// It flies toward the viewer.
    Approach,
    /// It swims to one side and back, together with the others that do.
    Swim,
    /// It stays in its place on the water.
    Drift,
    /// It walks, runs or hops to other places and back, on the ground or in shallow water.
    Walk,
    /// It goes its own way through the picture, and rests now and then: it paddles and glides, or walks, runs or hops far.
    Wander,
    /// It stays where it stands.
    Stay,
    Sit,
    /// It stays in its place, but flies away once and comes back.
    Leave,
}

impl Way {
    /// A short description for somebody choosing what a bird does.
    pub fn description(self) -> &'static str {
        match self {
            Self::Circle => "Circles",
            Self::Pass => "Flies past",
            Self::Hover => "Hovers",
            Self::Approach => "Flies toward you",
            Self::Swim => "Swims back and forth",
            Self::Drift => "Drifts",
            Self::Walk => "Walks around",
            Self::Wander => "Wanders",
            Self::Stay => "Stays",
            Self::Sit => "Perches",
            Self::Leave => "Flies away and comes back",
        }
    }

    /// Whether the bird has a place, which can be on the left or on the right.
    pub fn has_side(self) -> bool {
        !matches!(
            self,
            Self::Circle | Self::Pass | Self::Approach | Self::Swim
        )
    }
}

/// A half of the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
}

/// The moments of a loop at which something begins, and that nobody has yet.
#[derive(Debug, Clone, Default)]
pub(crate) struct Moments {
    /// The length of the loop.
    pub long: f32,
    /// How many there are in a loop without quiet times, and how long a bird rests between two on average.
    pub count: f32,
    pub rest: f32,
    /// Nothing begins from one of these moments to the other.
    pub quiet: Vec<[f32; 2]>,
    free: Vec<f32>,
}

/// How long it takes from one moment of a loop to another.
pub(crate) fn ahead(from: f32, to: f32, long: f32) -> f32 {
    (to - from).rem_euclid(long)
}

impl Moments {
    /// `pace` is how many there are in a second in a picture with many birds. A single bird has half as many. Nothing begins in
    /// the times `quiet`, each from one moment to another. A bird that should move more often has the others from
    /// [`Moments::more`].
    pub fn new(
        long: f32,
        pace: f32,
        birds: &[Wish],
        quiet: Vec<[f32; 2]>,
        dice: &mut Dice,
    ) -> Self {
        let number = birds.len().max(1) as f32;
        let usual = birds.iter().map(|wish| wish.often.min(1.0)).sum::<f32>();
        let all = pace * usual * long / (number + 1.0);
        let loud = loud(long, &quiet);
        let time = loud.iter().map(|[from, to]| to - from).sum::<f32>();
        // Most of what would begin in the quiet times begins in the others.
        let count = all.min(CLOSER * all * time / long).round() as usize;
        // Most gaps are short and a few are long, as if nobody had planned them.
        let gaps = (0..count).map(|_| {
            let long = -libm::logf(1.0 - dice.roll());
            SHORTEST + (1.0 - SHORTEST) * long.min(LONGEST)
        });
        let gaps = Vec::from_iter(gaps);
        let scale = time / gaps.iter().sum::<f32>();
        // The loop ends with the longest one. Something happens soon after the beginning, or people think that nothing moves.
        let longest = (0..count).max_by(|a, b| gaps[*a].total_cmp(&gaps[*b]));
        let longest = longest.unwrap_or_default();
        let mut free = Vec::new();
        let mut at = gaps
            .get(longest)
            .map_or(0.0, |gap| (0.5 * scale * gap).min(FIRST));
        for k in 1..=count {
            let mut at_loud = at;
            let stretch = loud.iter().find(|[from, to]| {
                at_loud -= to - from;
                at_loud < 0.0
            });
            free.extend(stretch.map(|[_, to]| to + at_loud));
            at += scale * gaps[(longest + k) % count];
        }
        Self {
            long,
            count: all,
            rest: (number + 1.0) / pace,
            quiet,
            free,
        }
    }

    /// Those that only this bird gets, because it should move more often than the others.
    pub fn more(&self, wish: Wish, dice: &mut Dice) -> Self {
        let pace = 2.0 * (wish.often - 1.0).max(0.0) / self.rest;
        Self::new(
            self.long,
            pace,
            &[Wish::default()],
            self.quiet.clone(),
            dice,
        )
    }

    /// Those of a bird that comes later. It gets as many as the others have on average.
    pub fn of_one_more(&self, wish: Wish, dice: &mut Dice) -> Self {
        let quiet = self.quiet.clone();
        Self::new(self.long, 2.0 / self.rest, &[wish], quiet, dice)
    }

    /// All that are left, in their order.
    pub fn rest(self) -> Vec<f32> {
        self.free
    }

    /// Takes some moments that are between `apart[0]` and `apart[1]` seconds apart, also from those that the bird has already.
    /// Empty if there are none.
    pub fn row(&mut self, count: usize, apart: [f32; 2], has: &[f32], dice: &mut Dice) -> Vec<f32> {
        const TRIES: usize = 12;
        let long = self.long;
        let is_apart = |a: f32, b: f32| ahead(a, b, long).min(ahead(b, a, long)) >= apart[0];
        for _ in 0..TRIES {
            let mut row: Vec<f32> = Vec::new();
            while row.len() < count {
                let can = self.free.iter().copied().filter(|moment| {
                    let is_near =
                        (row.last()).is_none_or(|last| ahead(*last, *moment, long) <= apart[1]);
                    is_near && row.iter().chain(has).all(|other| is_apart(*other, *moment))
                });
                let can = Vec::from_iter(can);
                if can.is_empty() {
                    break;
                }
                row.push(can[dice.below(can.len())]);
            }
            if row.len() == count {
                self.free.retain(|moment| !row.contains(moment));
                return row;
            }
        }
        Vec::new()
    }
}

/// What is left of a loop without the quiet times, which can go beyond its end.
fn loud(long: f32, quiet: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let quiet = quiet.iter().flat_map(|[from, to]| {
        let start = from.rem_euclid(long);
        [0.0, long].map(|lap| [start - lap, start - lap + (to - from).min(long)])
    });
    let mut quiet = Vec::from_iter(quiet);
    quiet.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut loud = Vec::new();
    let mut at = 0.0;
    for [from, to] in quiet.into_iter().chain([[long, long]]) {
        if from > at {
            loud.push([at, from]);
        }
        at = to.max(at);
    }
    loud
}

/// Divides so many things among birds. Each gets its share, or one more or less, so that the sum is right.
pub(crate) fn share(count: usize, weights: &[f32], dice: &mut Dice) -> Vec<usize> {
    let all = weights.iter().sum::<f32>();
    let mut sum = 0.0;
    let mut given = 0;
    let first = dice.roll();
    let of = |weight: &f32| {
        sum += weight / all.max(1e-6) * count as f32;
        let now = (sum + first).floor() as usize;
        let own = now.saturating_sub(given);
        given += own;
        own
    };
    weights.iter().map(of).collect()
}
