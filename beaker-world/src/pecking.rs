//! Pecking order. Birds keep their indices in the input, and perches run from left to right.
//! An arrangement has one entry per bird, its perch or `None` if it hasn't landed yet.

mod solve;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;

use beaker_collage::geometry::Dice;
use beaker_collage::reason::{Reason, Source};
use beaker_collage::traits::{Diet, Foraging, Traits};
use beaker_collage::{Perch, Point, Rect};
pub use solve::{Difficulty, Hint};

const MAX: usize = 10;

#[derive(Clone, Copy, Debug, Default)]
pub struct Bird {
    /// Size in the picture, in the same units for all birds.
    pub size: f32,
    pub diet: Diet,
    pub foraging: Foraging,
}

impl Bird {
    pub fn new(size: f32, traits: Option<Traits>) -> Self {
        Self {
            size,
            diet: traits.and_then(|t| t.diet).unwrap_or_default(),
            foraging: traits.and_then(|t| t.foraging).unwrap_or_default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Puzzle {
    pub places: Vec<Place>,
    pub wishes: Vec<Wish>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub twig: usize,
    /// Distance from the left end of this twig, for [`Perch::at`].
    pub along: f32,
    /// Where the feet go, in the coordinates of the bough. Smaller y is higher.
    pub at: Point,
    /// Diameter of the largest circle that fits the canvas without crossing the midpoint to any other perch.
    pub room: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    Open,
    Met,
    Unmet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wish {
    pub bird: usize,
    pub wants: Wants,
    pub why: Fact,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wants {
    At(usize),
    Beside(usize),
    JustLeft(usize),
    JustRight(usize),
    Apart(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fact {
    Ground,
    Canopy,
    Largest,
    Seeds,
    Invertebrates,
    Size(Ordering),
}

impl Wish {
    pub fn other(self) -> Option<usize> {
        use Wants::*;
        match self.wants {
            At(_) => None,
            Beside(b) | JustLeft(b) | JustRight(b) | Apart(b) => Some(b),
        }
    }

    /// A shared wish stays open until both birds have a place.
    pub fn answer(self, places: &[Option<usize>]) -> Answer {
        use Wants::*;
        let Some(a) = places[self.bird] else {
            return Answer::Open;
        };
        let Some(b) = places[self.other().unwrap_or(self.bird)] else {
            return Answer::Open;
        };
        let met = match self.wants {
            At(p) => a == p,
            Beside(_) => a.abs_diff(b) == 1,
            JustLeft(_) => a + 1 == b,
            JustRight(_) => b + 1 == a,
            Apart(_) => a.abs_diff(b) > 1,
        };
        if met {
            Answer::Met
        } else {
            Answer::Unmet
        }
    }

    /// Supply the display name of the other bird, if any.
    pub fn reason(self, other: &str) -> Reason {
        use Fact::*;
        use Wants::*;
        let so = match self.wants {
            At(p) => format!("I'd like perch {}", p + 1),
            Beside(_) => format!("I'd like to sit beside {other}"),
            JustLeft(_) => format!("Put me just to the left of {other}"),
            JustRight(_) => format!("Put me just to the right of {other}"),
            Apart(_) => format!("Leave at least one perch between me and {other}"),
        };
        let why = match self.why {
            Ground => "it's the lowest and I often feed on the ground",
            Canopy => "it's the highest and I often feed in the treetops",
            Largest => "I'm one of the biggest and it has the most room",
            Seeds => "we both eat seeds",
            Invertebrates => "we both eat invertebrates",
            Size(Ordering::Less) if matches!(self.wants, Apart(_)) => {
                "I'm the smaller bird and want a clear view"
            }
            Size(Ordering::Greater) if matches!(self.wants, Apart(_)) => {
                "I'm bigger and need room for my wings"
            }
            Size(Ordering::Equal) if matches!(self.wants, Apart(_)) => {
                "we need the same space for our wings"
            }
            Size(Ordering::Equal) => "we're the same size",
            Size(Ordering::Less) => "I want a bigger bird to shelter me",
            Size(Ordering::Greater) => "I want to shelter a smaller bird",
        };
        let from = match self.why {
            Size(_) | Largest => Source::Stage,
            _ => Source::Species,
        };
        Reason::new(why, from, so).because(why)
    }
}

// After each choice, take the point with the most room left around it.
fn spread(twigs: &[Perch], canvas: Rect, n: usize) -> Vec<Place> {
    let mut samples = Vec::new();
    for (twig, perch) in twigs.iter().enumerate() {
        let length = perch.length();
        for i in 0..4 * n {
            let along = length * (i as f32 + 0.5) / (4 * n) as f32;
            let at = perch.at(along);
            let across = (at.x - canvas.left).min(canvas.right - at.x);
            let down = (at.y - canvas.top).min(canvas.bottom - at.y);
            let room = 2. * across.min(down);
            if room > 0. {
                samples.push(Place {
                    twig,
                    along,
                    at,
                    room,
                });
            }
        }
    }
    let mut chosen = Vec::new();
    for _ in 0..n {
        let Some(&next) = samples.iter().max_by(|a, b| a.room.total_cmp(&b.room)) else {
            break;
        };
        chosen.push(next);
        for p in samples.iter_mut().chain(&mut chosen) {
            if p.at != next.at {
                p.room = p.room.min((p.at - next.at).length());
            }
        }
        samples.retain(|p| p.at != next.at);
    }
    chosen.sort_by(|a, b| a.at.x.total_cmp(&b.at.x));
    chosen
}

fn pair(birds: &[Bird], bird: usize, other: usize, wants: Wants) -> Wish {
    let (a, b) = (birds[bird], birds[other]);
    let together = !matches!(wants, Wants::Apart(_));
    let why = if together && a.diet.seeds.min(b.diet.seeds) >= 30 {
        Fact::Seeds
    } else if together && a.diet.invertebrates.min(b.diet.invertebrates) >= 30 {
        Fact::Invertebrates
    } else {
        Fact::Size(a.size.total_cmp(&b.size))
    };
    Wish { bird, wants, why }
}

impl Puzzle {
    /// Pass the twigs from [`beaker_collage::bough::Planted::perches`]. Returns `None` outside
    /// three to ten birds or if too few points of the twigs are inside the canvas.
    pub fn make(birds: &[Bird], twigs: &[Perch], canvas: Rect, seed: u64) -> Option<Self> {
        let n = birds.len();
        if !(3..=MAX).contains(&n) {
            return None;
        }
        let places = spread(twigs, canvas, n);
        if places.len() != n {
            return None;
        }
        let mut dice = Dice::new(seed);
        let empty = vec![None; n];
        // A bird's only wish may be redundant. Prefer a deal where every wish matters,
        // then one with more facts about species.
        let deals = if n <= 6 { 24 } else { 4 };
        (0..deals)
            .map(|_| Self::deal(birds, &places, &mut dice))
            .min_by_key(|p| {
                let sizes = p
                    .wishes
                    .iter()
                    .filter(|w| matches!(w.why, Fact::Size(_)))
                    .count();
                let mut fewer = p.clone();
                let redundant = (0..p.wishes.len())
                    .filter(|&i| {
                        let w = fewer.wishes.remove(i);
                        let unique = fewer.solutions(&empty, 2).len() == 1;
                        fewer.wishes.insert(i, w);
                        unique
                    })
                    .count();
                (redundant, sizes)
            })
    }

    fn deal(birds: &[Bird], places: &[Place], dice: &mut Dice) -> Self {
        use Wants::*;
        let n = birds.len();
        let mut order: Vec<_> = (0..n).collect();
        for i in 1..n {
            order.swap(i, dice.below(i + 1));
        }
        let largest = birds.iter().map(|b| b.size).fold(0., f32::max);
        let mut wishes = Vec::new();
        // Start with a path of neighbors. One left or right fixes its reflection.
        let reverse = dice.below(2) == 0;
        let directed = dice.below(n - 1);
        // Give the end bird first choice of a gap. It has no wish about a neighbor yet.
        for k in 0..n {
            let i = if reverse { k } else { n - 1 - k };
            let bird = order[i];
            let b = birds[bird];
            let p = places[i];
            if i < n - 1 {
                let (a, z) = if reverse {
                    (order[i + 1], bird)
                } else {
                    (bird, order[i + 1])
                };
                let wants = if i != directed && dice.below(4) != 0 {
                    Beside(z)
                } else if reverse {
                    JustRight(z)
                } else {
                    JustLeft(z)
                };
                wishes.push(pair(birds, a, z, wants));
            }
            let why = if b.foraging.ground >= 30 && places.iter().all(|q| p.at.y >= q.at.y) {
                Some(Fact::Ground)
            } else if b.foraging.canopy >= 30 && places.iter().all(|q| p.at.y <= q.at.y) {
                Some(Fact::Canopy)
            } else if b.size == largest && places.iter().all(|q| p.room >= q.room) {
                Some(Fact::Largest)
            } else {
                None
            };
            if let Some(why) = why {
                wishes.push(Wish {
                    bird,
                    wants: At(i),
                    why,
                });
            }
            let far: Vec<_> = (0..n)
                .filter(|&j| {
                    i.abs_diff(j) > 1
                        && !wishes
                            .iter()
                            .any(|w| w.bird == order[j] && w.wants == Apart(bird))
                })
                .collect();
            if !far.is_empty() {
                let other = order[far[dice.below(far.len())]];
                wishes.push(pair(birds, bird, other, Apart(other)));
            }
        }
        // Break up the path, but favor wishes based on species. Keep each bird's last wish.
        wishes.sort_by_key(|w| {
            (
                !matches!(w.why, Fact::Size(_)),
                matches!(w.wants, At(_) | Apart(_)),
            )
        });
        let mut puzzle = Self {
            places: places.to_vec(),
            wishes,
        };
        let empty = vec![None; n];
        let mut i = 0;
        while i < puzzle.wishes.len() {
            let w = puzzle.wishes.remove(i);
            if !puzzle.wishes.iter().any(|v| v.bird == w.bird)
                || puzzle.solutions(&empty, 2).len() != 1
            {
                puzzle.wishes.insert(i, w);
                i += 1;
            }
        }
        puzzle.wishes.sort_by_key(|w| w.bird);
        puzzle
    }
}
