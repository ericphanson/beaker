//! How visitors fly to their places and away again. Most photos show birds that sit, so a visitor is in the air for less than a
//! second, and whoever draws it blurs it along its way: see [`Goes::Darts`].

use beaker_collage::geometry::{on_curve, Dice, Point};
use serde::{Deserialize, Serialize};

use crate::go::turning;
use crate::{side, Bird, Goal, Goes, On, State, World, STEPS, TURNS};

/// How fast small and large birds are, in lengths per second, and how many seconds a flight takes at least and at most.
const FAST: [f32; 2] = [2.0, 2.5];
const LONG: [f32; 2] = [0.36, 0.72];
/// Birds that weigh more than this many grams are large. Without wings, they look odd in the air, so they are faster.
pub(crate) const LARGE: f32 = 120.0;
/// A bird swings up to its perch from so far below it, and comes down to the floor from so far above it, in lengths.
const SWING: f32 = 0.065;
const DOWN: f32 = 0.1;
/// How much farther a bird flies to leave to the side to which it looks, and not to the nearer one.
const FARTHER: f32 = 1.3;

/// A way through the air.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Flight {
    /// The control points of the curve on which it flies.
    pub way: [Point; 4],
    /// It begins and ends like this. It turns to the side to which it flies before it leaps.
    pub ends: [Goal; 2],
    pub near: [f32; 2],
    /// Whether it sits or stands at the beginning and at the end. Otherwise, it is outside of the picture there.
    pub rests: [bool; 2],
    /// The height of the floor below it at the beginning and at the end, if it lands there or comes from there.
    pub floor: Option<[f32; 2]>,
    /// What is below it at the end, or at the beginning if it leaves.
    pub on: On,
    /// For how many steps it has been in the air. Before it leaps, this is negative.
    pub since: i32,
    pub long: u32,
}

impl Flight {
    /// Moves a bird to where it is now. `size` is how many lengths one of its units has.
    pub(crate) fn carry(&self, size: f32, state: &mut State) {
        let [from, to] = self.ends;
        if self.since <= 0 && self.rests[0] {
            let moment = (self.since + TURNS as i32).max(0) as u32;
            (state.at, state.near, state.turn) = (from.at, self.near[0], from.turn);
            (state.facing, state.up) = match from.facing == to.facing {
                true => (from.facing, 0.0),
                false => turning(moment, [from.facing, to.facing]),
            };
            return;
        }
        let part = |since: f32| (since / self.long as f32).clamp(0.0, 1.0);
        let now = part(self.since as f32);
        let at = |since: f32| on_curve(&self.way, self.share(part(since)));
        let place = at(self.since as f32);
        let far = self.share(now);
        let mix = |[from, to]: [f32; 2]| from + (to - from) * far;
        state.near = mix(self.near);
        state.turn = mix([from.turn, to.turn]);
        (state.facing, state.on) = (to.facing, self.on);
        (state.at, state.up) = match self.floor {
            Some(floor) => {
                let floor = mix(floor).max(place.y);
                let up = (floor - place.y) / (size * state.near);
                (Point::new(place.x, floor), up)
            }
            None => (place, 0.0),
        };
        let soft = |x: f32| {
            let x = x.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };
        // It leaps and lands as it sits, and is stretched in between.
        let first = if self.rests[0] { soft(now / 0.3) } else { 1.0 };
        let last = if self.rests[1] {
            soft((1.0 - now) / 0.5)
        } else {
            1.0
        };
        state.goes = Goes::Darts {
            way: (place - at(self.since as f32 - 1.0)) * STEPS as f32,
            level: first.min(last),
        };
    }

    /// Which part of its way it has done after a part of the time. It is fast where nobody sees the beginning or the end.
    fn share(&self, part: f32) -> f32 {
        match self.rests {
            [false, _] => 1.0 - libm::powf(1.0 - part, 1.45),
            [true, false] => libm::powf(part, 1.35),
            [true, true] => part * (0.5 + part * (1.5 - part)),
        }
    }

    pub(crate) fn is_over(&self) -> bool {
        self.since >= self.long as i32
    }
}

impl World {
    /// A way from the edge of the picture to a place where the bird then looks ahead.
    pub(crate) fn way_in(
        &self,
        bird: &Bird,
        to: Goal,
        near: f32,
        on: On,
        mut dice: Dice,
    ) -> Flight {
        let high = match on {
            On::Perch(_) => dice.between(-0.26, 0.1),
            _ => -dice.between(0.15, 0.4),
        };
        let at = self.outside(bird, -to.facing, near, to.at.y + high);
        let from = Goal { at, ..to };
        self.flight(bird, [from, to], [near; 2], [false, true], on)
    }

    /// A way out of the picture for a bird in this state: to where it looks, or to the other side if that is much nearer.
    pub(crate) fn way_out(&self, bird: &Bird, state: &State, mut dice: Dice) -> Flight {
        let from = Goal::of(state);
        let rect = self.floor.rect;
        let far = |facing: f32| match facing > 0.0 {
            true => rect.right - from.at.x,
            false => from.at.x - rect.left,
        };
        let ahead = side(Point::default(), from.facing);
        let facing = match far(ahead) > FARTHER * far(-ahead) {
            true => -ahead,
            false => ahead,
        };
        let y = from.at.y - dice.between(-0.05, 0.32);
        let to = Goal {
            at: self.outside(bird, facing, state.near, y),
            facing,
            turn: 0.0,
        };
        self.flight(bird, [from, to], [state.near; 2], [true, false], state.on)
    }

    /// A way from one place in the picture to another one.
    pub(crate) fn way_over(
        &self,
        bird: &Bird,
        state: &State,
        to: Goal,
        near: f32,
        on: On,
    ) -> Flight {
        let from = Goal::of(state);
        let to = Goal {
            facing: side(to.at - from.at, to.facing),
            ..to
        };
        self.flight(bird, [from, to], [state.near, near], [true; 2], on)
    }

    /// A point so far beside the picture that nothing of the bird can be seen there.
    pub(crate) fn outside(&self, bird: &Bird, side: f32, near: f32, y: f32) -> Point {
        let rect = self.floor.rect;
        let off = (1.2 * bird.half + 0.3) * bird.size * near;
        let x = match side > 0.0 {
            true => rect.right + off,
            false => rect.left - off,
        };
        Point::new(x, y.clamp(rect.top, rect.bottom))
    }

    fn flight(
        &self,
        bird: &Bird,
        ends: [Goal; 2],
        near: [f32; 2],
        rests: [bool; 2],
        on: On,
    ) -> Flight {
        let [from, to] = ends.map(|end| end.at);
        let way = to - from;
        let is_perch = matches!(on, On::Perch(_)) || self.floor.is_paper();
        let sag = if is_perch { SWING } else { -DOWN };
        // The curve is the same in both directions: flat at the perch, and with a swing below it.
        let bend = |from: Point, way: Point| {
            [
                from + Point::new(0.12 * way.x, 0.35 * sag),
                from + Point::new(0.45 * way.x, 0.25 * way.y + sag),
            ]
        };
        let middle = match rests[0] {
            true => bend(from, way),
            false => {
                let [last, first] = bend(to, -way);
                [first, last]
            }
        };
        let fast = FAST[usize::from(bird.taste.grams > LARGE)];
        let long = (way.length() / fast).clamp(LONG[0], LONG[1]);
        let turns = ends[0].facing != ends[1].facing;
        Flight {
            way: [from, middle[0], middle[1], to],
            floor: (!is_perch).then_some(match rests {
                [false, _] => [to.y; 2],
                [_, false] => [from.y; 2],
                _ => [from.y, to.y],
            }),
            since: match rests[0] {
                true if turns => -(TURNS as i32 + 2),
                true => -4,
                false => -1,
            },
            long: (long * STEPS as f32) as u32,
            ends,
            near,
            rests,
            on,
        }
    }
}
