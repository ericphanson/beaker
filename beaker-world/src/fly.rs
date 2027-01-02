//! How birds come and go that have no photo in which they fly, such as visitors. They are in the air for less than a second, and
//! whoever draws them blurs them along their way: see [`Goes::Darts`].

use beaker_collage::geometry::{on_curve, Dice, Point};
use serde::{Deserialize, Serialize};

use crate::go::turning;
use crate::{side, Begun, Bird, Floor, Gesture, Goal, Goes, On, State, STEPS, TURNS};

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

/// What decides how a bird flies.
#[derive(Debug, Clone, Copy)]
pub struct Flyer {
    /// How many lengths one of its units has.
    pub size: f32,
    /// Half of its width, in units.
    pub half: f32,
    pub grams: f32,
}

/// A way through the air.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Flight {
    /// The control points of the curve on which it flies.
    pub way: [Point; 4],
    /// It begins and ends like this.
    pub ends: [Goal; 2],
    /// The side to which it flies. If it looks to the other side before or afterwards, it turns around in its place.
    pub facing: f32,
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
    /// Sample a flight at a fraction of its duration when the caller schedules
    /// takeoff and landing. Positions are in picture heights, with y down.
    pub fn between_perches(from: [f32; 2], to: [f32; 2], part: f32, bird: Flyer) -> [f32; 2] {
        let point = |[x, y]: [f32; 2]| Point::new(x, y);
        let mut state = State::new(point(from), 1.0);
        state.facing = side(point(to) - state.at, 1.0);
        let goal = Goal {
            at: point(to),
            facing: state.facing,
            turn: 0.0,
        };
        let flight = Floor::lawn(1.0).way_over(bird, &state, goal, 1.0, On::Perch(None));
        flight.show(
            part.clamp(0.0, 1.0) * flight.long as f32,
            bird.size,
            &mut state,
        );
        [state.at.x, state.at.y]
    }

    /// What a bird does when it has landed.
    pub const LANDS: Begun = Begun {
        gesture: Gesture::Lean(5.0),
        since: 0.0,
        long: 0.7,
        ease: [0.12, 0.5],
    };

    /// Moves a bird to where it is now.
    pub(crate) fn carry(&self, size: f32, state: &mut State) {
        self.show(self.since as f32, size, state);
    }

    /// Moves a bird to where it is so many steps after its leap. `size` is how many lengths one of its units has.
    pub fn show(&self, since: f32, size: f32, state: &mut State) {
        let [from, to] = self.ends;
        let after = since - self.long as f32;
        let rests = match self.rests {
            [true, _] if since <= 0.0 => {
                Some((0, since + TURNS as f32, [from.facing, self.facing]))
            }
            [_, true] if after >= 0.0 => Some((1, after, [self.facing, to.facing])),
            _ => None,
        };
        if let Some((end, moment, sides)) = rests {
            let goal = self.ends[end];
            (state.at, state.near, state.turn) = (goal.at, self.near[end], goal.turn);
            (state.facing, state.up) = match sides[0] == sides[1] {
                true => (goal.facing, 0.0),
                false => turning(moment.max(0.0), sides),
            };
            return;
        }
        let part = |since: f32| (since / self.long as f32).clamp(0.0, 1.0);
        let now = part(since);
        let at = |since: f32| on_curve(&self.way, self.share(part(since)));
        let place = at(since);
        let far = self.share(now);
        let mix = |[from, to]: [f32; 2]| from + (to - from) * far;
        state.near = mix(self.near);
        state.turn = mix([from.turn, to.turn]);
        (state.facing, state.on) = (self.facing, self.on);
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
            way: (place - at(since - 1.0)) * STEPS as f32,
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

    /// How many steps before the leap and after the landing it needs to turn around.
    pub fn turns(&self) -> [u32; 2] {
        let turns = |end: usize| self.rests[end] && self.ends[end].facing != self.facing;
        [0, 1].map(|end| if turns(end) { TURNS } else { 0 })
    }
}

impl Bird {
    pub(crate) fn flyer(&self) -> Flyer {
        Flyer {
            size: self.size,
            half: self.half,
            grams: self.taste.grams,
        }
    }
}

impl Floor {
    /// A way from the edge of the picture to a place, on which the bird flies to this side.
    pub(crate) fn way_in(
        &self,
        bird: Flyer,
        to: Goal,
        facing: f32,
        near: f32,
        on: On,
        mut dice: Dice,
    ) -> Flight {
        let high = match on {
            On::Perch(_) => dice.between(-0.26, 0.1),
            _ => -dice.between(0.15, 0.4),
        };
        let at = self.outside(bird, -facing, near, to.at.y + high);
        let from = Goal { at, facing, ..to };
        self.flight(bird, [from, to], facing, [near; 2], [false, true], on)
    }

    /// A way out of the picture for a bird in this state.
    pub fn way_out(&self, bird: Flyer, state: &State, mut dice: Dice) -> Flight {
        let from = Goal::of(state);
        let facing = self.nearer(from.at, side(Point::default(), from.facing));
        let y = from.at.y - dice.between(-0.05, 0.32);
        let to = Goal {
            at: self.outside(bird, facing, state.near, y),
            facing,
            turn: 0.0,
        };
        let near = [state.near; 2];
        self.flight(bird, [from, to], facing, near, [true, false], state.on)
    }

    /// The way back to this state for a bird that has left. It comes from behind, or from the other side if that is much nearer.
    pub fn way_back(&self, bird: Flyer, state: &State, dice: Dice) -> Flight {
        let to = Goal::of(state);
        let facing = -self.nearer(to.at, -side(Point::default(), to.facing));
        self.way_in(bird, to, facing, state.near, state.on, dice)
    }

    /// This side, or the other one if the edge of the picture is much nearer there.
    fn nearer(&self, from: Point, side: f32) -> f32 {
        let far = |side: f32| match side > 0.0 {
            true => self.rect.right - from.x,
            false => from.x - self.rect.left,
        };
        match far(side) > FARTHER * far(-side) {
            true => -side,
            false => side,
        }
    }

    /// A way from one place in the picture to another one.
    pub(crate) fn way_over(
        &self,
        bird: Flyer,
        state: &State,
        to: Goal,
        near: f32,
        on: On,
    ) -> Flight {
        let from = Goal::of(state);
        let facing = side(to.at - from.at, to.facing);
        let to = Goal { facing, ..to };
        let near = [state.near, near];
        self.flight(bird, [from, to], facing, near, [true; 2], on)
    }

    /// A point so far beside the picture that nothing of the bird can be seen there.
    pub(crate) fn outside(&self, bird: Flyer, side: f32, near: f32, y: f32) -> Point {
        let rect = self.rect;
        let off = (1.2 * bird.half + 0.3) * bird.size * near;
        let x = match side > 0.0 {
            true => rect.right + off,
            false => rect.left - off,
        };
        Point::new(x, y.clamp(rect.top, rect.bottom))
    }

    fn flight(
        &self,
        bird: Flyer,
        ends: [Goal; 2],
        facing: f32,
        near: [f32; 2],
        rests: [bool; 2],
        on: On,
    ) -> Flight {
        let [from, to] = ends.map(|end| end.at);
        let way = to - from;
        let is_perch = matches!(on, On::Perch(_)) || self.is_paper();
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
        let fast = FAST[usize::from(bird.grams > LARGE)];
        let long = (way.length() / fast).clamp(LONG[0], LONG[1]);
        let turns = ends[0].facing != facing;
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
            facing,
            near,
            rests,
            on,
        }
    }
}

#[test]
fn trips_between_perches_begin_and_end_on_the_wood() {
    let bird = Flyer {
        size: 44.,
        half: 0.3,
        grams: 50.,
    };
    for from in [[-80., 180.], [170., -20.]] {
        let to = [80., 100.];
        for (t, end) in [(0., from), (1., to)] {
            let at = Flight::between_perches(from, to, t, bird);
            assert!(
                (at[0] - end[0]).abs() < 0.01 && (at[1] - end[1]).abs() < 0.01,
                "{at:?} at {t}"
            );
        }
    }
}
