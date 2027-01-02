//! How a bird moves through a scene. All routes come back to their beginning after the time of the loop, and all are plain
//! functions of the time, so a frame doesn't depend on the ones before it.

use beaker_collage::geometry::{Dice, Point};
use beaker_collage::traits::{Flight, Gait};

use super::body::Stride;
use crate::manner::Wave;
use crate::pace::ahead;
use crate::rhythm::{Rhythm, Rows};
use crate::rig::Rig;
use crate::skin::{smooth, soft, Skin};
use crate::state::{Goes, State, USUAL};

const TAU: f32 = std::f32::consts::TAU;
/// How much faster the wings of a bird beat that stays in one place in the air.
const HOVERS: f32 = 1.3;
/// The rows of beats of birds that fly along are shorter than those of birds that leave the ground, and the glides are longer.
const ROW: f32 = 0.8;
const GLIDE: f32 = 2.8;
/// Swimmers rise and fall, and lean a little, this often in a second.
const FLOATS: [f32; 2] = [0.17, 0.12];

fn wave(turns: f32) -> f32 {
    libm::sinf(turns * TAU)
}

/// How many waves of about this length, in seconds, a loop has.
fn waves(long: f32, each: f32) -> f32 {
    (long / each).round().max(1.0)
}

#[derive(Debug, Clone)]
pub(crate) enum Route {
    Circle(Circle),
    Pass(Vec<Pass>),
    Hover(Hover),
    Approach(Approach),
    Float(Float),
    Swim(Swim),
    Paddle(Paddle),
    Ground(Ground),
    Sit(Sit),
    /// It stays as it is.
    Stays(State),
}

impl Route {
    /// The place of a bird that stays there, or the middle of the way of one that flies. `None` if it goes around.
    pub fn middle(&self) -> Option<Point> {
        match self {
            Self::Circle(circle) => Some(circle.center),
            Self::Pass(passes) => Some(passes.first()?.middle),
            Self::Hover(hover) => Some(hover.at),
            Self::Approach(approach) => Some(approach.middle()),
            Self::Float(float) => Some(float.at),
            Self::Sit(sit) => Some(sit.at),
            Self::Stays(state) => Some(state.at),
            Self::Swim(_) | Self::Paddle(_) | Self::Ground(_) => None,
        }
    }

    /// Where a bird begins, or the middle of its way if it always goes on.
    pub fn start(&self) -> Point {
        self.home().0
    }

    /// The same, and how much larger the bird is there.
    pub fn home(&self) -> (Point, f32) {
        match self {
            Self::Ground(ground) => (ground.from, ground.near),
            Self::Paddle(paddle) => (paddle.legs[0].from, paddle.legs[0].near[0]),
            Self::Swim(swim) => (swim.center, swim.near[1]),
            Self::Float(float) => (float.at, float.near),
            Self::Sit(sit) => (sit.at, sit.near),
            Self::Stays(state) => (state.at, state.near),
            _ => (self.middle().unwrap_or_default(), 1.0),
        }
    }

    /// Fits a way in the air or that of a pod into a loop that is `times` as long and takes `long` then. The others are made
    /// again, because they depend on what the bird does in this time.
    pub fn stretch(&mut self, times: f32, long: f32) {
        match self {
            Self::Circle(circle) => circle.laps = Circle::laps(long).copysign(circle.laps),
            Self::Pass(passes) => {
                let count = passes.len();
                for pass in passes {
                    let whole = pass.across + 2.0 * pass.outside;
                    pass.starts *= times;
                    pass.speed = pass.speed.max(Pass::slowest(whole, long, count));
                }
            }
            Self::Approach(approach) => {
                approach.starts *= times;
                approach.takes = Approach::takes(long);
            }
            // It doesn't get faster.
            Self::Swim(swim) => swim.wide *= times.min(1.0),
            _ => {}
        }
    }

    /// Moves the whole way of a bird that flies, so that its middle is there.
    pub fn go_to(&mut self, to: Point) {
        match self {
            Self::Circle(circle) => circle.center = to,
            Self::Pass(passes) => passes.iter_mut().for_each(|pass| pass.middle = to),
            Self::Hover(hover) => hover.at = to,
            Self::Approach(approach) => {
                let by = to - approach.middle();
                approach.from += by;
                approach.to += by;
            }
            _ => {}
        }
    }

    /// How a bird rises and falls on the water, and how it leans there, in a loop that takes `long`. `None` if it isn't there.
    pub fn floats(&self, long: f32) -> Option<[Wave; 2]> {
        let (Self::Float(Float { sway, .. })
        | Self::Swim(Swim { sway, .. })
        | Self::Paddle(Paddle { sway, .. })) = self
        else {
            return None;
        };
        let wave = |rate: f32, begins: f32| Wave {
            rate: (rate * long).round() / long,
            begins,
        };
        Some([wave(FLOATS[0], sway[2]), wave(FLOATS[1], sway[1])])
    }

    /// How much larger a bird that stays in its place is there. For the others, this is about 1.
    pub fn near(&self) -> f32 {
        match self {
            Self::Sit(sit) => sit.near,
            _ => 1.0,
        }
    }
}

/// Around a point in the air, on a circle that is seen from a little below.
#[derive(Debug, Clone)]
pub(crate) struct Circle {
    pub center: Point,
    pub wide: f32,
    /// The height of the circle divided by its width.
    pub flat: f32,
    /// Times around in one loop, negative for the other direction.
    pub laps: f32,
    pub phase: f32,
    /// How much it goes up and down.
    pub rise: f32,
    /// Where in their own slow waves the speed, the radius and the height begin.
    pub sway: [f32; 3],
    /// Its size in the middle, compared with the usual one, and how much larger it is in front.
    pub near: f32,
    pub deep: f32,
}

/// How much the radius of a [`Circle`] changes.
pub(crate) const SWAY: f32 = 0.07;

impl Circle {
    /// How many times a bird goes around in a loop that takes `long`.
    pub fn laps(long: f32) -> f32 {
        waves(long, 18.0)
    }

    fn at(&self, part: f32) -> (Point, f32) {
        let turns = self.laps * part + self.phase + 0.035 * wave(part + self.sway[0]);
        let radius = self.wide * (1.0 + SWAY * wave(part + self.sway[1]));
        let (x, near) = (wave(turns + 0.25), wave(turns));
        // What is nearer is higher in the air above us.
        let up = self.flat * radius * near + self.rise * wave(2.0 * part + self.sway[2]);
        (self.center + Point::new(radius * x, -up), near)
    }

    fn state(&self, part: f32) -> State {
        let (at, near) = self.at(part);
        let step = 0.002;
        let velocity = (self.at(part + step).0 - self.at(part - step).0) / (2.0 * step);
        let fastest = self.wide * self.laps.abs() * TAU;
        let near = self.near * (1.0 + self.deep * near);
        /// It turns around while it goes to a side more slowly than this fraction of its speed.
        const TURNING: f32 = 0.30;
        heading(State::new(at, near), velocity, fastest, TURNING)
    }
}

/// Turns a bird that is seen from the side to where it flies.
fn heading(state: State, velocity: Point, fastest: f32, turning: f32) -> State {
    let side = velocity.x / fastest.max(1e-6) / turning;
    let forward = velocity.x.abs().max(0.5 * fastest);
    let climb = libm::atan2f(-velocity.y, forward).to_degrees();
    State {
        facing: side.signum() * smooth(side.abs()),
        goes: flies(Some(climb), 0.0),
        ..state
    }
}

/// It holds its wings as in its photo.
fn flies(climb: Option<f32>, roll: f32) -> Goes {
    Goes::Flies {
        beats: 0.0,
        power: 0.0,
        climb,
        roll,
    }
}

/// From one side of the canvas to the other. Until it comes again, the bird is outside.
#[derive(Debug, Clone)]
pub(crate) struct Pass {
    pub goes_right: bool,
    /// The width of the canvas, and how far outside of it the bird begins.
    pub across: f32,
    pub outside: f32,
    /// Where it is after half of the time.
    pub middle: Point,
    /// How much higher or lower it ends.
    pub slope: f32,
    pub rise: f32,
    pub waves: f32,
    pub phase: f32,
    /// When it begins, in seconds, and how far it goes in a second.
    pub starts: f32,
    pub speed: f32,
    pub near: f32,
}

impl Pass {
    /// How fast a bird is at least that goes this far so many times in a loop, in lengths per second.
    pub fn slowest(whole: f32, long: f32, count: usize) -> f32 {
        1.04 * whole / (long / count as f32)
    }

    /// How far the middle is from the edge at which it comes.
    fn halfway(&self) -> f32 {
        if self.goes_right {
            self.middle.x
        } else {
            self.across - self.middle.x
        }
    }

    fn at(&self, gone: f32, part: f32) -> Point {
        let far = self.speed * gone - self.outside;
        let x = if self.goes_right {
            far
        } else {
            self.across - far
        };
        let y = self.middle.y
            + self.slope * (far / self.across - self.halfway() / self.across)
            + self.rise * wave(self.waves * part + self.phase);
        Point::new(x, y)
    }

    fn state(&self, time: f32, seconds: f32) -> Option<State> {
        // If the middle is farther away, it comes earlier.
        let starts = self.starts - (self.halfway() - self.across / 2.0) / self.speed;
        let gone = (time - starts).rem_euclid(seconds);
        if self.speed * gone > self.across + 2.0 * self.outside {
            return None;
        }
        let at = |by: f32| self.at(gone + by, (time + by) / seconds);
        let velocity = (at(0.02) - at(-0.02)) / 0.04;
        let state = State::new(at(0.0), self.near);
        Some(heading(state, velocity, self.speed, 1.0))
    }
}

/// In one place in the air, a little to all sides.
#[derive(Debug, Clone)]
pub(crate) struct Hover {
    pub at: Point,
    pub sway: [f32; 2],
    pub goes_right: bool,
}

impl Hover {
    fn state(&self, part: f32, seconds: f32, size: f32) -> State {
        let [a, b] = self.sway;
        let [slow, usual, quick] = [16.0, 9.0, 6.0].map(|each| waves(seconds, each) * part);
        let off = Point::new(
            0.50 * wave(slow + a) + 0.10 * wave(quick + b),
            0.25 * wave(usual + b),
        );
        State {
            facing: side(self.goes_right),
            goes: flies(None, 0.0),
            ..State::new(self.at + off * size, 1.0)
        }
    }
}

/// Toward the viewer from far away, until it leaves the canvas above us, or the other way around for a bird that is seen from
/// behind.
#[derive(Debug, Clone)]
pub(crate) struct Approach {
    /// Where it is when it is far away, and where it is when it is at the distance at which it has its usual size.
    pub from: Point,
    pub to: Point,
    /// How far away it is at first, and at last, if 1 is the distance of the usual size.
    pub distance: [f32; 2],
    pub starts: f32,
    /// How long it takes, in seconds.
    pub takes: f32,
    pub leaves: bool,
    /// How far it sways to the sides when it has its usual size, besides what its way adds.
    pub wide: f32,
    pub sway: f32,
}

impl Approach {
    /// How many seconds of a loop it takes.
    pub fn takes(long: f32) -> f32 {
        0.92 * long.min(16.0)
    }

    /// Where it is after half of the time.
    fn middle(&self) -> Point {
        let [far, close] = self.distance;
        self.from + (self.to - self.from) * (2.0 / (far + close))
    }

    fn state(&self, time: f32, seconds: f32) -> Option<State> {
        let gone = (time - self.starts).rem_euclid(seconds) / self.takes;
        if gone >= 1.0 {
            return None;
        }
        let part = if self.leaves { 1.0 - gone } else { gone };
        let [far, close] = self.distance;
        let near = 1.0 / (far + (close - far) * part);
        let sway = 0.05 * (self.to.x - self.from.x) + self.wide * near;
        let aside = sway * wave(2.0 * gone + self.sway);
        let at = self.from + (self.to - self.from) * near + Point::new(aside, 0.0);
        let roll = 3.0 * wave(2.0 * gone + self.sway + 0.25);
        Some(State {
            goes: flies(None, roll),
            ..State::new(at, near)
        })
    }
}

/// In one place on the water, where the bird drifts a little.
#[derive(Debug, Clone)]
pub(crate) struct Float {
    /// The height is that of the water line.
    pub at: Point,
    pub goes_right: bool,
    pub sway: [f32; 3],
    pub near: f32,
}

impl Float {
    fn state(&self, part: f32, seconds: f32, size: f32) -> State {
        let [slow, usual] = [19.0, 11.0].map(|each| waves(seconds, each) * part);
        let aside = 0.22 * wave(slow + self.sway[0]) + 0.05 * wave(usual + self.sway[1]);
        let at = self.at + Point::new(aside * size * self.near, 0.0);
        State {
            facing: side(self.goes_right),
            ..State::new(at, self.near)
        }
    }
}

/// To one side of the water and back, together with the others of a pod. All keep their places in it, so they never swim into
/// each other. The way back is a little farther away or nearer than the way there.
#[derive(Debug, Clone)]
pub(crate) struct Swim {
    /// The middle of its way.
    pub center: Point,
    /// How far it goes to each side, and up and down in the picture.
    pub wide: f32,
    pub deep: f32,
    /// How large it is on the farther and on the nearer way.
    pub near: [f32; 2],
    pub phase: f32,
    pub sway: [f32; 3],
}

impl Swim {
    /// How sudden the turns are. A bird is narrow for a third of a second then.
    const SHARP: f32 = 0.97;

    /// Where it is, and how fast it goes to the right, at most 1.
    fn along(turns: f32) -> (f32, f32) {
        let (sin, cos) = (wave(turns), wave(turns + 0.25));
        let steep = (1.0 - (Self::SHARP * sin).powi(2)).sqrt();
        let whole = libm::asinf(Self::SHARP);
        (libm::asinf(Self::SHARP * sin) / whole, cos / steep)
    }

    fn state(&self, part: f32, seconds: f32) -> State {
        // It falls back a little and catches up.
        let own = 0.010 * wave(part + self.sway[0]) + 0.004 * wave(3.0 * part + self.sway[1]);
        let turns = part + self.phase + own;
        let (x, speed) = Self::along(turns);
        let front = wave(turns + 0.25);
        let [far, close] = self.near;
        let near = far + (close - far) * (0.5 + 0.5 * front);
        let at = self.center + Point::new(self.wide * x, self.deep * front);
        /// It turns around while it is slower than this part of its speed.
        const TURNING: f32 = 0.30;
        let fastest = TAU * self.wide * Self::SHARP / libm::asinf(Self::SHARP) / seconds;
        State {
            facing: speed.signum() * smooth(speed.abs() / TURNING),
            goes: Goes::Swims {
                strokes: 0.0,
                pace: 0.0,
                speed: speed * fastest,
            },
            ..State::new(at, near)
        }
    }
}

/// Where a bird stops on its way through the picture, and for how long it rests there, in seconds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Stop {
    pub at: f32,
    pub rests: f32,
}

/// What decides how far a bird goes that goes its own way.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tour {
    /// How far it can go to the left, which is negative, and to the right.
    pub room: [f32; 2],
    /// How far it comes in a second, in the same unit.
    pub speed: f32,
    /// How much longer it takes to begin and to stop, and to turn around, in seconds.
    pub begins: f32,
    pub around: f32,
    /// Which part of the time it is on its way.
    pub part: f32,
    /// It only stops at whole numbers.
    pub is_whole: bool,
}

impl Tour {
    /// For how long it goes without a rest, in seconds.
    const WITHOUT: [f32; 2] = [2.2, 7.0];
    /// The shortest rest. Some are many times as long. In a loop with little time, it is shorter, but at least so long that a bird
    /// that reacts to something can [come back](beaker_world::Meet) during each of them.
    const SHORTEST: f32 = 0.4;
    const LEAST: f32 = 0.1;

    /// The stops of a loop. With the last one, it is back at 0, where it began. Empty if it can't go anywhere.
    pub fn stops(&self, seconds: f32, dice: &mut Dice) -> Vec<Stop> {
        let most = self.part * seconds * self.speed;
        let [left, right] = self.room;
        // First to the side where there is more room, and sometimes beyond its place on the way back.
        let [first, second] = if right > -left {
            [right, left]
        } else {
            [left, right]
        };
        let mut ends = Vec::new();
        let mut whole = 0.0;
        let mut at = 0.0;
        while ends.len() < 6 && (ends.is_empty() || whole + f32::abs(at) < 0.7 * most) {
            let is_first = ends.len() % 2 == 0;
            let end = match is_first {
                true => first * dice.between(0.6, 1.0),
                false => second * dice.between(0.0, 1.0),
            };
            whole += f32::abs(end - at);
            at = end;
            ends.push(end);
        }
        ends.push(0.0);
        whole += f32::abs(at);
        let less = (most / whole.max(1e-6)).min(1.0);
        let mut places = Vec::new();
        let mut at = 0.0;
        for end in ends {
            let end = less * end;
            let takes = f32::abs(end - at) / self.speed;
            let count = (takes / dice.between(Self::WITHOUT[0], Self::WITHOUT[1])).ceil();
            for k in 1..=count as usize {
                let part = match k as f32 == count {
                    true => 1.0,
                    false => (k as f32 + dice.between(-0.3, 0.3)) / count,
                };
                let place = at + part * (end - at);
                places.push(if self.is_whole { place.round() } else { place });
            }
            at = end;
        }
        places.dedup();
        if places.len() < 2 {
            return Vec::new();
        }
        let before = |k: usize| places[(k + places.len() - 1) % places.len()];
        let way = |k: usize| places[k] - before(k);
        let takes = (0..places.len()).map(|k| {
            let turns = way(k) * way((k + places.len() - 1) % places.len()) < 0.0;
            way(k).abs() / self.speed + self.begins + if turns { self.around } else { 0.0 }
        });
        let left = seconds - takes.sum::<f32>();
        let shortest = Self::SHORTEST.min(0.5 * left / places.len() as f32);
        if shortest < Self::LEAST {
            // The pauses are too short. A shorter way has fewer of them.
            let less = Self {
                part: 0.8 * self.part,
                ..*self
            };
            return less.stops(seconds, dice);
        }
        let weights = Vec::from_iter(places.iter().map(|_| -libm::logf(1.0 - dice.roll())));
        let each = (left - shortest * places.len() as f32) / weights.iter().sum::<f32>().max(1e-3);
        let stop = |(at, weight): (&f32, &f32)| Stop {
            at: *at,
            rests: shortest + weight * each,
        };
        places.iter().zip(&weights).map(stop).collect()
    }
}

/// Where a swimmer goes without a rest.
#[derive(Debug, Clone, Copy)]
struct Leg {
    /// When it sets off, in seconds since the first one, and how long it is on its way.
    starts: f32,
    takes: f32,
    from: Point,
    to: Point,
    /// How large it is at both ends.
    near: [f32; 2],
    /// It turns around first.
    turns: bool,
}

/// On its own way over the water: a bird paddles somewhere, glides until it is slow, and rests for a while before it goes on.
#[derive(Debug, Clone)]
pub(crate) struct Paddle {
    begins: f32,
    legs: Vec<Leg>,
    sway: [f32; 3],
}

impl Paddle {
    /// How long it takes to turn around.
    const AROUND: f32 = 0.9;
    /// The parts of the time of a leg after which it is fast, and after which it glides.
    const FAST: f32 = 0.14;
    const GLIDES: f32 = 0.58;
    /// How far it comes with its highest speed in the same time, if it comes as far as 1 in a leg.
    const WHOLE: f32 = Self::FAST / 2.0 + (Self::GLIDES - Self::FAST) + (1.0 - Self::GLIDES) / 3.0;
    /// How often it paddles in a second.
    const STROKES: f32 = 0.9;

    /// `from` is where it begins, and `line` gives the height of the water line and the size of the bird at the end of a way that
    /// is so long. `fastest` is in sizes per second.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        from: Point,
        near: f32,
        room: [f32; 2],
        fastest: f32,
        part: f32,
        size: f32,
        seconds: f32,
        dice: &mut Dice,
        mut line: impl FnMut(f32, &mut Dice) -> (f32, f32),
    ) -> Self {
        let speed = fastest * size * near * Self::WHOLE;
        let tour = Tour {
            room,
            speed,
            begins: 0.0,
            around: 0.5 * Self::AROUND,
            part,
            is_whole: false,
        };
        let stops = tour.stops(seconds, dice);
        let mut legs: Vec<Leg> = Vec::new();
        let (mut at, mut size) = (from, near);
        let mut starts = 0.0;
        let last = stops.len().saturating_sub(2);
        let mut before = stops.get(last).map_or(0.0, |stop| -stop.at);
        for (k, stop) in stops.iter().enumerate() {
            let x = from.x + stop.at;
            let (to, near) = match k + 1 == stops.len() {
                true => (from, near),
                false => {
                    let (y, near) = line(x - at.x, dice);
                    (Point::new(x, y), near)
                }
            };
            let way = to.x - at.x;
            let turns = way * before < 0.0;
            let takes = way.abs() / speed;
            legs.push(Leg {
                starts,
                takes,
                from: at,
                to,
                near: [size, near],
                turns,
            });
            starts += takes + stop.rests + if turns { tour.around } else { 0.0 };
            (at, size, before) = (to, near, way);
        }
        if legs.is_empty() {
            legs.push(Leg {
                starts,
                takes: 1.0,
                from,
                to: from,
                near: [near; 2],
                turns: false,
            });
        }
        Self {
            begins: dice.roll() * seconds,
            legs,
            sway: [dice.roll(), dice.roll(), dice.roll()],
        }
    }

    /// When it is on its way, and for how long.
    pub fn busy(&self, seconds: f32) -> Vec<[f32; 2]> {
        let busy = |leg: &Leg| [(self.begins + leg.starts).rem_euclid(seconds), leg.takes];
        self.legs.iter().map(busy).collect()
    }

    /// How much of its way it has covered after this part of the time, and how fast it is compared with its highest speed.
    fn along(part: f32) -> (f32, f32) {
        let (gone, speed) = if part < Self::FAST {
            (part * part / (2.0 * Self::FAST), part / Self::FAST)
        } else if part < Self::GLIDES {
            (part - Self::FAST / 2.0, 1.0)
        } else {
            let long = 1.0 - Self::GLIDES;
            let left = ((1.0 - part) / long).max(0.0);
            (Self::WHOLE - long / 3.0 * left.powi(3), left * left)
        };
        (gone / Self::WHOLE, speed)
    }

    fn state(&self, time: f32, seconds: f32, size: f32) -> State {
        let part = time / seconds;
        let time = ahead(self.begins, time, seconds);
        let now = self.legs.iter().rposition(|leg| leg.starts <= time);
        let leg = &self.legs[now.unwrap_or(0)];
        let gone = time - leg.starts;
        let late = if leg.turns { 0.5 * Self::AROUND } else { 0.0 };
        let (along, speed) = Self::along(((gone - late) / leg.takes).clamp(0.0, 1.0));
        let near = leg.near[0] + along * (leg.near[1] - leg.near[0]);
        // It is never quite still.
        let slow = waves(seconds, 13.0) * part;
        let aside = 0.05 * wave(slow + self.sway[0]) * size * near;
        let way = leg.to - leg.from;
        let turns = leg.turns && gone < Self::AROUND;
        let goes_right = leg.to.x >= leg.from.x;
        State {
            facing: match turns {
                true => around(!goes_right, gone / Self::AROUND),
                false => side(goes_right),
            },
            goes: Goes::Swims {
                strokes: ((Self::STROKES * seconds).round() * part + self.sway[2]).fract(),
                pace: speed,
                speed: speed * way.x / (Self::WHOLE * leg.takes.max(1e-3)),
            },
            ..State::new(leg.from + way * along + Point::new(aside, 0.0), near)
        }
    }
}

/// What a bird on the ground does for a while.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Doing {
    /// It walks so many steps.
    Go(f32),
    Stand,
    TurnAround,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Stretch {
    pub until: f32,
    pub doing: Doing,
    pub goes_right: bool,
    /// Where it begins, in steps from `Ground::from` to the right.
    pub at: f32,
}

/// To and fro on the ground or in shallow water. Most of the time, it stands there.
#[derive(Debug, Clone)]
pub(crate) struct Ground {
    pub from: Point,
    /// How long a step is.
    pub step: f32,
    pub near: f32,
    /// When the first stretch begins. They fill the whole loop.
    pub begins: f32,
    pub stretches: Vec<Stretch>,
}

/// Steps, or hops, in a second.
pub fn rate(gait: Gait, can_walk: bool, wades: bool) -> f32 {
    match (gait, can_walk) {
        _ if wades => 0.6,
        (Gait::Runs, true) => 2.2,
        (_, true) => 1.05,
        (Gait::Hops | Gait::Climbs, false) => 2.6,
        (Gait::Runs, false) => 4.5,
        (_, false) => 2.4,
    }
}

/// How much of a way has been covered, if it begins and ends slowly.
fn covered(part: f32, ramp: f32) -> f32 {
    let begun = |part: f32| part * part / (2.0 * ramp * (1.0 - ramp));
    if part < ramp {
        begun(part)
    } else if part > 1.0 - ramp {
        1.0 - begun(1.0 - part)
    } else {
        (part - ramp / 2.0) / (1.0 - ramp)
    }
}

impl Ground {
    /// How long a bird needs to turn around, and to begin and to stop walking.
    const AROUND: f32 = 0.5;
    const RAMP: f32 = 0.35;

    /// A plan for a loop: at each of the moments `goes`, the bird goes somewhere else, and with the last one, it comes back. It
    /// goes as far as `room`, which is negative to the left.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        from: Point,
        near: f32,
        gait: Gait,
        wades: bool,
        goes: &[f32],
        room: f32,
        size: f32,
        skin: &Skin,
        seconds: f32,
        dice: &mut Dice,
    ) -> Self {
        let hops = matches!(gait, Gait::Hops | Gait::Climbs);
        let can_walk = !hops && skin.stride() > 0.0;
        let rate = rate(gait, can_walk, wades);
        let step = Stride::usual(gait, skin) * size * near;
        let goes = Vec::from_iter(goes.iter().copied());
        let next = |k: usize| match goes.len() {
            1 => seconds,
            count => ahead(goes[k], goes[(k + 1) % count], seconds),
        };
        let shortest = (0..goes.len()).map(next).fold(f32::MAX, f32::min);
        let time = shortest - Self::AROUND - 2.0 * Self::RAMP - 0.5;
        let usual = match gait {
            _ if wades => 2.0,
            Gait::Runs => 7.0,
            Gait::Hops | Gait::Climbs => 4.0,
            _ if can_walk => 4.0,
            _ => 7.0,
        };
        let most = (time * rate)
            .min(room.abs() / step.max(1e-6))
            .min(usual)
            .floor();
        let side = room.signum();
        // Where it is after each of them, in steps. They are whole, so that both feet are on the ground.
        let mut places = Vec::new();
        let mut last = 0.0_f32;
        for k in 0..goes.len() {
            let others = (0..=most.max(0.0) as usize).map(|place| place as f32);
            let others =
                others.filter(|place| *place != last && (k + 2 < goes.len() || *place != 0.0));
            let others = Vec::from_iter(others);
            last = match k + 1 == goes.len() || others.is_empty() {
                true => 0.0,
                // Rather far than near.
                false => others[dice.below(others.len()).max(dice.below(others.len()))],
            };
            places.push(last);
        }
        let places = Vec::from_iter(places.iter().map(|place| side * place));
        let goes_right = Self::first_side(&places).unwrap_or(side > 0.0);
        let places = (places.iter().enumerate()).map(|(k, place)| (*place, next(k)));
        Self {
            from,
            step,
            near,
            begins: goes.first().copied().unwrap_or_default(),
            stretches: Self::stretches(places, goes_right, rate, seconds),
        }
    }

    /// Goes far, to both sides of `from`, and rests now and then. `part` is the part of the time in which it goes.
    #[allow(clippy::too_many_arguments)]
    pub fn wander(
        from: Point,
        near: f32,
        gait: Gait,
        wades: bool,
        room: [f32; 2],
        part: f32,
        size: f32,
        skin: &Skin,
        seconds: f32,
        dice: &mut Dice,
    ) -> Self {
        /// Nobody waits for a bird that wades to one place and back, but this one wants to get somewhere.
        const WADES: f32 = 1.4;
        let hops = matches!(gait, Gait::Hops | Gait::Climbs);
        let can_walk = !hops && skin.stride() > 0.0;
        let faster = if wades { WADES } else { 1.0 };
        let rate = faster * rate(gait, can_walk, wades) * dice.between(0.9, 1.15);
        let step = Stride::usual(gait, skin) * size * near;
        let tour = Tour {
            room: room.map(|room| (room / step.max(1e-6)).trunc()),
            speed: rate,
            begins: Self::RAMP,
            around: Self::AROUND,
            part,
            is_whole: true,
        };
        let stops = tour.stops(seconds, dice);
        let places = Vec::from_iter(stops.iter().map(|stop| stop.at));
        let goes_right = Self::first_side(&places).unwrap_or(room[1] > -room[0]);
        // Each time from when it sets off until it sets off again.
        let (mut at, mut right) = (0.0, goes_right);
        let places = Vec::from_iter(stops.iter().map(|stop| {
            let way = stop.at - at;
            let turns = way != 0.0 && (way > 0.0) != right;
            (at, right) = (stop.at, right != turns);
            let around = if turns { Self::AROUND } else { 0.0 };
            (stop.at, way.abs() / rate + Self::RAMP + around + stop.rests)
        }));
        let mut stretches = Self::stretches(places.into_iter(), goes_right, rate, seconds);
        if stops.is_empty() && part > 0.0 {
            // Without any room, it looks to the other side for a while.
            let back = dice.between(0.3, 0.7) * seconds;
            let turn = |from: f32, until: f32, goes_right| {
                let stretch = |until, doing, goes_right| Stretch {
                    until,
                    doing,
                    goes_right,
                    at: 0.0,
                };
                [
                    stretch(from + Self::AROUND, Doing::TurnAround, goes_right),
                    stretch(until, Doing::Stand, !goes_right),
                ]
            };
            stretches = [
                turn(0.0, back, goes_right),
                turn(back, seconds, !goes_right),
            ]
            .concat();
        }
        Self {
            from,
            step,
            near,
            begins: dice.roll() * seconds,
            stretches,
        }
    }

    /// Whether a bird that goes to these places looks to the right at first. That is where it goes last, because the end of the loop
    /// is also its beginning. `None` if it doesn't go anywhere.
    fn first_side(places: &[f32]) -> Option<bool> {
        let from = [0.0].into_iter().chain(places.iter().copied());
        let ways = places.iter().zip(from).map(|(to, from)| to - from);
        ways.filter(|way| *way != 0.0).last().map(|way| way > 0.0)
    }

    /// What a bird does that goes to these places, in steps to the right of its own, and sets off again after so many seconds.
    fn stretches(
        places: impl Iterator<Item = (f32, f32)>,
        mut goes_right: bool,
        rate: f32,
        seconds: f32,
    ) -> Vec<Stretch> {
        let mut stretches = Vec::new();
        let mut at = 0.0_f32;
        let mut until = 0.0;
        for (to, next) in places {
            let begin = until;
            let way = to - at;
            let mut add = |takes: f32, doing, goes_right, at| {
                until += takes;
                stretches.push(Stretch {
                    until,
                    doing,
                    goes_right,
                    at,
                });
            };
            if way != 0.0 && (way > 0.0) != goes_right {
                add(Self::AROUND, Doing::TurnAround, goes_right, at);
                goes_right = way > 0.0;
            }
            if way != 0.0 {
                let takes = way.abs() / rate + Self::RAMP;
                add(takes, Doing::Go(way.abs()), goes_right, at);
            }
            at = to;
            until = begin + next;
            stretches.push(Stretch {
                until,
                doing: Doing::Stand,
                goes_right,
                at,
            });
        }
        if stretches.is_empty() {
            stretches.push(Stretch {
                until: seconds,
                doing: Doing::Stand,
                goes_right,
                at,
            });
        }
        stretches
    }

    /// When it doesn't stand, and for how long.
    pub fn busy(&self, seconds: f32) -> Vec<[f32; 2]> {
        let mut begin = 0.0;
        let mut busy = Vec::new();
        for stretch in &self.stretches {
            if stretch.doing != Doing::Stand {
                busy.push([
                    (self.begins + begin).rem_euclid(seconds),
                    stretch.until - begin,
                ]);
            }
            begin = stretch.until;
        }
        busy
    }

    fn state(&self, time: f32, seconds: f32) -> State {
        let time = ahead(self.begins, time, seconds);
        let now = self
            .stretches
            .iter()
            .position(|stretch| time < stretch.until);
        let now = now.unwrap_or(self.stretches.len() - 1);
        let begin = if now == 0 {
            0.0
        } else {
            self.stretches[now - 1].until
        };
        let now = self.stretches[now];
        let takes = (now.until - begin).max(1e-3);
        let part = ((time - begin) / takes).clamp(0.0, 1.0);
        let (steps, pace) = match now.doing {
            Doing::Go(steps) => {
                let pace = part.min(1.0 - part) * takes / Self::RAMP;
                (steps * covered(part, Self::RAMP / takes), pace.min(1.0))
            }
            _ => (0.0, 0.0),
        };
        let mut state = State::new(self.from, self.near);
        state.facing = side(now.goes_right);
        state.at.x += (now.at + state.facing * steps) * self.step;
        state.goes = Goes::Walks {
            steps,
            pace,
            stride: USUAL,
        };
        if now.doing == Doing::TurnAround {
            (state.facing, state.up) = (around(now.goes_right, part), hop(part));
        }
        state
    }
}

/// The side to which a bird looks.
pub(crate) fn side(goes_right: bool) -> f32 {
    if goes_right {
        1.0
    } else {
        -1.0
    }
}

/// The side to which a bird looks when it has turned around for this part of the time.
fn around(goes_right: bool, part: f32) -> f32 {
    side(goes_right) * libm::cosf(soft(part) * std::f32::consts::PI)
}

/// How high it is in the small hop with which a bird turns around on the ground, in units.
fn hop(part: f32) -> f32 {
    0.06 * 4.0 * part * (1.0 - part)
}

/// On a wire.
#[derive(Debug, Clone)]
pub(crate) struct Sit {
    pub at: Point,
    pub goes_right: bool,
    /// When it turns around. There is an even number of times.
    pub turns: Vec<f32>,
    pub near: f32,
}

impl Sit {
    /// How long it takes to turn around.
    pub const TAKES: f32 = 0.5;

    fn state(&self, time: f32) -> State {
        let over = |start: &&f32| time > **start + Self::TAKES;
        let is_right = self.goes_right != (self.turns.iter().filter(over).count() % 2 == 1);
        let mut state = State::new(self.at, self.near);
        state.facing = side(is_right);
        let parts = self.turns.iter().map(|start| (time - start) / Self::TAKES);
        for part in parts.filter(|part| (0.0..=1.0).contains(part)) {
            (state.facing, state.up) = (around(is_right, part), hop(part));
        }
        state
    }
}

impl Route {
    /// Where a bird of this `size` is, and how it gets around. `None` while it is outside of the canvas.
    pub fn state(&self, time: f32, seconds: f32, size: f32) -> Option<State> {
        let time = time.rem_euclid(seconds);
        let part = time / seconds;
        Some(match self {
            Self::Circle(circle) => circle.state(part),
            Self::Pass(all) => return all.iter().find_map(|pass| pass.state(time, seconds)),
            Self::Hover(hover) => hover.state(part, seconds, size),
            Self::Approach(approach) => return approach.state(time, seconds),
            Self::Float(float) => float.state(part, seconds, size),
            Self::Swim(swim) => swim.state(part, seconds),
            Self::Paddle(paddle) => paddle.state(time, seconds, size),
            Self::Ground(ground) => ground.state(time, seconds),
            Self::Sit(sit) => sit.state(time),
            Self::Stays(state) => state.clone(),
        })
    }
}

/// How the wings beat on a route.
#[derive(Debug, Clone)]
pub(crate) struct Flap {
    rows: Rows,
    /// How far a small bird rises while it beats its wings and falls while it doesn't, in units.
    dip: f32,
}

impl Flap {
    /// `often` is how often the bird does something, compared with the usual.
    pub fn new(
        flight: Option<Flight>,
        rig: &Rig,
        often: f32,
        seconds: f32,
        dice: &mut Dice,
    ) -> Self {
        let usual = Rhythm::of(rig);
        let (beats, row, glide) = match flight {
            Some(Flight::Soars) => (1.0, 0.7, 2.2),
            Some(Flight::Hovers) => (HOVERS, 1.0, 0.0),
            // In truth, they never pause, but that looks restless.
            Some(Flight::Flaps) => (1.0, 1.6, 0.6),
            Some(Flight::Glides | Flight::Bounds | Flight::Never) | None => (1.0, 1.0, 1.0),
        };
        // Wings that beat all the time look restless, also in a lively picture.
        let glide = glide * (GLIDE / often.max(0.5)).max(1.0);
        let usual = Rhythm {
            beats: beats * usual.beats,
            row: (ROW * row * usual.row).round().max(1.0),
            glide: glide * usual.glide,
        };
        Self {
            rows: Rows::new(usual, seconds, dice),
            dip: if flight == Some(Flight::Bounds) {
                0.09
            } else {
                0.0
            },
        }
    }

    /// How many beats have passed in this row, how much of a beat the wings make, and how far the bird is above its route, in units.
    pub fn at(&self, time: f32) -> (f32, f32, f32) {
        let (beats, power, part) = self.rows.at(time);
        (beats, power, -self.dip * libm::cosf(TAU * part))
    }
}
