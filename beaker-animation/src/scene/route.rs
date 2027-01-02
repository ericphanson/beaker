//! How a bird moves through a scene. All routes come back to their beginning after the time of the loop, and all are plain
//! functions of the time, so a frame doesn't depend on the ones before it.

use beaker_collage::geometry::{wrap, Dice, Point};
use beaker_collage::traits::{Flight, Gait};

use super::habit::View;
use crate::pace::ahead;
use crate::rhythm::{Rhythm, Rows};
use crate::rig::Rig;
use crate::skin::{smooth, soft, Pose, Skin};

const TAU: f32 = std::f32::consts::TAU;
/// How much faster the wings of a bird beat that stays in one place in the air.
const HOVERS: f32 = 1.3;
/// The rows of beats of birds that fly along are shorter than those of birds that leave the ground, and the glides are longer.
const ROW: f32 = 0.8;
const GLIDE: f32 = 2.8;
/// Swimmers rise and fall, and lean a little, this often in a second, by so many units and degrees.
const BOBS: f32 = 0.17;
const BOB: f32 = 0.012;
const LEANS: f32 = 0.12;
const LEAN: f32 = 0.7;
/// A bird that turns around looks like a paper figure that is turned over. It never gets narrower than this part of its width.
const NARROW: f32 = 0.55;

/// Nearly the same value if it is small, and never beyond the limit. A bird that reaches it doesn't stop suddenly.
fn within(value: f32, limit: f32) -> f32 {
    limit * libm::tanhf(value / limit)
}

fn wave(turns: f32) -> f32 {
    libm::sinf(turns * TAU)
}

/// How many waves of about this length, in seconds, a loop has.
fn waves(long: f32, each: f32) -> f32 {
    (long / each).round().max(1.0)
}

/// Where a bird is at a moment, and how it is turned.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Spot {
    /// The place of its feet, or of its middle if it flies, in pixels of the canvas.
    pub at: Point,
    /// How much larger it is because it is near.
    pub near: f32,
    /// How much of its width can be seen, negative if it goes to the left. A bird that turns around is narrow for a moment.
    pub width: f32,
    /// By how many degrees it is turned clockwise.
    pub turn: f32,
    pub pose: Pose,
    /// How far it is above the ground, in units.
    pub air: f32,
    /// How fast it goes over the water, in sizes per second, negative to the left.
    pub speed: f32,
}

impl Spot {
    pub fn new(at: Point, near: f32) -> Self {
        Self {
            at,
            near,
            width: 1.0,
            turn: 0.0,
            pose: Pose::default(),
            air: 0.0,
            speed: 0.0,
        }
    }
}

/// What a route has to know about a bird.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Body {
    /// Pixels per unit if it is neither near nor far.
    pub size: f32,
    pub view: View,
    /// How far the head is lower than the tail, in degrees, as if the bird looked to the right.
    pub pitch: f32,
    /// Half of its width and height, in units.
    pub half: Point,
    /// Half of its width at the water line, in units.
    pub hull: f32,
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
            Self::Swim(_) | Self::Paddle(_) | Self::Ground(_) => None,
        }
    }

    /// Where a bird begins, or the middle of its way if it always goes on.
    pub fn start(&self) -> Point {
        match self {
            Self::Ground(ground) => ground.from,
            Self::Paddle(paddle) => paddle.legs[0].from,
            Self::Swim(swim) => swim.center,
            _ => self.middle().unwrap_or_default(),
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
            Self::Float(_) | Self::Swim(_) | Self::Paddle(_) | Self::Ground(_) | Self::Sit(_) => {}
        }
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
    /// How much it goes up and down, in pixels.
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

    fn spot(&self, part: f32, body: &Body) -> Spot {
        let (at, near) = self.at(part);
        let step = 0.002;
        let velocity = (self.at(part + step).0 - self.at(part - step).0) / (2.0 * step);
        let fastest = self.wide * self.laps.abs() * TAU;
        let mut spot = Spot::new(at, self.near * (1.0 + self.deep * near));
        /// It turns around while it goes to a side more slowly than this fraction of its speed.
        const TURNING: f32 = 0.30;
        heading(&mut spot, velocity, fastest, TURNING, body);
        spot
    }
}

/// Turns a bird that is seen from the side to where it flies.
fn heading(spot: &mut Spot, velocity: Point, fastest: f32, turning: f32, body: &Body) {
    let side = velocity.x / fastest.max(1e-3) / turning;
    let width = side.signum() * smooth(side.abs());
    spot.width = turned(width);
    let climb = libm::atan2f(velocity.y, velocity.x.abs().max(0.5 * fastest)).to_degrees();
    let turn = within(0.7 * within(climb, 25.0) - 0.6 * body.pitch, 32.0);
    spot.turn = turn * width;
}

/// How much of the width of a bird is shown when it has turned so far, from -1 to 1.
fn turned(width: f32) -> f32 {
    let side = if width < 0.0 { -1.0 } else { 1.0 };
    side * (NARROW + (1.0 - NARROW) * width.abs())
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
    /// When it begins, in seconds, and how many pixels it goes in a second.
    pub starts: f32,
    pub speed: f32,
    pub near: f32,
}

impl Pass {
    /// How fast a bird is at least that goes this far so many times in a loop, in pixels per second.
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

    fn spot(&self, time: f32, seconds: f32, body: &Body) -> Option<Spot> {
        // If the middle is farther away, it comes earlier.
        let starts = self.starts - (self.halfway() - self.across / 2.0) / self.speed;
        let gone = (time - starts).rem_euclid(seconds);
        if self.speed * gone > self.across + 2.0 * self.outside {
            return None;
        }
        let at = |by: f32| self.at(gone + by, (time + by) / seconds);
        let mut spot = Spot::new(at(0.0), self.near);
        let velocity = (at(0.02) - at(-0.02)) / 0.04;
        heading(&mut spot, velocity, self.speed, 1.0, body);
        Some(spot)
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
    fn spot(&self, part: f32, seconds: f32, body: &Body) -> Spot {
        let [a, b] = self.sway;
        let [slow, usual, quick] = [16.0, 9.0, 6.0].map(|each| waves(seconds, each) * part);
        let off = Point::new(
            0.50 * wave(slow + a) + 0.10 * wave(quick + b),
            0.25 * wave(usual + b),
        );
        let mut spot = Spot::new(self.at + off * body.size, 1.0);
        spot.width = if self.goes_right { 1.0 } else { -1.0 };
        spot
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

    fn spot(&self, time: f32, seconds: f32) -> Option<Spot> {
        let gone = (time - self.starts).rem_euclid(seconds) / self.takes;
        if gone >= 1.0 {
            return None;
        }
        let part = if self.leaves { 1.0 - gone } else { gone };
        let [far, close] = self.distance;
        let near = 1.0 / (far + (close - far) * part);
        let sway = 0.05 * (self.to.x - self.from.x) + 12.0 * near;
        let side = sway * wave(2.0 * gone + self.sway);
        let at = self.from + (self.to - self.from) * near + Point::new(side, 0.0);
        let mut spot = Spot::new(at, near);
        spot.turn = 3.0 * wave(2.0 * gone + self.sway + 0.25);
        Some(spot)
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
    fn spot(&self, part: f32, seconds: f32, body: &Body) -> Spot {
        let size = body.size * self.near;
        let [slow, usual] = [19.0, 11.0].map(|each| waves(seconds, each) * part);
        let aside = 0.22 * wave(slow + self.sway[0]) + 0.05 * wave(usual + self.sway[1]);
        let bob = BOB * wave((BOBS * seconds).round() * part + self.sway[2]);
        let mut spot = Spot::new(self.at + Point::new(aside, bob) * size, self.near);
        spot.width = if self.goes_right { 1.0 } else { -1.0 };
        spot.turn = LEAN * wave((LEANS * seconds).round() * part + self.sway[1]);
        spot
    }
}

/// To one side of the water and back, together with the others of a pod. All keep their places in it, so they never swim into
/// each other. The way back is a little farther away or nearer than the way there.
#[derive(Debug, Clone)]
pub(crate) struct Swim {
    /// The middle of its way.
    pub center: Point,
    /// How far it goes to each side, and up and down in the picture, in pixels.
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

    fn spot(&self, part: f32, seconds: f32, body: &Body) -> Spot {
        // It falls back a little and catches up.
        let own = 0.010 * wave(part + self.sway[0]) + 0.004 * wave(3.0 * part + self.sway[1]);
        let turns = part + self.phase + own;
        let (x, speed) = Self::along(turns);
        let front = wave(turns + 0.25);
        let [far, close] = self.near;
        let near = far + (close - far) * (0.5 + 0.5 * front);
        let size = body.size * near;
        let bob = BOB * size * wave((BOBS * seconds).round() * part + self.sway[2]);
        let at = self.center + Point::new(self.wide * x, self.deep * front + bob);
        let mut spot = Spot::new(at, near);
        /// It turns around while it is slower than this part of its speed.
        const TURNING: f32 = 0.30;
        spot.width = turned(speed.signum() * smooth(speed.abs() / TURNING));
        spot.turn = LEAN * wave((LEANS * seconds).round() * part + self.sway[1]);
        let fastest = TAU * self.wide * Self::SHARP / libm::asinf(Self::SHARP) / seconds;
        spot.speed = speed * fastest / size;
        spot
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
    /// The shortest rest. Some are many times as long.
    const SHORTEST: f32 = 0.4;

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
        let less = (most / whole.max(1e-3)).min(1.0);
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
        if shortest <= 0.0 {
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
    /// How often it paddles in a second, and how far each stroke pushes it, in units.
    const STROKES: f32 = 0.9;
    const PUSH: f32 = 0.018;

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

    fn spot(&self, time: f32, seconds: f32, body: &Body) -> Spot {
        let part = time / seconds;
        let time = ahead(self.begins, time, seconds);
        let now = self.legs.iter().rposition(|leg| leg.starts <= time);
        let leg = &self.legs[now.unwrap_or(0)];
        let gone = time - leg.starts;
        let late = if leg.turns { 0.5 * Self::AROUND } else { 0.0 };
        let (along, speed) = Self::along(((gone - late) / leg.takes).clamp(0.0, 1.0));
        let near = leg.near[0] + along * (leg.near[1] - leg.near[0]);
        let size = body.size * near;
        let side = if leg.to.x < leg.from.x { -1.0 } else { 1.0 };
        // It is never quite still, and each stroke pushes it a little.
        let stroke = ((Self::STROKES * seconds).round() * part + self.sway[2]).fract();
        let push = Self::PUSH * speed.min(1.0) * wave(stroke);
        let slow = waves(seconds, 13.0) * part;
        let aside = 0.05 * wave(slow + self.sway[0]) + side * push;
        let bob = BOB * wave((BOBS * seconds).round() * part + self.sway[2]);
        let way = leg.to - leg.from;
        let at = leg.from + way * along + Point::new(aside, bob) * size;
        let mut spot = Spot::new(at, near);
        spot.width = side;
        if leg.turns && gone < Self::AROUND {
            let part = gone / Self::AROUND;
            spot.width *= -turned(libm::cosf(soft(part) * std::f32::consts::PI));
        }
        spot.turn = LEAN * wave((LEANS * seconds).round() * part + self.sway[1])
            + 0.5 * speed * wave(stroke + 0.25);
        spot.speed = speed * way.x / (Self::WHOLE * leg.takes.max(1e-3)) / size;
        spot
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
    /// How long a step is, in pixels.
    pub step: f32,
    pub near: f32,
    pub gait: Gait,
    /// Which part of a step it has done when it stands, and how far that is. With a quarter, its legs are beside each other.
    pub stands: f32,
    ahead: f32,
    /// When the first stretch begins. They fill the whole loop.
    pub begins: f32,
    pub stretches: Vec<Stretch>,
}

/// How far a bird has come after some steps, with a pose for that moment.
struct Stride {
    pose: Pose,
    /// In units, to where the bird looks.
    ahead: f32,
    up: f32,
    air: f32,
    turn: f32,
}

/// Steps, or hops, in a second.
fn rate(gait: Gait, can_walk: bool, wades: bool) -> f32 {
    match (gait, can_walk) {
        _ if wades => 0.6,
        (Gait::Runs, true) => 2.2,
        (_, true) => 1.05,
        (Gait::Hops | Gait::Climbs, false) => 2.6,
        (Gait::Runs, false) => 4.5,
        (_, false) => 2.4,
    }
}

impl Stride {
    fn new(gait: Gait, skin: &Skin, steps: f32) -> Self {
        // A bird that hops does so with both legs, even if they could walk. So does one that climbs, when it is on the ground.
        let hops = matches!(gait, Gait::Hops | Gait::Climbs);
        let walks = (!hops).then(|| skin.walk(steps)).flatten();
        if let Some((pose, by)) = walks {
            return Self {
                pose,
                ahead: by.x.abs(),
                up: -by.y,
                air: 0.0,
                turn: 0.0,
            };
        }
        // Legs that can't be moved are off the ground while the bird moves, so they don't slide.
        let (long, high, moving) = match gait {
            Gait::Hops | Gait::Climbs => (0.62, 0.17, 0.62),
            Gait::Runs => (0.24, 0.035, 0.85),
            Gait::Walks | Gait::Barely => (0.24, 0.045, 0.75),
        };
        let (count, part) = (steps.floor(), steps - steps.floor());
        let part = (part / moving).min(1.0);
        let air = high * 4.0 * part * (1.0 - part);
        let is_left = count.rem_euclid(2.0) < 1.0;
        let rock = if hops { 0.0 } else { 2.2 };
        let side = if is_left { 1.0 } else { -1.0 };
        Self {
            pose: Pose::default(),
            ahead: long * (count + smooth(part)),
            up: air,
            air,
            turn: rock * side * libm::sinf(part * std::f32::consts::PI),
        }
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
    /// goes as far as `room`, which is negative to the left. At first, it looks to where it goes last.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        from: Point,
        near: f32,
        gait: Gait,
        wades: bool,
        goes: &[f32],
        room: f32,
        body: &Body,
        skin: &Skin,
        seconds: f32,
        dice: &mut Dice,
    ) -> Self {
        let hops = matches!(gait, Gait::Hops | Gait::Climbs);
        let can_walk = !hops && skin.stride() > 0.0;
        let rate = rate(gait, can_walk, wades);
        let size = body.size * near;
        let step = Stride::new(gait, skin, 1.0).ahead * size;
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
            .min(room.abs() / step.max(1e-3))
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
        let before = places.iter().rev().nth(1).copied().unwrap_or_default();
        let goes_right = if before > 0.0 { side < 0.0 } else { side > 0.0 };
        let places = (places.iter().enumerate()).map(|(k, place)| (side * place, next(k)));
        Self {
            from,
            step,
            near,
            gait,
            stands: 0.0,
            ahead: 0.0,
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
        body: &Body,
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
        let stands = if can_walk { 0.25 } else { 0.0 };
        let step = Stride::new(gait, skin, 1.0).ahead * body.size * near;
        let tour = Tour {
            room: room.map(|room| (room / step.max(1e-3)).trunc()),
            speed: rate,
            begins: Self::RAMP,
            around: Self::AROUND,
            part,
            is_whole: true,
        };
        let stops = tour.stops(seconds, dice);
        let last = stops.len().saturating_sub(2);
        let goes_right = match stops.get(last) {
            Some(stop) => stop.at < 0.0,
            None => room[1] > -room[0],
        };
        // Each time from when it sets off until it sets off again.
        let (mut at, mut right) = (0.0, goes_right);
        let places = Vec::from_iter(stops.iter().map(|stop| {
            let way = stop.at - at;
            let turns = (way > 0.0) != right;
            (at, right) = (stop.at, way > 0.0);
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
            gait,
            stands,
            ahead: Stride::new(gait, skin, stands).ahead,
            begins: dice.roll() * seconds,
            stretches,
        }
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

    fn spot(&self, time: f32, seconds: f32, skin: &Skin, body: &Body) -> Spot {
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
        let steps = match now.doing {
            Doing::Go(steps) => steps * covered(part, Self::RAMP / takes),
            _ => 0.0,
        };
        let size = body.size * self.near;
        let mut stride = Stride::new(self.gait, skin, self.stands + steps);
        if self.stands > 0.0 {
            // It puts down its foot before it stands.
            let lifts = match now.doing {
                Doing::Go(_) => smooth((part.min(1.0 - part) * takes / 0.25).min(1.0)),
                _ => 0.0,
            };
            stride.pose.lift = stride.pose.lift.map(|lift| lifts * lift);
        }
        let side = if now.goes_right { 1.0 } else { -1.0 };
        let gone = now.at * self.step + side * (stride.ahead - self.ahead) * size;
        let at = self.from + Point::new(gone, -stride.up * size);
        let mut spot = Spot::new(at, self.near);
        (spot.width, spot.air, spot.pose) = (side, stride.air, stride.pose);
        spot.turn = stride.turn;
        if now.doing == Doing::TurnAround {
            around(&mut spot, part, size);
        }
        spot
    }
}

/// Turns a bird around with a small hop, like a paper figure.
fn around(spot: &mut Spot, part: f32, size: f32) {
    let up = 0.06 * 4.0 * part * (1.0 - part);
    spot.width *= turned(libm::cosf(soft(part) * std::f32::consts::PI));
    spot.at.y -= up * size;
    spot.air += up;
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

    fn spot(&self, time: f32, body: &Body) -> Spot {
        let mut spot = Spot::new(self.at, self.near);
        let over = self
            .turns
            .iter()
            .filter(|start| time > **start + Self::TAKES);
        let is_right = self.goes_right != (over.count() % 2 == 1);
        spot.width = if is_right { 1.0 } else { -1.0 };
        for start in &self.turns {
            let part = (time - start) / Self::TAKES;
            if (0.0..=1.0).contains(&part) {
                around(&mut spot, part, body.size * self.near);
            }
        }
        spot
    }
}

impl Route {
    /// `None` while the bird is outside of the canvas.
    pub fn spot(&self, time: f32, seconds: f32, skin: &Skin, body: &Body) -> Option<Spot> {
        let time = time.rem_euclid(seconds);
        let part = time / seconds;
        Some(match self {
            Self::Circle(circle) => circle.spot(part, body),
            Self::Pass(all) => return all.iter().find_map(|pass| pass.spot(time, seconds, body)),
            Self::Hover(hover) => hover.spot(part, seconds, body),
            Self::Approach(approach) => return approach.spot(time, seconds),
            Self::Float(swim) => swim.spot(part, seconds, body),
            Self::Swim(swim) => swim.spot(part, seconds, body),
            Self::Paddle(paddle) => paddle.spot(time, seconds, body),
            Self::Ground(ground) => ground.spot(time, seconds, skin, body),
            Self::Sit(sit) => sit.spot(time, body),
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

    /// Beats the wings in this pose, and returns how far the bird is above its route, in units.
    pub fn beat(&self, time: f32, pose: &mut Pose) -> f32 {
        let part = self.rows.flap(time, pose);
        -self.dip * libm::cosf(TAU * part)
    }
}

/// How far the head is lower than the tail in the photo, in degrees, as if the bird looked to the right.
pub(crate) fn pitch(axis: f32, goes_right: bool) -> f32 {
    let pitch = if goes_right {
        wrap(axis)
    } else {
        wrap(180.0 - axis)
    };
    pitch.clamp(-90.0, 90.0)
}
