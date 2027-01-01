//! How a bird moves through a scene. All routes come back to their beginning after the time of the loop, and all are plain
//! functions of the time, so a frame doesn't depend on the ones before it.

use beaker_collage::geometry::{wrap, Dice, Point};
use beaker_collage::traits::{Flight, Gait};

use super::habit::View;
use crate::rhythm::Rhythm;
use crate::rig::Rig;
use crate::skin::{smooth, Pose, Skin};

const TAU: f32 = std::f32::consts::TAU;
/// How much faster the wings of a bird beat that stays in one place in the air.
const HOVERS: f32 = 1.5;
/// Swimmers rise and fall, and lean a little, this often in a second, by so many units and degrees.
const BOBS: f32 = 0.24;
const BOB: f32 = 0.012;
const LEANS: f32 = 0.17;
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
    Pass(Pass),
    Hover(Hover),
    Approach(Approach),
    Float(Float),
    Swim(Swim),
    Ground(Ground),
    Sit(Sit),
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
    /// How much larger it is in front than in the middle.
    pub deep: f32,
}

impl Circle {
    fn at(&self, part: f32) -> (Point, f32) {
        let turns = self.laps * part + self.phase + 0.035 * wave(part + self.sway[0]);
        let radius = self.wide * (1.0 + 0.07 * wave(part + self.sway[1]));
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
        let mut spot = Spot::new(at, 1.0 + self.deep * near);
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
    pub height: f32,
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
    fn at(&self, gone: f32, part: f32) -> Point {
        let far = self.speed * gone - self.outside;
        let x = if self.goes_right {
            far
        } else {
            self.across - far
        };
        let y = self.height
            + self.slope * (far / self.across - 0.5)
            + self.rise * wave(self.waves * part + self.phase);
        Point::new(x, y)
    }

    fn spot(&self, time: f32, seconds: f32, body: &Body) -> Option<Spot> {
        let gone = (time - self.starts).rem_euclid(seconds);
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
    fn spot(&self, part: f32, body: &Body) -> Spot {
        let [a, b] = self.sway;
        let off = Point::new(
            0.55 * wave(part + a) + 0.12 * wave(3.0 * part + b),
            0.35 * wave(2.0 * part + b),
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
        let aside = 0.25 * wave(2.0 * part + self.sway[0]) + 0.05 * wave(3.0 * part + self.sway[1]);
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

/// What a bird on the ground does for a while.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Doing {
    /// It walks from one of these numbers of steps to the other.
    Go(f32, f32),
    Look,
    /// It picks something from the ground this many times.
    Peck(u8),
    TurnAround,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Stretch {
    pub until: f32,
    pub doing: Doing,
    pub goes_right: bool,
    /// The number of steps at which the bird was at `Ground::from`, or at the other end if it goes back.
    pub counted_from: f32,
    pub at_end: bool,
}

/// To and fro on the ground or in shallow water, with pauses.
#[derive(Debug, Clone)]
pub(crate) struct Ground {
    /// Where it begins, and how far the other end is, in pixels. Negative if that is to the left.
    pub from: Point,
    pub length: f32,
    pub near: f32,
    pub gait: Gait,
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

impl Ground {
    /// A plan for a loop: some steps, a pause, some more, and the same way back. `pecks` is how likely the bird picks something
    /// up while it pauses.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        from: Point,
        near: f32,
        gait: Gait,
        wades: bool,
        pecks: f32,
        room: f32,
        body: &Body,
        skin: &Skin,
        seconds: f32,
        dice: &mut Dice,
    ) -> Self {
        /// A loop is divided into parts of about this length, in each of which the bird comes back.
        const CYCLE: f32 = 12.0;
        /// How long a bird needs to turn around.
        const AROUND: f32 = 0.42;
        let hops = matches!(gait, Gait::Hops | Gait::Climbs);
        let can_walk = !hops && skin.stride() > 0.0;
        let rate = rate(gait, can_walk, wades);
        let cycles = (seconds / CYCLE).round().max(1.0);
        let each = seconds / cycles;
        let size = body.size * near;
        let one = Stride::new(gait, skin, 1.0).ahead * size;
        // The fraction of the time that it walks.
        let busy = if wades {
            0.35
        } else {
            dice.between(0.42, 0.55)
        };
        let most = (busy * each / 2.0 * rate).min(room.abs() / one.max(1e-3));
        let count = if body.view == View::Front || gait == Gait::Barely {
            0.0
        } else {
            most.floor()
        };
        let mut stretches = Vec::new();
        let mut time = 0.0;
        let mut steps = 0.0;
        let to_right = room > 0.0;
        for _ in 0..cycles as usize {
            let begin = time;
            let going = 2.0 * count / rate;
            let around = if count > 0.0 { 2.0 * AROUND } else { 0.0 };
            // Where it stops on the way, which is after a whole number of steps, with both feet on the ground.
            let stops = |dice: &mut Dice| {
                let halves = (2.0 * count) as usize;
                let step = if can_walk { 0.5 } else { 1.0 };
                if halves < 4 {
                    return vec![count];
                }
                let stop = (count * dice.between(0.3, 0.7) / step).round() * step;
                vec![stop, count - stop]
            };
            let ways = [stops(dice), stops(dice)];
            let pauses = ways.iter().map(Vec::len).sum::<usize>() + 1;
            let shares = Vec::from_iter((0..pauses).map(|_| dice.between(0.6, 1.6)));
            let all = shares.iter().sum::<f32>();
            let rest = each - going - around;
            let mut pauses = shares.iter().map(|share| rest * share / all);
            let mut add = |time: &mut f32, takes: f32, doing, is_back: bool, counted_from| {
                *time += takes;
                stretches.push(Stretch {
                    until: *time,
                    doing,
                    goes_right: to_right != is_back,
                    counted_from,
                    at_end: is_back,
                });
            };
            let pause = |dice: &mut Dice, takes: f32| {
                let pecks = takes > 1.0 && dice.roll() < pecks;
                match pecks {
                    true => Doing::Peck((1 + dice.below(2)) as u8),
                    false => Doing::Look,
                }
            };
            let first = pauses.next().unwrap_or(0.0);
            add(&mut time, first, Doing::Look, false, steps);
            for (is_back, way) in [false, true].into_iter().zip(&ways) {
                let counted_from = steps;
                if count == 0.0 {
                    let takes = pauses.next().unwrap_or(0.0);
                    add(&mut time, takes, pause(dice, takes), false, steps);
                    continue;
                }
                for go in way {
                    let doing = Doing::Go(steps, steps + go);
                    add(&mut time, go / rate, doing, is_back, counted_from);
                    steps += go;
                    let takes = pauses.next().unwrap_or(0.0);
                    add(&mut time, takes, pause(dice, takes), is_back, counted_from);
                }
                add(&mut time, AROUND, Doing::TurnAround, is_back, counted_from);
            }
            time = begin + each;
        }
        Self {
            from,
            length: count * one * room.signum(),
            near,
            gait,
            stretches,
        }
    }

    fn spot(&self, time: f32, skin: &Skin, body: &Body) -> Spot {
        let mut begin = 0.0;
        let mut steps = 0.0;
        let mut now = self.stretches[0];
        for stretch in &self.stretches {
            now = *stretch;
            if time < stretch.until {
                break;
            }
            if let Doing::Go(_, last) = stretch.doing {
                steps = last;
            }
            begin = stretch.until;
        }
        let part = ((time - begin) / (now.until - begin).max(1e-3)).clamp(0.0, 1.0);
        if let Doing::Go(first, last) = now.doing {
            steps = first + (last - first) * part;
        }
        let size = body.size * self.near;
        let [stride, before] =
            [steps, now.counted_from].map(|steps| Stride::new(self.gait, skin, steps));
        let gone = (stride.ahead - before.ahead) * size;
        let side = if now.goes_right { 1.0 } else { -1.0 };
        let start = if now.at_end { self.length } else { 0.0 };
        let at = self.from + Point::new(start + side * gone, -stride.up * size);
        let mut spot = Spot::new(at, self.near);
        (spot.width, spot.air, spot.pose) = (side, stride.air, stride.pose);
        spot.turn = stride.turn;
        match now.doing {
            Doing::TurnAround => around(&mut spot, part, size),
            Doing::Peck(times) => {
                // The head goes down quickly, and stays there for a moment.
                let part = (part * 1.25 - 0.1) * f32::from(times);
                let part = if (0.0..f32::from(times)).contains(&part) {
                    part.fract()
                } else {
                    0.0
                };
                let down = smooth(part / 0.3) * (1.0 - smooth((part - 0.6) / 0.4));
                (spot.pose.nod, spot.pose.lean) = (18.0 * down, 16.0 * down);
            }
            _ => {}
        }
        spot
    }
}

/// Turns a bird around with a small hop, like a paper figure.
fn around(spot: &mut Spot, part: f32, size: f32) {
    let up = 0.10 * 4.0 * part * (1.0 - part);
    spot.width *= turned(libm::cosf(smooth(part) * std::f32::consts::PI));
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
    fn spot(&self, time: f32, body: &Body) -> Spot {
        const TAKES: f32 = 0.42;
        let mut spot = Spot::new(self.at, self.near);
        let over = self.turns.iter().filter(|start| time > **start + TAKES);
        let is_right = self.goes_right != (over.count() % 2 == 1);
        spot.width = if is_right { 1.0 } else { -1.0 };
        for start in &self.turns {
            let part = (time - start) / TAKES;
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
            Self::Pass(pass) => return pass.spot(time, seconds, body),
            Self::Hover(hover) => hover.spot(part, body),
            Self::Approach(approach) => return approach.spot(time, seconds),
            Self::Float(swim) => swim.spot(part, seconds, body),
            Self::Swim(swim) => swim.spot(part, seconds, body),
            Self::Ground(ground) => ground.spot(time, skin, body),
            Self::Sit(sit) => sit.spot(time, body),
        })
    }
}

/// How the wings beat on a route.
#[derive(Debug, Clone)]
pub(crate) struct Flap {
    rhythm: Rhythm,
    /// Where in the rhythm the loop begins, in beats.
    first: f32,
    /// How far a small bird rises while it beats its wings and falls while it doesn't, in units.
    dip: f32,
}

impl Flap {
    pub fn new(flight: Option<Flight>, rig: &Rig, seconds: f32, dice: &mut Dice) -> Self {
        let usual = Rhythm::of(rig);
        let rhythm = match flight {
            Some(Flight::Soars) => Rhythm {
                row: 2.0,
                glide: 2.6 * usual.glide,
                ..usual
            },
            Some(Flight::Hovers) => Rhythm {
                beats: HOVERS * usual.beats,
                glide: 0.0,
                ..usual
            },
            // In truth, they never pause, but that looks restless.
            Some(Flight::Flaps) => Rhythm {
                row: 2.0 * usual.row,
                glide: 0.6 * usual.glide,
                ..usual
            },
            Some(Flight::Glides | Flight::Bounds | Flight::Never) | None => usual,
        };
        let rhythm = rhythm.in_loop(seconds);
        Self {
            rhythm,
            first: dice.roll() * rhythm.round(),
            dip: if flight == Some(Flight::Bounds) {
                0.09
            } else {
                0.0
            },
        }
    }

    /// What the wings do.
    pub fn so(&self) -> String {
        let Rhythm { beats, row, glide } = self.rhythm;
        if glide > 0.0 {
            format!("Beats its wings {row:.0} times, {beats:.1} a second, and glides for {glide:.1} seconds")
        } else {
            format!("Beats its wings {beats:.1} times a second")
        }
    }

    /// Beats the wings in this pose, and returns how far the bird is above its route, in units.
    pub fn beat(&self, time: f32, pose: &mut Pose) -> f32 {
        let count = self.first + self.rhythm.beats * time;
        self.rhythm.flap(count, 1.0, pose);
        -self.dip * libm::cosf(TAU * (count / self.rhythm.round() - 0.05))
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
