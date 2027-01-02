//! How a bird of a scene looks in a [`State`]. Nothing here knows why the bird does that, or what it does next.

use beaker_collage::geometry::{wrap, Point};
use beaker_collage::reason::Reason;
use beaker_collage::traits::Gait;
use beaker_collage::Place;

use super::habit::View;
use super::{Shown, IN_FRONT};
use crate::manner::{bends, Manner, Wave};
use crate::skin::{smooth, Pose, Skin};
use crate::state::{Camera, Goes, On, State, USUAL};
use crate::takeoff::Takeoff;

/// Swimmers rise and fall, and lean a little, by so many units and degrees.
const BOB: f32 = 0.012;
const LEAN: f32 = 0.7;
/// How far each stroke of its feet pushes a swimmer, in units, and how much it turns the bird, in degrees.
const PUSH: f32 = 0.018;
const TURN: f32 = 0.5;
/// A bird that turns around looks like a paper figure that is turned over. It never gets narrower than this part of its width.
const NARROW: f32 = 0.55;
/// A visitor in the air is turned toward its way by so many degrees at most, and so many seconds of its way are in one picture.
const ALONG: f32 = 50.0;
const SHUTTER: f32 = 0.036;

/// What decides how a bird looks, whatever it does.
#[derive(Debug, Clone)]
pub(crate) struct Body {
    /// Lengths per unit if it is neither near nor far.
    pub size: f32,
    pub view: View,
    /// How far the head is lower than the tail, in degrees, as if the bird looked to the right.
    pub pitch: f32,
    /// Half of its width and height, in units.
    pub half: Point,
    /// Half of its width at the water line, in units.
    pub hull: f32,
    /// The point that is on the ground, the water line or the wire, in units.
    pub base: Point,
    pub gait: Gait,
    /// Which part of a step it has done when it stands. With a quarter, its legs are beside each other. `None` if it stands as in its
    /// photo. See [`stand`](Self::stand).
    pub stands: Option<f32>,
    pub manner: Manner,
    /// How it rises and falls on the water, and how it leans there.
    pub floats: Option<[Wave; 2]>,
    /// Whether its wings can beat.
    pub can_beat: bool,
    /// What it looks like in the air if it usually sits, stands or swims.
    pub flight: Option<Flight>,
    /// Its shadow can be seen on the ground.
    pub has_shadow: bool,
}

/// Another photo of a bird, in which it flies.
#[derive(Debug, Clone)]
pub(crate) struct Flight {
    /// The bird with this photo, by its position in the list of birds.
    pub bird: usize,
    pub takeoff: Takeoff,
    /// Why this photo is used.
    pub reasons: Vec<Reason>,
}

/// What its movement adds to the place of a bird.
#[derive(Default)]
struct Motion {
    pose: Pose,
    /// By how many degrees it is turned clockwise.
    turn: f32,
    /// How far it is to the right of its place and below it, in units. What is below the bird moves with it.
    off: Point,
    /// How far it is above the ground, in units.
    air: f32,
}

impl Body {
    /// `bird` is its position in the list, and `skin` is its mesh.
    pub fn show(&self, bird: usize, state: &State, camera: &Camera, skin: &Skin) -> Shown {
        let size = camera.scale * self.size * state.near;
        let motion = self.motion(state, skin);
        let home = state.home();
        let below = camera.to_canvas(home) + motion.off * size;
        let has_left = matches!(state.goes, Goes::Leaves { .. } | Goes::Lands { .. });
        let air = motion.air + if has_left { 0.0 } else { state.up };
        let base = below - Point::new(0.0, air * size);
        let width = if self.looks_right() { 1.0 } else { -1.0 } * turned(state.facing);
        let across = Point::toward(motion.turn + state.turn) * size;
        let (right, down) = (across * width, Point::new(-across.y, across.x));
        let mut pose = self.manner.pose(state.clock, state.head, &state.begun);
        let bent = state.begun.iter().map(bends).fold(0.0, f32::max);
        if bent > 0.0 && !self.manner.is_cut {
            pose = pose.plus(&self.eats(skin).times(bent));
        }
        (pose.swing, pose.lift, pose.down) =
            (motion.pose.swing, motion.pose.lift, motion.pose.down);
        if let (Goes::Flies { beats, power, .. }, true) = (state.goes, self.can_beat) {
            pose.flap(beats, 1.0);
            pose.wings = pose.wings.map(|wave| wave * power);
        }
        let speed = match state.goes {
            Goes::Swims { speed, .. } => speed / (self.size * state.near),
            _ => 0.0,
        };
        let blur = match state.goes {
            Goes::Darts { way, .. } => way * (SHUTTER * camera.scale),
            _ => Point::default(),
        };
        let has_shadow = self.has_shadow && !matches!(state.on, On::Perch(_));
        let shown = Shown {
            actor: 0,
            bird,
            at: base - right * self.base.x - down * self.base.y,
            right,
            down,
            base,
            pose,
            size,
            depth: match state.on {
                On::Air => 0.1 * state.near,
                On::Perch(_) => 0.2,
                On::Paper => IN_FRONT,
                // Farther down in the picture is nearer.
                On::Ground | On::Shallows | On::Water => 1.0 + below.y,
            },
            water: matches!(state.on, On::Water | On::Shallows).then_some(below.y),
            ground: has_shadow.then_some((below, air)),
            speed,
            blur,
        };
        match &self.flight {
            Some(flight) if has_left => {
                let gone = (state.at - home) * camera.scale - Point::new(0.0, state.up * size);
                flight.show(state.goes, gone, shown)
            }
            _ => shown,
        }
    }

    /// Whether its photo shows it from its right side.
    pub fn looks_right(&self) -> bool {
        !matches!(self.view, View::Side { goes_right: false })
    }

    /// The pose in which it picks something up.
    pub fn eats(&self, skin: &Skin) -> Pose {
        /// The toes are a little nearer to the viewer than what it eats.
        const ABOVE: f32 = 0.04;
        // A bird on the water only tips a little, because its tail would come out of the water.
        let swims = self.floats.is_some();
        let (bow, crouch) = if swims { (9.0, 0.0) } else { (72.0, 0.1) };
        let most = Pose {
            bow: if self.looks_right() { bow } else { -bow },
            nod: 30.0,
            crouch,
            ..Pose::STILL
        };
        skin.bent_down(self.base.y - ABOVE, &most)
    }

    fn motion(&self, state: &State, skin: &Skin) -> Motion {
        let mut motion = match state.goes {
            Goes::Walks {
                steps,
                pace,
                stride,
            } => self.walk(steps, pace, stride, state.facing, skin),
            Goes::Stays | Goes::Leaves { .. } | Goes::Lands { .. } if self.stands.is_some() => {
                self.walk(0.0, 0.0, USUAL, state.facing, skin)
            }
            Goes::Swims { strokes, pace, .. } => Motion {
                off: Point::new(PUSH * state.facing.signum() * pace * wave(strokes), 0.0),
                turn: TURN * pace * wave(strokes + 0.25),
                ..Motion::default()
            },
            Goes::Flies { climb, roll, .. } => {
                let along = climb.map_or(0.0, |climb| {
                    within(-0.7 * within(climb, 25.0) - 0.6 * self.pitch, 32.0)
                });
                Motion {
                    turn: along * state.facing + roll,
                    ..Motion::default()
                }
            }
            Goes::Darts { way, level } => {
                let climb = libm::atan2f(-way.y, way.x.abs()).to_degrees();
                let along = (-climb - self.pitch).clamp(-ALONG, ALONG);
                Motion {
                    turn: along * level * state.facing.signum(),
                    ..Motion::default()
                }
            }
            Goes::Stays | Goes::Leaves { .. } | Goes::Lands { .. } => Motion::default(),
        };
        if let (Some([rises, leans]), On::Water) = (self.floats, state.on) {
            motion.off.y += BOB * rises.at(state.clock);
            motion.turn += LEAN * leans.at(state.clock);
        }
        motion
    }

    /// Which part of a step it has done when it stands. `None` if its legs stay as they are in its photo, also on its way.
    pub fn stand(&self, skin: &Skin) -> Option<f32> {
        let hops = matches!(self.gait, Gait::Hops | Gait::Climbs);
        let can_walk = !hops && skin.stride() > 0.0;
        self.stands.or_else(|| skin.stands()).filter(|_| can_walk)
    }

    /// How far a usual step leads, in units.
    pub fn step(&self, skin: &Skin) -> f32 {
        self.stride(skin, 1.0, USUAL).ahead
    }

    fn stride(&self, skin: &Skin, steps: f32, leads: Point) -> Stride {
        Stride::new(self.gait, skin, steps, leads, self.stand(skin).is_some())
    }

    /// The body goes forward over a foot that stays where it is, so it is a little before or behind its place during a step.
    fn walk(&self, steps: f32, pace: f32, leads: Point, side: f32, skin: &Skin) -> Motion {
        let usual = self.step(skin);
        // Down in the picture, in units.
        let leads = Point::new(leads.x, leads.y * usual);
        let stride = |steps: f32| self.stride(skin, steps, leads);
        let stands = self.stand(skin).unwrap_or_default();
        let mut now = stride(stands + steps);
        if stands > 0.0 {
            // It puts down its foot before it stands.
            let lifts = smooth((1.4 * pace).min(1.0));
            now.pose.lift = now.pose.lift.map(|lift| lifts * lift);
        }
        let ahead = now.ahead - stride(stands).ahead - steps * (leads.x * usual);
        Motion {
            pose: now.pose,
            turn: now.turn,
            off: Point::new(side.signum() * ahead, now.down - now.up),
            air: now.air,
        }
    }
}

impl Flight {
    /// The bird when it has gone so far from its place, in pixels, and is in the photo for that moment. `shown` is how it would sit
    /// otherwise.
    fn show(&self, goes: Goes, gone: Point, shown: Shown) -> Shown {
        let home = shown.seat();
        let seat = Place {
            at: home.at + gone,
            ..home
        };
        let moment = match goes {
            Goes::Leaves { since, climb, .. } => self.takeoff.at(since, climb, &seat, &shown.pose),
            Goes::Lands { since, climb, .. } => {
                self.takeoff.landing(since, climb, &seat, &shown.pose)
            }
            _ => return shown,
        };
        let place = moment.place;
        let frame = place.frame();
        let [right, down] = [Point::new(1.0, 0.0), Point::new(0.0, 1.0)]
            .map(|axis| frame.to_canvas(axis) - frame.to_canvas(Point::default()));
        // How far it has gone up, in its own size.
        let up = ((home.at.y - place.at.y) / shown.size).max(0.0);
        Shown {
            bird: if moment.is_flying {
                self.bird
            } else {
                shown.bird
            },
            at: place.at,
            right,
            down,
            pose: moment.pose,
            size: place.size,
            // The shadow stays on the ground, and a bird that swims leaves the water behind.
            ground: (shown.ground).map(|(below, _)| (Point::new(place.at.x, below.y), up)),
            water: shown.water.filter(|_| !moment.is_flying),
            ..shown
        }
    }
}

fn wave(turns: f32) -> f32 {
    libm::sinf(turns * std::f32::consts::TAU)
}

/// Nearly the same value if it is small, and never beyond the limit. A bird that reaches it doesn't stop suddenly.
fn within(value: f32, limit: f32) -> f32 {
    limit * libm::tanhf(value / limit)
}

/// How much of the width of a bird is shown when it looks so far to a side, from -1 to 1.
fn turned(side: f32) -> f32 {
    let width = NARROW + (1.0 - NARROW) * side.abs();
    if side < 0.0 {
        -width
    } else {
        width
    }
}

/// How far a bird has come after some steps, with a pose for that moment.
pub(crate) struct Stride {
    pub pose: Pose,
    /// In units, to where the bird looks.
    pub ahead: f32,
    /// How much farther down in the picture it is than if it went there evenly.
    pub down: f32,
    /// How far its feet carry it up, in units, and how far it is above the ground.
    pub up: f32,
    pub air: f32,
    pub turn: f32,
}

impl Stride {
    /// How far a step leads, in units, if nothing changes it.
    pub fn usual(gait: Gait, skin: &Skin) -> f32 {
        Self::new(gait, skin, 1.0, USUAL, true).ahead
    }

    /// `leads` is where a step leads: so many times as far as usual, and so many units down in the picture.
    pub fn new(gait: Gait, skin: &Skin, steps: f32, leads: Point, moves_legs: bool) -> Self {
        // A bird that hops does so with both legs, even if they could walk. So does one that climbs, when it is on the ground.
        let hops = matches!(gait, Gait::Hops | Gait::Climbs);
        let walks = (!hops && moves_legs).then(|| skin.walk(steps, leads));
        let walks = walks.flatten();
        if let Some((pose, by)) = walks {
            return Self {
                pose,
                ahead: leads.x.signum() * by.x.abs(),
                down: 0.0,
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
            ahead: leads.x * (long * (count + smooth(part))),
            down: leads.y * (count + smooth(part) - steps),
            up: 0.0,
            air,
            turn: rock * side * libm::sinf(part * std::f32::consts::PI),
        }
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
