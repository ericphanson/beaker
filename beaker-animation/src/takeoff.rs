//! A bird that leaves the ground. It needs two photos: in one it sits or stands, and in the other one it flies. The first one
//! crouches, stretches its legs and leaps, and when it is in the air, the second one takes its place and flies away. Both
//! photos fit at that moment: the bird has the same direction, size and angle, and its head and body are in the same place.
//!
//! All lengths are in units of the sitting bird, and all times are in seconds from the moment at which the photo changes.

use beaker_collage::geometry::{elevation, Point};
use beaker_collage::Place;

use crate::reason::{Reason, Source};
use crate::rhythm::Rhythm;
use crate::rig::Rig;
use crate::skin::{smooth, Pose, Skin};

/// How long the crouch takes, and how long the first photo is in the air before the second one takes its place.
const CROUCH: f32 = 0.28;
const AIR: f32 = 0.05;
/// How far the body goes down, and the shortest way that it goes up while the legs push.
const DOWN: f32 = 0.10;
const LEAST_PUSH: f32 = 0.16;
/// How fast it is when it leaves the ground, in units per second, and how steeply it leaps, in degrees.
const LEAP: f32 = 4.6;
const STEEP: f32 = 52.0;
/// How long it takes to get to its later speed and to level out, and for the beats of its wings to calm down.
const FASTER: f32 = 0.55;
const LEVEL: f32 = 0.45;
const CALM: f32 = 0.9;
/// How far each photo is turned at most so that they fit, and how far the second one remains turned.
const TURNS: [f32; 2] = [16.0, 50.0];
const LATER: f32 = 25.0;
/// How much faster and deeper the first beats are.
const FASTER_BEATS: f32 = 0.2;
const DEEPER: f32 = 1.0;
/// A bird that looks shorter than this part of its length from left to right flies toward the camera or away from it.
const SHORT: f32 = 0.74;

/// How a bird looks at a moment, and in which photo.
#[derive(Debug, Clone, Copy)]
pub struct Moment {
    /// Whether to draw the flying bird.
    pub is_flying: bool,
    /// For the [`Skin`] of that bird.
    pub pose: Pose,
    /// For that bird, except that `bird` is still the one of the seat.
    pub place: Place,
    /// Pixels of the canvas per second.
    pub velocity: Point,
}

/// How a sitting and a flying photo of a bird fit together.
#[derive(Debug, Clone)]
pub struct Takeoff {
    /// The speed that it gets to, in units per second, and how steeply it climbs then, in degrees.
    pub speed: f32,
    pub climb: f32,
    /// How its wings beat, a while after it has left the ground.
    pub rhythm: Rhythm,
    /// The size of the flying bird on the canvas, compared with the sitting one.
    pub size: f32,
    /// Whether the second photo shows the bird from the side. If it doesn't, the bird seems to slide, so another photo is
    /// better if there is one.
    pub is_from_side: bool,
    /// Why it looks like this.
    pub reasons: Vec<Reason>,
    /// Which way the sitting bird goes in its photo, and whether the flying one has to be mirrored for that.
    goes_right: bool,
    is_mirrored: bool,
    /// How far each bird is turned up at the change, and the flying one later, in degrees.
    turned: [f32; 2],
    later: f32,
    /// The points that have to be in the same place, relative to the origin of each bird, in its own units, before turning.
    joined: [Point; 2],
    /// How far its legs can be stretched.
    stretch: f32,
}

/// Which way the body of a bird points. A bird can look back, but it can't fly there.
fn goes_right(rig: &Rig) -> bool {
    let along = Point::toward(rig.axis).x;
    if along.abs() > 0.25 {
        along > 0.0
    } else {
        rig.faces_right
    }
}

/// What [`lengths`] measures.
const SAME: [&str; 3] = ["bill", "back", "head"];

/// What has the same length in both photos of a bird, the best one first: from the eye to the tip of the bill, the back from
/// the neck to the tail, and the head, whose box is lower if the bird stretches its neck forward.
fn lengths(rig: &Rig) -> [Option<f32>; 3] {
    let head = rig.head;
    let side = head.filter(|head| !head.looks_at_us && rig.eyes.len() == 1);
    let bill = side.and_then(|head| Some((head.bill? - rig.eyes[0].at).length()));
    let back = head.zip(rig.tail);
    let back = back.map(|(head, tail)| (head.neck - tail.from).length());
    [bill, back, head.map(|head| head.radius)]
}

/// Whether a flying bird looks nearly as long from left to right as it is while it sits, in radii of its head. The tail of a
/// bird that comes toward the camera often can't be found.
fn is_from_side(sitting: &Rig, flying: &Rig) -> bool {
    let long = |rig: &Rig, of: fn(Point) -> f32| {
        let (head, tail) = rig.head.zip(rig.tail)?;
        Some(of(head.middle - tail.to) / head.radius)
    };
    let (whole, across) = (
        long(sitting, Point::length),
        long(flying, |line| line.x.abs()),
    );
    across.is_some_and(|across| whole.is_none_or(|whole| across > SHORT * whole))
}

/// The middle between the head and the body, where the shoulders are in most birds.
fn shoulders(rig: &Rig) -> Point {
    let front = rig.head.map_or(rig.body, |head| head.neck);
    let back = rig.tail.map_or(rig.body, |tail| tail.from);
    front * 0.7 + back * 0.3
}

impl Takeoff {
    /// The second photo should show the bird from the same side, and flying roughly to the left or the right. `None` if one
    /// of them can't be used, because the edge of the photo cuts off a part of the bird, or the second one doesn't fly.
    pub fn new(sitting: &Skin, flying: &Skin) -> Option<Self> {
        let [one, other] = [&sitting.rig, &flying.rig];
        if one.is_cut || other.is_cut || one.is_flying || !other.is_flying {
            return None;
        }
        let known = "A second photo shows it in flight";
        let reason = Reason::new(known, Source::Photo, "Takes off");
        let mut reasons = vec![reason.because("another photo shows it in flight")];
        let ratios = lengths(one).into_iter().zip(lengths(other));
        let mut ratios = ratios.zip(SAME);
        let size = ratios.find_map(|((a, b), part)| Some((a? / b?, part)));
        let size = size.map_or(1.0, |(size, part)| {
            let known = format!("The length of its {part} in both photos");
            let so = "Both photos show the bird in the same size";
            reasons.push(Reason::new(known, Source::Photo, so));
            size
        });
        let is_mirrored = goes_right(one) != goes_right(other);
        if is_mirrored {
            let so = "The flying photo is mirrored, so that it flies to where it looked";
            reasons.push(Reason::new(
                "Faces the other way in flight",
                Source::Photo,
                so,
            ));
        }
        let is_from_side = is_from_side(one, other);
        if !is_from_side {
            let so = "Seems to slide a little, because there is no photo from the side";
            reasons.push(Reason::new("Flies toward the camera", Source::Photo, so));
        }
        let [from, to] = [one, other].map(|rig| elevation(rig.axis));
        // The sitting bird turns toward the leap as far as it can, and the flying one begins with that angle.
        let first = (0.6 * STEEP - from).clamp(-TURNS[0], TURNS[0]);
        let second = (from + first - to).clamp(-TURNS[1], TURNS[1]);
        let climb = 16.0;
        Some(Self {
            speed: 7.0,
            climb,
            rhythm: Rhythm::of(other),
            size,
            is_from_side,
            reasons,
            goes_right: goes_right(one),
            is_mirrored,
            turned: [first, second],
            later: (climb - to).clamp(-LATER, LATER),
            joined: [shoulders(one), shoulders(other)],
            stretch: sitting.stretch(),
        })
    }

    /// The same, except that the bird climbs more steeply, by so many degrees.
    pub fn steeper(&self, by: f32) -> Self {
        Self {
            climb: self.climb + by,
            later: (self.later + by).clamp(-LATER, LATER),
            ..self.clone()
        }
    }

    /// How long before the change the bird begins to crouch, in seconds. It needs the same time to settle after a landing.
    pub fn begins(&self) -> f32 {
        CROUCH + self.push() + AIR
    }

    fn push(&self) -> f32 {
        2.0 * (DOWN + self.stretch).max(LEAST_PUSH) / (LEAP * Point::toward(STEEP).y)
    }

    /// The bird that leaves `seat`, which is the place of the sitting one. `idle` is what it would do otherwise.
    pub fn at(&self, time: f32, seat: &Place, idle: &Pose) -> Moment {
        self.moment(time, seat, idle, false)
    }

    /// The same backwards, except that it comes from behind: the bird flies until time 0, and settles after that.
    pub fn landing(&self, time: f32, seat: &Place, idle: &Pose) -> Moment {
        self.moment(-time, seat, idle, true)
    }

    /// `is_back` for the landing, where `time` runs backwards.
    fn moment(&self, time: f32, seat: &Place, idle: &Pose, is_back: bool) -> Moment {
        let goes_right = self.goes_right != seat.is_mirrored;
        let side = if goes_right { 1.0 } else { -1.0 };
        // A way forward and up, in units of the sitting bird.
        let forward = if is_back { -side } else { side };
        let to_canvas = |way: Point| Point::new(forward * way.x, -way.y) * seat.size;
        // Time runs backwards for the way, but not for the canvas.
        let speed = |way: Point| to_canvas(way) * if is_back { -1.0 } else { 1.0 };
        let leap = Point::toward(STEEP) * LEAP;
        let turned_up = |degrees: f32| -side * degrees;
        let lifted = |time: f32| Place {
            at: seat.at + to_canvas(leap * (time + AIR).max(0.0)),
            turn: seat.turn
                + turned_up(self.turned[0] * smooth((time + AIR + 0.06) / (AIR + 0.06))),
            ..*seat
        };
        if time < 0.0 {
            let (mut pose, share) = self.pushes(time);
            if is_back {
                pose.lean *= 0.3;
                pose.swing = pose.swing.map(|angle| -angle);
            }
            let is_in_air = time > -AIR;
            return Moment {
                is_flying: false,
                pose: pose.plus(&idle.times(1.0 - share)),
                place: lifted(time),
                velocity: speed(if is_in_air { leap } else { Point::default() }),
            };
        }
        // From the leap to the later speed.
        let later = Point::toward(self.climb) * self.speed;
        let slow = |takes: f32| 1.0 - libm::expf(-time / takes);
        let way = Point::new(
            later.x * time + (leap.x - later.x) * FASTER * slow(FASTER),
            later.y * time + (leap.y - later.y) * LEVEL * slow(LEVEL),
        );
        let velocity = Point::new(
            later.x + (leap.x - later.x) * (1.0 - slow(FASTER)),
            later.y + (leap.y - later.y) * (1.0 - slow(LEVEL)),
        );
        let share = smooth(time / 0.7);
        let turn = self.turned[1] + (self.later - self.turned[1]) * share;
        let mut place = Place {
            size: seat.size * self.size,
            turn: turned_up(turn),
            is_mirrored: seat.is_mirrored != self.is_mirrored,
            ..*seat
        };
        // Where the shoulders were when the photo changed, and where they are now.
        let last = lifted(0.0);
        let shoulders = |place: &Place, k: usize| place.frame().to_canvas(self.joined[k]);
        place.at += shoulders(&last, 0) + to_canvas(way) - shoulders(&place, 1);
        let mut pose = Pose::default();
        // The wings go down after the leap, and they go up before the landing.
        let count = 0.25 + self.rhythm.beats * (time + FASTER_BEATS * CALM * slow(CALM));
        let (turns, share) = self.rhythm.at(count);
        let turns = if is_back { 0.5 - turns } else { turns };
        pose.flap(turns, 1.0 + DEEPER * (1.0 - slow(CALM)));
        pose.wings = pose.wings.map(|wave| wave * share);
        Moment {
            is_flying: true,
            pose,
            place,
            velocity: speed(velocity),
        }
    }

    /// The pose of the sitting bird before the change, and how much of its other motions it has given up.
    fn pushes(&self, time: f32) -> (Pose, f32) {
        let off = -AIR;
        let push = self.push();
        let down = smooth((time - (off - push - CROUCH)) / (0.8 * CROUCH));
        // The legs push evenly, so the bird gets faster until it leaves the ground.
        let up = ((time - (off - push)) / push).clamp(0.0, 1.0);
        let up = up * up;
        let trail = smooth((time - off) / 0.06);
        let pose = Pose {
            crouch: DOWN * down - (DOWN + self.stretch) * up,
            lean: 6.0 * down + 8.0 * up,
            reach: 0.03 * down,
            swing: [-14.0 * trail; 2],
            ..Pose::default()
        };
        (pose, down)
    }
}
