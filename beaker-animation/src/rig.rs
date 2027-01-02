//! The joints of a bird. The head and the eyes are from the detector, and so are the neck, the tail, the legs and the wings
//! if it has looked for joints. Otherwise, the outline tells where the neck, the tail and the legs are, and the wings have no
//! joints. All positions are in units of the bird, so a rig stays valid if the picture is scaled. A person can correct it,
//! because it is only data.

use std::f32::consts::PI;

use beaker_collage::geometry::{wrap, Point, Rect};
use beaker_collage::pose::Pose;
use beaker_collage::reason::{weight, Reason, Source};
use beaker_collage::{Bird, Part};
use serde::{Deserialize, Serialize};

use crate::grid::Grid;
use crate::limbs::{Leg, Limbs, Wing};
use crate::spread;

/// An eye with less confidence is often a dark spot on the plumage.
const SURE_EYE: f32 = 0.35;
/// A circle of this many radii around the head separates the bill from the body.
const CUT_AT: f32 = 1.25;
/// A bill is thinner than this many radii of the head on each side of its middle.
const BILL: f32 = 0.35;
/// A crest or a bill has at most this many times the area of the head.
const LARGE: f32 = 2.0;
/// What is thinner than this many girths of the body can be a leg.
const THIN: f32 = 0.42;
/// Legs point down, or at most this many degrees to a side.
const LEG_SLANT: f32 = 60.0;
/// A leg is at least this long, in units.
const LEAST_LEG: f32 = 0.12;
/// Legs are thinner than this many girths of the body on average.
const LEG_WIDTH: f32 = 0.40;
/// The same for two legs that touch, if they do not point to where the tail should be.
const LEGS_WIDTH: f32 = 0.60;
/// The corners of a tail are shorter than this many girths, and legs are longer.
const CORNER: f32 = 0.6;
/// If only one thin part hangs down, exactly where the tail should be, and is longer than this many girths, it is a tail.
const LONG_TAIL: f32 = 2.5;
/// A tail reaches at least this many girths from the middle of the body. Otherwise the bird is seen from the front, or
/// something hides its tail.
const LEAST_TAIL: f32 = 1.45;

/// Beats of the wings per second.
pub(crate) const FASTEST: f32 = 2.1;
pub(crate) const SLOWEST: f32 = 1.4;
/// The mass in grams of birds that beat their wings that fast, such as sparrows and eagles. The rate falls with the sixth
/// root of the mass.
const MASS: [f32; 2] = [15.0, 3000.0];
/// What is called a small and a large bird.
const SMALL_BIRD: f32 = 60.0;
const LARGE_BIRD: f32 = 600.0;
/// If the species is unknown, the length of the wings decides, in radiuses of the head: those of larks, ducks and parrots,
/// and those of eagles, cranes and vultures.
const WINGS: [f32; 2] = [8.0, 15.0];
/// What is called slow and quick.
const SLOW: f32 = 1.6;
const QUICK: f32 = 1.9;

/// What follows from the pose, and from the joints of the wings.
const WINGS_BEAT: &str = "Beats its wings";
const SLOW_BEATS: &str = "Each beat is slow";
const QUICK_BEATS: &str = "Each beat is quick";
const GLIDES: &str = "Flies in its place";
pub(crate) const WINGS_STILL: &str = "Holds its wings still";
const ONE_WING: &str = "Beats only one wing";
const ON_FEET: &str = "Keeps its wings still";
const WING_TURNS: &str = "It turns around its shoulder and its wrist";
const WINGS_TURN: &str = "Each one turns around its shoulder and its wrist";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Line {
    /// The joint.
    pub from: Point,
    pub to: Point,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Head {
    pub middle: Point,
    pub radius: f32,
    /// The joint around which the head turns.
    pub neck: Point,
    /// The direction from the eye to the tip of the bill, in degrees. If the bird looks into the camera, it only says
    /// which way is to its side.
    pub facing: f32,
    pub looks_at_us: bool,
    /// The tip of the bill, if the detector has looked for joints and is certain of it.
    pub bill: Option<Point>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Eye {
    pub at: Point,
    pub radius: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rig {
    pub head: Option<Head>,
    pub eyes: Vec<Eye>,
    /// The middle of the largest circle that fits into the body, and its radius.
    pub body: Point,
    pub girth: f32,
    /// The direction from the tail to the head, in degrees.
    pub axis: f32,
    pub faces_right: bool,
    /// From its base to its tip.
    pub tail: Option<Line>,
    pub legs: Vec<Leg>,
    /// Those of a bird in the air, which don't move by themselves.
    pub trailing: Vec<Leg>,
    /// Only spread wings. If there are none although the bird flaps, nobody knows where their joints are.
    pub wings: Vec<Wing>,
    pub is_flying: bool,
    /// Whether the wings can beat. Those of a bird in flight may be hidden or folded.
    pub flaps: bool,
    /// Whether the edge of the photo cuts off a part of the bird. The rest of it must not move away from that edge.
    pub is_cut: bool,
    /// What the species weighs, in grams.
    pub mass: Option<f32>,
    /// How we know where the joints are, apart from those that were only guessed from the outline.
    pub sources: Vec<(Joint, Source)>,
    /// What decides whether the bird flies and whether its wings beat.
    pub reasons: Vec<Reason>,
}

/// A point of a rig. A person can move all of them but the head, the bill and the hips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Joint {
    /// The middle of the body, from which the wings go out.
    Body,
    Head,
    /// Its tip.
    Bill,
    Neck,
    TailBase,
    TailTip,
    /// Of the leg with this number.
    Hip(usize),
    Ankle(usize),
    Foot(usize),
    /// Of the wing with this number.
    Shoulder(usize),
    Wrist(usize),
    WingTip(usize),
}

/// What a person has corrected about a rig.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Fix {
    pub is_flying: Option<bool>,
    /// Where joints are, in units of the bird.
    pub joints: Vec<(Joint, Point)>,
}

impl Fix {
    pub fn get(&self, joint: Joint) -> Option<Point> {
        let found = self.joints.iter().find(|(known, _)| *known == joint);
        found.map(|(_, at)| *at)
    }

    pub fn set(&mut self, joint: Joint, at: Point) {
        self.joints.retain(|(known, _)| *known != joint);
        self.joints.push((joint, at));
    }
}

/// The shape of a bird on a grid, for measuring it.
pub(crate) struct Shape {
    pub grid: Grid,
    pub is_in: Vec<bool>,
}

impl Shape {
    pub fn new(bird: &Bird, area: &Rect) -> Self {
        let grid = Grid::over(area);
        let is_in = (0..grid.len()).map(|k| bird.outline.distance(grid.center(k)) < 0.0);
        Self {
            is_in: is_in.collect(),
            grid,
        }
    }

    /// The cell of the bird that is nearest to a point.
    pub fn nearest(&self, point: Point) -> usize {
        let away = |k: &usize| (self.grid.center(*k) - point).length();
        let cells = (0..self.grid.len()).filter(|&k| self.is_in[k]);
        let nearest = cells.min_by(|a, b| away(a).total_cmp(&away(b)));
        nearest.unwrap_or(0)
    }
}

/// The box around what can be seen of the bird, in units.
pub(crate) fn bounds(bird: &Bird) -> Rect {
    Rect::around(bird.outline.extremes.iter().copied())
}

impl Rig {
    pub fn of(bird: &Bird) -> Self {
        Self::corrected(bird, &Fix::default())
    }

    /// Whether the bird is in the air or spreads a wing.
    pub fn seems_to_fly(bird: &Bird) -> bool {
        let has_wings = || Limbs::of(bird).is_some_and(|limbs| !limbs.wings.is_empty());
        bird.about.is_flying() || has_wings()
    }

    /// How often the wings beat in a second. Large birds beat them more slowly. If the species is unknown, they are those with
    /// long wings and a small head, but wings that point at the camera look short. All beat them more slowly than in nature,
    /// because that looks restless, and a film needs at least ten frames for a beat.
    pub fn beats(&self) -> f32 {
        self.pace().0
    }

    /// The same with the reason.
    pub fn pace(&self) -> (f32, Reason) {
        if let Some(mass) = self.mass {
            let in_nature = |mass: f32| libm::powf(mass, -1.0 / 6.0);
            let [light, heavy] = MASS.map(in_nature);
            let share = ((in_nature(mass) - heavy) / (light - heavy)).clamp(0.0, 1.0);
            let rate = SLOWEST + (FASTEST - SLOWEST) * share;
            let size = match mass {
                ..SMALL_BIRD => "Small",
                LARGE_BIRD.. => "Large",
                _ => "Medium-sized",
            };
            let weight = weight(mass);
            let known = format!("{size} bird, {weight}");
            let reason = |so: &str| Reason::new(known.clone(), Source::Species, so);
            let reason = match mass {
                ..SMALL_BIRD => {
                    reason(QUICK_BEATS).because(&format!("it is a small bird (about {weight})"))
                }
                LARGE_BIRD.. => {
                    reason(SLOW_BEATS).because(&format!("it is a large bird (about {weight})"))
                }
                _ => reason(&beats(rate)),
            };
            return (rate, reason);
        }
        let length =
            |wing: &Wing| (wing.wrist - wing.shoulder).length() + (wing.tip - wing.wrist).length();
        let longest = self.wings.iter().map(length).fold(0.0, f32::max);
        let heads = self.head.map_or(0.0, |head| longest / head.radius);
        if heads == 0.0 {
            let rate = (SLOWEST + FASTEST) / 2.0;
            let known = "Wings of unknown length";
            return (rate, Reason::new(known, Source::Chance, beats(rate)));
        }
        let [short, long] = WINGS;
        let share = ((heads - short) / (long - short)).clamp(0.0, 1.0);
        let rate = FASTEST + (SLOWEST - FASTEST) * share;
        let length = format!("{:.0} times as long as its head", heads / 2.0);
        let reason = |size: &str, so: &str| {
            let known = format!("{size} {length}");
            Reason::new(known, Source::Photo, so)
        };
        let reason = match rate {
            ..SLOW => reason("Long wings,", SLOW_BEATS)
                .because("its wings are long compared with its head"),
            QUICK.. => reason("Short wings,", QUICK_BEATS)
                .because("its wings are short compared with its head"),
            _ => reason("Wings", &beats(rate)),
        };
        (rate, reason)
    }

    /// The joints that a person can move, and where they are. A tail that was not found has a tip nevertheless, where it
    /// should be. Birds in flight do not move the tail or the legs.
    pub fn joints(&self) -> Vec<(Joint, Point)> {
        let mut joints = Vec::from_iter(self.head.map(|head| (Joint::Neck, head.neck)));
        for (k, wing) in self.wings.iter().enumerate() {
            joints.push((Joint::Shoulder(k), wing.shoulder));
            joints.push((Joint::Wrist(k), wing.wrist));
            joints.push((Joint::WingTip(k), wing.tip));
        }
        if self.is_flying {
            if self.flaps && self.wings.is_empty() {
                joints.push((Joint::Body, self.body));
            }
            return joints;
        }
        joints.extend(self.tail.map(|tail| (Joint::TailBase, tail.from)));
        let tip = self.tail.map_or_else(
            || self.body - Point::toward(self.axis) * (LEAST_TAIL * self.girth),
            |tail| tail.to,
        );
        joints.push((Joint::TailTip, tip));
        for (k, leg) in self.legs.iter().enumerate() {
            joints.extend(leg.ankle.map(|ankle| (Joint::Ankle(k), ankle)));
            joints.push((Joint::Foot(k), leg.foot));
        }
        joints
    }

    /// One of the legs of a bird on its feet or in the air.
    fn leg(&self, number: usize) -> Option<&Leg> {
        self.legs.iter().chain(&self.trailing).nth(number)
    }

    /// Where a joint is, if the bird has it.
    pub fn at(&self, joint: Joint) -> Option<Point> {
        match joint {
            Joint::Head => Some(self.head?.middle),
            Joint::Bill => self.head?.bill,
            Joint::Hip(k) => Some(self.leg(k)?.hip),
            Joint::Ankle(k) => self.leg(k)?.ankle,
            Joint::Foot(k) => Some(self.leg(k)?.foot),
            Joint::Body => Some(self.body),
            _ => {
                // Nobody can move the tail of a bird in flight, but it has one.
                let tail = self.tail.into_iter();
                let tail =
                    tail.flat_map(|tail| [(Joint::TailBase, tail.from), (Joint::TailTip, tail.to)]);
                let mut known = tail.chain(self.joints());
                known.find(|(own, _)| *own == joint).map(|(_, at)| at)
            }
        }
    }

    /// Its wings could beat, but that would look wrong.
    pub(crate) fn holds_still(&mut self) {
        self.flaps = false;
        self.reasons.retain(|reason| reason.so != ONE_WING);
        for reason in &mut self.reasons {
            if reason.so == WINGS_BEAT {
                *reason = reason.clone().so(GLIDES);
            }
        }
    }

    /// How we know where a joint is.
    pub fn source(&self, joint: Joint) -> Source {
        let mut sources = self.sources.iter();
        let found = sources.find(|(own, _)| *own == joint);
        found.map_or(Source::Outline, |(_, from)| *from)
    }

    /// The joints with what a person has corrected. The others follow from that: what is a tail now is not a leg any more.
    pub fn corrected(bird: &Bird, fix: &Fix) -> Self {
        let shape = Shape::new(bird, &bounds(bird).grown(0.03));
        let about = &bird.about;
        let limbs = Limbs::of(bird);
        let has_wings = limbs.as_ref().is_some_and(|limbs| !limbs.wings.is_empty());
        let seen = |pose: Pose, so: &str| Reason::of_pose(pose, about.pose_sure, so);
        let chosen = |known: &str, so: &str| {
            let why = format!("you chose “{known}”");
            Reason::new(known, Source::Person, so).because(&why)
        };
        let (is_flying, reason) = match (fix.is_flying, about.pose) {
            (Some(true), _) => (true, chosen("Flying", WINGS_BEAT)),
            (Some(false), _) => (false, chosen("Sitting", ON_FEET)),
            (None, Some(pose @ Pose::Flying)) => (true, seen(pose, WINGS_BEAT)),
            (None, _) if has_wings => {
                let sure = limbs.as_ref().map_or(0.0, |limbs| limbs.sure);
                let reason = Reason::new("Spread wings", Source::Photo, WINGS_BEAT).sure(sure);
                (true, reason.because("its wings are spread in your photo"))
            }
            (None, Some(pose)) => (false, seen(pose, ON_FEET)),
            (None, None) => {
                let reason = Reason::new("Pose unclear", Source::Photo, ON_FEET);
                let guess =
                    ". Beaker can't tell from your photo what it was doing, so this is a guess.";
                (false, reason.says(guess))
            }
        };
        // The outline does not tell whether the wings of a bird in flight can be seen.
        let is_spread = limbs.as_ref().is_none_or(|limbs| limbs.is_spread);
        // Wings must not pull along another bird that overlaps this one in the photo.
        let is_alone = about.others == 0;
        let still = match is_flying {
            true if !is_alone => Some((
                "Overlaps another bird",
                "it overlaps another bird in your photo",
            )),
            true if !has_wings && !is_spread && fix.is_flying.is_none() => Some((
                "Its wings are hidden or folded",
                "they are hidden or folded in your photo",
            )),
            _ => None,
        };
        let flaps = is_flying && still.is_none();
        let reasons = match still {
            Some((known, why)) => {
                let still = Reason::new(known, Source::Photo, WINGS_STILL);
                vec![reason.so(GLIDES), still.because(why)]
            }
            None => vec![reason],
        };

        let eyes = about.eyes.iter().filter(|eye| eye.confidence >= SURE_EYE);
        let eyes = Vec::from_iter(eyes.map(|eye| Eye {
            at: bird.to_units(eye.area.center()),
            radius: eye.area.side() / 2.0 / bird.unit,
        }));
        let skull = about.head.map(|head| {
            let size = head.area.size();
            let middle = bird.to_units(head.area.center());
            // The box contains the bill, but the eye is near the middle of the skull.
            let seen = eyes.iter().fold(Point::default(), |sum, eye| sum + eye.at);
            let middle = match eyes.len() {
                0 => middle,
                count => middle * 0.4 + seen / count as f32 * 0.6,
            };
            (middle, 0.46 * size.x.min(size.y) / bird.unit)
        });

        let (body, girth) = body(bird, &shape, skull);
        let from_body = skull.map(|(middle, _)| (middle - body).angle());
        let axis = about.body_angle.or(from_body).unwrap_or(0.0);
        let facing = bird.gaze.or(about.head_angle).unwrap_or(axis);
        let faces_right = Point::toward(facing).x >= 0.0;

        let from_body = shape.grid.paths(&shape.is_in, &[shape.nearest(body)]);
        let head = skull.map(|(middle, radius)| Head {
            middle,
            radius,
            neck: (fix.get(Joint::Neck))
                .or(limbs.as_ref().and_then(|limbs| limbs.neck))
                .unwrap_or_else(|| neck(&shape, &from_body, middle, 0.9 * radius)),
            facing,
            looks_at_us: about.looks_at_us(),
            bill: limbs.as_ref().and_then(|limbs| limbs.bill),
        });
        let mut rig = Self {
            head,
            eyes,
            body,
            girth,
            axis,
            faces_right,
            tail: None,
            legs: Vec::new(),
            trailing: Vec::new(),
            wings: Vec::new(),
            is_flying,
            flaps,
            is_cut: bird.is_cut.contains(&true),
            mass: (about.names.as_ref())
                .and_then(|names| names.traits)
                .map(|traits| traits.mass),
            reasons,
            // The first source that is known for a joint counts.
            sources: fix
                .joints
                .iter()
                .map(|(joint, _)| (*joint, Source::Person))
                .collect(),
        };
        let from_photo = |joints: &mut dyn Iterator<Item = Joint>| {
            Vec::from_iter(joints.map(|joint| (joint, Source::Photo)))
        };
        rig.sources
            .extend(from_photo(&mut [Joint::Head, Joint::Bill].into_iter()));
        if limbs.as_ref().is_some_and(|limbs| limbs.neck.is_some()) {
            rig.sources.push((Joint::Neck, Source::Photo));
        }
        let mut not_tail = is_beyond_neck(bird, &rig, &shape);
        if !is_flying {
            let legs = legs(bird, &rig, &shape);
            // What hangs down and is as thin as a leg is taken for one. If it is the tail, it does not move, but the
            // other way round, a bird would swing its legs.
            let are_legs = legs.iter().filter(|(leg, cells)| {
                let line = leg.to - leg.from;
                let (length, off) = (line.length(), wrap(line.angle() - axis - 180.0).abs());
                let area = cells.len() as f32 * shape.grid.cell * shape.grid.cell;
                let width = area / length / girth;
                let is_long_tail = legs.len() == 1 && off < 12.0 && length > LONG_TAIL * girth;
                width < LEG_WIDTH && !is_long_tail || width < LEGS_WIDTH && off > 35.0
            });
            for k in are_legs.flat_map(|(_, cells)| cells) {
                not_tail[*k] = true;
            }
        }
        rig.tail = match &limbs {
            Some(limbs) => {
                if limbs.tail.is_some() {
                    let joints = [Joint::TailBase, Joint::TailTip];
                    rig.sources.extend(from_photo(&mut joints.into_iter()));
                }
                limbs.tail
            }
            None => tail(&rig, &shape, &from_body, &not_tail),
        };
        if let Some(to) = fix.get(Joint::TailTip) {
            let length = |tail: Line| (tail.from - body).length() / (tail.to - body).length();
            let base = rig.tail.map_or(0.55, length);
            let from = body + (to - body) * base;
            // Whoever drags the tip into the body says that no tail can be seen.
            let is_tail = (to - body).length() > girth;
            rig.tail = is_tail.then_some(Line { from, to });
        }
        if let Some((tail, from)) = rig.tail.as_mut().zip(fix.get(Joint::TailBase)) {
            tail.from = from;
        }
        if let Some(limbs) = limbs.as_ref().filter(|_| is_flying) {
            rig.trailing.clone_from(&limbs.trailing);
            let joints = |k| [Joint::Hip(k), Joint::Ankle(k), Joint::Foot(k)];
            let mut joints = (0..rig.trailing.len()).flat_map(joints);
            rig.sources.extend(from_photo(&mut joints));
        }
        match limbs {
            Some(limbs) if flaps => {
                rig.wings.clone_from(&limbs.wings);
                let joints = |k| [Joint::Shoulder(k), Joint::Wrist(k), Joint::WingTip(k)];
                let mut joints = (0..limbs.wings.len()).flat_map(joints);
                rig.sources.extend(from_photo(&mut joints));
                let others = spread::from_outline(bird, &rig, &limbs, &shape);
                let missing = 2 - rig.wings.len();
                let (found, count) = (rig.wings.len(), others.len().min(missing));
                rig.wings.extend(others.into_iter().take(missing));
                let reason = match (found, count) {
                    (0, 0) => {
                        let so = "They turn around the body as a whole";
                        Reason::new("No joints found in its wings", Source::Outline, so)
                    }
                    (_, 0) => {
                        let (known, so) = match found {
                            1 => ("One wing found", WING_TURNS),
                            _ => ("Both wings found", WINGS_TURN),
                        };
                        Reason::new(known, Source::Photo, so).sure(limbs.sure)
                    }
                    (0, _) => Reason::new("Shape of its wings", Source::Outline, WINGS_TURN),
                    _ => {
                        let known = "One wing found, and the shape of the other one";
                        Reason::new(known, Source::Outline, WINGS_TURN)
                    }
                };
                rig.reasons.push(reason);
                if rig.wings.len() == 1 {
                    let known = "One wing wasn't found";
                    let reason = Reason::new(known, Source::Outline, ONE_WING);
                    let why = "beaker found only one in your photo";
                    rig.reasons.push(reason.because(why));
                }
            }
            _ if is_flying => {}
            limbs => {
                let found = legs(bird, &rig, &shape);
                let found = found.into_iter().map(|(bone, _)| Leg::from(bone));
                rig.legs = match limbs {
                    Some(mut limbs) => {
                        let joints = |k| [Joint::Hip(k), Joint::Ankle(k), Joint::Foot(k)];
                        let mut joints = (0..limbs.legs.len()).flat_map(joints);
                        rig.sources.extend(from_photo(&mut joints));
                        limbs.add_legs(found);
                        limbs.legs
                    }
                    None => found.collect(),
                };
            }
        }
        for (k, leg) in rig.legs.iter_mut().enumerate() {
            leg.ankle = leg.ankle.map(|at| fix.get(Joint::Ankle(k)).unwrap_or(at));
            leg.foot = fix.get(Joint::Foot(k)).unwrap_or(leg.foot);
        }
        for (k, wing) in rig.wings.iter_mut().enumerate() {
            wing.shoulder = fix.get(Joint::Shoulder(k)).unwrap_or(wing.shoulder);
            wing.wrist = fix.get(Joint::Wrist(k)).unwrap_or(wing.wrist);
            wing.tip = fix.get(Joint::WingTip(k)).unwrap_or(wing.tip);
        }
        rig.body = fix.get(Joint::Body).unwrap_or(body);
        rig
    }
}

/// How often the wings beat, in words.
pub(crate) fn beats(rate: f32) -> String {
    format!("Beats its wings {rate:.1} times a second")
}

/// The largest circle in the bird that is not on its head.
fn body(bird: &Bird, shape: &Shape, skull: Option<(Point, f32)>) -> (Point, f32) {
    let deep = |k: usize| {
        let at = shape.grid.center(k);
        let is_head = skull.is_some_and(|(middle, radius)| (at - middle).length() < 1.25 * radius);
        // Of places that are equally wide, the one near the center of mass is chosen.
        let depth = -bird.outline.distance(at) - 0.03 * at.length();
        (at, if is_head { depth - 1.0 } else { depth })
    };
    let all = (0..shape.grid.len()).map(deep);
    let deepest = all.max_by(|a, b| a.1.total_cmp(&b.1));
    let middle = deepest.map_or(Point::default(), |(at, _)| at);
    (middle, (-bird.outline.distance(middle)).max(0.05))
}

/// The point at this distance from the middle of the head on the shortest way to the body.
fn neck(shape: &Shape, from_body: &[f32], middle: Point, distance: f32) -> Point {
    let grid = &shape.grid;
    let mut k = shape.nearest(middle);
    if !from_body[k].is_finite() {
        return middle;
    }
    while (grid.center(k) - middle).length() < distance {
        let next = grid.around(k).filter(|&next| shape.is_in[next]);
        let next = next.min_by(|&a, &b| from_body[a].total_cmp(&from_body[b]));
        match next.filter(|&next| from_body[next] < from_body[k]) {
            Some(next) => k = next,
            None => break,
        }
    }
    grid.center(k)
}

/// The cells of the head, and of what is only connected to the body through it, such as the bill.
pub(crate) fn is_beyond_neck(bird: &Bird, rig: &Rig, shape: &Shape) -> Vec<bool> {
    let grid = &shape.grid;
    let Some(head) = rig.head else {
        return vec![false; grid.len()];
    };
    let from_middle = |k: usize| (grid.center(k) - head.middle).length();
    let is_apart = |k: usize| shape.is_in[k] && from_middle(k) > CUT_AT * head.radius;
    let (piece, sizes) = grid.pieces(&Vec::from_iter((0..grid.len()).map(is_apart)));
    // The circle can also cut the body in two, or touch its middle if the head lies on the breast. What is much larger than
    // the head is not a crest or a bill.
    let skull = PI * head.radius * head.radius / (grid.cell * grid.cell);
    let largest = (0..sizes.len()).max_by_key(|&number| sizes[number]);
    let body = piece[shape.nearest(rig.body)];
    let is_body = |number: usize| {
        let is_large = sizes[number] as f32 > LARGE * skull;
        is_large || Some(number) == largest || Some(number) == body
    };
    // A short bill may still be connected to the throat then. It is thin, and in front of the eye. A bill that points down
    // has the edge of the shoulder in front of it, so it only reaches as far as the detector has seen it.
    let seen = bird.about.bill.map(|Part { area, .. }| {
        let from = bird.to_units(Point::new(area.left, area.top));
        let to = bird.to_units(Point::new(area.right, area.bottom));
        let area = Rect {
            left: from.x,
            top: from.y,
            right: to.x,
            bottom: to.y,
        };
        area.grown(0.3 * head.radius)
    });
    let front = Point::toward(head.facing);
    let is_bill = |k: usize| {
        let at = grid.center(k);
        let off = at - head.middle;
        let aside = (off - front * off.dot(front)).length();
        let is_thin = -bird.outline.distance(at) < BILL * head.radius;
        let is_in_front = off.dot(front) > 0.0 && aside < 2.0 * BILL * head.radius;
        let is_seen = seen.map_or(off.length() < 4.0 * head.radius, |area| area.contains(at));
        !head.looks_at_us && is_in_front && is_thin && is_seen
    };
    let mut is_near = vec![false; grid.len()];
    for k in (0..grid.len()).filter(|&k| from_middle(k) < CUT_AT * head.radius + 1.5 * grid.cell) {
        if let Some(number) = piece[k] {
            is_near[number] = true;
        }
    }
    let is_beyond = |k: usize| {
        let is_other = piece[k].is_some_and(|number| is_near[number] && !is_body(number));
        shape.is_in[k] && (from_middle(k) < head.radius || is_other || is_bill(k))
    };
    (0..grid.len()).map(is_beyond).collect()
}

fn tail(rig: &Rig, shape: &Shape, from_body: &[f32], not_tail: &[bool]) -> Option<Line> {
    let grid = &shape.grid;
    let away = Point::toward(rig.axis + 180.0);
    let across = Point::new(-away.y, away.x);
    let cells = (0..grid.len()).filter(|&k| from_body[k].is_finite() && !not_tail[k]);
    let far = |k: &usize| {
        let at = grid.center(*k) - rig.body;
        at.dot(away) - 0.7 * at.dot(across).abs()
    };
    let tip = grid.center(cells.clone().max_by(|a, b| far(a).total_cmp(&far(b)))?);
    let line = tip - rig.body;
    let length = line.length();
    if length < LEAST_TAIL * rig.girth {
        return None;
    }
    // The width of the bird at each place between the body and the tip.
    const PLACES: usize = 40;
    let (along, across) = (line.unit(), Point::new(-line.y, line.x).unit());
    let mut widths = [0.0_f32; PLACES];
    for k in cells {
        let at = grid.center(k) - rig.body;
        let place = at.dot(along) / length * PLACES as f32;
        if place >= 0.0 && (place as usize) < PLACES && at.dot(across).abs() < 1.1 * rig.girth {
            widths[place as usize] += grid.cell * grid.cell / (length / PLACES as f32);
        }
    }
    let narrow = widths.iter().position(|width| *width < 1.0 * rig.girth);
    let base = narrow.unwrap_or(PLACES) as f32 / PLACES as f32;
    let from = rig.body + line * base.clamp(0.4, 0.72);
    Some(Line { from, to: tip })
}

/// The legs, and the cells of each.
pub(crate) fn legs(bird: &Bird, rig: &Rig, shape: &Shape) -> Vec<(Line, Vec<usize>)> {
    let grid = &shape.grid;
    let thin = THIN * rig.girth;
    // What remains if a disc is moved around everywhere inside the bird is thick.
    let deep =
        Vec::from_iter((0..grid.len()).filter(|&k| -bird.outline.distance(grid.center(k)) > thin));
    let mut is_thick = vec![false; grid.len()];
    let reach = (thin / grid.cell).ceil() as i32;
    let reach = reach.min(grid.columns.max(grid.rows) as i32);
    // Find the width of each row of the disc once, then stamp it at every center.
    let rows = (-reach..=reach).filter_map(|dy| {
        let inside =
            |&dx: &i32| Point::new(dx as f32, dy as f32).length() * grid.cell <= thin * 1.15;
        Some((dy, (0..=reach).rev().find(inside)? as usize))
    });
    let rows = Vec::from_iter(rows);
    for k in deep {
        let (x, y) = (k % grid.columns, k / grid.columns);
        for &(dy, half) in &rows {
            let row = y as i32 + dy;
            if (0..grid.rows as i32).contains(&row) {
                let start = row as usize * grid.columns;
                let left = x.saturating_sub(half);
                let right = (x + half).min(grid.columns - 1);
                is_thick[start + left..=start + right].fill(true);
            }
        }
    }
    let is_head = is_beyond_neck(bird, rig, shape);
    let is_thin =
        Vec::from_iter((0..grid.len()).map(|k| shape.is_in[k] && !is_thick[k] && !is_head[k]));
    let (piece, sizes) = grid.pieces(&is_thin);
    let mut found = Vec::new();
    for number in 0..sizes.len() {
        let cells = Vec::from_iter((0..grid.len()).filter(|&k| piece[k] == Some(number)));
        let is_joint = |k: &usize| {
            grid.around(*k)
                .any(|next| is_thick[next] && shape.is_in[next])
        };
        let joints = Vec::from_iter(cells.iter().copied().filter(is_joint));
        if joints.is_empty() {
            continue;
        }
        let sum = joints
            .iter()
            .fold(Point::default(), |sum, &k| sum + grid.center(k));
        let hip = sum / joints.len() as f32;
        let length = |k: &usize| (grid.center(*k) - hip).length();
        let Some(foot) = cells
            .iter()
            .copied()
            .max_by(|a, b| length(a).total_cmp(&length(b)))
        else {
            continue;
        };
        let foot = grid.center(foot);
        let slant = wrap((foot - hip).angle() - 90.0).abs();
        let is_long = (foot - hip).length() > LEAST_LEG;
        let is_low = foot.y > rig.body.y + 0.6 * rig.girth;
        let is_tail = rig.tail.is_some_and(|tail| {
            // A wide tail has two corners, which are short.
            let is_short = (foot - hip).length() < CORNER * rig.girth;
            let (line, off) = (tail.to - tail.from, hip - tail.from);
            let along = off.dot(line.unit());
            if is_short && along > 0.0 && (off - line.unit() * along).length() < 0.8 * rig.girth {
                return true;
            }
            let near = cells.iter().map(|&k| (grid.center(k) - tail.to).length());
            near.fold(f32::INFINITY, f32::min) < 2.0 * grid.cell
        });
        if slant < LEG_SLANT && is_long && is_low && !is_tail {
            found.push((
                Line {
                    from: hip,
                    to: foot,
                },
                cells,
            ));
        }
    }
    found
}
