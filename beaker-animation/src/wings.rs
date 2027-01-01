//! How spread wings beat. Each wing turns around the long axis of the body, which the photo shows from one side only. So we
//! estimate how the bird is turned to the camera, and then every place on the wing goes where the camera would see it.
//!
//! A wing that points across the line of sight only gets shorter when it is raised or lowered. The shorter it already looks
//! compared with its real length, the more its tip goes up and down. If the bird flies toward the camera, the wings turn in
//! the plane of the picture.

use beaker_collage::geometry::Point;
use beaker_collage::Bird;

use crate::limbs::{Limbs, Wing};
use crate::reason::{Reason, Source};
use crate::rig::{is_beyond_neck, Rig, Shape};
use crate::skin::smooth;

/// A wing is probably a little longer than the longer one of the two looks, and more so if only one can be seen.
const LONGER: [f32; 2] = [1.15, 1.08];
/// The body from the neck to the base of the tail in lengths of a wing. If it looks shorter, the bird flies toward the
/// camera or away. It is the lower quartile of labeled birds, because many of them are turned a little.
const BODY: f32 = 0.3;
/// How high the middle of a beat is, in degrees.
const MIDDLE: f32 = 8.0;
/// The inner part of a wing does not go as far as the outer one.
const INNER_SHARE: f32 = 0.85;

/// How far wings can go before they look broken. The limits were chosen with the answers of people and models who judged
/// frames of birds from the training photos (`docs/animation.md`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// How far a wing goes up or down from the middle of its beat, in degrees.
    swing: f32,
    /// It keeps at least this part of its area in the photo. Where nothing is left of it, it would turn over, and we would
    /// have to show its other side.
    area: f32,
    /// It never looks shorter than this part of the longer wing in the photo.
    short: f32,
    /// Its parts get at most this many times as long, because the feathers would be blurred.
    long: f32,
    /// Neighbors in the mesh move at most this far apart, in units.
    pub torn: f32,
}

/// For a beat that goes on for a long time, and for the first ones of a bird that leaves the ground.
pub(crate) const CALM: Limits = Limits {
    swing: 32.0,
    area: 0.4,
    short: 0.6,
    long: 1.3,
    torn: 0.12,
};
pub(crate) const STRONG: Limits = Limits {
    swing: 45.0,
    area: 0.4,
    short: 0.7,
    long: 1.6,
    torn: 0.12,
};
/// How far the tip of a wing goes in the picture in a calm beat if possible, as a part of its length, and the least that is
/// worth moving it.
const SEEN: f32 = 0.4;
const HARDLY_SEEN: f32 = 0.25;
/// Seen from below, a wing gets this much shorter if it goes up, because that is away from the camera.
const FARTHER_AWAY: f32 = 0.12;
/// Feathers beyond the tip belong to it up to this length of the outer part.
const BEYOND: f32 = 1.2;

/// A wing of which only the outline is known is at least this long, compared with the other wing, or in units if both are
/// not known.
const LEAST: [f32; 2] = [0.4, 0.5];
/// Its wrist is this far from the body, as a part of its length.
const INNER: f32 = 0.4;
/// It is a tail instead if it begins this far back on the body, as a part of its length, and goes straight on. The second
/// number is the cosine of 18 degrees.
const BEHIND: f32 = 0.7;
const STRAIGHT: f32 = 0.95;

/// The direction in which the feathers of a part of a wing point: along the body if that is possible.
fn chord(part: Point, axis: Point) -> Point {
    let part = part.unit();
    let mut aside = Point::new(-part.y, part.x);
    if aside.dot(axis) < 0.0 {
        aside = -aside;
    }
    let off = cross(part, axis).abs();
    (axis + aside * (2.0 * (0.7 - off).max(0.0))).unit()
}

fn cross(a: Point, b: Point) -> f32 {
    a.x * b.y - a.y * b.x
}

/// A part of a wing, in the photo and a quarter of a turn above it.
#[derive(Debug, Clone, Copy)]
struct Part {
    now: Point,
    above: Point,
}

impl Part {
    fn turned(&self, degrees: f32) -> Point {
        let turned = Point::toward(degrees);
        self.now * turned.x + self.above * turned.y
    }
}

/// How the wings of a bird beat.
#[derive(Debug, Clone, Default)]
pub struct Beat {
    parts: Vec<[Part; 2]>,
    /// The lowest and the highest angle, compared with the photo, for calm and for strong beats.
    ranges: [[f32; 2]; 2],
    /// Why they go so far, see [`Beat::within`].
    pub reason: Option<Reason>,
}

impl Beat {
    pub fn new(rig: &Rig) -> Self {
        let wings = &rig.wings;
        if wings.is_empty() {
            return Self::default();
        }
        let [front, base] = Trunk::new(rig).lines[1];
        let axis = (front - base).unit();
        let lengths = |part: fn(&Wing) -> Point| {
            let longest = wings.iter().map(|wing| part(wing).length());
            longest.fold(0.0, f32::max) * LONGER[usize::from(wings.len() > 1)]
        };
        let own: [fn(&Wing) -> Point; 2] = [|w| w.wrist - w.shoulder, |w| w.tip - w.wrist];
        let real = own.map(lengths);
        let whole = real[0] + real[1];
        // How much of the length of the body can be seen, and how much of it points to the camera.
        let shown = ((front - base).length() / (BODY * whole)).min(1.0);
        // A body that is seen from the front can look long nevertheless.
        let looks_at_us = rig.head.is_some_and(|head| head.looks_at_us);
        // And if it flies up or down in the picture, wings that go up look more natural than wings that get shorter.
        let shown = shown
            * if looks_at_us {
                0.4
            } else {
                1.0 - 0.3 * axis.y.abs()
            };
        let depth = (1.0 - shown * shown).sqrt();
        let up = Point::new(axis.y, -axis.x);
        let up = if up.y > 0.0 { -up } else { up };
        // The camera is right above or below a bird whose wings point away from each other, across the body.
        let across = Vec::from_iter(wings.iter().map(|wing| (wing.tip - wing.shoulder).dot(up)));
        let below = match across[..] {
            [a, b] if a * b < 0.0 => a.abs().min(b.abs()) / whole * shown,
            _ => 0.0,
        };
        let below = smooth((below - 0.3) / 0.3);
        let middle = wings.iter().map(|wing| wing.tip.x).sum::<f32>() / wings.len() as f32;
        let parts = wings.iter().map(|wing| {
            // On which side of the picture the wing is.
            let side = match wings.len() {
                1 => wing.tip.x - wing.shoulder.x,
                _ => wing.tip.x - middle,
            };
            [0, 1].map(|k| {
                let now = own[k](wing);
                let hidden = (real[k] * real[k] - now.dot(now)).max(0.0).sqrt();
                let around = Point::new(now.y, -now.x) * side.signum();
                let beside = up * (hidden * shown * (1.0 - below));
                Part {
                    now,
                    above: beside + around * depth - now * (FARTHER_AWAY * below),
                }
            })
        });
        let parts = Vec::from_iter(parts);
        // The part of its area that each part of a wing has at an angle.
        let area = |part: &Part, degrees: f32| {
            let chord = chord(part.now, axis);
            cross(part.turned(degrees), chord) / cross(part.now, chord)
        };
        let least_area = |degrees: f32| {
            let areas = parts.iter().flatten().map(|part| area(part, degrees));
            areas.fold(f32::INFINITY, f32::min)
        };
        let length = |wing: &[Part; 2], degrees: f32| {
            (wing[0].turned(degrees) + wing[1].turned(degrees)).length()
        };
        let longest = parts
            .iter()
            .map(|wing| length(wing, 0.0))
            .fold(0.0, f32::max);
        let can_be = |degrees: f32, limits: &Limits| {
            let is_long =
                |part: &Part| part.turned(degrees).length() > limits.long * part.now.length();
            // A wing that is shorter in the photo must not get much shorter.
            let is_short = |wing: &[Part; 2]| {
                length(wing, degrees) < (limits.short * longest).min(0.9 * length(wing, 0.0))
            };
            least_area(degrees) > limits.area
                && !parts.iter().any(is_short)
                && !parts.iter().flatten().any(is_long)
        };
        let until = |step: f32, limits: &Limits| {
            let steps = (1..=60).map(|k| step * k as f32);
            let possible = steps.take_while(|angle| can_be(*angle, limits));
            possible.last().unwrap_or(0.0)
        };
        let heights = wings.iter().map(|wing| wing.shoulder.y - wing.tip.y);
        let height = heights.sum::<f32>() / wings.len() as f32 / whole;
        let raised = libm::asinf(height.clamp(-1.0, 1.0)).to_degrees() * (1.0 - below);
        let ranges = [CALM, STRONG].map(|limits| {
            let aim = [
                MIDDLE - raised - limits.swing,
                MIDDLE - raised + limits.swing,
            ];
            // The photo is a part of the beat.
            let [lowest, highest] = [until(-2.0, &limits), until(2.0, &limits)];
            [aim[0].min(0.0).max(lowest), aim[1].max(0.0).min(highest)]
        });
        Self {
            ranges,
            parts,
            reason: None,
        }
    }

    /// The angles of a beat that can be made without tearing the picture. `free` is how much of a calm and of a strong beat
    /// that is, from 0 to 1.
    ///
    /// Seen from below, wings hardly move in the picture, and look as if they trembled. So a calm beat of such a bird goes
    /// further, but not beyond a strong one. If even that can't be seen, the wings hold still.
    pub fn within(mut self, free: [f32; 2]) -> Self {
        for (range, free) in self.ranges.iter_mut().zip(free) {
            *range = range.map(|angle| angle * free);
        }
        let [calm, strong] = self.ranges;
        if self.seen(strong) < self.seen(calm) {
            self.ranges[1] = calm;
        }
        let further = |k| between(calm, self.ranges[1], k as f32 / 10.0);
        let enough = (0..10).find(|k| self.seen(further(*k)) >= SEEN);
        self.ranges[0] = enough.map_or(self.ranges[1], further);
        let [low, high] = self.ranges[0];
        let (known, so) = if self.seen(self.ranges[0]) < HARDLY_SEEN {
            self.ranges = [[0.0; 2]; 2];
            let so = "Glides, because a beat would hardly show or look torn";
            ("Its wings can hardly move in this view", so.into())
        } else if enough == Some(0) {
            let so = format!("They beat through {:.0} degrees", high - low);
            ("Its wings show well in this view", so)
        } else {
            let so = format!(
                "They beat further, through {:.0} degrees, so that it shows",
                high - low
            );
            ("Its wings hardly change in this view", so)
        };
        self.reason = (!self.parts.is_empty()).then(|| Reason::new(known, Source::Photo, so));
        self
    }

    /// How far the tip of a wing goes in the picture between two angles, as a part of the length of the longer wing.
    fn seen(&self, range: [f32; 2]) -> f32 {
        let tip = |wing: &[Part; 2], degrees: f32| {
            wing[0].turned(INNER_SHARE * degrees) + wing[1].turned(degrees)
        };
        let ways = self.parts.iter().map(|wing| {
            let [low, high] = range.map(|degrees| tip(wing, degrees));
            (high - low).length()
        });
        let lengths = self.parts.iter().map(|wing| tip(wing, 0.0).length());
        ways.fold(0.0, f32::max) / lengths.fold(1e-3, f32::max)
    }

    /// Whether the wings move at all.
    pub fn is_visible(&self) -> bool {
        self.ranges != [[0.0; 2]; 2]
    }

    /// How far the wrist of each wing goes, and how far its tip goes in addition. `waves` go from -1 to 1, for the inner and
    /// the outer part, and `share` is how much of the beat there is, up to 2 for the strongest one.
    pub fn moves(&self, waves: [f32; 2], share: f32) -> Vec<[Point; 2]> {
        let [calm, strong] = self.ranges;
        let [least, most] = between(calm, strong, (share - 1.0).clamp(0.0, 1.0));
        let share = share.min(1.0);
        let angles = [INNER_SHARE, 1.0]
            .into_iter()
            .zip(waves)
            .map(|(part, wave)| {
                share * ((least + most) / 2.0 + (most - least) / 2.0 * wave * part)
            });
        let angles = Vec::from_iter(angles);
        let moved = |parts: &[Part; 2]| [0, 1].map(|k| parts[k].turned(angles[k]) - parts[k].now);
        self.parts.iter().map(moved).collect()
    }
}

fn between(from: [f32; 2], to: [f32; 2], share: f32) -> [f32; 2] {
    [0, 1].map(|k| from[k] + (to[k] - from[k]) * share)
}

/// How far out on a wing a point is.
pub(crate) struct Span {
    wing: Wing,
    chords: [Point; 2],
    /// The part of the inner wing that is on the body, and does not move.
    hinge: f32,
}

impl Span {
    pub fn new(wing: Wing, axis: Point, hinge: f32) -> Self {
        let chord = |part: Point| chord(part, axis);
        Self {
            chords: [
                chord(wing.wrist - wing.shoulder),
                chord(wing.tip - wing.wrist),
            ],
            wing,
            hinge: hinge.min(0.6),
        }
    }

    /// From 0 at the body to 1 at the wrist, and from 0 there to 1 at the tip.
    pub fn at(&self, p: Point) -> [f32; 2] {
        let Wing {
            shoulder,
            wrist,
            tip,
        } = self.wing;
        let along = |from: Point, to: Point, chord: Point| {
            let whole = cross(to - from, chord);
            cross(p - from, chord) / if whole.abs() < 1e-4 { 1e-4 } else { whole }
        };
        let inner = along(shoulder, wrist, self.chords[0]);
        let outer = along(wrist, tip, self.chords[1]);
        let is_outer = smooth((inner - 0.6) / 0.4);
        let inner = ((inner - self.hinge) / (1.0 - self.hinge)).clamp(0.0, 1.0);
        [inner, outer.clamp(0.0, BEYOND) * is_outer]
    }
}

/// How far a point is from a line between two others.
pub(crate) fn from_line(p: Point, [from, to]: [Point; 2]) -> f32 {
    let (line, off) = (to - from, p - from);
    let along = (off.dot(line) / line.dot(line).max(1e-6)).clamp(0.0, 1.0);
    (off - line * along).length()
}

impl Wing {
    fn distance(&self, p: Point) -> f32 {
        let inner = from_line(p, [self.shoulder, self.wrist]);
        inner.min(from_line(p, [self.wrist, self.tip]))
    }
}

/// The head, the body and the tail, which the wings do not move.
struct Trunk {
    /// The lines along the neck, the back and the tail.
    lines: [[Point; 2]; 3],
    /// Half of its width.
    half: f32,
}

impl Trunk {
    fn new(rig: &Rig) -> Self {
        let back = Point::toward(rig.axis + 180.0) * rig.girth;
        let front = rig.head.map_or(rig.body - back, |head| head.neck);
        let base = rig.tail.map_or(rig.body + back, |tail| tail.from);
        let tip = rig.tail.map_or(base, |tail| tail.to);
        let head = rig.head.map_or(front, |head| head.middle);
        // The largest circle in a bird with spread wings can be wider than its body.
        let shoulders = rig
            .wings
            .iter()
            .map(|wing| from_line(wing.shoulder, [front, base]));
        let half = shoulders.fold(0.0, f32::max);
        Self {
            lines: [[head, front], [front, base], [base, tip]],
            half: half.clamp(0.25 * rig.girth, 0.6 * rig.girth),
        }
    }

    fn distance(&self, p: Point) -> f32 {
        let all = self.lines.map(|line| from_line(p, line));
        all.into_iter().fold(f32::INFINITY, f32::min)
    }
}

/// For each wing where its feathers are, and which cells of the grid certainly belong to it (1) or not (0). A wing that is
/// beside the head or the bill in the picture must not pull it along.
pub(crate) fn fields(rig: &Rig, shape: &Shape, is_head: &[bool]) -> Vec<(Span, Vec<Option<f32>>)> {
    let trunk = Trunk::new(rig);
    let [front, base] = trunk.lines[1];
    let field = |(number, wing): (usize, &Wing)| {
        let other = rig.wings.iter().enumerate().find(|(k, _)| *k != number);
        let fixed = |k: usize| {
            shape.is_in[k].then_some(())?;
            let at = shape.grid.center(k);
            let (own, body) = (wing.distance(at), trunk.distance(at));
            let is_other = other.is_some_and(|(_, other)| other.distance(at) < 0.6 * own);
            if is_other || body < trunk.half || is_head[k] {
                return Some(0.0);
            }
            (own < 0.6 * body).then_some(1.0)
        };
        let hinge = 0.3 * trunk.half / (wing.wrist - wing.shoulder).length().max(1e-3);
        let span = Span::new(*wing, (front - base).unit(), hinge);
        (span, (0..shape.grid.len()).map(fixed).collect())
    };
    rig.wings.iter().enumerate().map(field).collect()
}

/// Wings of which the detector has not found the joints, longest first: what is on neither the head, the body, the tail nor
/// a known wing.
pub(crate) fn from_outline(bird: &Bird, rig: &Rig, limbs: &Limbs, shape: &Shape) -> Vec<Wing> {
    let grid = &shape.grid;
    let trunk = Trunk::new(rig);
    let [front, base] = trunk.lines[1];
    let is_head = is_beyond_neck(bird, rig, shape);
    let known = rig
        .wings
        .iter()
        .map(|wing| (wing.tip - wing.shoulder).length());
    let least = match known.fold(0.0, f32::max) {
        0.0 => LEAST[1],
        longest => LEAST[0] * longest,
    };
    // A shoulder is on the body, which is near both wings.
    let outer = rig.wings.iter().map(|wing| Wing {
        shoulder: (wing.shoulder + wing.wrist) / 2.0,
        ..*wing
    });
    let outer = Vec::from_iter(outer);
    let is_free = |k: usize| {
        let at = grid.center(k);
        let away = trunk.distance(at);
        let is_known = outer.iter().any(|wing| wing.distance(at) < away);
        shape.is_in[k] && !is_head[k] && away > trunk.half && !is_known
    };
    let is_free = Vec::from_iter((0..grid.len()).map(is_free));
    let on_trunk = |k: &usize| shape.is_in[*k] && trunk.distance(grid.center(*k)) <= trunk.half;
    let from_trunk = grid.paths(
        &shape.is_in,
        &Vec::from_iter((0..grid.len()).filter(on_trunk)),
    );
    let (piece, sizes) = grid.pieces(&is_free);
    let wing = |number: usize| {
        let cells = (0..grid.len()).filter(|&k| piece[k] == Some(number));
        let cells = cells.filter(|&k| from_trunk[k].is_finite());
        let tip = cells.max_by(|&a, &b| from_trunk[a].total_cmp(&from_trunk[b]))?;
        let length = from_trunk[tip];
        let (mut k, mut wrist) = (tip, tip);
        // The shortest way back to the body.
        while from_trunk[k] > 0.0 {
            let next = grid
                .touching(k)
                .filter(|&next| from_trunk[next] < from_trunk[k]);
            k = next.min_by(|&a, &b| from_trunk[a].total_cmp(&from_trunk[b]))?;
            if from_trunk[k] >= INNER * length {
                wrist = k;
            }
        }
        let [shoulder, wrist, tip] = [k, wrist, tip].map(|k| grid.center(k));
        // A long tail goes on where the body ends.
        let back = base - front;
        let is_behind = (shoulder - front).dot(back) > BEHIND * back.dot(back);
        let is_tail = is_behind && (tip - shoulder).unit().dot(back.unit()) > STRAIGHT;
        let is_wing = length > least && !limbs.is_other_tip(tip) && !is_tail;
        is_wing.then_some((
            length,
            Wing {
                shoulder,
                wrist,
                tip,
            },
        ))
    };
    let mut wings = Vec::from_iter((0..sizes.len()).filter_map(wing));
    wings.sort_by(|a, b| b.0.total_cmp(&a.0));
    wings.into_iter().map(|(_, wing)| wing).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wing(shoulder: [f32; 2], wrist: [f32; 2], tip: [f32; 2]) -> Wing {
        let [shoulder, wrist, tip] = [shoulder, wrist, tip].map(|[x, y]| Point::new(x, y));
        Wing {
            shoulder,
            wrist,
            tip,
        }
    }

    fn beat(wings: [Wing; 2], neck: Point, tail: Point) -> Beat {
        let body = (neck + tail) / 2.0;
        Beat::new(&Rig {
            head: Some(crate::rig::Head {
                middle: neck,
                radius: 0.1,
                neck,
                facing: 0.0,
                looks_at_us: false,
                bill: None,
            }),
            eyes: Vec::new(),
            body,
            girth: 0.3,
            axis: (neck - tail).angle(),
            faces_right: true,
            tail: Some(crate::rig::Line {
                from: tail,
                to: tail,
            }),
            legs: Vec::new(),
            trailing: Vec::new(),
            wings: wings.to_vec(),
            is_flying: true,
            flaps: true,
            is_cut: false,
            mass: None,
            sources: Vec::new(),
            reasons: Vec::new(),
        })
    }

    #[test]
    fn wings_turn_in_the_picture_if_the_bird_flies_toward_us() {
        let wings = [
            wing([0.1, 0.0], [0.6, 0.0], [1.4, 0.0]),
            wing([-0.1, 0.0], [-0.6, 0.0], [-1.4, 0.0]),
        ];
        let beat = beat(wings, Point::default(), Point::default());
        for (wave, is_up) in [(1.0, true), (-1.0, false)] {
            let [right, left] = beat.moves([wave; 2], 1.0)[..] else {
                panic!("two wings")
            };
            let [right, left] = [right, left].map(|[wrist, tip]| wrist + tip);
            assert_eq!(right.y < -0.3, is_up, "{right:?}");
            assert_eq!(left.y < -0.3, is_up, "{left:?}");
            assert!((right.x + left.x).abs() < 1e-4 && right.x < 0.0);
        }
    }

    #[test]
    fn wings_that_are_seen_from_below_get_shorter_together() {
        let wings = [
            wing([0.0, 0.1], [0.0, 0.6], [0.0, 1.4]),
            wing([0.0, -0.1], [0.0, -0.6], [0.0, -1.4]),
        ];
        let beat = beat(wings, Point::new(0.3, 0.0), Point::new(-0.4, 0.0));
        let nothing = beat.moves([1.0; 2], 0.0);
        assert!(nothing.iter().flatten().all(|off| off.length() < 1e-5));
        let [one, other] = beat.moves([1.0; 2], 1.0)[..] else {
            panic!("two wings")
        };
        let [one, other] = [one, other].map(|[wrist, tip]| wrist + tip);
        assert!(one.y < -0.2 && other.y > 0.2, "{one:?} {other:?}");
        assert!(one.x.abs() < 1e-4 && (one.y + other.y).abs() < 1e-4);
    }

    #[test]
    fn wings_hold_still_if_a_beat_would_hardly_show() {
        let wings = [
            wing([0.1, 0.0], [0.6, 0.0], [1.4, 0.0]),
            wing([-0.1, 0.0], [-0.6, 0.0], [-1.4, 0.0]),
        ];
        let beats = |free| {
            let beat = beat(wings, Point::default(), Point::default()).within(free);
            let reason = beat.reason.as_ref().unwrap();
            (beat.is_visible(), reason.known.clone(), reason.so.clone())
        };
        let (is_visible, known, so) = beats([1.0; 2]);
        assert!(is_visible && known.ends_with("show well in this view") && so.contains("beat"));
        let (is_visible, known, so) = beats([0.1; 2]);
        assert!(!is_visible && known.contains("hardly move") && so.starts_with("Glides"));
    }

    #[test]
    fn a_span_goes_from_the_body_to_the_tip() {
        let own = wing([0.1, 0.0], [0.6, -0.2], [1.4, 0.1]);
        let span = Span::new(own, Point::new(0.0, -1.0), 0.2);
        let near = |p: Point, expected: [f32; 2]| {
            let is = span.at(p);
            let off = [is[0] - expected[0], is[1] - expected[1]];
            assert!(off.iter().all(|off| off.abs() < 0.02), "{is:?} at {p:?}");
        };
        near(own.shoulder, [0.0, 0.0]);
        near(own.wrist, [1.0, 0.0]);
        near(own.tip, [1.0, 1.0]);
        // The rear edge moves with the front edge.
        near(Point::new(0.6, 0.4), [1.0, 0.0]);
        near(Point::new(1.0, 0.4), [1.0, 0.5]);
    }
}
