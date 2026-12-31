//! How spread wings beat. Each wing turns around the long axis of the body, which the photo shows from one side only. So we
//! estimate how the bird is turned to the camera, and then every place on the wing goes where the camera would see it.
//!
//! A wing that points across the line of sight only gets shorter when it is raised or lowered. The shorter it already looks
//! compared with its real length, the more its tip goes up and down. If the bird flies toward the camera, the wings turn in
//! the plane of the picture.

use beaker_collage::geometry::Point;
use beaker_collage::Bird;

use crate::limbs::{Limbs, Wing};
use crate::rig::{is_beyond_neck, Rig, Shape};
use crate::skin::smooth;

/// A wing is probably a little longer than the longer one of the two looks, and more so if only one can be seen.
const LONGER: [f32; 2] = [1.15, 1.08];
/// The body from the neck to the base of the tail in lengths of a wing. If it looks shorter, the bird flies toward the
/// camera or away. It is the lower quartile of labeled birds, because many of them are turned a little.
const BODY: f32 = 0.3;
/// How far a wing goes up or down from the middle of its beat, in degrees, and how high that middle is.
const SWING: f32 = 32.0;
const MIDDLE: f32 = 8.0;
/// The outer part of the wing goes farther than the inner one.
const FARTHER: f32 = 1.15;
/// While it beats, a wing takes at least this part of its area in the photo, and gets at most this many times as long.
/// Otherwise, its feathers would become a line, or blurred.
const LEAST_AREA: f32 = 0.6;
const LONGEST: f32 = 1.3;
/// Seen from below, a wing gets this much shorter if it goes up, because that is away from the camera.
const FARTHER_AWAY: f32 = 0.12;
/// Feathers beyond the tip belong to it up to this length of the outer part.
const BEYOND: f32 = 1.2;

/// A wing of which only the outline is known is at least this long, compared with the other wing, or in units if both are
/// not known.
const LEAST: [f32; 2] = [0.4, 0.5];
/// Its wrist is this far from the body, as a part of its length.
const INNER: f32 = 0.4;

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
    /// The lowest and the highest angle, compared with the photo.
    range: [f32; 2],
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
        let can_be = |degrees: f32| {
            parts.iter().flatten().all(|part| {
                let (chord, then) = (chord(part.now, axis), part.turned(degrees));
                cross(then, chord) / cross(part.now, chord) > LEAST_AREA
                    && then.length() < LONGEST * part.now.length()
            })
        };
        let until = |step: f32| {
            let steps = (1..=40).map(|k| step * k as f32);
            let possible = steps.take_while(|angle| can_be(*angle));
            possible.last().unwrap_or(0.0)
        };
        let most = [until(-2.0), until(2.0)];
        let heights = wings.iter().map(|wing| wing.shoulder.y - wing.tip.y);
        let height = heights.sum::<f32>() / wings.len() as f32 / whole;
        let raised = libm::asinf(height.clamp(-1.0, 1.0)).to_degrees() * (1.0 - below);
        let aim = [MIDDLE - raised - SWING, MIDDLE - raised + SWING];
        // The photo is a part of the beat.
        let range = [aim[0].min(0.0).max(most[0]), aim[1].max(0.0).min(most[1])];
        // TRIAL: RANGE=-80,80 sets the angles, whatever they look like.
        let range = match std::env::var("RANGE") {
            Ok(text) => {
                let ends = Vec::from_iter(text.split(',').filter_map(|end| end.parse().ok()));
                [ends[0], ends[1]]
            }
            Err(_) => range,
        };
        Self { parts, range }
    }

    pub fn range_(&self) -> [f32; 2] {
        self.range
    }

    /// How far the wrist of each wing goes, and how far its tip goes in addition. `waves` go from -1 to 1, for the inner and
    /// the outer part, and `share` is how much of the beat there is.
    pub fn moves(&self, waves: [f32; 2], share: f32) -> Vec<[Point; 2]> {
        let [least, most] = self.range;
        let angles = [(0, 1.0), (1, FARTHER)].map(|(k, times)| {
            let angle = (least + most) / 2.0 + (most - least) / 2.0 * waves[k] * times;
            (angle * share).clamp(least, most)
        });
        let moved = |parts: &[Part; 2]| [0, 1].map(|k| parts[k].turned(angles[k]) - parts[k].now);
        self.parts.iter().map(moved).collect()
    }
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

/// For each wing where its feathers are, and which cells of the grid certainly belong to it (1) or not (0).
pub(crate) fn fields(rig: &Rig, shape: &Shape) -> Vec<(Span, Vec<Option<f32>>)> {
    let trunk = Trunk::new(rig);
    let [front, base] = trunk.lines[1];
    let field = |(number, wing): (usize, &Wing)| {
        let other = rig.wings.iter().enumerate().find(|(k, _)| *k != number);
        let fixed = |k: usize| {
            shape.is_in[k].then_some(())?;
            let at = shape.grid.center(k);
            let (own, body) = (wing.distance(at), trunk.distance(at));
            let is_other = other.is_some_and(|(_, other)| other.distance(at) < 0.6 * own);
            if is_other || body < trunk.half {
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
        let is_wing = length > least && !limbs.is_other_tip(tip);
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
            }),
            eyes: Vec::new(),
            body,
            girth: 0.3,
            axis: (neck - tail).angle(),
            faces_right: true,
            tail: Some(crate::rig::Bone {
                from: tail,
                to: tail,
            }),
            legs: Vec::new(),
            wings: wings.to_vec(),
            is_flying: true,
            flaps: true,
            is_cut: false,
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

/// TRIAL: a wing for each part of which the joints are not known.
pub(crate) fn from_parts(bird: &Bird, rig: &Rig, shape: &Shape) -> Vec<Wing> {
    let grid = &shape.grid;
    let taken = rig.wings.iter().map(|wing| if crate::skin::near_share(bird, wing) >= 0 { 3 } else { 4 });
    let taken = Vec::from_iter(taken);
    let front = Trunk::new(rig).lines[1][0];
    let wing = |part: u8| {
        let own = Vec::from_iter((0..grid.len()).map(|k| shape.is_in[k] && bird.part_at(grid.center(k)) == part));
        let is_trunk = |k: usize| shape.is_in[k] && [1, 2, 5].contains(&bird.part_at(grid.center(k)));
        let root = Vec::from_iter((0..grid.len()).filter(|&k| own[k] && grid.touching(k).any(is_trunk)));
        // The front end of the root is the shoulder.
        let away = |k: &usize| (grid.center(*k) - front).length();
        let shoulder = *root.iter().min_by(|a, b| away(a).total_cmp(&away(b)))?;
        let from = grid.paths(&own, &[shoulder]);
        let cells = (0..grid.len()).filter(|&k| from[k].is_finite());
        let tip = cells.max_by(|&a, &b| from[a].total_cmp(&from[b]))?;
        let mut wrist = tip;
        while from[wrist] > INNER * from[tip] {
            wrist = grid.touching(wrist).min_by(|&a, &b| from[a].total_cmp(&from[b]))?;
        }
        let [shoulder, wrist, tip] = [shoulder, wrist, tip].map(|k| grid.center(k));
        ((tip - shoulder).length() > 0.3).then_some(Wing { shoulder, wrist, tip })
    };
    [3, 4].into_iter().filter(|part| !taken.contains(part)).filter_map(wing).collect()
}

/// TRIAL: whether a point is on the head, the body or the tail as far as the joints tell.
pub(crate) fn on_trunk(rig: &Rig) -> impl Fn(Point) -> bool + '_ {
    let trunk = Trunk::new(rig);
    move |p| {
        let [neck, back, tail] = trunk.lines.map(|line| from_line(p, line));
        neck.min(back) < 1.05 * trunk.half || tail < 0.45 * trunk.half
    }
}
