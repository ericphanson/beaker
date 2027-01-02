//! A mesh over the picture of a bird, and how it follows the joints.
//!
//! Every vertex has a weight for the head, the tail and the legs, from 0 to 1. A joint does not turn the vertices between
//! two parts by a mean of two positions, which would make the neck thinner, but by a part of its angle.

use std::collections::BTreeMap;

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::reason::{Reason, Source};
use beaker_collage::Bird;

use crate::grid::Grid;
use crate::limbs::Leg;
use crate::pins::Pin;
use crate::rig::{is_beyond_neck, legs, Eye, Joint, Line, Rig, Shape};
use crate::spread::from_line;
use crate::wings::{fields, Beat, CALM, STRONG};

/// Cells of the mesh along the longer side of the picture, and across an eye.
const CELLS: f32 = 36.0;
const EYE_CELLS: usize = 10;
/// The skin around an eye moves within this many radii of the eye.
const LIDS: f32 = 1.7;
/// An eye so close to the edge of the head, in radii, is never closed, because the edge would move.
const LEAST_LIDS: f32 = 1.1;
/// Neighbors in the mesh move at most this far apart, in units. Farther apart, the picture between them looks torn.
const TORN: f32 = 0.05;
/// The longest step for which this is checked: how far a leg swings and how far its ankle bends, in degrees.
const STEP: f32 = 25.0;
const LIFT: f32 = 60.0;
/// A bird that can make less than this part of it stands. Its steps would hardly be seen, and often one of its legs is none.
const LEAST_STEP: f32 = 0.4;
/// Legs that are closer than this, in cells of the grid, can't be told apart well enough to move them past each other.
const APART: f32 = 3.0;

/// How a bird deviates from its photo at a moment. All zeros is the photo.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Pose {
    /// How far the bill goes down, in degrees.
    pub nod: f32,
    /// How far the head turns toward the viewer, in degrees, or to the right for a bird that looks at us.
    pub turn: f32,
    /// How far the head goes forward, in units.
    pub reach: f32,
    /// How far the eyes are closed, from 0 to 1.
    pub blink: f32,
    /// How far the tail goes up, in degrees.
    pub tail: f32,
    /// How much wider the chest is, as a fraction.
    pub breath: f32,
    /// How far the body leans forward around the feet, in degrees.
    pub lean: f32,
    /// How far the body turns clockwise around the hips, in degrees. This lowers the front of a bird that looks to the right.
    pub bow: f32,
    /// How far it bows toward the viewer or away. Everything above its hips gets lower in the picture by this part of its height.
    pub stoop: f32,
    /// How far the body goes down while the feet stay, in units. If it is negative, the legs are stretched, at most by
    /// [`Skin::stretch`].
    pub crouch: f32,
    /// How far the whole bird is off the ground, in units.
    pub hop: f32,
    /// Where the wings of a flying bird are, from -1 at the lowest to 1 at the highest, for the inner and the outer part.
    pub wings: [f32; 2],
    /// How far they go from where they are in the photo to there, from 0 to 1, or up to 2 for the strong beats of a bird that
    /// leaves the ground.
    pub beat: f32,
    /// How far each leg of [`Rig::legs`] swings forward, in degrees. The foot stays level.
    pub swing: [f32; 2],
    /// How far the ankle of each leg bends, in degrees, which lifts the foot. A leg without a known ankle gets shorter.
    pub lift: [f32; 2],
    /// How much lower each foot is, in units, because it is nearer to the viewer than the body.
    pub down: [f32; 2],
}

impl Pose {
    /// Beats the wings. `turns` counts the beats, and can grow faster or slower over time. A bird that glides has a
    /// `strength` of 0, and its wings are as in the photo.
    pub fn flap(&mut self, turns: f32, strength: f32) {
        let wave = |lag: f32| libm::sinf((turns - lag) * std::f32::consts::TAU);
        // The outer part of the wings follows a little later. The body does not go up and down, because birds hold the head
        // still in flight, and a head that shakes with each beat is the first thing one sees.
        self.wings = [wave(0.0), wave(0.13)];
        self.beat = strength;
    }

    /// As in the photo.
    pub const STILL: Self = Self {
        nod: 0.0,
        turn: 0.0,
        reach: 0.0,
        blink: 0.0,
        tail: 0.0,
        breath: 0.0,
        lean: 0.0,
        bow: 0.0,
        stoop: 0.0,
        crouch: 0.0,
        hop: 0.0,
        wings: [0.0; 2],
        beat: 0.0,
        swing: [0.0; 2],
        lift: [0.0; 2],
        down: [0.0; 2],
    };

    /// Only a part of the way from the photo to this pose.
    pub fn times(self, share: f32) -> Self {
        Self {
            nod: self.nod * share,
            turn: self.turn * share,
            reach: self.reach * share,
            blink: self.blink * share,
            tail: self.tail * share,
            breath: self.breath * share,
            lean: self.lean * share,
            bow: self.bow * share,
            stoop: self.stoop * share,
            crouch: self.crouch * share,
            hop: self.hop * share,
            wings: self.wings,
            beat: self.beat * share,
            swing: self.swing.map(|angle| angle * share),
            lift: self.lift.map(|angle| angle * share),
            down: self.down.map(|down| down * share),
        }
    }

    /// Both motions at once. If both beat the wings, only the first one does.
    pub fn plus(self, other: &Self) -> Self {
        let both = |a: [f32; 2], b: [f32; 2]| [a[0] + b[0], a[1] + b[1]];
        let first = if self.beat > 0.0 { &self } else { other };
        Self {
            nod: self.nod + other.nod,
            turn: self.turn + other.turn,
            reach: self.reach + other.reach,
            blink: self.blink.max(other.blink),
            tail: self.tail + other.tail,
            breath: self.breath + other.breath,
            lean: self.lean + other.lean,
            bow: self.bow + other.bow,
            stoop: self.stoop + other.stoop,
            crouch: self.crouch + other.crouch,
            hop: self.hop + other.hop,
            wings: first.wings,
            beat: first.beat,
            swing: both(self.swing, other.swing),
            lift: both(self.lift, other.lift),
            down: both(self.down, other.down),
        }
    }
}

#[cfg(test)]
impl Pose {
    /// How much it differs from another one, compared with what can change in 10 milliseconds. Above 1, it is a jump.
    pub(crate) fn off(&self, other: &Self) -> f32 {
        let beat = |pose: &Self| pose.wings.map(|wing| wing * pose.beat);
        let pairs = |a: [f32; 2], b: [f32; 2], most: f32| [0, 1].map(|k| (a[k] - b[k]) / most);
        let own = [
            (self.nod - other.nod) / 3.0,
            (self.turn - other.turn) / 3.0,
            (self.reach - other.reach) / 0.01,
            (self.blink - other.blink) / 0.3,
            (self.tail - other.tail) / 2.0,
            (self.breath - other.breath) / 0.005,
            (self.lean - other.lean) / 2.0,
            (self.bow - other.bow) / 2.0,
            (self.stoop - other.stoop) / 0.03,
            (self.crouch - other.crouch) / 0.04,
            (self.hop - other.hop) / 0.06,
            (self.beat - other.beat) / 0.3,
        ];
        let limbs = [
            pairs(beat(self), beat(other), 0.8),
            pairs(self.swing, other.swing, 6.0),
            pairs(self.lift, other.lift, 8.0),
            pairs(self.down, other.down, 0.05),
        ];
        let off = own.into_iter().chain(limbs.into_iter().flatten());
        off.map(f32::abs).fold(0.0, f32::max)
    }
}

/// How the parts of a bird are joined at a vertex.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Weights {
    pub head: f32,
    pub tail: f32,
    /// 0 at the feet and 1 at the body.
    pub carried: f32,
    /// How much of the breath arrives here.
    pub chest: f32,
    /// How much this moves with the ankle of each leg.
    pub ankles: [f32; 2],
    /// The same for each foot.
    pub feet: [f32; 2],
    /// How far out on each wing this is: up to 1 at the wrist, and more from there to 1 at the tip.
    pub wings: [[f32; 2]; 2],
}

#[derive(Debug, Clone)]
pub struct Skin {
    pub rig: Rig,
    /// Where each vertex is in the photo, in units.
    pub rest: Vec<Point>,
    /// In the order in which they have to be drawn: the body, and then the legs, which can pass each other.
    pub triangles: Vec<[u32; 3]>,
    /// How many of them belong to each of these parts.
    pub parts: [usize; 3],
    pub(crate) weights: Vec<Weights>,
    /// The vertices that are on the bird and not beside it.
    inside: Vec<usize>,
    /// Around this point the body leans.
    ground: Point,
    /// How much of their motion the head, the tail, the wings in a calm and in a strong beat, the ankles in a crouch and the
    /// legs in a step can make without tearing the picture, from 0 to 1. A bill that lies on the breast can hardly move, for
    /// example.
    free: [f32; 6],
    /// How far the skin around each eye can be stretched, in radii of the eye. The edge of the head must not move.
    lids: Vec<f32>,
    /// Where the joints are in the mesh.
    pub(crate) pins: Vec<(Joint, Pin)>,
    /// Whether it can walk, and why. This only matters if it is supposed to.
    pub walks: Reason,
    /// Why some parts move less than others.
    reasons: Vec<Reason>,
}

impl Skin {
    /// A mesh over a picture of the bird that shows this area, in units. The picture may have a border and a shadow.
    pub fn new(bird: &Bird, rig: Rig, area: &Rect) -> Self {
        let shape = Shape::new(bird, area);
        let lines = |from: f32, to: f32, eye: fn(Point) -> f32| {
            let cell = area.size().x.max(area.size().y) / CELLS;
            let count = ((to - from) / cell).ceil().max(1.0);
            let mut lines =
                Vec::from_iter((0..=count as usize).map(|k| from + (to - from) * k as f32 / count));
            for eye_ in &rig.eyes {
                let reach = LIDS * eye_.radius;
                let middle = eye(eye_.at);
                let line = |k| middle - reach + 2.0 * reach * k as f32 / EYE_CELLS as f32;
                // Lines that are too close to these would only make thin triangles.
                lines.retain(|x| *x == from || *x == to || (x - middle).abs() > reach * 1.15);
                lines.extend((0..=EYE_CELLS).map(line).filter(|x| *x > from && *x < to));
            }
            lines.sort_by(f32::total_cmp);
            lines.dedup();
            lines
        };
        let across = lines(area.left, area.right, |p| p.x);
        let down = lines(area.top, area.bottom, |p| p.y);
        let points = down
            .iter()
            .flat_map(|&y| across.iter().map(move |&x| Point::new(x, y)));
        let rest = Vec::from_iter(points);

        // Cells without a bird are left out, but not those with its border and its shadow.
        let bounds = crate::rig::bounds(bird);
        let border = f32::max(
            (bounds.left - area.left).max(area.right - bounds.right),
            (bounds.top - area.top).max(area.bottom - bounds.bottom),
        );
        let near = 0.75 * area.size().x.max(area.size().y) / CELLS + border.max(0.0);
        let distances = Vec::from_iter(rest.iter().map(|p| bird.outline.distance(*p)));
        let is_near = |k: usize| distances[k] < near;
        let mut triangles = Vec::new();
        for y in 0..down.len() - 1 {
            for x in 0..across.len() - 1 {
                let a = y * across.len() + x;
                let [b, c, d] = [a + 1, a + across.len(), a + across.len() + 1];
                if [a, b, c, d].iter().any(|&k| is_near(k)) {
                    let [a, b, c, d] = [a, b, c, d].map(|k| k as u32);
                    // Diagonals that alternate bend equally well in both directions.
                    if (x + y) % 2 == 0 {
                        triangles.extend([[a, b, d], [a, d, c]]);
                    } else {
                        triangles.extend([[a, b, c], [b, d, c]]);
                    }
                }
            }
        }
        let feet = Vec::from_iter(rig.legs.iter().map(|leg| leg.foot));
        let ground = if feet.is_empty() {
            Point::new(rig.body.x, bounds.bottom.min(rig.body.y + 1.3 * rig.girth))
        } else {
            feet.iter().fold(Point::default(), |sum, foot| sum + *foot) / feet.len() as f32
        };
        let lids = rig.eyes.iter().map(|eye| {
            let room = -bird.outline.distance(eye.at) / eye.radius;
            (0.92 * room).min(LIDS)
        });
        let (weights, hindrance) = weights(bird, &rig, &shape, &rest);
        let inside = (0..rest.len()).filter(|k| distances[*k] < 0.0);
        let mut skin = Self {
            inside: inside.collect(),
            parts: [triangles.len(), 0, 0],
            free: [1.0; 6],
            lids: lids.collect(),
            pins: Vec::new(),
            walks: Reason::new("", Source::Outline, ""),
            reasons: Vec::new(),
            weights,
            rest,
            triangles,
            ground,
            rig,
        };
        if hindrance.is_none() {
            skin.part_legs(&distances);
        }
        skin.sort_wings();
        skin.pin();
        let distances = skin.rest.iter().map(|p| bird.outline.distance(*p));
        let distances = Vec::from_iter(distances);
        let pose = Pose::default();
        let head = [-16.0, 18.0].map(|nod| Pose { nod, ..pose });
        let turned = [-16.0, 22.0].map(|turn| Pose { turn, ..pose });
        let head = skin.untorn(&[head, turned].concat(), TORN, &distances);
        let tail = skin.untorn(&[Pose { tail: 14.0, ..pose }], TORN, &distances);
        let ends = [[1.0, 1.0], [-1.0, -1.0], [1.0, 0.5], [-1.0, -0.5]];
        let [calm, strong] = [(1.0, CALM.torn), (2.0, STRONG.torn)].map(|(beat, torn)| {
            let poses = ends.map(|wings| Pose {
                wings,
                beat,
                ..pose
            });
            match skin.rig.wings.is_empty() {
                true => 1.0,
                false => skin.untorn(&poses, torn, &distances),
            }
        });
        let crouch = [Pose {
            crouch: 0.1,
            ..pose
        }];
        let ankles = skin.untorn(&crouch, TORN, &distances);
        let step = |swing, lift| Pose {
            swing,
            lift,
            ..pose
        };
        let steps = [
            step([STEP, -STEP], [0.0; 2]),
            step([-STEP, STEP], [0.0; 2]),
            step([0.0; 2], [LIFT, 0.0]),
            step([0.0; 2], [0.0, LIFT]),
        ];
        let (steps, known) = match hindrance {
            Some(known) => (0.0, known),
            None => match skin.untorn(&steps, TORN, &distances) {
                steps if steps < LEAST_STEP => (0.0, "Its legs would tear off"),
                steps => (steps, "Two legs that are apart"),
            },
        };
        let so = match steps > 0.0 {
            true => "Can walk",
            false => "Can't walk, so it stands or hops",
        };
        skin.walks = Reason::new(known, skin.rig.source(Joint::Foot(0)), so);
        skin.free = [head, tail, calm, strong, ankles, steps];
        if skin.rig.flaps {
            skin.reasons.extend(skin.beat().reason);
            if !skin.can_beat() {
                skin.rig.holds_still();
            }
        }
        if skin.rig.head.is_some() && head < 0.5 {
            let so = "Turns its head only a little";
            let reason = Reason::new("Its head touches its body", Source::Outline, so);
            skin.reasons
                .push(reason.because("it rests on the body in your photo"));
        }
        skin
    }

    /// Whether this leg goes past the other one behind it. The one that is nearer to the camera ends lower in the picture.
    pub(crate) fn is_behind(&self, leg: usize) -> bool {
        match self.rig.legs[..] {
            [one, other] => (leg == 0) == (one.foot.y < other.foot.y),
            _ => false,
        }
    }

    /// Gives each of two legs triangles of its own, so that nothing is stretched between them when they pass each other.
    /// Where they touch, they stay connected.
    fn part_legs(&mut self, distances: &[f32]) {
        let share = |w: &Weights, leg: usize| w.ankles[leg] + w.feet[leg];
        let leg_at = |k: u32| {
            let w = &self.weights[k as usize];
            let nearest = usize::from(share(w, 1) > share(w, 0));
            (share(w, nearest) > 0.02).then_some(nearest)
        };
        let [one, other] = self.rig.legs[..] else {
            return;
        };
        let mut parts = [const { Vec::new() }; 3];
        let mut copies = BTreeMap::new();
        for mut triangle in std::mem::take(&mut self.triangles) {
            let legs = triangle.map(leg_at);
            let is_seen =
                |leg| (0..3).any(|k| legs[k] == Some(leg) && distances[triangle[k] as usize] < 0.0);
            let is_between = legs.contains(&Some(0)) && legs.contains(&Some(1));
            let leg = if is_between && !(is_seen(0) && is_seen(1)) {
                let at = triangle.map(|k| self.rest[k as usize]);
                let middle = (at[0] + at[1] + at[2]) / 3.0;
                let nearest = usize::from(from_leg(&other, middle) < from_leg(&one, middle));
                for k in triangle
                    .iter_mut()
                    .zip(legs)
                    .filter(|(_, leg)| *leg == Some(1 - nearest))
                {
                    let count = (distances.len() + copies.len()) as u32;
                    *k.0 = *copies.entry((*k.0, nearest)).or_insert(count);
                }
                Some(nearest)
            } else {
                legs.into_iter().flatten().next()
            };
            parts[leg.map_or(0, |leg| if self.is_behind(leg) { 1 } else { 2 })].push(triangle);
        }
        let mut copies = Vec::from_iter(copies);
        copies.sort_by_key(|(_, copy)| *copy);
        for ((k, leg), _) in copies {
            let at = self.rest[k as usize];
            let [carried, ankle, foot] = shares_of([one, other][leg], at);
            let mut weights = self.weights[k as usize];
            (weights.ankles, weights.feet) = ([0.0; 2], [0.0; 2]);
            (weights.ankles[leg], weights.feet[leg]) = (ankle, foot);
            if [one, other][leg].ankle.is_some() {
                weights.carried = carried;
            }
            self.rest.push(at);
            self.weights.push(weights);
        }
        self.parts = parts.each_ref().map(Vec::len);
        self.triangles = parts.concat();
    }

    /// Puts the triangles of the far wing before those of the body, and the near wing after them, because the wings go past the
    /// body in a strong beat. The wing that looks longer is probably the near one.
    fn sort_wings(&mut self) {
        let length = |k: usize| {
            let wing = self.rig.wings.get(k);
            wing.map_or(0.0, |wing| (wing.tip - wing.shoulder).length())
        };
        let near = usize::from(length(1) > length(0));
        let weights = &self.weights;
        let place = |triangle: &[u32; 3]| {
            let share = |k: usize| {
                let shares = triangle.map(|n| weights[n as usize].wings[k]);
                let shares = shares.map(|[inner, outer]| inner.max(outer));
                shares.into_iter().fold(0.0, f32::max)
            };
            match [share(near), share(1 - near)] {
                [own, other] if own > 0.0 && own >= other => 2,
                [_, other] if other > 0.0 => 0,
                _ => 1,
            }
        };
        self.triangles[..self.parts[0]].sort_by_key(place);
    }

    /// How much of a step the legs can make, from 0 to 1. It is 0 if the bird can't walk, because fewer than two legs are
    /// known, or because they touch each other in the photo.
    pub fn stride(&self) -> f32 {
        let [.., steps] = self.free;
        steps
    }

    /// How far the body can go up until the legs are straight, in units. It is 0 without legs whose ankles are known.
    pub fn stretch(&self) -> f32 {
        let room = |leg: &Leg| {
            let ankle = leg.ankle?;
            let long = (ankle - leg.hip).length() + (leg.foot - ankle).length();
            let line = leg.foot - leg.hip;
            // The hip goes up, and the foot stays below it.
            let up = (long * long - line.x * line.x).max(0.0).sqrt() - line.y;
            Some(up.clamp(0.0, 0.25))
        };
        let [.., crouches, _] = self.free;
        let least = self.rig.legs.iter().map(room);
        let least = least.reduce(|a, b| Some(a?.min(b?))).flatten();
        least.unwrap_or(0.0) * crouches
    }

    /// How much of these poses is possible without tearing the picture of the bird.
    fn untorn(&self, poses: &[Pose], torn: f32, distances: &[f32]) -> f32 {
        let edges = self
            .triangles
            .iter()
            .flat_map(|[a, b, c]| [[a, b], [b, c], [c, a]]);
        let edges = edges.map(|edge| edge.map(|k| *k as usize));
        let edges = Vec::from_iter(edges.filter(|edge| edge.iter().all(|k| distances[*k] < 0.0)));
        let beat = Beat::new(&self.rig);
        let most = poses.iter().flat_map(|pose| {
            let bent = self.bent_with(pose, &beat);
            let more = |&[a, b]: &[usize; 2]| {
                (bent[a] - bent[b]).length() - (self.rest[a] - self.rest[b]).length()
            };
            Vec::from_iter(edges.iter().map(more))
        });
        (torn / most.fold(torn, f32::max)).min(1.0)
    }

    /// How much each vertex follows the head and the tail, and how much it is carried by the legs, for judging a rig.
    pub fn shares(&self) -> impl Iterator<Item = (Point, [f32; 3])> + '_ {
        let weights = self.weights.iter().map(|w| [w.head, w.tail, w.carried]);
        self.rest.iter().copied().zip(weights)
    }

    /// Where each vertex is in this pose, in units.
    pub fn bent(&self, pose: &Pose) -> Vec<Point> {
        self.bent_with(pose, &self.beat())
    }

    /// What decides how the bird moves, whatever it does. A [`Scene`](crate::Scene) and a [`Takeoff`](crate::Takeoff) have reasons of
    /// their own.
    pub fn reasons(&self) -> Vec<Reason> {
        self.rig
            .reasons
            .iter()
            .chain(&self.reasons)
            .cloned()
            .collect()
    }

    /// Whether its wings can beat. Some can't go far enough in the picture without looking broken, so the bird glides.
    pub fn can_beat(&self) -> bool {
        match self.rig.wings.is_empty() {
            true => self.rig.flaps,
            false => self.beat().is_visible(),
        }
    }

    /// How the wings beat.
    fn beat(&self) -> Beat {
        let [_, _, calm, strong, ..] = self.free;
        Beat::new(&self.rig).within([calm, strong])
    }

    fn bent_with(&self, pose: &Pose, beat: &Beat) -> Vec<Point> {
        let [head, tail, ..] = self.free;
        let pose = &Pose {
            nod: pose.nod * head,
            turn: pose.turn * head,
            tail: pose.tail * tail,
            ..*pose
        };
        let beat = match pose.beat > 0.0 {
            true => beat.moves(pose.wings, pose.beat),
            false => Vec::new(),
        };
        let points = self.rest.iter().zip(&self.weights);
        let across = Point::toward(self.rig.axis + 90.0);
        let steps = Vec::from_iter((0..self.rig.legs.len()).map(|k| self.step(k, pose)));
        points
            .map(|(p, weights)| {
                let mut p = self.moved(*p, weights, pose, across);
                for ([wrist, tip], [inner, outer]) in beat.iter().zip(weights.wings) {
                    p += *wrist * inner + *tip * outer;
                }
                let shares = weights.ankles.iter().zip(weights.feet);
                for ([ankle, foot], (at_ankle, at_foot)) in steps.iter().zip(shares) {
                    p += *ankle * *at_ankle + *foot * at_foot;
                }
                p
            })
            .collect()
    }

    /// Around this point the body bends down. Without legs, this is the middle of the body.
    fn hips(&self) -> Point {
        let legs = &self.rig.legs;
        match legs.len() {
            0 => self.rig.body,
            count => legs.iter().fold(Point::default(), |sum, leg| sum + leg.hip) / count as f32,
        }
    }

    /// The tip of the bill in this pose, in units. `None` without a head.
    pub(crate) fn bill(&self, pose: &Pose) -> Option<Point> {
        /// Without a known bill, the head ends so many of its radii in front of its middle.
        const FACE: f32 = 1.5;
        let head = self.rig.head.as_ref()?;
        let face = head.middle + Point::toward(head.facing) * (FACE * head.radius);
        let weights = Weights {
            head: 1.0,
            carried: 1.0,
            ..Weights::default()
        };
        let pose = Pose {
            nod: pose.nod * self.free[0],
            ..*pose
        };
        let across = Point::toward(self.rig.axis + 90.0);
        Some(self.moved(head.bill.unwrap_or(face), &weights, &pose, across))
    }

    /// The smallest part of `most` that brings the bill so far down, in units, or as far down as this pose can.
    pub(crate) fn bent_down(&self, to: f32, most: &Pose) -> Pose {
        let mut best = Pose::STILL;
        for share in (1..=24).map(|k| k as f32 / 24.0) {
            let pose = most.times(share);
            let (Some(before), Some(bill)) = (self.bill(&best), self.bill(&pose)) else {
                return pose;
            };
            if before.y >= to || bill.y <= before.y {
                break;
            }
            best = pose;
        }
        best
    }

    /// How far below its feet the lowest part of the bird is in this pose, as a part of its height. What is lower in the photo already,
    /// such as the tail of a bird on a branch, doesn't count. `feet` is their height in units.
    pub(crate) fn sinks(&self, pose: &Pose, feet: f32) -> f32 {
        let range = |points: &[Point]| {
            let heights = self.inside.iter().map(|k| points[*k].y);
            heights.fold([f32::MAX, f32::MIN], |[a, b], y| [a.min(y), b.max(y)])
        };
        let ([top, bottom], [_, lowest]) = (range(&self.rest), range(&self.bent(pose)));
        ((lowest - bottom.max(feet)) / (bottom - top).max(f32::MIN_POSITIVE)).max(0.0)
    }

    /// Where the foot of a leg is in this pose, in units. A bird that walks has to be placed so that the foot that carries
    /// it stays where it is.
    pub fn foot(&self, leg: usize, pose: &Pose) -> Option<Point> {
        let rest = self.rig.legs.get(leg)?.foot;
        let [_, foot] = self.step(leg, pose);
        Some(rest + foot - Point::new(0.0, pose.hop))
    }

    /// How far the ankle and the foot of a leg move. If the body only goes down, the foot stays and the ankle bends.
    fn step(&self, leg: usize, pose: &Pose) -> [Point; 2] {
        let still = [Point::default(); 2];
        let (Some(swing), Some(lift)) = (pose.swing.get(leg), pose.lift.get(leg)) else {
            return still;
        };
        let lower = Point::new(0.0, pose.down[leg]);
        if [*swing, *lift, pose.crouch, lower.y] == [0.0; 4] {
            return still;
        }
        let [.., crouches, steps] = self.free;
        let rest = &self.rig.legs[leg];
        // In birds, the ankle points back, so the foot goes forward when it bends.
        let forward = if self.rig.faces_right { -1.0 } else { 1.0 };
        let fold = if self.points_back(rest) {
            forward
        } else {
            -forward
        };
        let middle = rest.ankle.unwrap_or((rest.hip + rest.foot) / 2.0);
        let swing = forward * swing * steps;
        let ankle = around(middle, rest.hip, swing);
        let below = around(rest.foot, middle, fold * lift * steps) - middle;
        let foot = ankle + around(below, Point::default(), swing);
        let down = Point::new(0.0, pose.crouch);
        let bent = match pose.crouch != 0.0 {
            true => ankle + (self.bent_ankle(rest, rest.hip + down, foot) - ankle) * crouches,
            false => ankle,
        };
        let ankle = rest
            .ankle
            .map_or(Point::default(), |at| bent - at + lower / 2.0);
        [ankle, foot - rest.foot + lower]
    }

    /// Whether the ankle of a leg is behind the line from the hip to the foot. A straight leg bends like that.
    fn points_back(&self, leg: &Leg) -> bool {
        let line = (leg.foot - leg.hip).unit();
        // To the left of the picture if the foot is below the hip.
        let left = Point::new(-line.y, line.x);
        let off = leg.ankle.map_or(0.0, |ankle| (ankle - leg.hip).dot(left));
        off.abs() < 0.05 * (leg.foot - leg.hip).length() || (off > 0.0) == self.rig.faces_right
    }

    /// Where the ankle is if the hip and the foot are here, because the bones keep their lengths.
    fn bent_ankle(&self, leg: &Leg, hip: Point, foot: Point) -> Point {
        let Some(ankle) = leg.ankle else {
            return hip;
        };
        let (upper, lower) = ((ankle - leg.hip).length(), (leg.foot - ankle).length());
        let line = foot - hip;
        let length = line.length().max(1e-3);
        let along = (upper * upper - lower * lower + length * length) / (2.0 * length);
        let aside = (upper * upper - along * along).max(0.0).sqrt();
        let is_left = self.points_back(leg) == self.rig.faces_right;
        let aside = if is_left { aside } else { -aside };
        let line = line / length;
        hip + line * along + Point::new(-line.y, line.x) * aside
    }

    /// `across` is the direction from one wing to the other. What does not move at this vertex is left out, because this
    /// happens thousands of times in each frame.
    fn moved(&self, rest: Point, weights: &Weights, pose: &Pose, across: Point) -> Point {
        let rig = &self.rig;
        // Clockwise turns lower the bill of a bird that looks to the right.
        let side = if rig.faces_right { 1.0 } else { -1.0 };
        let mut p = rest;
        let facing = rig.head.map_or(0.0, |head| head.facing);
        if pose.blink > 0.0 {
            let eyes = rig.eyes.iter().zip(&self.lids);
            for (eye, lids) in eyes.filter(|(_, lids)| **lids > LEAST_LIDS) {
                p = closed(p, eye, *lids, facing, pose.blink);
            }
        }
        if let Some(head) = rig.head.as_ref().filter(|_| weights.head > 0.0) {
            let part = weights.head;
            let front = match head.looks_at_us {
                true => Point::new(1.0, 0.0),
                false => Point::toward(head.facing),
            };
            // The skull is a ball. Its nearest point goes against the bill if the bird turns to the viewer.
            let from_middle = p - head.middle;
            let off = from_middle.length() / (1.15 * head.radius);
            let depth = 1.15 * head.radius * (1.0 - off * off).max(0.0);
            let turned = Point::toward(pose.turn * part);
            let along = from_middle.dot(front);
            let toward = if head.looks_at_us { -depth } else { depth };
            p += front * (along * turned.x - toward * turned.y - along);
            p = around(p, head.neck, side * pose.nod * part) + front * (pose.reach * part);
        }
        if let Some(tail) = &rig.tail {
            p = around(p, tail.from, side * pose.tail * weights.tail);
        }
        if rig.flaps && rig.wings.is_empty() && pose.beat > 0.0 {
            p = self.flapped(
                p,
                pose.wings
                    .map(|wave| pose.beat.min(1.0) * (36.0 * wave - 4.0)),
                across,
            );
        }
        p += across * ((rest - rig.body).dot(across) * pose.breath * weights.chest);
        if pose.bow != 0.0 {
            p = around(p, self.hips(), pose.bow * weights.carried);
        }
        if pose.stoop != 0.0 {
            let from = if rig.legs.is_empty() {
                self.ground
            } else {
                self.hips()
            };
            p.y += pose.stoop * (from.y - p.y).max(0.0) * weights.carried;
        }
        p = around(p, self.ground, side * pose.lean * weights.carried);
        p + Point::new(0.0, pose.crouch * weights.carried - pose.hop)
    }

    /// Wings without joints turn around the body, which makes them shorter in the picture. It also moves the tips up or down,
    /// but hardly for a bird that is seen from right below, whose wings can point up and down in the picture.
    fn flapped(&self, p: Point, [shoulder, tip]: [f32; 2], across: Point) -> Point {
        let rig = &self.rig;
        let off = (p - rig.body).dot(across);
        let (from, reach) = (0.5 * rig.girth, 2.2);
        let out = (off.abs() - from).max(0.0);
        let share = (out / reach).min(1.0);
        // The outer part of the wing follows later, so the angle changes along the wing.
        let angle = shoulder + (tip - shoulder) * share;
        let soft = (out / (0.5 * rig.girth)).min(1.0);
        let turned = Point::toward(angle * soft);
        let up = Point::new(0.0, -0.15 - 0.4 * across.x.abs());
        p + across * (off.signum() * out * (turned.x - 1.0)) + up * (out * turned.y)
    }
}

/// Turns a point around a joint by degrees.
fn around(p: Point, joint: Point, degrees: f32) -> Point {
    if degrees == 0.0 {
        return p;
    }
    let Point { x: cos, y: sin } = Point::toward(degrees);
    let from = p - joint;
    joint + Point::new(cos * from.x - sin * from.y, sin * from.x + cos * from.y)
}

/// Pulls the skin above and below an eye over it, so that it becomes a line.
fn closed(p: Point, eye: &Eye, lids: f32, facing: f32, blink: f32) -> Point {
    /// The lids meet this far below the middle, in radii.
    const LINE: f32 = 0.2;
    /// How much of the eye remains visible, so that the line has the color of the eye.
    const LEFT: f32 = 0.06;
    if (p - eye.at).length() > 2.0 * lids.max(1.0) * eye.radius {
        return p;
    }
    let along = Point::toward(facing);
    let along = if along.x < 0.0 { -along } else { along };
    let down = Point::new(-along.y, along.x);
    let from = (p - eye.at) / eye.radius;
    let (x, y) = (from.dot(along), from.dot(down));
    if x.abs() >= 1.0 || y.abs() >= lids {
        return p;
    }
    // The upper and the lower edge of the eye above and below this place.
    let half = (1.0 - x * x).sqrt();
    let line = LINE * half;
    let (edge, side) = (half, y.signum());
    let shut = |y: f32| y + (line + (y - line) * LEFT - y) * blink;
    let moved = if y.abs() < edge {
        shut(y)
    } else {
        let part = (y.abs() - edge) / (lids - edge);
        shut(side * edge) * (1.0 - part) + side * lids * part
    };
    p + down * ((moved - y) * eye.radius)
}

/// From 0 to 1 without a corner at either end.
pub(crate) fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The same, but it also begins and ends softly.
pub(crate) fn soft(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
}

/// How far a point is from the line of a leg, which goes on to the toes.
fn from_leg(leg: &Leg, at: Point) -> f32 {
    let ankle = leg.ankle.unwrap_or(leg.hip);
    let toes = leg.foot + (leg.foot - ankle) * 0.2;
    from_line(at, [leg.hip, ankle]).min(from_line(at, [ankle, toes]))
}

/// How much a place on a leg moves with the body, the ankle and the foot. Together, they are 1.
fn shares_of(leg: Leg, at: Point) -> [f32; 3] {
    let share = |[from, to]: [Point; 2]| {
        let line = to - from;
        ((at - from).dot(line) / line.dot(line).max(1e-6)).clamp(0.0, 1.0)
    };
    let Some(ankle) = leg.ankle else {
        let foot = share([leg.hip, leg.foot]);
        return [1.0 - foot, 0.0, foot];
    };
    if from_line(at, [leg.hip, ankle]) < from_line(at, [ankle, leg.foot]) {
        let upper = share([leg.hip, ankle]);
        [1.0 - upper, upper, 0.0]
    } else {
        let foot = share([ankle, leg.foot]);
        [0.0, 1.0 - foot, foot]
    }
}

/// The legs of the rig with their cells. A person can have moved a foot, so that it is not at the end of a thin part.
fn legs_of(bird: &Bird, rig: &Rig, shape: &Shape) -> Vec<(Leg, Vec<usize>)> {
    let Shape { grid, is_in } = shape;
    let from_leg = |leg: &Leg, k: usize| from_leg(leg, grid.center(k));
    let mut found = legs(bird, rig, shape);
    let mut its = Vec::from_iter(rig.legs.iter().map(|leg| {
        let away = |one: &Line| (one.from - leg.hip).length() + (one.to - leg.foot).length();
        // Another grid gives slightly other joints.
        if let Some(k) = found.iter().position(|(one, _)| away(one) < 0.15) {
            return (*leg, found.swap_remove(k).1);
        }
        let is_near = |k: &usize| is_in[*k] && from_leg(leg, *k) < 0.35 * rig.girth;
        (*leg, (0..grid.len()).filter(is_near).collect())
    }));

    // Toes that are farther away are only connected to the body through the leg.
    let mut rest = is_in.clone();
    for k in its.iter().flat_map(|(_, cells)| cells) {
        rest[*k] = false;
    }
    let (piece, sizes) = grid.pieces(&rest);
    for (leg, cells) in &mut its {
        let mut are_toes = vec![false; sizes.len()];
        for next in cells.iter().flat_map(|&k| grid.around(k)) {
            if let Some(piece) = piece[next] {
                are_toes[piece] = true;
            }
        }
        for k in 0..grid.len() {
            let away = |from: Point| (grid.center(k) - from).length();
            if let Some(piece) = piece[k].filter(|_| away(leg.hip) < away(leg.foot)) {
                are_toes[piece] = false;
            }
        }
        cells.extend((0..grid.len()).filter(|&k| piece[k].is_some_and(|piece| are_toes[piece])));
    }

    // Two legs can touch.
    if let [(one, cells), (other, others)] = &mut its[..] {
        cells.retain(|&k| !others.contains(&k) || from_leg(one, k) < from_leg(other, k));
        others.retain(|k| !cells.contains(k));
    }
    its
}

/// How far apart two legs are where they are nearest, in units. They always meet at the body.
fn gap(legs: &[(Leg, Vec<usize>)], grid: &Grid) -> f32 {
    let [one, other] = legs else {
        return 0.0;
    };
    let below = |(leg, cells): &(Leg, Vec<usize>)| {
        let least = 0.3 * (leg.foot - leg.hip).length();
        let at = cells.iter().map(|&k| grid.center(k));
        Vec::from_iter(at.filter(|at| (*at - leg.hip).length() > least))
    };
    let others = below(other);
    let gaps = below(one)
        .into_iter()
        .flat_map(|at| others.iter().map(move |other| (at - *other).length()));
    gaps.fold(f32::INFINITY, f32::min)
}

/// The weights of these points, and what keeps the bird from walking.
fn weights(
    bird: &Bird,
    rig: &Rig,
    shape: &Shape,
    points: &[Point],
) -> (Vec<Weights>, Option<&'static str>) {
    let Shape { grid, is_in } = shape;
    let cells = 0..grid.len();
    let from_body = grid.paths(is_in, &[shape.nearest(rig.body)]);
    // Pieces that are apart, such as the tip of a thin bill, follow the nearest part of the bird.
    let (is_any, is_in) = (
        is_in,
        &Vec::from_iter(from_body.iter().map(|length| length.is_finite())),
    );
    let (piece, sizes) = grid.pieces(is_any);
    // Each of them moves as a whole. Otherwise, a foot between a leg and the body would be stretched.
    let filled = |fixed: Vec<Option<f32>>| {
        let values = grid.filled(is_in, &fixed);
        let mut sums = vec![0.0; sizes.len()];
        for k in cells.clone() {
            if let Some(piece) = piece[k] {
                sums[piece] += values[k];
            }
        }
        let fixed = cells.clone().map(|k| {
            let mean = piece[k].map(|piece| sums[piece] / sizes[piece] as f32);
            if is_in[k] {
                Some(values[k])
            } else {
                mean
            }
        });
        grid.filled(is_any, &Vec::from_iter(fixed))
    };

    let is_head = is_beyond_neck(bird, rig, shape);
    let head = rig.head.map(|head| {
        let from_head = grid.paths(is_in, &[shape.nearest(head.middle)]);
        let distance = (rig.body - head.middle).length();
        // A long neck bends everywhere, and a short one over the size of the head.
        let reach = distance - head.radius - 0.6 * rig.girth;
        let reach = head.radius + reach.clamp(0.9 * head.radius, 3.0 * head.radius);
        // A person can have found the joint farther down.
        let reach = reach.max(1.3 * (head.neck - head.middle).length());
        let fixed = cells.clone().map(|k| {
            let is_body = from_head[k] > reach;
            is_in[k].then_some(())?;
            if is_head[k] {
                Some(1.0)
            } else {
                is_body.then_some(0.0)
            }
        });
        filled(Vec::from_iter(fixed))
    });

    let legs = legs_of(bird, rig, shape);
    let mut is_leg = vec![false; grid.len()];
    for k in legs.iter().flat_map(|(_, cells)| cells) {
        is_leg[*k] = true;
    }
    let tail = rig.tail.map(|Line { from, to }| {
        let line = to - from;
        let length = line.length().max(1e-3);
        let along = line / length;
        let fixed = cells.clone().map(|k| {
            is_in[k].then_some(())?;
            let at = grid.center(k) - from;
            let (off, aside) = (at.dot(along), (at - along * at.dot(along)).length());
            // Tails get wider toward the tip.
            let is_near = aside < 0.9 * rig.girth + 0.5 * off.max(0.0) && !is_leg[k];
            if off > 0.22 * length && is_near {
                Some(1.0)
            } else {
                (off < -0.22 * length || !is_near).then_some(0.0)
            }
        });
        filled(Vec::from_iter(fixed))
    });

    let mut carried = Vec::from_iter(is_in.iter().map(|is_in| is_in.then_some(1.0)));
    let hindrance = match legs.len() {
        0 => Some("No legs found"),
        1 => Some("Only one leg found"),
        2 if gap(&legs, grid) > APART * grid.cell => None,
        2 => Some("Its legs touch"),
        _ => Some("Too many legs found"),
    };
    let (mut ankles, mut feet) = (Vec::new(), Vec::new());
    for (leg, cells) in legs {
        let length = (leg.foot - leg.hip).length();
        let mut bends = Vec::from_iter(is_in.iter().map(|is_in| is_in.then_some(0.0)));
        let mut steps = bends.clone();
        for k in cells {
            let at = grid.center(k);
            let [body, ankle, foot] = shares_of(leg, at);
            (bends[k], steps[k]) = (Some(ankle), Some(foot));
            carried[k] = match leg.ankle {
                Some(_) => Some(body),
                None => ((at - leg.hip).length() > 0.72 * length).then_some(0.0),
            };
        }
        ankles.push(leg.ankle.map(|_| filled(bends)));
        feet.push(Some(filled(steps)));
    }
    let carried = filled(carried);

    let wings = fields(rig, shape, &is_head)
        .into_iter()
        .map(|(span, fixed)| (span, filled(fixed)));
    let wings = Vec::from_iter(wings);

    let at = |values: &Option<Vec<f32>>, p: Point| {
        values
            .as_ref()
            .map_or(0.0, |values| smooth(grid.at(values, p)))
    };
    let weights = |p: &Point| {
        let (head, tail, carried) = (at(&head, *p), at(&tail, *p), grid.at(&carried, *p));
        let off = (*p - rig.body).length() / (1.9 * rig.girth);
        let chest = (1.0 - off * off).max(0.0) * (1.0 - head) * (1.0 - tail) * carried;
        // There can be more than two legs if they are only known from the outline.
        let of_legs = |fields: &[Option<Vec<f32>>]| {
            let at = |field: &Option<Vec<f32>>| field.as_ref().map(|field| grid.at(field, *p));
            [0, 1].map(|leg| fields.get(leg).and_then(at).unwrap_or(0.0))
        };
        let mut shares = [[0.0; 2]; 2];
        for (own, (span, field)) in shares.iter_mut().zip(&wings) {
            let share = smooth(grid.at(field, *p));
            *own = span.at(*p).map(|out| out * share);
        }
        Weights {
            head,
            tail,
            carried,
            chest,
            ankles: of_legs(&ankles),
            feet: of_legs(&feet),
            wings: shares,
        }
    };
    (points.iter().map(weights).collect(), hindrance)
}
