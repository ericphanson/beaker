//! A mesh over the picture of a bird, and how it follows the joints.
//!
//! Every vertex has a weight for the head, the tail and the legs, from 0 to 1. A joint does not turn the vertices between
//! two parts by a mean of two positions, which would make the neck thinner, but by a part of its angle.

use std::collections::BTreeMap;

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::Bird;
use serde::{Deserialize, Serialize};

use crate::grid::Grid;
use crate::limbs::Leg;
use crate::rig::{is_beyond_neck, legs, Bone, Eye, Rig, Shape};
use crate::wings::{fields, from_line, Beat};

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
    /// How far the body goes down while the feet stay, in units.
    pub crouch: f32,
    /// How far the whole bird is off the ground, in units.
    pub hop: f32,
    /// Where the wings of a flying bird are, from -1 at the lowest to 1 at the highest, for the inner and the outer part.
    pub wings: [f32; 2],
    /// How far they go from where they are in the photo to there, from 0 to 1.
    pub beat: f32,
    /// How far each leg of [`Rig::legs`] swings forward, in degrees. The foot stays level.
    pub swing: [f32; 2],
    /// How far the ankle of each leg bends, in degrees, which lifts the foot. A leg without a known ankle gets shorter.
    pub lift: [f32; 2],
}

impl Pose {
    /// Beats the wings. `turns` counts the beats, and can grow faster or slower over time. A bird that glides has a
    /// `strength` of 0, and its wings are as in the photo.
    pub fn flap(&mut self, turns: f32, strength: f32) {
        let wave = |lag: f32| libm::sinf((turns - lag) * std::f32::consts::TAU);
        // The outer part of the wings follows a little later, and the body goes up while the wings go down.
        self.wings = [wave(0.0), wave(0.13)];
        self.beat = strength;
        self.hop = -0.035 * strength * wave(0.05);
    }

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
            crouch: self.crouch * share,
            hop: self.hop * share,
            wings: self.wings,
            beat: self.beat * share,
            swing: self.swing.map(|angle| angle * share),
            lift: self.lift.map(|angle| angle * share),
        }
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

/// The long lists are not serialized with the rest, because they would be large as JSON. See [`Skin::lists`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Skin {
    pub rig: Rig,
    /// Where each vertex is in the photo, in units.
    #[serde(skip)]
    pub rest: Vec<Point>,
    /// In the order in which they have to be drawn: the body, and then the legs, which can pass each other.
    #[serde(skip)]
    pub triangles: Vec<[u32; 3]>,
    /// How many of them belong to each of these parts.
    pub parts: [usize; 3],
    #[serde(skip)]
    pub(crate) weights: Vec<Weights>,
    /// Around this point the body leans.
    ground: Point,
    /// How much of their motion the head, the tail, the wings, the ankles in a crouch and the legs in a step can make without
    /// tearing the picture, from 0 to 1. A bill that lies on the breast can hardly move, for example.
    free: [f32; 5],
    /// How far the skin around each eye can be stretched, in radii of the eye. The edge of the head must not move.
    lids: Vec<f32>,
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
        let mut rest = Vec::from_iter(points);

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
        let known = mode(bird) > 0 && !(rig.wings.is_empty() && rig.is_flying);
        let map = known.then(|| Map::new(bird, &rig, &shape));
        let layered = mode(bird) == 2 && !rig.wings.is_empty();
        let (count, single) = (rest.len(), triangles.len());
        let (weights, can_walk) = if layered {
            let of = |layer| weights(bird, &rig, &shape, &rest, map.as_ref(), Some(layer)).0;
            let all = [0, 1, 2].map(of).concat();
            let first = triangles.clone();
            for layer in 1..3 {
                let next = first.iter();
                triangles.extend(next.map(|t| t.map(|k| k + (layer * count) as u32)));
            }
            rest = rest.repeat(3);
            (all, false)
        } else {
            weights(bird, &rig, &shape, &rest, map.as_ref(), None)
        };
        let mut skin = Self {
            parts: if layered { [single; 3] } else { [single, 0, 0] },
            free: [1.0; 5],
            lids: lids.collect(),
            weights,
            rest,
            triangles,
            ground,
            rig,
        };
        if can_walk {
            skin.part_legs(&distances);
        }
        let distances = skin.rest.iter().map(|p| bird.outline.distance(*p));
        let mut distances = Vec::from_iter(distances);
        if layered {
            for (k, distance) in distances.iter_mut().enumerate() {
                let layer = match bird.part_at(skin.rest[k]) {
                    4 => 0,
                    3 => 2,
                    _ => 1,
                };
                if layer != k / count {
                    *distance = 1.0;
                }
            }
        }
        let pose = Pose::default();
        let head = [-16.0, 18.0].map(|nod| Pose { nod, ..pose });
        let turned = [-16.0, 22.0].map(|turn| Pose { turn, ..pose });
        let head = skin.untorn(&[head, turned].concat(), &distances);
        let tail = skin.untorn(&[Pose { tail: 14.0, ..pose }], &distances);
        let ends = [[1.0, 1.0], [-1.0, -1.0], [1.0, 0.5], [-1.0, -0.5]];
        let wings = match skin.rig.wings.is_empty() {
            true => 1.0,
            false => skin.untorn(
                &ends.map(|wings| Pose {
                    wings,
                    beat: 1.0,
                    ..pose
                }),
                &distances,
            ),
        };
        let crouch = [Pose {
            crouch: 0.07,
            ..pose
        }];
        let ankles = skin.untorn(&crouch, &distances);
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
        let steps = match can_walk {
            true => skin.untorn(&steps, &distances),
            false => 0.0,
        };
        skin.free = [head, tail, wings, ankles, steps];
        if std::env::var("SHOW").is_ok() {
            let range = Beat::new(&skin.rig).range_();
            eprintln!("head {head:.2} tail {tail:.2} wings {wings:.2} of {} in {range:.0?}", skin.rig.wings.len());
        }
        skin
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
            // The leg that is nearer to the camera ends lower in the picture.
            let is_behind = |leg| (leg == 0) == (one.foot.y < other.foot.y);
            parts[leg.map_or(0, |leg| if is_behind(leg) { 1 } else { 2 })].push(triangle);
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

    /// How much of a step the legs can make, from 0 to 1. It is 0 if the bird can't walk, because fewer than two legs are
    /// known, or because they touch each other in the photo.
    pub fn stride(&self) -> f32 {
        let [.., steps] = self.free;
        steps
    }

    /// How much of these poses is possible without tearing the picture of the bird.
    fn untorn(&self, poses: &[Pose], distances: &[f32]) -> f32 {
        let edges = self
            .triangles
            .iter()
            .flat_map(|[a, b, c]| [[a, b], [b, c], [c, a]]);
        let edges = edges.map(|edge| edge.map(|k| *k as usize));
        let edges = Vec::from_iter(edges.filter(|edge| edge.iter().all(|k| distances[*k] < 0.0)));
        let most = poses.iter().flat_map(|pose| {
            let bent = self.bent(pose);
            let more = |&[a, b]: &[usize; 2]| {
                (bent[a] - bent[b]).length() - (self.rest[a] - self.rest[b]).length()
            };
            Vec::from_iter(edges.iter().map(more))
        });
        {
            // TRIAL: TORN=0.2 loosens the limit.
            let torn = std::env::var("TORN").ok().and_then(|text| text.parse().ok()).unwrap_or(TORN);
            (torn / most.fold(torn, f32::max)).min(1.0)
        }
    }

    /// How much each vertex follows the head and the tail, and how much it is carried by the legs, for judging a rig.
    pub fn shares(&self) -> impl Iterator<Item = (Point, [f32; 3])> + '_ {
        let weights = self.weights.iter().map(|w| [w.head, w.tail, w.carried]);
        self.rest.iter().copied().zip(weights)
    }

    /// The lists of the vertices and triangles as bytes, for sending them to another thread of a browser.
    pub fn lists(&self) -> Vec<u8> {
        let vertices = self.rest.iter().zip(&self.weights);
        let vertices = vertices.flat_map(|(p, w)| {
            let [[a, b], [c, d]] = w.wings;
            let ([e, f], [g, h]) = (w.ankles, w.feet);
            [
                p.x, p.y, w.head, w.tail, w.carried, w.chest, a, b, c, d, e, f, g, h,
            ]
        });
        let count = self.rest.len() as u32;
        let numbers = vertices.map(f32::to_le_bytes);
        let corners = self.triangles.iter().flatten().map(|k| k.to_le_bytes());
        let all = [count.to_le_bytes()].into_iter().chain(numbers);
        all.chain(corners).flatten().collect()
    }

    /// Puts the lists back. `None` if they do not belong together.
    pub fn with_lists(mut self, bytes: &[u8]) -> Option<Self> {
        let (words, _) = bytes.as_chunks::<4>();
        let (count, words) = words.split_first()?;
        let count = u32::from_le_bytes(*count);
        let (vertices, corners) = words.split_at_checked(14 * count as usize)?;
        (self.rest, self.weights) = (Vec::new(), Vec::new());
        for vertex in vertices.as_chunks::<14>().0 {
            let [x, y, head, tail, carried, chest, a, b, c, d, e, f, g, h] =
                vertex.map(f32::from_le_bytes);
            self.rest.push(Point::new(x, y));
            self.weights.push(Weights {
                head,
                tail,
                carried,
                chest,
                ankles: [e, f],
                feet: [g, h],
                wings: [[a, b], [c, d]],
            });
        }
        let corners = corners.as_chunks::<3>().0.iter();
        self.triangles = corners.map(|all| all.map(u32::from_le_bytes)).collect();
        let is_known = self.triangles.iter().flatten().all(|k| *k < count);
        is_known.then_some(self)
    }

    /// Where each vertex is in this pose, in units.
    pub fn bent(&self, pose: &Pose) -> Vec<Point> {
        let [head, tail, wings, ..] = self.free;
        let pose = &Pose {
            nod: pose.nod * head,
            turn: pose.turn * head,
            tail: pose.tail * tail,
            beat: pose.beat * wings,
            ..*pose
        };
        let beat = match pose.beat > 0.0 {
            true => Beat::new(&self.rig).moves(pose.wings, pose.beat),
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
        if [*swing, *lift, pose.crouch] == [0.0; 3] {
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
        let bent = match pose.crouch > 0.0 {
            true => ankle + (self.bent_ankle(rest, rest.hip + down, foot) - ankle) * crouches,
            false => ankle,
        };
        let ankle = rest.ankle.map_or(Point::default(), |at| bent - at);
        [ankle, foot - rest.foot]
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
                pose.wings.map(|wave| pose.beat * (36.0 * wave - 4.0)),
                across,
            );
        }
        p += across * ((rest - rig.body).dot(across) * pose.breath * weights.chest);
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
        let away = |one: &Bone| (one.from - leg.hip).length() + (one.to - leg.foot).length();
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

/// The weights of these points, and whether the legs are far enough apart to walk.
fn weights(
    bird: &Bird,
    rig: &Rig,
    shape: &Shape,
    points: &[Point],
    map: Option<&Map>,
    layer: Option<usize>,
) -> (Vec<Weights>, bool) {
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

    let head = rig.head.map(|head| {
        let is_head = match map {
            Some(map) => Vec::from_iter(map.of.iter().map(|part| *part == 1)),
            None => is_beyond_neck(bird, rig, shape),
        };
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
            if let Some(map) = map.filter(|map| map.of[k] >= 3) {
                let is_wing = map.of[k] < 5;
                return (layer.is_none() && !map.is_edge[k] || !is_wing).then_some(0.0);
            }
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
    let tail = rig.tail.map(|Bone { from, to }| {
        let line = to - from;
        let length = line.length().max(1e-3);
        let along = line / length;
        let fixed = cells.clone().map(|k| {
            is_in[k].then_some(())?;
            if let Some(map) = map {
                let is_wing = [3, 4].contains(&map.of[k]);
                return match map.of[k] {
                    _ if map.is_edge[k] || is_wing && layer.is_some() => None,
                    5 => Some(1.0),
                    _ => Some(0.0),
                };
            }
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
    let can_walk = gap(&legs, grid) > APART * grid.cell;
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

    let wings = fields(rig, shape)
        .into_iter()
        .enumerate()
        .map(|(number, (span, fixed))| {
            let Some(map) = map else {
                return (span, filled(fixed));
            };
            let own = map.wings[number];
            if let Some(layer) = layer {
                let is_own = layer == if own == 4 { 0 } else { 2 };
                return (span, vec![if is_own { 1.0 } else { 0.0 }; grid.len()]);
            }
            let fixed = (0..grid.len()).map(|k| {
                let is_free = !is_in[k] || map.is_edge[k];
                (!is_free).then_some(if map.of[k] == own { 1.0 } else { 0.0 })
            });
            (span, filled(fixed.collect()))
        });
    let wings = Vec::from_iter(wings);

    let at = |values: &Option<Vec<f32>>, p: Point| {
        values
            .as_ref()
            .map_or(0.0, |values| smooth(grid.at(values, p)))
    };
    let weights = |p: &Point| {
        let (mut head, mut tail) = (at(&head, *p), at(&tail, *p));
        let carried = grid.at(&carried, *p);
        if [Some(0), Some(2)].contains(&layer) {
            (head, tail) = (0.0, 0.0);
        }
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
    (points.iter().map(weights).collect(), can_walk)
}

/// TRIAL: 0 uses only the joints, 1 takes the weights from the parts, and 2 also draws the wings as layers of their own.
pub fn mode(bird: &Bird) -> u8 {
    let mode = std::env::var("PARTS").ok().and_then(|text| text.parse().ok());
    if bird.about.parts.is_some() {
        mode.unwrap_or(2)
    } else {
        0
    }
}

/// The part of each cell, which cells are near another part, and which part each wing of the rig is.
struct Map {
    of: Vec<u8>,
    is_edge: Vec<bool>,
    wings: Vec<u8>,
}

impl Map {
    fn new(bird: &Bird, rig: &Rig, shape: &Shape) -> Self {
        let grid = &shape.grid;
        let part = |k: usize| if shape.is_in[k] { bird.part_at(grid.center(k)) } else { 0 };
        let mut of = Vec::from_iter((0..grid.len()).map(part));
        for _ in 0..4 {
            let old = of.clone();
            for k in (0..grid.len()).filter(|&k| shape.is_in[k] && old[k] == 0) {
                of[k] = grid.touching(k).map(|k| old[k]).max().unwrap_or(0);
            }
        }
        let mut is_edge = vec![false; grid.len()];
        for k in 0..grid.len() {
            let near = grid.touching(k).flat_map(|k| grid.touching(k));
            is_edge[k] = of[k] > 0 && near.into_iter().any(|next| of[next] > 0 && of[next] != of[k]);
        }
        let near_share = |wing: &crate::limbs::Wing| near_share(bird, wing);
        let shares = Vec::from_iter(rig.wings.iter().map(near_share));
        let wings = match shares[..] {
            [a, b] if a > b => vec![3, 4],
            [_, _] => vec![4, 3],
            [a] if a >= 0 => vec![3],
            _ => vec![4],
        };
        Self { of, is_edge, wings }
    }
}

pub(crate) fn near_share(bird: &Bird, wing: &crate::limbs::Wing) -> i32 {
            let mut sum = 0;
            for step in 0..20 {
                let part = step as f32 / 20.0;
                for p in [
                    wing.shoulder * (1.0 - part) + wing.wrist * part,
                    wing.wrist * (1.0 - part) + wing.tip * part,
                ] {
                    sum += match bird.part_at(p) {
                        3 => 1,
                        4 => -1,
                        _ => 0,
                    };
                }
            }
            sum
}

/// TRIAL: a folded wing is never the far one, except for its tip.
pub(crate) fn has_two_wings(bird: &Bird) -> bool {
    let Some(parts) = bird.about.parts.as_ref().filter(|_| mode(bird) > 0) else {
        return false;
    };
    let count = |is: fn(u8) -> bool| parts.of.iter().filter(|part| is(**part)).count() as f32;
    count(|part| part == 4) > 0.08 * count(|part| part > 0)
}
