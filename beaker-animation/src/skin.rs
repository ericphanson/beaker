//! A mesh over the picture of a bird, and how it follows the joints.
//!
//! Every vertex has a weight for the head, the tail and the legs, from 0 to 1. A joint does not turn the vertices between
//! two parts by a mean of two positions, which would make the neck thinner, but by a part of its angle.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::Bird;
use serde::{Deserialize, Serialize};

use crate::rig::{is_beyond_neck, legs, Bone, Eye, Rig, Shape};

/// Cells of the mesh along the longer side of the picture, and across an eye.
const CELLS: f32 = 36.0;
const EYE_CELLS: usize = 10;
/// The skin around an eye moves within this many radii of the eye.
const LIDS: f32 = 1.7;
/// An eye so close to the edge of the head, in radii, is never closed, because the edge would move.
const LEAST_LIDS: f32 = 1.1;
/// Neighbors in the mesh move at most this far apart, in units. Farther apart, the picture between them looks torn.
const TORN: f32 = 0.05;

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
    /// How far the wings of a flying bird are above (or, below 0, under) where they are in the photo, in degrees, at the
    /// shoulder and at the tip.
    pub wings: [f32; 2],
}

impl Pose {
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
            wings: self.wings.map(|angle| angle * share),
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
}

/// The long lists are not serialized with the rest, because they would be large as JSON. See [`Skin::lists`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Skin {
    pub rig: Rig,
    /// Where each vertex is in the photo, in units.
    #[serde(skip)]
    pub rest: Vec<Point>,
    #[serde(skip)]
    pub triangles: Vec<[u32; 3]>,
    #[serde(skip)]
    pub(crate) weights: Vec<Weights>,
    /// Around this point the body leans.
    ground: Point,
    /// How much of its motion the head and the tail can make without tearing the picture, from 0 to 1. A bill that lies on
    /// the breast can hardly move, for example.
    free: [f32; 2],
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
        let feet = Vec::from_iter(rig.legs.iter().map(|leg| leg.to));
        let ground = if feet.is_empty() {
            Point::new(rig.body.x, bounds.bottom.min(rig.body.y + 1.3 * rig.girth))
        } else {
            feet.iter().fold(Point::default(), |sum, foot| sum + *foot) / feet.len() as f32
        };
        let lids = rig.eyes.iter().map(|eye| {
            let room = -bird.outline.distance(eye.at) / eye.radius;
            (0.92 * room).min(LIDS)
        });
        let mut skin = Self {
            free: [1.0; 2],
            lids: lids.collect(),
            weights: weights(bird, &rig, &shape, &rest),
            rest,
            triangles,
            ground,
            rig,
        };
        let pose = Pose::default();
        let head = [-16.0, 18.0].map(|nod| Pose { nod, ..pose });
        let turned = [-16.0, 22.0].map(|turn| Pose { turn, ..pose });
        let head = skin.untorn(&[head, turned].concat(), &distances);
        let tail = skin.untorn(&[Pose { tail: 14.0, ..pose }], &distances);
        skin.free = [head, tail];
        skin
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
        (TORN / most.fold(TORN, f32::max)).min(1.0)
    }

    /// How much each vertex follows the head and the tail, and how much it is carried by the legs, for judging a rig.
    pub fn shares(&self) -> impl Iterator<Item = (Point, [f32; 3])> + '_ {
        let weights = self.weights.iter().map(|w| [w.head, w.tail, w.carried]);
        self.rest.iter().copied().zip(weights)
    }

    /// The lists of the vertices and triangles as bytes, for sending them to another thread of a browser.
    pub fn lists(&self) -> Vec<u8> {
        let vertices = self.rest.iter().zip(&self.weights);
        let vertices = vertices.flat_map(|(p, w)| [p.x, p.y, w.head, w.tail, w.carried, w.chest]);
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
        let (vertices, corners) = words.split_at_checked(6 * count as usize)?;
        (self.rest, self.weights) = (Vec::new(), Vec::new());
        for vertex in vertices.as_chunks::<6>().0 {
            let [x, y, head, tail, carried, chest] = vertex.map(f32::from_le_bytes);
            self.rest.push(Point::new(x, y));
            self.weights.push(Weights {
                head,
                tail,
                carried,
                chest,
            });
        }
        let corners = corners.as_chunks::<3>().0.iter();
        self.triangles = corners.map(|all| all.map(u32::from_le_bytes)).collect();
        let is_known = self.triangles.iter().flatten().all(|k| *k < count);
        is_known.then_some(self)
    }

    /// Where each vertex is in this pose, in units.
    pub fn bent(&self, pose: &Pose) -> Vec<Point> {
        let [head, tail] = self.free;
        let pose = &Pose {
            nod: pose.nod * head,
            turn: pose.turn * head,
            tail: pose.tail * tail,
            ..*pose
        };
        let points = self.rest.iter().zip(&self.weights);
        let across = Point::toward(self.rig.axis + 90.0);
        points
            .map(|(p, weights)| self.moved(*p, weights, pose, across))
            .collect()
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
        if rig.is_flying {
            p = self.flapped(p, pose.wings, across);
        }
        p += across * ((rest - rig.body).dot(across) * pose.breath * weights.chest);
        p = around(p, self.ground, side * pose.lean * weights.carried);
        p + Point::new(0.0, pose.crouch * weights.carried - pose.hop)
    }

    /// Wings turn around the body, which makes them shorter in the picture. It also moves the tips up or down, but hardly for
    /// a bird that is seen from right below, whose wings can point up and down in the picture.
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

/// The legs of the rig with their cells. A person can have moved a foot, so that it is not at the end of a thin part.
fn legs_of(bird: &Bird, rig: &Rig, shape: &Shape) -> Vec<(Bone, Vec<usize>)> {
    let mut found = legs(bird, rig, shape);
    let its = rig.legs.iter().map(|leg| {
        let away = |one: &Bone| (one.from - leg.from).length() + (one.to - leg.to).length();
        // Another grid gives slightly other joints.
        if let Some(k) = found.iter().position(|(one, _)| away(one) < 0.15) {
            return found.swap_remove(k);
        }
        let line = leg.to - leg.from;
        let is_near = |k: &usize| {
            let off = shape.grid.center(*k) - leg.from;
            let along = (off.dot(line) / line.dot(line).max(1e-6)).clamp(0.0, 1.2);
            shape.is_in[*k] && (off - line * along).length() < 0.35 * rig.girth
        };
        (*leg, (0..shape.grid.len()).filter(is_near).collect())
    });
    its.collect()
}

fn weights(bird: &Bird, rig: &Rig, shape: &Shape, points: &[Point]) -> Vec<Weights> {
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
        let is_head = is_beyond_neck(bird, rig, shape);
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
    let tail = rig.tail.map(|Bone { from, to }| {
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
    for (leg, cells) in legs {
        let length = (leg.to - leg.from).length();
        for k in cells {
            let from_hip = (grid.center(k) - leg.from).length();
            carried[k] = (from_hip > 0.72 * length).then_some(0.0);
        }
    }
    let carried = filled(carried);

    let at = |values: &Option<Vec<f32>>, p: Point| {
        values
            .as_ref()
            .map_or(0.0, |values| smooth(grid.at(values, p)))
    };
    let weights = |p: &Point| {
        let (head, tail, carried) = (at(&head, *p), at(&tail, *p), grid.at(&carried, *p));
        let off = (*p - rig.body).length() / (1.9 * rig.girth);
        let chest = (1.0 - off * off).max(0.0) * (1.0 - head) * (1.0 - tail) * carried;
        Weights {
            head,
            tail,
            carried,
            chest,
        }
    };
    points.iter().map(weights).collect()
}
