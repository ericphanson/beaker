//! Spread wings of which only the outline is known.

use beaker_collage::geometry::Point;
use beaker_collage::Bird;

use crate::limbs::{Limbs, Wing};
use crate::rig::{is_beyond_neck, Rig, Shape};

/// A wing of which only the outline is known is at least this long, compared with the other wing, or in units if both are
/// not known.
const LEAST: [f32; 2] = [0.4, 0.5];
/// Its wrist is this far from the body, as a part of its length.
const INNER: f32 = 0.4;
/// It is a tail instead if it begins this far back on the body, as a part of its length, and goes straight on. The second
/// number is the cosine of 18 degrees.
const BEHIND: f32 = 0.7;
const STRAIGHT: f32 = 0.95;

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

/// How far a point is from a line between two others.
pub(crate) fn from_line(p: Point, [from, to]: [Point; 2]) -> f32 {
    let (line, off) = (to - from, p - from);
    let along = (off.dot(line) / line.dot(line).max(1e-6)).clamp(0.0, 1.0);
    (off - line * along).length()
}

impl Wing {
    pub(crate) fn distance(&self, p: Point) -> f32 {
        let inner = from_line(p, [self.shoulder, self.wrist]);
        inner.min(from_line(p, [self.wrist, self.tip]))
    }
}

/// The head, the body and the tail, which the wings do not move.
pub(crate) struct Trunk {
    /// The lines along the neck, the back and the tail.
    pub lines: [[Point; 2]; 3],
    /// Half of its width.
    pub half: f32,
}

impl Trunk {
    pub fn new(rig: &Rig) -> Self {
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

    pub fn distance(&self, p: Point) -> f32 {
        let all = self.lines.map(|line| from_line(p, line));
        all.into_iter().fold(f32::INFINITY, f32::min)
    }
}
