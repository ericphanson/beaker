//! The joints and the bones of a bird as it moves. They follow the mesh, so they are where the picture is.

use beaker_collage::geometry::Point;
use serde::{Deserialize, Serialize};

use crate::bones::Bone;
use crate::rig::Joint;
use crate::skin::{Pose, Skin};

/// A point of the photo in a triangle of the mesh: how much of each corner it is made of.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Pin {
    corners: [u32; 3],
    shares: [f32; 3],
}

impl Pin {
    /// In the first of these triangles that contains the point. If there is none, it goes with the nearest corner.
    fn new(at: Point, triangles: [&[[u32; 3]]; 2], rest: &[Point]) -> Self {
        let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
        let within = |corners: &[u32; 3]| {
            let [a, b, c] = corners.map(|k| rest[k as usize]);
            let whole = cross(b - a, c - a);
            let shares = [cross(b - at, c - at), cross(c - at, a - at)].map(|part| part / whole);
            let shares = [shares[0], shares[1], 1.0 - shares[0] - shares[1]];
            let is_in = whole != 0.0 && shares.iter().all(|share| *share > -1e-3);
            is_in.then_some(Self {
                corners: *corners,
                shares,
            })
        };
        let mut all = triangles.into_iter().flatten();
        all.find_map(within).unwrap_or_else(|| {
            let away = |k: &u32| (rest[*k as usize] - at).length();
            let corners = triangles.into_iter().flatten().flatten().copied();
            let nearest = corners.min_by(|a, b| away(a).total_cmp(&away(b)));
            Self {
                corners: [nearest.unwrap_or(0); 3],
                shares: [1.0, 0.0, 0.0],
            }
        })
    }

    /// How far the point has moved with the mesh.
    fn moved(&self, bent: &[Point], rest: &[Point]) -> Point {
        let corners = self.corners.iter().zip(self.shares);
        corners.fold(Point::default(), |sum, (k, share)| {
            sum + (bent[*k as usize] - rest[*k as usize]) * share
        })
    }
}

impl Skin {
    /// Finds the joints in the mesh, so that they move with it.
    pub(crate) fn pin(&mut self) {
        let [body, behind, _] = self.parts;
        let (body, legs) = self.triangles.split_at(body);
        let (behind, front) = legs.split_at(behind);
        let ends = self.rig.bones().into_iter().flat_map(|bone| bone.ends);
        let joints = ends.map(|end| end.joint);
        let joints = joints.chain(self.rig.joints().into_iter().map(|(joint, _)| joint));
        let pins = joints.filter_map(|joint| {
            // Each of two legs that can walk has triangles of its own.
            let own = match joint {
                Joint::Hip(k) | Joint::Ankle(k) | Joint::Foot(k) => {
                    let is_behind = self.is_behind(k);
                    [if is_behind { behind } else { front }, body]
                }
                _ => [body, legs],
            };
            Some((joint, Pin::new(self.rig.at(joint)?, own, &self.rest)))
        });
        self.pins = pins.collect();
    }

    /// Where a joint is if the vertices are there, see [`Skin::bent`].
    pub fn joint_in(&self, bent: &[Point], joint: Joint) -> Option<Point> {
        let mut pins = self.pins.iter();
        let (_, pin) = pins.find(|(known, _)| *known == joint)?;
        Some(self.rig.at(joint)? + pin.moved(bent, &self.rest))
    }

    /// The bones in this pose. They move with the picture.
    pub fn bones(&self, pose: &Pose) -> Vec<Bone> {
        self.bones_in(&self.bent(pose))
    }

    /// The same for the vertices of a pose.
    pub fn bones_in(&self, bent: &[Point]) -> Vec<Bone> {
        let mut bones = self.rig.bones();
        for end in bones.iter_mut().flat_map(|bone| &mut bone.ends) {
            end.at = self.joint_in(bent, end.joint).unwrap_or(end.at);
        }
        bones
    }
}
