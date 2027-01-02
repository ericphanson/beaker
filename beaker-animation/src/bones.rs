//! The bones of a bird, for people who want to see how it is done.

use beaker_collage::geometry::Point;
use beaker_collage::reason::Source;
use serde::{Deserialize, Serialize};

use crate::rig::{Joint, Rig};

/// What a bone belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Limb {
    /// From the middle of the head to the tip of the bill.
    Bill,
    Neck,
    Back,
    Tail,
    /// The leg with this number of [`Rig::legs`], or of [`Rig::trailing`] in the air.
    Leg(usize),
    /// The wing with this number of [`Rig::wings`].
    Wing(usize),
}

/// The end of a bone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct End {
    pub joint: Joint,
    /// In units of the bird.
    pub at: Point,
    /// [`Source::Photo`] if the detector has found it, [`Source::Outline`] if it was guessed from the shape of the bird, and
    /// [`Source::Person`] if somebody has put it there.
    pub from: Source,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub limb: Limb,
    pub ends: [End; 2],
}

impl Rig {
    /// The bones as they are in the photo.
    pub fn bones(&self) -> Vec<Bone> {
        let mut lines = vec![
            (Limb::Bill, [Joint::Head, Joint::Bill]),
            (Limb::Neck, [Joint::Neck, Joint::Head]),
        ];
        let back = if self.tail.is_some() {
            Joint::TailBase
        } else {
            Joint::Body
        };
        lines.push((Limb::Back, [Joint::Neck, back]));
        if self.tail.is_some() {
            lines.push((Limb::Tail, [Joint::TailBase, Joint::TailTip]));
        }
        for (k, leg) in self.legs.iter().chain(&self.trailing).enumerate() {
            let (hip, ankle, foot) = (Joint::Hip(k), Joint::Ankle(k), Joint::Foot(k));
            match leg.ankle {
                Some(_) => {
                    lines.extend([[hip, ankle], [ankle, foot]].map(|line| (Limb::Leg(k), line)))
                }
                None => lines.push((Limb::Leg(k), [hip, foot])),
            }
        }
        for k in 0..self.wings.len() {
            let (shoulder, wrist, tip) = (Joint::Shoulder(k), Joint::Wrist(k), Joint::WingTip(k));
            lines.extend([[shoulder, wrist], [wrist, tip]].map(|line| (Limb::Wing(k), line)));
        }
        let end = |joint: Joint| {
            Some(End {
                joint,
                at: self.at(joint)?,
                from: self.source(joint),
            })
        };
        let bones = lines.into_iter().filter_map(|(limb, [from, to])| {
            let ends = [end(from)?, end(to)?];
            Some(Bone { limb, ends })
        });
        bones.collect()
    }
}
