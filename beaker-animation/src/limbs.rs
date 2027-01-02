//! Which of the joints that the detector has found can be used. About 40% of birds have at least one joint in a wrong place,
//! so a limb whose joints cannot all be right is left out. Then it does not move, or the outline tells where it is.
//!
//! All limits were chosen on birds with labeled joints (`models/detector/training/joints/README.md`). Lengths are fractions of
//! the longer side of the bird.

use beaker_collage::geometry::Point;
use beaker_collage::joints::Mark;
use beaker_collage::Bird;
use serde::{Deserialize, Serialize};

use crate::rig::{bounds, Line};

/// How likely the places of joints have to be. A tail in a wrong place looks worse than one that stays still.
const SURE: f32 = 0.5;
const SURE_TAIL: f32 = 0.6;
/// If one wing is right, this is enough for the other one, as long as its tip can be seen. A bird that only beats one of its
/// wings looks odd.
const SURE_SECOND: f32 = 0.35;
/// Joints are at most this far outside of the outline.
const OUTSIDE: f32 = 0.05;
/// A foot is at least this far from where the leg leaves the feathers, and at most this far.
const LEG: [f32; 2] = [0.05, 0.6];
/// It is lower by at least this fraction of the length of the leg.
const DOWN: f32 = 0.3;
/// Two legs that are closer than this are the same one.
const APART: f32 = 0.05;
/// An ankle makes the way from the body to the foot at most this many times as long, and it is at least this part of the
/// length of the leg from both of its ends.
const DETOUR: f32 = 1.4;
const PART: f32 = 0.2;
/// The longest inner and outer part of a wing.
const WING: [f32; 2] = [0.4, 0.6];
/// Only one of the tips of a wing and the tail can be right if they are closer than this: the more certain one.
const FROM_TAIL: f32 = 0.1;

/// The same for a wing of which only the outline is known, and for feet, even if they are probably hidden.
const NEAR_OTHERS: f32 = 0.12;
const UNSEEN: f32 = -2.0;
/// Hips and feet of birds in the air count as visible from this value on. The detector is too careful there
/// (`models/detector/training/joints/README.md`).
const SEEN_IN_AIR: f32 = -1.25;
/// The outline and the detector mean the same foot if they are at most this far apart.
const SAME: f32 = 0.08;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Leg {
    /// Where it leaves the feathers.
    pub hip: Point,
    /// `None` if the leg is straight, or if nobody knows.
    pub ankle: Option<Point>,
    pub foot: Point,
}

impl From<Line> for Leg {
    fn from(
        Line {
            from: hip,
            to: foot,
        }: Line,
    ) -> Self {
        Self {
            hip,
            ankle: None,
            foot,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Wing {
    pub shoulder: Point,
    pub wrist: Point,
    pub tip: Point,
}

/// The limbs of a bird that can be right.
#[derive(Debug, Clone, Default)]
pub struct Limbs {
    /// The tip of the bill.
    pub bill: Option<Point>,
    pub neck: Option<Point>,
    pub tail: Option<Line>,
    pub legs: Vec<Leg>,
    /// The same if the bird is in the air, where legs point anywhere.
    pub trailing: Vec<Leg>,
    /// Only spread wings.
    pub wings: Vec<Wing>,
    /// How likely the place of their least certain joint is.
    pub sure: f32,
    /// Feet that can be seen, also those of legs that are not certain.
    feet: Vec<Point>,
    /// Where the tail and the feet probably end.
    others: Vec<Point>,
    /// The longer side of the bird.
    unit: f32,
    /// Whether a shoulder can be seen, which is only so if a wing is spread.
    pub is_spread: bool,
}

impl Limbs {
    /// `None` if nobody has looked for the joints.
    pub fn of(bird: &Bird) -> Option<Self> {
        let size = bounds(bird).size();
        let unit = size.x.max(size.y);
        let known = bird.about.joints?.moved(|at| bird.to_units(at));
        let away = |a: Point, b: Point| (a - b).length() / unit;
        let is_on_bird = |mark: &Mark| bird.outline.distance(mark.at) < OUTSIDE * unit;
        let is_sure = |mark: &Mark, least: f32| mark.sure >= least && is_on_bird(mark);
        let can_be_seen = |mark: &Mark| mark.seen > 0.0 && is_sure(mark, SURE);

        let bill = Some(known.bill).filter(|bill| is_sure(bill, SURE));
        let neck = Some(known.neck).filter(|neck| is_sure(neck, SURE));
        let tail = [known.tail_base, known.tail];
        let is_tail = tail.iter().all(|mark| is_sure(mark, SURE_TAIL));

        let leg = |[hip, ankle, foot]: [Mark; 3], is_in_air: bool| {
            let length = away(hip.at, foot.at);
            let is_down = is_in_air || (foot.at - hip.at).y > DOWN * length * unit;
            let least = if is_in_air { SEEN_IN_AIR } else { 0.0 };
            let is_leg = [hip, foot]
                .iter()
                .all(|mark| mark.seen > least && is_sure(mark, SURE));
            let (upper, lower) = (away(hip.at, ankle.at), away(ankle.at, foot.at));
            let is_between = upper.min(lower) > PART * length && upper + lower < DETOUR * length;
            let has_ankle = can_be_seen(&ankle) && is_between;
            let leg = Leg {
                hip: hip.at,
                ankle: has_ankle.then_some(ankle.at),
                foot: foot.at,
            };
            let is_leg = is_leg && is_down && (LEG[0]..=LEG[1]).contains(&length);
            is_leg.then_some((hip.sure.min(foot.sure), leg))
        };
        let [legs, trailing] = [false, true].map(|is_in_air| {
            let legs = known.legs.into_iter();
            let mut legs = Vec::from_iter(legs.filter_map(|marks| leg(marks, is_in_air)));
            if let [(first, one), (second, other)] = legs[..] {
                let gap = away(one.hip, other.hip).max(away(one.foot, other.foot));
                if gap < APART {
                    legs.remove(if first < second { 0 } else { 1 });
                }
            }
            Vec::from_iter(legs.into_iter().map(|(_, leg)| leg))
        });

        let wing = |marks: [Mark; 3], is_known: &dyn Fn([&Mark; 3]) -> bool| {
            let [shoulder, wrist, tip] = marks.map(|mark| mark.at);
            let (inner, outer) = (wrist - shoulder, tip - wrist);
            // It is stretched, and not folded back.
            let is_straight = inner.dot(outer) > 0.0;
            let is_long = away(shoulder, wrist) > WING[0] || away(wrist, tip) > WING[1];
            let is_wing = is_known(marks.each_ref()) && is_straight && !is_long;
            let is_tail = away(tip, known.tail.at) < FROM_TAIL && marks[2].sure < known.tail.sure;
            let sure = marks.iter().map(|mark| mark.sure).fold(1.0, f32::min);
            let wing = Wing {
                shoulder,
                wrist,
                tip,
            };
            (is_wing && !is_tail).then_some((sure, wing))
        };
        let is_first = |marks: [&Mark; 3]| marks.into_iter().all(can_be_seen);
        let is_second = |marks: [&Mark; 3]| {
            marks[2].seen > 0.0 && marks.iter().all(|mark| is_sure(mark, SURE_SECOND))
        };
        let wings = known.wings.map(|marks| wing(marks, &is_first));
        let wings: Vec<(f32, Wing)> = match wings {
            [Some(first), None] | [None, Some(first)] => {
                let other = known.wings[usize::from(wings[0].is_some())];
                let second = wing(other, &is_second);
                let is_other =
                    |(_, second): &(f32, Wing)| away(first.1.tip, second.tip) > FROM_TAIL;
                Vec::from_iter([first].into_iter().chain(second.filter(is_other)))
            }
            both => both.into_iter().flatten().collect(),
        };
        let feet = known.legs.iter().map(|[.., foot]| foot);
        let feet = feet.filter(|foot| foot.seen > UNSEEN && is_sure(foot, SURE));
        let seen = known.legs.iter().filter(|[.., foot]| foot.seen > 0.0);
        Some(Self {
            feet: seen.map(|[.., foot]| foot.at).collect(),
            others: feet.chain([&known.tail]).map(|mark| mark.at).collect(),
            unit,
            bill: bill.map(|bill| bill.at),
            neck: neck.map(|neck| neck.at),
            tail: is_tail.then_some(Line {
                from: known.tail_base.at,
                to: known.tail.at,
            }),
            legs,
            trailing,
            sure: wings.iter().map(|(sure, _)| *sure).fold(1.0, f32::min),
            wings: wings.into_iter().map(|(_, wing)| wing).collect(),
            is_spread: known.wings.iter().any(|[shoulder, ..]| shoulder.seen > 0.0),
        })
    }

    /// Adds legs from the outline that end at a foot of which the detector has not found the whole leg.
    pub(crate) fn add_legs(&mut self, found: impl Iterator<Item = Leg>) {
        let is_near = |a: Point, b: Point, share: f32| (a - b).length() < share * self.unit;
        for leg in found {
            let is_foot = self.feet.iter().any(|foot| is_near(*foot, leg.foot, SAME));
            let is_known = |known: &Leg| is_near(known.foot, leg.foot, 2.0 * SAME);
            if is_foot && self.legs.len() < 2 && !self.legs.iter().any(is_known) {
                self.legs.push(leg);
            }
        }
    }

    /// Whether this is the tip of the tail or a foot rather than that of a wing.
    pub(crate) fn is_other_tip(&self, tip: Point) -> bool {
        let mut others = self.others.iter();
        others.any(|other| (*other - tip).length() < NEAR_OTHERS * self.unit)
    }
}
