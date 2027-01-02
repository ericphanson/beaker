//! The joints of a bird, as the detector finds them. `models/detector/training/joints/README.md` defines them.

use serde::{Deserialize, Serialize};

use crate::geometry::{rounded, Point};

/// Where a joint is, or the best guess if it is hidden.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Mark {
    pub at: Point,
    /// Above 0 if the joint can be seen. For the bill, the neck and the tail this is not reliable.
    pub seen: f32,
    /// How much of the probability is near this place, from 0 to 1.
    pub sure: f32,
}

/// All joints of a bird. Which of its two legs or wings is the left one is a guess.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Joints {
    /// The tip of the bill.
    pub bill: Mark,
    /// The base of the neck.
    pub neck: Mark,
    pub tail_base: Mark,
    pub tail: Mark,
    /// Where a leg leaves the feathers, the ankle, and the foot.
    pub legs: [[Mark; 3]; 2],
    /// Shoulder, wrist and tip.
    pub wings: [[Mark; 3]; 2],
}

impl Joints {
    pub const COUNT: usize = 16;

    /// In the order of the model's outputs.
    pub fn from_marks(marks: [Mark; Self::COUNT]) -> Self {
        let limb = |first: usize| [0, 1, 2].map(|k| marks[first + k]);
        Self {
            bill: marks[0],
            neck: marks[1],
            tail_base: marks[2],
            tail: marks[3],
            legs: [limb(4), limb(7)],
            wings: [limb(10), limb(13)],
        }
    }

    /// The same joints on another picture.
    pub fn moved(self, to: impl Fn(Point) -> Point) -> Self {
        let mark = |mark: Mark| Mark {
            at: to(mark.at),
            ..mark
        };
        Self {
            bill: mark(self.bill),
            neck: mark(self.neck),
            tail_base: mark(self.tail_base),
            tail: mark(self.tail),
            legs: self.legs.map(|leg| leg.map(mark)),
            wings: self.wings.map(|wing| wing.map(mark)),
        }
    }

    /// See [`About::rounded`](crate::About::rounded).
    pub fn rounded(self) -> Self {
        let mark = |mark: Mark| Mark {
            at: mark.at.rounded(),
            seen: rounded(mark.seen, 1),
            sure: rounded(mark.sure, 2),
        };
        Self {
            bill: mark(self.bill),
            neck: mark(self.neck),
            tail_base: mark(self.tail_base),
            tail: mark(self.tail),
            legs: self.legs.map(|leg| leg.map(mark)),
            wings: self.wings.map(|wing| wing.map(mark)),
        }
    }
}
