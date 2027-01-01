//! What a bird does in a scene. Its photo says whether it flies, swims, walks or sits, and its species says how: an eagle soars, a
//! plover runs and stops, and a sparrow hops.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::joints::Mark;
use beaker_collage::pose::Pose as Seen;
use beaker_collage::traits::{Flight, Gait, Life, Traits};
use beaker_collage::{Bird, Names};

use crate::reason::{Reason, Source};
use crate::rig::Rig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Fly,
    Swim,
    /// It stands in shallow water.
    Wade,
    Walk,
    /// It sits on something and looks around.
    Perch,
}

/// What is typical of the species of a bird, or of its genus or family.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Habit {
    name: Option<String>,
    traits: Option<Traits>,
}

impl Habit {
    pub fn of(bird: &Bird) -> Self {
        let names = bird.about.names.as_ref();
        let name = |names: &Names| names.english.as_ref().unwrap_or(&names.scientific).clone();
        Self {
            name: names.map(name),
            traits: names.and_then(|names| names.traits),
        }
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// `None` is a bird without a name. It does nothing unusual.
    pub fn flight(&self) -> Option<Flight> {
        self.traits.map(|traits| traits.flight)
    }

    pub fn gait(&self) -> Gait {
        self.traits.map_or(Gait::Walks, |traits| traits.gait)
    }

    /// Whether it swims where its feet don't reach the ground, so that they are never seen in the water.
    fn swims(&self) -> bool {
        let lives = self.traits.map(|traits| traits.life);
        // Gulls and terns are flyers.
        matches!(lives, Some(Life::Swimmer | Life::Diver | Life::Flyer))
    }

    /// The true size to the eye, in centimeters.
    pub fn size(&self, is_flying: bool) -> Option<f32> {
        self.traits.map(|traits| traits.size(is_flying))
    }

    /// The reason for something that is typical of this species. `what` is that, for example `soars`.
    fn because(&self, what: &str, so: impl Into<String>) -> Reason {
        let known = match &self.name {
            Some(name) if self.traits.is_some() => format!("{name}: {what}"),
            Some(name) => format!("{name}, about which nothing is known"),
            None => "Unknown species".into(),
        };
        Reason::new(known, Source::Species, so)
    }

    pub fn why_flight(&self, so: impl Into<String>) -> Reason {
        let what = match self.flight() {
            Some(Flight::Soars) => "soars",
            Some(Flight::Glides) => "beats its wings and glides in turns",
            Some(Flight::Bounds) => "closes its wings between short rows of beats",
            Some(Flight::Hovers) => "can stay in one place in the air",
            Some(Flight::Never) => "can't fly",
            Some(Flight::Flaps) | None => "beats its wings all the time",
        };
        self.because(what, so)
    }

    pub fn why_gait(&self, so: &str) -> Reason {
        let what = match self.gait() {
            Gait::Walks => "walks",
            Gait::Runs => "runs",
            Gait::Hops => "hops",
            Gait::Climbs => "climbs",
            Gait::Barely => "hardly walks",
        };
        self.because(what, so)
    }

    /// `times` is how large it is drawn, compared with the others.
    pub fn why_size(&self, is_flying: bool, times: f32) -> Reason {
        let what = match self.traits {
            Some(traits) if is_flying => format!("wingspan about {:.0} cm", traits.wingspan()),
            Some(traits) if traits.mass < 1000.0 => format!("{:.0} g", traits.mass),
            Some(traits) => format!("{:.1} kg", traits.mass / 1000.0),
            None => String::new(),
        };
        let from = match self.traits {
            Some(_) if is_flying => {
                ". The wingspan is estimated from its weight and its folded wing"
            }
            Some(_) => ". Its size is estimated from its weight",
            None => "",
        };
        self.because(
            &what,
            format!("Drawn in {times:.1} times the usual size{from}"),
        )
    }
}

/// Whether a bird holds a wing open. Then the detector sees its shoulder, which the feathers hide otherwise.
pub(super) fn has_open_wings(bird: &Bird) -> bool {
    /// Less than what makes the detector certain (0), because it is often too careful. `docs/scenes.md` has measurements.
    const OPEN: f32 = -1.0;
    let wings = bird.about.joints.map(|joints| joints.wings);
    wings.is_some_and(|wings| wings.iter().any(|[shoulder, ..]| shoulder.seen > OPEN))
}

impl Role {
    /// What the photo shows, with the reasons, of which the first is the most important one. If the model isn't sure, the bird gets
    /// a part that suits what can be seen of it.
    pub fn of(bird: &Bird, rig: &Rig) -> (Self, Vec<Reason>) {
        let seen = |known: &str, so: &str| Reason {
            sure: bird.about.pose_sure,
            ..Reason::new(known, Source::Photo, so)
        };
        let unsure = |known: &str, from: Source, so: &str| vec![Reason::new(known, from, so)];
        match bird.about.pose {
            Some(Seen::Flying) => (Self::Fly, vec![seen("Flying", "Flies")]),
            Some(Seen::InWater) => match stands(bird, rig) {
                (true, why) => (
                    Self::Wade,
                    vec![seen("In water", "Stands or wades there"), why],
                ),
                (false, why) => (Self::Swim, vec![seen("In water", "Swims"), why]),
            },
            Some(Seen::OnGround) => (
                Self::Walk,
                vec![seen("On the ground", "Walks or stands there")],
            ),
            Some(Seen::InVegetation) => {
                (Self::Perch, vec![seen("In vegetation", "Sits on a wire")])
            }
            Some(Seen::OnStructure) => {
                (Self::Perch, vec![seen("On a structure", "Sits on a wire")])
            }
            // The detector doesn't know what the bird does.
            None if rig.is_flying => (
                Self::Fly,
                unsure("Pose unclear, wings spread", Source::Photo, "Flies"),
            ),
            None => match legs(bird, rig) {
                Some(from) => (
                    Self::Walk,
                    unsure("Pose unclear, legs visible", from, "Walks or stands"),
                ),
                None => {
                    let why = unsure("Pose unclear", Source::Photo, "Sits on a wire");
                    (Self::Perch, why)
                }
            },
        }
    }
}

/// How the legs were found if some can be seen: by the detector, or on the outline.
fn legs(bird: &Bird, rig: &Rig) -> Option<Source> {
    // Short legs can also be the edge of the belly in the water.
    let mut long = (rig.legs.iter()).filter(|leg| (leg.foot - leg.hip).length() > 0.25);
    long.next().map(|_| match bird.about.joints {
        Some(_) => Source::Photo,
        None => Source::Outline,
    })
}

/// Whether a bird in the water stands there instead of swimming, and why.
fn stands(bird: &Bird, rig: &Rig) -> (bool, Reason) {
    /// The belly of a swimmer is about this far below the middle of its body, in units of its girth.
    const BELLY: f32 = 1.7;
    const STANDS: &str = "Stands in shallow water";
    let bounds = Rect::around(bird.outline.extremes.iter().copied());
    if (bounds.bottom - rig.body.y) / rig.girth > BELLY {
        let why = Reason::new("Body high above the water", Source::Outline, STANDS);
        return (true, why);
    }
    if !hidden_feet(bird).is_empty() {
        return (true, Reason::new("Visible feet", Source::Photo, STANDS));
    }
    let habit = Habit::of(bird);
    match legs(bird, rig) {
        Some(from) if !habit.swims() => (true, Reason::new("Visible legs", from, STANDS)),
        Some(_) => (
            false,
            habit.because("swims", "Swims, although legs can be seen"),
        ),
        None => {
            let why = Reason::new("No legs to be seen", Source::Outline, "Swims");
            (false, why)
        }
    }
}

/// Where the detector believes the feet to be, also if feathers, leaves or a branch hide them, in units. The feet of a bird that
/// swims are so unlikely to be seen that they aren't among them. The limits are those of `limbs.rs`.
pub(crate) fn hidden_feet(bird: &Bird) -> Vec<Point> {
    const UNSEEN: f32 = -2.0;
    const SURE: f32 = 0.5;
    let legs = bird.about.joints.iter().flat_map(|joints| joints.legs);
    legs.map(|[.., foot]| foot)
        .filter(|foot| foot.seen > UNSEEN && foot.sure > SURE)
        .map(|foot| bird.to_units(foot.at))
        .collect()
}

/// From where the photo shows the bird.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum View {
    /// It can go to the side on which its head is, or to the other one if it is mirrored. This is also how a bird that is seen
    /// from below moves: if it turned freely, but wasn't really seen from below, it would fly upside down.
    Side { goes_right: bool },
    /// From the front or the back. If it went to a side, it would seem to slide.
    Front,
}

impl View {
    pub fn of(bird: &Bird, rig: &Rig) -> (Self, Reason) {
        const STAYS: &str = "Never goes to a side";
        let along = Point::toward(rig.axis);
        let is_level = along.x.abs() > 0.3;
        if is_foreshortened(bird, rig) {
            let known = "Seen from the front or from behind";
            return (Self::Front, Reason::new(known, Source::Photo, STAYS));
        }
        if bird.looks_at_us() && along.x.abs() < 0.6 {
            let why = Reason::new("Looks at the camera", Source::Photo, STAYS);
            return (Self::Front, why);
        }
        if !is_level && bird.gaze.is_none() {
            let known = "Unclear where it looks";
            return (Self::Front, Reason::new(known, Source::Photo, STAYS));
        }
        let goes_right = if is_level {
            along.x > 0.0
        } else {
            rig.faces_right
        };
        let known = "Seen from the side";
        let so = "Goes to the left and to the right";
        let why = Reason::new(known, Source::Photo, so);
        (Self::Side { goes_right }, why)
    }
}

/// Whether the bird points toward the camera or away from it, according to its joints: from left to right, the bill is close to the
/// tip of the tail, and the neck is close to the base of the tail. Either of them alone would also be the case for many birds in
/// profile, such as an ostrich, whose long legs and neck make its trunk look short, or one that feeds.
fn is_foreshortened(bird: &Bird, rig: &Rig) -> bool {
    /// In units of the longer side of the bird, from `docs/training/details.md`.
    const SHORT: f32 = 0.74;
    /// In units of the girth of the body.
    const TRUNK: f32 = 1.2;
    /// Uncertain joints are often in the same place. Then, a bird that stands should rather stay where it is, but one in the air
    /// has to go somewhere.
    const SURE: f32 = 0.5;
    let Some(joints) = &bird.about.joints else {
        return false;
    };
    if rig.is_flying && joints.neck.sure.min(joints.tail_base.sure) < SURE {
        return false;
    }
    let across = |a: Mark, b: Mark| (bird.to_units(a.at).x - bird.to_units(b.at).x).abs();
    let size = Rect::around(bird.outline.extremes.iter().copied()).size();
    across(joints.bill, joints.tail) < SHORT * size.x.max(size.y)
        && across(joints.neck, joints.tail_base) < TRUNK * rig.girth
}
