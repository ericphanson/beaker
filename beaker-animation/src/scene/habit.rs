//! What a bird does in a scene. Its photo says whether it flies, swims, walks or sits, and its family says how: a duck glides
//! over the water, a sandpiper runs and stops, and a sparrow hops.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::joints::Mark;
use beaker_collage::pose::Pose as Seen;
use beaker_collage::Bird;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flight {
    /// It glides, and beats its wings a few times now and then.
    Soar,
    /// It beats its wings all the time.
    Row,
    /// A few quick beats and a short dip in turn, as small birds do.
    Bound,
    /// It stays in one place with very quick beats.
    Hover,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gait {
    Walk,
    /// It runs a few quick steps and stops.
    Run,
    Hop,
}

impl Flight {
    /// What a bird does that flies like this.
    fn so(self) -> &'static str {
        match self {
            Self::Soar => "Glides, and beats its wings now and then",
            Self::Row => "Beats its wings in long rows",
            Self::Bound => "Beats its wings in short rows, and dips in between",
            Self::Hover => "Stays in one place with quick beats",
        }
    }
}

impl Gait {
    fn so(self) -> &'static str {
        match self {
            Self::Walk => "Walks step by step",
            Self::Run => "Runs a little and stops",
            Self::Hop => "Hops",
        }
    }
}

/// How birds of a family move.
#[derive(Debug, Clone, PartialEq)]
pub struct Habit {
    /// The family, or that nobody knows it.
    known: String,
    /// The mass of a typical bird, in grams.
    pub mass: f32,
    pub flight: Flight,
    pub gait: Gait,
    /// Whether it swims, so that its feet are never seen in the water.
    pub swims: bool,
}

impl Habit {
    /// `None` is a bird without a name. It does nothing unusual.
    pub fn of(family: Option<&str>) -> Self {
        use Flight::{Bound, Hover, Row, Soar};
        use Gait::{Hop, Run, Walk};
        let (mass, flight, gait, swims) = match family.unwrap_or_default() {
            "" => (400.0, Row, Walk, false),
            "Struthionidae" | "Rheidae" | "Casuariidae" => (30e3, Row, Walk, false),
            "Diomedeidae" | "Pelecanidae" => (6000.0, Soar, Walk, true),
            "Cathartidae" | "Ciconiidae" | "Gruidae" => (4000.0, Soar, Walk, false),
            "Accipitridae" | "Pandionidae" => (1500.0, Soar, Walk, false),
            "Fregatidae" => (1300.0, Soar, Walk, false),
            "Sulidae" => (1800.0, Soar, Walk, true),
            "Threskiornithidae" => (1400.0, Soar, Walk, false),
            "Laridae" | "Procellariidae" | "Stercorariidae" => (500.0, Soar, Walk, true),
            "Falconidae" | "Phaethontidae" => (500.0, Soar, Walk, false),
            "Spheniscidae" => (4000.0, Row, Walk, true),
            "Phoenicopteridae" | "Otididae" | "Bucerotidae" | "Cracidae" => {
                (2500.0, Row, Walk, false)
            }
            "Anatidae" | "Phalacrocoracidae" | "Anhingidae" => (1500.0, Row, Walk, true),
            "Gaviidae" => (3000.0, Row, Walk, true),
            "Ardeidae" | "Phasianidae" | "Numididae" | "Aramidae" => (1000.0, Row, Walk, false),
            "Podicipedidae" | "Alcidae" | "Heliornithidae" => (500.0, Row, Walk, true),
            "Haematopodidae" | "Corvidae" | "Strigidae" | "Tytonidae" | "Ramphastidae"
            | "Cacatuidae" => (500.0, Row, Walk, false),
            "Rallidae" => (350.0, Row, Walk, false),
            "Columbidae" | "Odontophoridae" | "Psittacidae" | "Psittaculidae"
            | "Recurvirostridae" | "Cuculidae" | "Jacanidae" => (200.0, Row, Walk, false),
            "Burhinidae" => (500.0, Row, Run, false),
            "Charadriidae" | "Scolopacidae" | "Glareolidae" => (120.0, Row, Run, false),
            "Picidae" | "Alcedinidae" | "Trogonidae" | "Meropidae" | "Coraciidae" | "Momotidae" => {
                (90.0, Bound, Hop, false)
            }
            "Motacillidae" | "Alaudidae" => (30.0, Bound, Run, false),
            "Sturnidae" | "Icteridae" => (75.0, Bound, Walk, false),
            "Turdidae" | "Mimidae" | "Pittidae" | "Ptilonorhynchidae" => (80.0, Bound, Hop, false),
            "Hirundinidae" | "Apodidae" => (25.0, Soar, Hop, false),
            "Trochilidae" => (6.0, Hover, Hop, false),
            // Most of the other families are songbirds.
            _ => (25.0, Bound, Hop, false),
        };
        Self {
            known: match family {
                Some(family) => format!("Family {family}"),
                None => "Unknown species".into(),
            },
            mass,
            flight,
            gait,
            swims,
        }
    }

    /// The reason for something that birds of this family do.
    fn because(&self, so: impl Into<String>) -> Reason {
        Reason::new(self.known.clone(), Source::Species, so)
    }

    pub(super) fn why_flight(&self) -> Reason {
        self.because(self.flight.so())
    }

    pub(super) fn why_gait(&self) -> Reason {
        self.because(self.gait.so())
    }

    pub(super) fn why_size(&self) -> Reason {
        let mass = match self.mass {
            mass if mass < 1000.0 => format!("about {mass:.0} g"),
            mass => format!("about {:.1} kg", mass / 1000.0),
        };
        let size = self.size();
        let known = format!("{}, {mass}", self.known);
        let so = format!("Drawn {size:.1} times as large as a pigeon");
        Reason::new(known, Source::Species, so)
    }

    /// How large the bird is shown compared with others. The real differences are much larger: a crane is about six times as
    /// long as a lark, which would hardly be seen next to it.
    pub fn size(&self) -> f32 {
        const LESS: f32 = 0.6;
        libm::powf(self.mass / 400.0, LESS / 3.0).clamp(0.5, 1.6)
    }

    pub fn of_bird(bird: &Bird) -> Self {
        let names = bird.about.names.as_ref();
        Self::of(names.and_then(|names| names.family.as_deref()))
    }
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
    let habit = Habit::of_bird(bird);
    match legs(bird, rig) {
        Some(from) if !habit.swims => (true, Reason::new("Visible legs", from, STANDS)),
        Some(_) => (false, habit.because("Swims, although legs can be seen")),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_move_in_their_own_way() {
        assert_eq!(Habit::of(Some("Trochilidae")).flight, Flight::Hover);
        assert_eq!(Habit::of(Some("Scolopacidae")).gait, Gait::Run);
        assert_eq!(Habit::of(Some("Passerellidae")).gait, Gait::Hop);
        assert!(Habit::of(Some("Anatidae")).swims);
        let unknown = Habit::of(None);
        assert_eq!((unknown.size(), unknown.gait), (1.0, Gait::Walk));
        let larger = |a, b| Habit::of(Some(a)).size() > 1.8 * Habit::of(Some(b)).size();
        assert!(larger("Gruidae", "Alaudidae") && larger("Anatidae", "Passeridae"));
    }
}
