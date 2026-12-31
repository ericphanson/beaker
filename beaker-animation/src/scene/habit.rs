//! What a bird does in a scene. Its photo says whether it flies, swims, walks or sits, and its family says how: a duck glides
//! over the water, a sandpiper runs and stops, and a sparrow hops.

use beaker_collage::details::ContactKind;
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::pose::Pose as Seen;
use beaker_collage::Bird;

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

/// How birds of a family move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Habit {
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
            mass,
            flight,
            gait,
            swims,
        }
    }

    /// How large the bird is shown compared with others. The real differences are much larger: a crane is about six times as
    /// long as a lark, which would hardly be seen next to it.
    pub fn size(&self) -> f32 {
        const LESS: f32 = 0.6;
        libm::powf(self.mass / 400.0, LESS / 3.0).clamp(0.5, 1.6)
    }

    pub fn of_bird(bird: &Bird) -> Self {
        let names = bird.about.names.as_ref();
        let mut habit = Self::of(names.and_then(|names| names.family.as_deref()));
        let mass = bird.about.traits.and_then(|traits| traits.mass);
        habit.mass = mass.unwrap_or(habit.mass);
        habit
    }
}

impl Role {
    /// What the photo shows. If the model isn't sure, the bird gets a part that suits what can be seen of it.
    pub fn of(bird: &Bird, rig: &Rig) -> Self {
        let has_legs = rig.legs.iter().any(|leg| {
            // Short legs can also be the edge of the belly in the water.
            (leg.foot - leg.hip).length() > 0.25
        });
        let wades = || {
            /// The belly of a swimmer is about this far below the middle of its body, in units of its girth.
            const BELLY: f32 = 1.7;
            let bounds = Rect::around(bird.outline.extremes.iter().copied());
            let is_high = (bounds.bottom - rig.body.y) / rig.girth > BELLY;
            is_high || !hidden_feet(bird).is_empty() || has_legs && !Habit::of_bird(bird).swims
        };
        match bird.about.contact.map(|contact| contact.kind) {
            Some(ContactKind::Swimming) => return Self::Swim,
            Some(ContactKind::Wading) => return Self::Wade,
            _ => {}
        }
        match bird.about.pose {
            Some(Seen::Flying) => Self::Fly,
            Some(Seen::InWater) if wades() => Self::Wade,
            Some(Seen::InWater) => Self::Swim,
            Some(Seen::OnGround) => Self::Walk,
            Some(Seen::InVegetation | Seen::OnStructure) => Self::Perch,
            None if rig.is_flying => Self::Fly,
            None if has_legs => Self::Walk,
            None => Self::Perch,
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
    /// It can go to the side on which its head is, or to the other one if it is mirrored.
    Side { goes_right: bool },
    /// From below or above with both wings spread. It can be turned in any direction.
    Flat,
    /// From the front or the back. If it went to a side, it would seem to slide.
    Front,
}

impl View {
    pub fn of(bird: &Bird, rig: &Rig) -> Self {
        let along = Point::toward(rig.axis);
        if let Some(view) = bird.about.view {
            // A bird that points at the camera, or away from it, by more than about 40 degrees.
            const FRONT: f32 = 0.62;
            const FLAT: f32 = 0.65;
            if rig.is_flying && view.above.abs() > FLAT {
                return Self::Flat;
            }
            if view.toward.abs() > FRONT {
                return Self::Front;
            }
            return Self::Side {
                goes_right: if along.x.abs() > 0.15 {
                    along.x > 0.0
                } else {
                    rig.faces_right
                },
            };
        }
        if rig.is_flying && Self::is_flat(bird, rig) {
            return Self::Flat;
        }
        let is_level = along.x.abs() > 0.3;
        if bird.looks_at_us() && along.x.abs() < 0.6 || !is_level && bird.gaze.is_none() {
            return Self::Front;
        }
        let goes_right = if is_level {
            along.x > 0.0
        } else {
            rig.faces_right
        };
        Self::Side { goes_right }
    }

    /// Whether the wings go out on both sides of the body, and about equally far.
    fn is_flat(bird: &Bird, rig: &Rig) -> bool {
        const LEAST: f32 = 0.7;
        const EVEN: f32 = 0.5;
        let across = Point::toward(rig.axis + 90.0);
        let reach = |sides: [f32; 2]| {
            let [a, b] = sides.map(f32::abs);
            sides[0] * sides[1] < 0.0 && a.min(b) > LEAST && a.min(b) > EVEN * a.max(b)
        };
        if let [a, b] = rig.wings[..] {
            return reach([a, b].map(|wing| (wing.tip - rig.body).dot(across)));
        }
        let sides = bird.outline.extremes.iter();
        let sides = sides.map(|p| (*p - rig.body).dot(across));
        let ends = sides.fold([0.0_f32; 2], |[low, high], at| [low.min(at), high.max(at)]);
        rig.wings.is_empty() && reach(ends)
    }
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
