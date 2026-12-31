//! What a bird does in a scene. Its photo says whether it flies, swims, walks or sits, and its family says how: a duck glides
//! over the water, a sandpiper runs and stops, and a sparrow hops.

use beaker_collage::geometry::Point;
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
    /// How large it is shown compared with other birds. The real differences are much larger.
    pub size: f32,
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
        let (size, flight, gait) = match family.unwrap_or_default() {
            "" => (1.0, Row, Walk),
            "Pelecanidae" | "Diomedeidae" | "Cathartidae" | "Ciconiidae" | "Gruidae"
            | "Fregatidae" => (1.25, Soar, Walk),
            "Accipitridae" | "Pandionidae" | "Threskiornithidae" | "Sulidae" => (1.15, Soar, Walk),
            "Laridae" | "Procellariidae" | "Stercorariidae" | "Falconidae" | "Phaethontidae" => {
                (1.0, Soar, Walk)
            }
            "Phoenicopteridae" | "Struthionidae" | "Rheidae" | "Casuariidae" | "Spheniscidae" => {
                (1.25, Row, Walk)
            }
            "Anatidae" | "Ardeidae" | "Phalacrocoracidae" | "Anhingidae" | "Gaviidae"
            | "Phasianidae" | "Cracidae" | "Numididae" | "Otididae" | "Bucerotidae" => {
                (1.15, Row, Walk)
            }
            "Rallidae" | "Podicipedidae" | "Alcidae" | "Haematopodidae" | "Recurvirostridae"
            | "Columbidae" | "Corvidae" | "Psittacidae" | "Psittaculidae" | "Cacatuidae"
            | "Strigidae" | "Tytonidae" | "Ramphastidae" | "Odontophoridae" | "Heliornithidae"
            | "Aramidae" | "Cuculidae" => (0.95, Row, Walk),
            "Charadriidae" | "Scolopacidae" | "Burhinidae" | "Glareolidae" => (0.85, Row, Run),
            "Motacillidae" | "Alaudidae" => (0.75, Bound, Run),
            "Sturnidae" | "Icteridae" => (0.8, Bound, Walk),
            "Hirundinidae" | "Apodidae" => (0.75, Soar, Hop),
            "Trochilidae" => (0.6, Hover, Hop),
            // Most of the other families are songbirds.
            _ => (0.75, Bound, Hop),
        };
        let swims = matches!(
            family.unwrap_or_default(),
            "Anatidae"
                | "Gaviidae"
                | "Podicipedidae"
                | "Alcidae"
                | "Pelecanidae"
                | "Phalacrocoracidae"
                | "Anhingidae"
                | "Laridae"
                | "Procellariidae"
                | "Diomedeidae"
                | "Sulidae"
                | "Spheniscidae"
                | "Heliornithidae"
        );
        Self {
            size,
            flight,
            gait,
            swims,
        }
    }

    pub fn of_bird(bird: &Bird) -> Self {
        let names = bird.about.names.as_ref();
        Self::of(names.and_then(|names| names.family.as_deref()))
    }
}

impl Role {
    /// What the photo shows. If the model isn't sure, the bird gets a part that suits what can be seen of it.
    pub fn of(bird: &Bird, rig: &Rig) -> Self {
        let has_feet = rig.legs.iter().any(|leg| {
            // Short legs can also be the edge of the belly in the water.
            (leg.foot - leg.hip).length() > 0.25
        });
        let swims = Habit::of_bird(bird).swims;
        match bird.about.pose {
            Some(Seen::Flying) => Self::Fly,
            Some(Seen::InWater) if has_feet && !swims => Self::Wade,
            Some(Seen::InWater) => Self::Swim,
            Some(Seen::OnGround) => Self::Walk,
            Some(Seen::InVegetation | Seen::OnStructure) => Self::Perch,
            None if rig.is_flying => Self::Fly,
            None if has_feet => Self::Walk,
            None => Self::Perch,
        }
    }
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
        assert_eq!((unknown.size, unknown.gait), (1.0, Gait::Walk));
    }
}
