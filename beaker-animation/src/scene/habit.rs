//! What a bird does in a scene. Its photo says whether it flies, swims, walks or sits, and its species says how: an eagle soars, a
//! plover runs and stops, and a sparrow hops.

use std::ops::RangeInclusive;

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::joints::Mark;
use beaker_collage::pose::Pose as Seen;
use beaker_collage::traits::{together, Flight, Gait, Life, Traits};
use beaker_collage::{Bird, Names};

use crate::reason::{rough, weight, Reason, Source};
use crate::rig::Rig;

/// What birds do that don't walk.
pub(super) const ON_GROUND: &str = "Stands on the ground";
/// What birds do in the water if their feet reach the ground.
pub(super) const STANDS: &str = "Stands in shallow water";
/// A bird whose photo doesn't show which way it goes.
pub(super) const UNCLEAR: &str = "Unclear where it looks";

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
    /// Whether that is the name of a species, and not of a genus or a family.
    pub is_species: bool,
    traits: Option<Traits>,
    /// See [`About::others`](beaker_collage::About::others).
    pub others: usize,
}

impl Habit {
    pub fn of(bird: &Bird) -> Self {
        let names = bird.about.names.as_ref();
        let name = |names: &Names| names.english.as_ref().unwrap_or(&names.scientific).clone();
        Self {
            name: names.map(name),
            is_species: names.is_some_and(|names| names.scientific.contains(' ')),
            traits: names.and_then(|names| names.traits),
            others: bird.about.others,
        }
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// `None` is a bird without a name. It does nothing unusual.
    pub fn flight(&self) -> Option<Flight> {
        self.traits.map(|traits| traits.flight)
    }

    pub fn traits(&self) -> Option<&Traits> {
        self.traits.as_ref()
    }

    pub fn gait(&self) -> Gait {
        self.traits.map_or(Gait::Walks, |traits| traits.gait)
    }

    /// Whether a bird in a collage can leave its place on its feet. People have to see them, or it would slide.
    pub fn goes_over_paper(&self, bird: &Bird, rig: &Rig) -> bool {
        let is_side = View::of(bird, rig).0 != View::Front;
        let is_whole = !bird.is_decoration && !rig.is_cut && !rig.is_flying && self.others == 0;
        let has_feet = is_side && is_whole && legs(bird, rig).is_some();
        has_feet
            && self.gait() != Gait::Barely
            && !matches!(Role::of(bird, rig).0, Role::Fly | Role::Swim)
    }

    /// Whether it swims where its feet don't reach the ground, so that they are never seen in the water.
    fn swims(&self) -> bool {
        let lives = self.traits.map(|traits| traits.life);
        // Gulls and terns are flyers.
        matches!(lives, Some(Life::Swimmer | Life::Diver | Life::Flyer))
    }

    /// The true size to the eye, in centimeters, of all birds that are together in its picture.
    pub fn size(&self, is_flying: bool) -> Option<f32> {
        let size = |traits: Traits| traits.size(is_flying) * together(self.others);
        self.traits.map(size)
    }

    /// The reason for something that is typical of this species. `what` is that, for example `soars`.
    fn typical(&self, what: &str, so: impl Into<String>) -> Reason {
        let known = match &self.name {
            Some(name) if self.traits.is_some() => format!("{name}: {what}"),
            Some(name) => format!("{name}, about which nothing is known"),
            None => "Unknown species".into(),
        };
        Reason::new(known, Source::Species, so)
    }

    /// The end of a sentence about all birds of this kind, with one of two verbs.
    fn they(&self, one: &str, many: &str) -> String {
        match self.is_species {
            true => format!("this species {one}"),
            false => format!("these birds {many}"),
        }
    }

    pub fn why_flight(&self) -> Reason {
        let like_others = |what: &str, so: &str| {
            let rest = format!(", as {}.", self.they("does", "do"));
            self.typical(what, so).says(&rest)
        };
        match self.flight() {
            Some(Flight::Soars) => like_others("soars", "Glides most of the time"),
            Some(Flight::Glides) => like_others(
                "beats its wings and glides in turns",
                "Glides between its wing beats",
            ),
            Some(Flight::Bounds) => like_others(
                "closes its wings between short rows of beats",
                "Flies in waves",
            ),
            Some(Flight::Hovers) => {
                let so = "Stays in one place in the air";
                let reason = self.typical("can stay in one place in the air", so);
                reason.says(&format!(", as {}.", self.they("can", "can")))
            }
            Some(Flight::Flaps) => like_others(
                "beats its wings all the time",
                "Beats its wings most of the time",
            ),
            Some(Flight::Never) => self.typical("can't fly", "Beats its wings"),
            None => self.typical("", "Beats its wings"),
        }
    }

    pub fn why_gait(&self) -> Reason {
        let like_others = |what: &str, so: &str| {
            let rest = format!(", as {}.", self.they("does", "do"));
            self.typical(what, so).says(&rest)
        };
        match self.gait() {
            Gait::Walks => self.typical("walks", "Goes step by step"),
            Gait::Runs => like_others("runs", "Runs in short bursts"),
            Gait::Hops => like_others("hops", "Hops instead of walking"),
            Gait::Climbs => like_others("climbs", "Hops instead of walking"),
            Gait::Barely => {
                let why = self.they("hardly walks", "hardly walk");
                self.typical("hardly walks", "Stays in one place")
                    .because(&why)
            }
        }
    }

    /// Why it is as large as it is. `times` is how large it is compared with the others, as far as its species is the cause, and
    /// `others` is how many there are.
    pub fn why_size(&self, is_flying: bool, times: f32, others: usize) -> Reason {
        /// Nobody can see smaller differences.
        const SAME: RangeInclusive<f32> = 0.87..=1.15;
        let same = "As large as most others";
        let Some(traits) = self.traits else {
            return self.typical("", same);
        };
        let (so, only) = match (times < 1.0, others) {
            _ if SAME.contains(&times) => (same, ""),
            (true, 1) => ("Smaller than the other bird", "only "),
            (false, 1) => ("Larger than the other bird", ""),
            (true, _) => ("Smaller than most others", "only "),
            (false, _) => ("Larger than most others", ""),
        };
        let (what, why) = if is_flying {
            let wingspan = format!("{:.0} cm", rough(traits.wingspan()));
            let has = self.they("has", "have");
            let why = format!("{has} a wingspan of {only}about {wingspan}");
            (format!("wingspan about {wingspan}"), why)
        } else {
            let mass = weight(traits.mass);
            let weighs = self.they("weighs", "weigh");
            (mass.clone(), format!("{weighs} {only}about {mass}"))
        };
        let reason = self.typical(&what, so);
        match so == same {
            true => reason,
            false => reason.because(&why),
        }
    }
}

/// Whether a bird holds a wing open. Then the detector sees its shoulder, which the feathers hide otherwise.
pub(super) fn has_open_wings(bird: &Bird) -> bool {
    /// Less than what makes the detector certain (0), because it is often too careful.
    /// `docs/development/scenes.md` has measurements.
    const OPEN: f32 = -1.0;
    let wings = bird.about.joints.map(|joints| joints.wings);
    wings.is_some_and(|wings| wings.iter().any(|[shoulder, ..]| shoulder.seen > OPEN))
}

impl Role {
    /// What the photo shows, with the reasons, of which the first is the most important one. If the model isn't sure, the bird gets
    /// a part that suits what can be seen of it.
    pub fn of(bird: &Bird, rig: &Rig) -> (Self, Vec<Reason>) {
        let about = &bird.about;
        // The detector doesn't know what the bird does.
        let Some(pose) = about.pose else {
            let new = |known: &str, from: Source, so: &str| Reason::new(known, from, so);
            if rig.is_flying {
                let why = new("Spread wings", Source::Photo, "Flies");
                return (
                    Self::Fly,
                    vec![why.because("its wings are spread in your photo")],
                );
            }
            if let Some(from) = legs(bird, rig) {
                let why = new("Visible legs", from, ON_GROUND);
                return (
                    Self::Walk,
                    vec![why.because("its legs can be seen in your photo")],
                );
            }
            let why = new("Pose unclear", Source::Photo, "Sits on a wire")
                .says(". Beaker can't tell from your photo what it was doing, so this is a guess.");
            return (Self::Perch, vec![why]);
        };
        let seen = |so: &str| Reason::of_pose(pose, about.pose_sure, so);
        match pose {
            Seen::Flying => (Self::Fly, vec![seen("Flies")]),
            Seen::InWater => {
                let (stands, and, why) = stands(bird, rig);
                let (role, so) = match stands {
                    true => (Self::Wade, STANDS),
                    false => (Self::Swim, "Swims"),
                };
                (role, vec![seen(so).and(&and), why])
            }
            Seen::OnGround => (Self::Walk, vec![seen(ON_GROUND)]),
            Seen::InVegetation | Seen::OnStructure => (Self::Perch, vec![seen("Sits on a wire")]),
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

/// Whether a bird in the water stands there instead of swimming, the words for why, and the reason.
fn stands(bird: &Bird, rig: &Rig) -> (bool, String, Reason) {
    /// The belly of a swimmer is about this far below the middle of its body, in units of its girth.
    const BELLY: f32 = 1.7;
    let bounds = Rect::around(bird.outline.extremes.iter().copied());
    // Several birds that overlap are higher together, also if all of them swim.
    let is_alone = bird.about.others == 0;
    if is_alone && (bounds.bottom - rig.body.y) / rig.girth > BELLY {
        let why = Reason::new("Body high above the water", Source::Outline, STANDS);
        return (true, "its body is well above the water".into(), why);
    }
    if !hidden_feet(bird).is_empty() {
        let why = Reason::new("Visible feet", Source::Photo, STANDS);
        return (true, "its feet can be seen".into(), why);
    }
    let habit = Habit::of(bird);
    match legs(bird, rig) {
        Some(from) if !habit.swims() => {
            let why = Reason::new("Visible legs", from, STANDS);
            (true, "its legs can be seen".into(), why)
        }
        Some(_) => {
            let why = habit.typical("swims", "Swims");
            (false, habit.they("usually swims", "usually swim"), why)
        }
        None => {
            let why = Reason::new("No legs to be seen", Source::Outline, "Swims");
            (false, "its legs can't be seen".into(), why)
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
        const STAYS: &str = "Stays in one place";
        let along = Point::toward(rig.axis);
        let is_level = along.x.abs() > 0.3;
        if is_foreshortened(bird, rig) {
            let known = "Seen from the front or from behind";
            let why = Reason::new(known, Source::Photo, STAYS);
            let why = why.because("your photo shows it from the front or from behind");
            return (Self::Front, why);
        }
        if bird.looks_at_us() && along.x.abs() < 0.6 {
            let why = Reason::new("Looks at the camera", Source::Photo, STAYS);
            return (
                Self::Front,
                why.because("it looks at the camera in your photo"),
            );
        }
        if !is_level && bird.gaze.is_none() {
            let why = Reason::new(UNCLEAR, Source::Photo, STAYS);
            let why = why.because("your photo doesn't show which way it looks");
            return (Self::Front, why);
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
    /// In units of the longer side of the bird, from `models/detector/training/details/README.md`.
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
