//! The filter: which birds and photos are shown. To add one, give `Filter` a field, `Clause` a variant, and
//! handle both in `fails`, `clauses` and `without`.

use beaker::scene::{Habitat, Pose};
use beaker::sharpness;
use beaker::species::words;
use serde::{Deserialize, Serialize};

use super::{Collection, Item, Mark};

/// How well a bird is named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NameClass {
    Species,
    /// Only the genus or the family is known.
    Group,
    Unnamed,
    /// The detector itself is not sure that this is a bird.
    Doubtful,
}

impl NameClass {
    pub const ALL: [NameClass; 4] = [
        NameClass::Species,
        NameClass::Group,
        NameClass::Unnamed,
        NameClass::Doubtful,
    ];

    pub fn title(self) -> &'static str {
        match self {
            NameClass::Species => "Sure",
            NameClass::Group => "Only the genus",
            NameClass::Unnamed => "No name",
            NameClass::Doubtful => "Unsure if a bird",
        }
    }
}

/// A year, a month of any year (1 to 12), or a month of one year.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct When {
    pub year: Option<i32>,
    pub month: Option<u32>,
}

impl When {
    /// `July 2026`, `July` or `2026`.
    pub fn text(self) -> String {
        let month = self
            .month
            .map(|month| MONTHS[month as usize - 1].to_string());
        let year = self.year.map(|year| year.to_string());
        Vec::from_iter(month.into_iter().chain(year)).join(" ")
    }
}

pub const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// What a bird is doing, or that this is uncertain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Doing {
    Flying,
    InWater,
    OnGround,
    InVegetation,
    OnStructure,
    Unclear,
}

impl Doing {
    pub const ALL: [Doing; 6] = [
        Doing::Flying,
        Doing::InWater,
        Doing::OnGround,
        Doing::InVegetation,
        Doing::OnStructure,
        Doing::Unclear,
    ];

    pub fn of(pose: Option<Pose>) -> Self {
        match pose {
            Some(Pose::Flying) => Doing::Flying,
            Some(Pose::InWater) => Doing::InWater,
            Some(Pose::OnGround) => Doing::OnGround,
            Some(Pose::InVegetation) => Doing::InVegetation,
            Some(Pose::OnStructure) => Doing::OnStructure,
            None => Doing::Unclear,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Doing::Flying => "Flying",
            Doing::InWater => "In water",
            Doing::OnGround => "On the ground",
            Doing::InVegetation => "In vegetation",
            Doing::OnStructure => "On a structure",
            Doing::Unclear => "Not clear",
        }
    }
}

/// In the order of the filter.
pub const HABITATS: [Habitat; 7] = [
    Habitat::OpenWater,
    Habitat::Wetland,
    Habitat::Shore,
    Habitat::Forest,
    Habitat::OpenLand,
    Habitat::RockOrSnow,
    Habitat::TownOrGarden,
];

/// What was decided about a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Yours {
    Kept,
    Rejected,
    Undecided,
    /// Those that the owner keeps, and those that beaker proposes to keep where the owner has not decided.
    ToKeep,
}

impl Yours {
    pub const ALL: [Yours; 4] = [
        Yours::Kept,
        Yours::Rejected,
        Yours::Undecided,
        Yours::ToKeep,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Yours::Kept => "Kept by you",
            Yours::Rejected => "Rejected",
            Yours::Undecided => "Undecided",
            Yours::ToKeep => "The best shots",
        }
    }
}

/// The detail of a very sharp and large head, where the scales in the GUI end.
pub const MOST_DETAIL: f32 = 30.0;
/// The line from sharp to blurred ends here. Heads with even less detail all look the same.
const LEAST_DETAIL: f32 = 2.0;

/// Where a detail is on the line from sharp, at 0, to blurred, at 100. The scale is logarithmic. This puts the heads
/// that beaker calls neither sharp nor blurred in the middle, with as much space for "sharp" as for "blurred".
pub fn along(detail: f32) -> f32 {
    let whole = MOST_DETAIL / LEAST_DETAIL;
    100.0 * (MOST_DETAIL / detail.clamp(LEAST_DETAIL, MOST_DETAIL)).log(whole)
}

/// The detail at a place on this line.
pub fn detail_at(place: f32) -> f32 {
    MOST_DETAIL * (LEAST_DETAIL / MOST_DETAIL).powf(place / 100.0)
}

/// Birds have to pass all parts that are set. Photos without birds are shown only if none is set that is about birds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Filter {
    /// The beginnings of words in names, folders and files.
    pub text: String,
    /// Which classes of names to leave out.
    pub without: Vec<NameClass>,
    /// The least detail that a head has to have, up to `MOST_DETAIL`.
    pub detail: Option<f32>,
    /// The direction in which a bird looks: from the first angle clockwise to the second, in degrees. 0 is right and
    /// 90 is down.
    pub looks: Option<[f32; 2]>,
    pub when: Option<When>,
    pub doing: Option<Doing>,
    pub habitat: Option<Habitat>,
    pub yours: Option<Yours>,
}

/// One part of a filter. The sentence shows each as words with a button that removes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Clause {
    Text,
    Names,
    Detail,
    Looks,
    When,
    Doing,
    Yours,
    Habitat,
}

impl Clause {
    pub(super) fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// Whether `angle` lies between two others, clockwise.
fn is_between(angle: f32, [from, to]: [f32; 2]) -> bool {
    (angle - from).rem_euclid(360.0) <= (to - from).rem_euclid(360.0)
}

/// The direction in words.
pub fn direction(angle: f32) -> &'static str {
    let names = [
        "right",
        "down to the right",
        "down",
        "down to the left",
        "left",
        "up to the left",
        "up",
        "up to the right",
    ];
    names[((angle.rem_euclid(360.0) + 22.5) / 45.0) as usize % 8]
}

impl Filter {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The parts that are set, in words.
    pub fn clauses(&self) -> Vec<(Clause, String)> {
        let mut clauses = Vec::new();
        if !self.text.trim().is_empty() {
            clauses.push((Clause::Text, format!("“{}”", self.text.trim())));
        }
        if let Some(when) = self.when {
            clauses.push((Clause::When, when.text()));
        }
        if let Some(detail) = self.detail {
            let [sharp, blurred] = sharpness::LIMITS;
            let text = if detail > sharp {
                "only the sharpest heads".into()
            } else if detail == sharp {
                "only sharp heads".into()
            } else if detail > blurred {
                format!("heads with a detail of {detail:.0} or more")
            } else if detail == blurred {
                "no blurred heads".into()
            } else {
                "not the most blurred heads".into()
            };
            clauses.push((Clause::Detail, text));
        }
        if let Some([from, to]) = self.looks {
            let middle = from + (to - from).rem_euclid(360.0) / 2.0;
            clauses.push((Clause::Looks, format!("looking {}", direction(middle))));
        }
        if !self.without.is_empty() {
            let with = NameClass::ALL
                .into_iter()
                .filter(|class| !self.without.contains(class));
            let text = match Vec::from_iter(with)[..] {
                [] => "no names".into(),
                [NameClass::Species] => "sure of the species".into(),
                [NameClass::Group] => "only genus or family known".into(),
                [NameClass::Unnamed] => "without a name".into(),
                [NameClass::Doubtful] => "doubtful".into(),
                _ => {
                    let without = self.without.iter().map(|class| match class {
                        NameClass::Species => "species",
                        NameClass::Group => "genus or family only",
                        NameClass::Unnamed => "unnamed",
                        NameClass::Doubtful => "doubtful",
                    });
                    format!("not {}", Vec::from_iter(without).join(", "))
                }
            };
            clauses.push((Clause::Names, text));
        }
        if let Some(doing) = self.doing {
            clauses.push((Clause::Doing, doing.title().to_lowercase()));
        }
        if let Some(habitat) = self.habitat {
            clauses.push((Clause::Habitat, habitat.to_string()));
        }
        if let Some(yours) = self.yours {
            clauses.push((Clause::Yours, yours.title().to_lowercase()));
        }
        clauses
    }

    /// The same filter without one of its parts.
    pub fn without(&self, clause: Clause) -> Self {
        let mut filter = self.clone();
        match clause {
            Clause::Text => filter.text.clear(),
            Clause::Names => filter.without.clear(),
            Clause::Detail => filter.detail = None,
            Clause::Looks => filter.looks = None,
            Clause::When => filter.when = None,
            Clause::Doing => filter.doing = None,
            Clause::Yours => filter.yours = None,
            Clause::Habitat => filter.habitat = None,
        }
        filter
    }
}

/// A filter that is ready to be asked about many birds.
pub(super) struct Sieve<'a> {
    filter: &'a Filter,
    words: Vec<String>,
}

impl<'a> Sieve<'a> {
    pub fn new(filter: &'a Filter) -> Self {
        Self {
            filter,
            words: words(&filter.text),
        }
    }

    /// The parts of the filter that a bird fails, as the sum of their `Clause::bit`. With this, the number next to
    /// each choice in the filter column counts the birds that pass all the other parts.
    pub fn fails(&self, collection: &Collection, item: Item, mark: Option<&Mark>) -> u8 {
        let (filter, photo) = (self.filter, &collection.photos[item.photo]);
        let mut fails = 0;
        let mut need = |clause: Clause, passes: bool| {
            if !passes {
                fails |= clause.bit();
            }
        };
        let kind = mark.map_or("", |mark| &collection.kinds[mark.kind].words);
        let has = |word: &String| begins(kind, word) || begins(&photo.words, word);
        need(Clause::Text, self.words.iter().all(has));
        if let Some(When { year, month }) = filter.when {
            use chrono::Datelike;
            let fits = photo.record.taken.is_some_and(|taken| {
                year.is_none_or(|year| year == taken.year())
                    && month.is_none_or(|month| month == taken.month())
            });
            need(Clause::When, fits);
        }
        if !filter.without.is_empty() {
            need(
                Clause::Names,
                mark.is_some_and(|mark| !filter.without.contains(&mark.class)),
            );
        }
        if let Some(least) = filter.detail {
            need(
                Clause::Detail,
                mark.and_then(|mark| mark.detail)
                    .is_some_and(|detail| detail >= least),
            );
        }
        if let Some(range) = filter.looks {
            let looks = mark.and_then(|mark| mark.looks);
            need(
                Clause::Looks,
                looks.is_some_and(|angle| is_between(angle, range)),
            );
        }
        if let Some(doing) = filter.doing {
            need(Clause::Doing, mark.is_some_and(|mark| mark.doing == doing));
        }
        if let Some(wanted) = filter.habitat {
            let own = photo.record.habitat;
            need(Clause::Habitat, own.is_some_and(|own| own.name == wanted));
        }
        if let Some(yours) = filter.yours {
            need(Clause::Yours, collection.is_yours(item.photo, yours));
        }
        fails
    }
}

/// Whether one of the words in `text` begins with `word`.
fn begins(text: &str, word: &str) -> bool {
    text.split(' ').any(|other| other.starts_with(word))
}

impl Collection {
    pub(super) fn is_yours(&self, photo: usize, yours: Yours) -> bool {
        let decision = self.decision(photo);
        match yours {
            Yours::Kept => decision == Some(true),
            Yours::Rejected => decision == Some(false),
            Yours::Undecided => decision.is_none(),
            Yours::ToKeep => self.keeps(photo),
        }
    }

    /// The photos and birds that pass a filter, with the parts that each fails.
    pub(super) fn sift<'a>(
        &'a self,
        sieve: &'a Sieve,
    ) -> impl Iterator<Item = (Item, Option<&'a Mark>, u8)> + 'a {
        self.photos.iter().enumerate().flat_map(move |(i, photo)| {
            let no_bird = photo.marks.is_empty().then_some(None);
            let marks = no_bird.into_iter().chain(photo.marks.iter().map(Some));
            marks.enumerate().map(move |(k, mark)| {
                let bird = mark.map(|_| k);
                let item = Item { photo: i, bird };
                (item, mark, sieve.fails(self, item, mark))
            })
        })
    }
}
