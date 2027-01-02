//! What a person can turn up or down about a design, in one table for the knobs of a GUI, the options of a command and
//! their help.
//!
//! Every design has a few [`Dial`]s of its own. [`Dials`] has the values that somebody has chosen, and a design does what
//! it thinks best about the others.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::pattern::Pattern;
use crate::{Design, Layout, Shape};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Dial {
    Close,
    Face,
    Rings,
    Lean,
    Facing,
    Birds,
    Tones,
    Frieze,
    Symmetry,
    Letters,
    Times,
    Middle,
    Hole,
    Wires,
    Rows,
    Depth,
    Sizes,
    Bough,
    Second,
    Right,
    Zoom,
    Size,
}

/// How the values of a dial are written.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scale {
    Percent,
    Degrees,
    Count,
    /// One of these words. The value is its position.
    Words(&'static [&'static str]),
}

/// The words of a switch.
pub const SWITCH: [&str; 2] = ["no", "yes"];

/// How large birds are beside each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sizes {
    /// All birds are about equally large.
    Equal,
    /// Large species are larger, but not by as much as in nature, where a swan is ten times as large as a wren.
    Natural,
    /// As in nature. In a place whose scale is known, they are exactly as large as they would be there.
    True,
}

impl Sizes {
    pub const ALL: [Self; 3] = [Self::Equal, Self::Natural, Self::True];

    /// How much larger to draw a bird that is so many times as large as the usual one in nature.
    pub fn times(self, ratio: f32) -> f32 {
        match self {
            Self::Equal => 1.0,
            Self::Natural => libm::sqrtf(ratio),
            Self::True => ratio,
        }
    }
}

/// The names of [`Sizes::ALL`].
pub const SIZES: [&str; 3] = ["equal", "natural", "true"];

/// A row of the table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Facts {
    /// One word in lower case.
    pub name: &'static str,
    pub scale: Scale,
    /// The least and the greatest value, and a step that can be seen.
    pub range: [f32; 3],
    /// The value of a design that nobody has changed, unless it depends on the birds.
    pub usual: Option<f32>,
}

impl Dial {
    pub const ALL: [Self; 22] = [
        Self::Close,
        Self::Face,
        Self::Rings,
        Self::Lean,
        Self::Facing,
        Self::Birds,
        Self::Tones,
        Self::Frieze,
        Self::Symmetry,
        Self::Letters,
        Self::Times,
        Self::Middle,
        Self::Hole,
        Self::Wires,
        Self::Rows,
        Self::Depth,
        Self::Sizes,
        Self::Bough,
        Self::Second,
        Self::Right,
        Self::Zoom,
        Self::Size,
    ];

    /// What can be turned about a scene.
    pub const OF_SCENE: [Self; 1] = [Self::Sizes];

    /// What can be turned about a design. The first ones matter most.
    pub fn of(design: &Design) -> &'static [Self] {
        match design {
            Design::Pattern(Pattern::Mosaic) => &[Self::Close, Self::Face],
            Design::Pattern(Pattern::Rosette) => &[Self::Rings, Self::Lean, Self::Facing],
            Design::Pattern(Pattern::Fit) => &[Self::Birds, Self::Tones],
            Design::Pattern(Pattern::Border) => &[Self::Frieze],
            Design::Pattern(Pattern::Tiles) => &[Self::Symmetry],
            Design::Pattern(Pattern::Flower | Pattern::Escher) => &[],
            // `Sizes` is missing where every face has to be seen, where the birds fill a shape evenly, and where those far
            // away are small.
            Design::Layout(layout) => match layout {
                Layout::Shape(Shape::Text(_)) => &[Self::Letters, Self::Times],
                Layout::Shape(_) => &[Self::Times],
                Layout::Stare(_) => &[Self::Middle, Self::Sizes],
                Layout::Ring => &[Self::Hole, Self::Sizes],
                Layout::Wires => &[Self::Wires, Self::Sizes],
                Layout::Branch => &[
                    Self::Bough,
                    Self::Second,
                    Self::Right,
                    Self::Zoom,
                    Self::Size,
                    Self::Sizes,
                ],
                Layout::Plate => &[Self::Rows, Self::Sizes],
                Layout::Class => &[Self::Rows],
                Layout::Flock(_) => &[Self::Depth],
                Layout::Packed | Layout::Pairs | Layout::Repeat => &[Self::Sizes],
                Layout::Group => &[],
            },
        }
    }

    pub fn facts(self) -> Facts {
        use Scale::{Count, Degrees, Percent, Words};
        let percent = [0.0, 100.0, 5.0];
        let words = |words: &'static [&'static str]| {
            let last = words.len() as f32 - 1.0;
            (Words(words), [0.0, last, 1.0])
        };
        let (name, (scale, range), usual) = match self {
            Self::Close => ("close", (Percent, percent), None),
            Self::Face => ("face", (Percent, percent), Some(72.0)),
            Self::Rings => ("rings", (Count, [1.0, 5.0, 1.0]), None),
            Self::Lean => ("lean", (Degrees, [-90.0, 90.0, 5.0]), Some(0.0)),
            Self::Facing => ("facing", words(&SWITCH), None),
            Self::Birds => ("birds", (Count, [1.0, 4.0, 1.0]), None),
            Self::Tones => ("tones", words(&SWITCH), Some(0.0)),
            Self::Frieze => ("frieze", words(&FRIEZES), Some(0.0)),
            Self::Symmetry => ("symmetry", words(&SYMMETRIES), Some(0.0)),
            Self::Letters => ("letters", words(&LETTERS), Some(0.0)),
            Self::Times => ("times", (Count, [1.0, 10.0, 1.0]), None),
            Self::Middle => ("middle", (Percent, [100.0, 300.0, 10.0]), Some(150.0)),
            Self::Hole => ("hole", (Percent, [0.0, 80.0, 4.0]), Some(32.0)),
            Self::Wires => ("wires", (Count, [1.0, 9.0, 1.0]), None),
            Self::Rows => ("rows", (Count, [1.0, 16.0, 1.0]), None),
            Self::Depth => ("depth", (Percent, [0.0, 90.0, 5.0]), None),
            Self::Sizes => ("sizes", words(&SIZES), None),
            Self::Bough => ("bough", words(&BOUGHS), None),
            Self::Second => ("second", words(&SECONDS), None),
            Self::Right => ("right", words(&SWITCH), None),
            Self::Zoom => ("plant-size", (Percent, [60.0, 180.0, 10.0]), Some(100.0)),
            Self::Size => ("bird-size", (Percent, [50.0, 250.0, 10.0]), Some(100.0)),
        };
        Facts {
            name,
            scale,
            range,
            usual,
        }
    }

    /// What it changes, for the help of a command.
    pub fn help(self) -> &'static str {
        match self {
            Self::Close => "how close up the large bird is: 0 shows all of it, and 100 its head",
            Self::Face => "how much smaller the birds on the face are",
            Self::Rings => "number of rings, one inside the other",
            Self::Lean => "how far each bird is tilted",
            Self::Facing => "place the birds of each ring bill to bill",
            Self::Birds => "number of different birds",
            Self::Tones => "put light and dark shapes behind the birds",
            Self::Frieze => "how the birds in each row stand",
            Self::Symmetry => "symmetry in which the piece of the photo is repeated",
            Self::Letters => "font of the word that the birds fill",
            Self::Times => "how often each bird appears",
            Self::Middle => "size of the middle bird, compared with the others",
            Self::Hole => "width of the open middle, compared with the picture",
            Self::Wires => "number of wires, if the birds have room",
            Self::Rows => "number of rows, if the birds have room",
            Self::Depth => "how much smaller the birds far away are",
            Self::Sizes => "how much larger large species are than small ones",
            Self::Bough => "plant on which the birds sit",
            Self::Second => "another plant",
            Self::Right => "the bough comes in from the right",
            Self::Zoom => "size of the plants",
            Self::Size => "size of the birds",
        }
    }

    /// A value as in a command.
    pub fn text(self, value: f32) -> String {
        match self.facts().scale {
            Scale::Words(words) => {
                let last = words.len() - 1;
                words[(value.max(0.0) as usize).min(last)].into()
            }
            _ => value.to_string(),
        }
    }

    /// The dial with this name.
    pub fn named(name: &str) -> Option<Self> {
        let mut all = Self::ALL.into_iter();
        all.find(|dial| dial.facts().name == name)
    }

    /// Reads a value from a command, if it is one of those that are [expected](Self::expected).
    pub fn value(self, text: &str) -> Option<f32> {
        let Facts { scale, range, .. } = self.facts();
        if let Scale::Words(words) = scale {
            let known = words.iter().position(|word| *word == text);
            return known.map(|k| k as f32);
        }
        let [least, most, _] = range;
        let value = text.trim_end_matches('%').parse::<f32>().ok();
        value.filter(|value| (least..=most).contains(value))
    }

    /// For an error message.
    pub fn expected(self) -> String {
        let Facts { scale, range, .. } = self.facts();
        match scale {
            Scale::Words(words) => words.join(", "),
            _ => format!("a number from {} to {}", range[0], range[1]),
        }
    }
}

/// The names of all [friezes](crate::pattern::border::Frieze::ALL), after that for a different one in each row.
pub const FRIEZES: [&str; 8] = [
    "mixed",
    "bill-to-bill",
    "one-way",
    "tumbling-pairs",
    "tumbling",
    "upside-down",
    "reflected-pairs",
    "reflected",
];

/// The names of all [ways](crate::pattern::kaleidoscope::Way::WALLPAPER), after that for the one that suits the photo best.
pub const SYMMETRIES: [&str; 11] = [
    "auto", "p6m", "p6", "p4m", "p3m1", "p4g", "p31m", "p4", "p3", "cmm", "pmm",
];

/// The names of [the fonts for words](crate::Typeface::WIDE).
pub const LETTERS: [&str; 5] = ["sign", "poster", "playful", "tall", "script"];

/// A word for the plants that suit the birds, and the names of all that have [places for birds](crate::bough::Bough).
pub const BOUGHS: [&str; 16] = [
    "auto",
    "log",
    "stump",
    "rock",
    "larch",
    "jessamine",
    "winterberry",
    "alder",
    "ardisia",
    "nutmeg",
    "apple",
    "fir",
    "oak",
    "protium",
    "mango",
    "cacao",
];

/// The same for a second plant, which can be missing.
pub const SECONDS: [&str; 17] = [
    "auto",
    "none",
    "log",
    "stump",
    "rock",
    "larch",
    "jessamine",
    "winterberry",
    "alder",
    "ardisia",
    "nutmeg",
    "apple",
    "fir",
    "oak",
    "protium",
    "mango",
    "cacao",
];

/// The values that a person has chosen, as in [`Facts::range`]. They are written as in a command, such as `rings=2,lean=20`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(into = "String", from = "String")]
pub struct Dials(Vec<(Dial, f32)>);

impl fmt::Display for Dials {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for (k, (dial, value)) in self.0.iter().enumerate() {
            let comma = if k > 0 { "," } else { "" };
            write!(f, "{comma}{}={}", dial.facts().name, dial.text(*value))?;
        }
        Ok(())
    }
}

impl From<Dials> for String {
    fn from(dials: Dials) -> Self {
        dials.to_string()
    }
}

impl From<String> for Dials {
    /// Skips what is not known, because another version can have written it.
    fn from(text: String) -> Self {
        let known = text.split(',').filter_map(|one| {
            let (name, value) = one.split_once('=')?;
            let dial = Dial::named(name)?;
            Some((dial, dial.value(value)?))
        });
        known.collect()
    }
}

impl FromIterator<(Dial, f32)> for Dials {
    fn from_iter<T: IntoIterator<Item = (Dial, f32)>>(values: T) -> Self {
        let mut dials = Self::default();
        for (dial, value) in values {
            dials.set(dial, Some(value));
        }
        dials
    }
}

impl Dials {
    /// Changes a value, or leaves it to the design again.
    pub fn set(&mut self, dial: Dial, value: Option<f32>) {
        self.0.retain(|(other, _)| *other != dial);
        if let Some(value) = value {
            let place = self.0.partition_point(|(other, _)| *other < dial);
            self.0.insert(place, (dial, value));
        }
    }

    /// The values in the order of [`Dial::ALL`].
    pub fn all(&self) -> &[(Dial, f32)] {
        &self.0
    }

    /// The value that somebody has chosen.
    pub fn own(&self, dial: Dial) -> Option<f32> {
        let mut all = self.0.iter();
        all.find_map(|(other, value)| (*other == dial).then_some(*value))
    }

    /// A value within its range. Percents are fractions.
    pub fn get(&self, dial: Dial) -> Option<f32> {
        let Facts { scale, range, .. } = dial.facts();
        let value = self.own(dial)?.clamp(range[0], range[1]);
        Some(match scale {
            Scale::Percent => value / 100.0,
            _ => value,
        })
    }

    pub fn count(&self, dial: Dial) -> Option<usize> {
        self.get(dial).map(|value| value.round() as usize)
    }

    /// Whether a switch is on.
    pub fn is_on(&self, dial: Dial) -> Option<bool> {
        self.count(dial).map(|value| value > 0)
    }

    /// How large birds are beside each other, if somebody has chosen it.
    pub fn sizes(&self) -> Option<Sizes> {
        let word = self.count(Dial::Sizes)?;
        Sizes::ALL.get(word).copied()
    }

    /// The position in a list that comes after a first word, which stands for the best one.
    pub fn choice(&self, dial: Dial) -> Option<usize> {
        self.count(dial)?.checked_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pattern::border::Frieze;
    use crate::pattern::kaleidoscope::Way;
    use crate::pattern::{Choices, Ground};
    use crate::Typeface;
    use crate::{arrange, made_up, Decoration, Style};

    /// The layouts that have dials of their own. A word is a shape, too.
    fn layouts() -> [Layout; 8] {
        [
            Layout::Shape(Shape::Heart),
            Layout::Stare(None),
            Layout::Ring,
            Layout::Wires,
            Layout::Branch,
            Layout::Class,
            Layout::Plate,
            Layout::FLOCK,
        ]
    }

    #[test]
    fn every_dial_belongs_to_a_design_and_can_be_read() {
        let word = Layout::Shape(Shape::Text("BIRD".into()));
        let layouts = layouts().into_iter().chain([word]).map(Design::Layout);
        let designs = Vec::from_iter(Pattern::ALL.map(Design::Pattern).into_iter().chain(layouts));
        let used = Vec::from_iter(designs.iter().flat_map(|design| Dial::of(design)));
        for dial in Dial::ALL {
            assert!(used.contains(&&dial), "{dial:?}");
            let Facts { range, usual, .. } = dial.facts();
            let [least, most, step] = range;
            assert!(least < most && step > 0.0);
            assert!(usual.is_none_or(|usual| (least..=most).contains(&usual)));
            for value in [least, most] {
                assert_eq!(dial.value(&dial.text(value)), Some(value));
            }
            assert_eq!(dial.value("owl"), None);
            assert_eq!(Dial::named(dial.facts().name), Some(dial));
        }
        assert_eq!(FRIEZES.len(), Frieze::ALL.len() + 1);
        assert_eq!(SYMMETRIES[1..], Way::WALLPAPER.map(Way::name));
        assert_eq!(LETTERS, Typeface::WIDE.map(Typeface::name));
        let boughs = Decoration::ALL.iter();
        let boughs = boughs.filter(|plant| plant.origin().bough.is_some());
        let boughs = Vec::from_iter(boughs.map(|plant| plant.name()));
        assert_eq!((&BOUGHS[1..], &SECONDS[2..]), (&boughs[..], &boughs[..]));

        let text = "rings=2,lean=-12.5,frieze=one-way";
        let dials = Dials::from(format!("{text},tint=72,lean=900,"));
        assert_eq!(dials.to_string(), text);
        assert_eq!(
            (dials.count(Dial::Rings), dials.own(Dial::Close)),
            (Some(2), None)
        );
    }

    #[test]
    fn dials_change_a_layout_unless_they_are_as_usual() -> anyhow::Result<()> {
        let birds = made_up::birds(6);
        for layout in layouts() {
            let design = Design::Layout(layout.clone());
            let places = |dials| {
                let style = Style {
                    dials,
                    spacing: 0.3,
                    ..Style::of(layout.clone())
                };
                let found = arrange(&birds, [900, 600], &style, &|_| true)?;
                anyhow::Ok((found.places, found.setting.dials))
            };
            let (plain, decided) = places(Dials::default())?;
            // Only birds with names have true sizes, as in the tests of `arrange`.
            for dial in Dial::of(&design)
                .iter()
                .filter(|dial| **dial != Dial::Sizes)
            {
                let Facts { range, usual, .. } = dial.facts();
                let with = |value| places([(*dial, value)].into_iter().collect());
                let others = [with(range[0])?.0, with(range[1])?.0];
                assert!(others[0] != others[1], "{dial:?} changes nothing");
                // What a layout has decided itself is rounded for the knob.
                let near = if usual.is_some() { 0.0 } else { 15.0 };
                let usual = usual.or(decided.own(*dial));
                let again = with(usual.expect("the layout says what it has decided"))?.0;
                let moved = again
                    .iter()
                    .zip(&plain)
                    .map(|(a, b)| (a.at - b.at).length());
                let moved = moved.fold(0.0, f32::max);
                assert!(moved <= near, "{dial:?} moves birds by {moved}");
            }
        }
        Ok(())
    }

    #[test]
    fn dials_change_a_pattern_unless_they_are_as_usual() -> anyhow::Result<()> {
        let birds = made_up::birds(4);
        for pattern in Pattern::ALL {
            let draw = |dials| {
                let choices = Choices {
                    ground: Ground::Plain([250, 240, 230]),
                    dials,
                    ..Choices::default()
                };
                anyhow::Ok(
                    pattern
                        .picture(&birds, [300, 200], &choices, &|_| true)?
                        .picture,
                )
            };
            let plain = draw(Dials::default())?;
            for dial in Dial::of(&Design::Pattern(pattern)) {
                let Facts { range, usual, .. } = dial.facts();
                let with = |value| draw([(*dial, value)].into_iter().collect());
                let others = [with(range[0])?, with(range[1])?];
                assert!(others[0] != others[1], "{dial:?} changes nothing");
                if let Some(usual) = usual {
                    assert!(with(usual)? == plain, "{dial:?}");
                }
            }
        }
        Ok(())
    }
}
