//! What a person can choose about a collage. This is plain data without egui or threads. A `Recipe` with some birds
//! becomes a `Plan`, from which `studio` makes the picture. docs/development/collage.md
//! describes the whole maker.

pub mod animation;
pub mod cutouts;
pub mod studio;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use beaker::collage::dial::{Dial, Dials, Scale, SWITCH};
use beaker::collage::pattern::border::Borders;
use beaker::collage::pattern::kaleidoscope::{Kaleidoscope, Way};
use beaker::collage::pattern::mosaic::Mosaic;
use beaker::collage::pattern::{fit, rosette, Choices, Ground, Pattern};
use beaker::collage::print::{Inks, Print, Technique};
use beaker::collage::title::{Edge, Spot, Title};
use beaker::collage::{
    backdrop, bough, ground, part_of, text, Decoration, Design, Finish, Gaze, Layout, Point, Rect,
    Scenery, Shape, Sizes, Stance, Style, Typeface,
};
use beaker::photo::Photo;
use beaker::sort::Sort;
use beaker::species::Name;
use beaker_animation::Fix;
use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::collection::Item;
use animation::{Marks, Motion, Pace};

/// The designs, by what somebody sees. Most are layouts of `beaker::collage`, and the others are patterns.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum Kind {
    Scene,
    #[default]
    Page,
    Circle,
    Group,
    Heart,
    Guide,
    Star,
    Word,
    Silhouette,
    Pairs,
    Class,
    Wires,
    Mosaic,
    Flock,
    Wrapping,
    Branch,
    Rosette,
    Flower,
    Kaleidoscope,
    Ribbons,
    Puzzle,
    Counterchange,
}

impl Kind {
    /// Those of all birds come first, and then those of [one or a few](Self::is_of_one). The first ones are seen without
    /// scrolling, so they are as different as possible. The place of each is its number.
    pub const ALL: [Self; 22] = [
        Self::Scene,
        Self::Page,
        Self::Circle,
        Self::Group,
        Self::Heart,
        Self::Guide,
        Self::Star,
        Self::Word,
        Self::Silhouette,
        Self::Pairs,
        Self::Class,
        Self::Wires,
        Self::Mosaic,
        Self::Flock,
        Self::Wrapping,
        Self::Branch,
        Self::Rosette,
        Self::Flower,
        Self::Kaleidoscope,
        Self::Ribbons,
        Self::Puzzle,
        Self::Counterchange,
    ];

    /// The name of the design for so many birds.
    pub fn title(self, count: usize) -> &'static str {
        match self {
            Self::Guide if count < 2 => "One bird",
            Self::Scene => "Scene",
            Self::Page => "Side by side",
            Self::Circle => "Circle",
            Self::Group => "Group photo",
            Self::Heart => "Heart",
            Self::Rosette => "Rosette",
            Self::Flower => "Flower",
            Self::Guide => "Field guide",
            Self::Star => "Around one",
            Self::Word => "Word",
            Self::Silhouette => "Silhouette",
            Self::Pairs => "Pairs",
            Self::Class => "Class photo",
            Self::Wires => "On wires",
            Self::Branch => "On a branch",
            Self::Mosaic => "Bird of birds",
            Self::Kaleidoscope => "Kaleidoscope",
            Self::Flock => "Flock",
            Self::Ribbons => "Ribbons",
            Self::Puzzle => "Puzzle",
            Self::Counterchange => "Light, dark",
            Self::Wrapping => "Gift wrap",
        }
    }

    /// The fewest birds with which it looks like its name.
    pub fn least(self) -> usize {
        match self {
            Self::Page | Self::Pairs | Self::Group | Self::Wires | Self::Star => 2,
            Self::Circle | Self::Class | Self::Heart | Self::Flock | Self::Mosaic => 4,
            Self::Silhouette | Self::Word => 6,
            _ => 1,
        }
    }

    /// The design for this many birds if nobody has chosen one.
    fn usual(count: usize) -> Self {
        match count {
            0 | 1 => Self::Rosette,
            2 => Self::Pairs,
            _ => Self::Page,
        }
    }

    /// The designs for this many birds, the best first. A single bird is repeated, so they have another order if there was only
    /// one `at_first`.
    pub fn suiting(count: usize, at_first: usize) -> Vec<Self> {
        let fits = Self::ALL.into_iter();
        let mut fits = Vec::from_iter(fits.filter(|kind| kind.least() <= count));
        if at_first < 2 {
            // One that shows it once would not be a collage, but it is what many want.
            fits.order_by_key(|kind| match kind {
                Self::Scene => 0,
                Self::Rosette => 1,
                Self::Guide => 2,
                Self::Wrapping => 4,
                _ => 3,
            });
        }
        fits
    }

    pub fn pattern(self) -> Option<Pattern> {
        Some(match self {
            Self::Rosette => Pattern::Rosette,
            Self::Flower => Pattern::Flower,
            Self::Kaleidoscope => Pattern::Tiles,
            Self::Puzzle => Pattern::Fit,
            Self::Counterchange => Pattern::Escher,
            Self::Mosaic => Pattern::Mosaic,
            Self::Ribbons => Pattern::Border,
            _ => return None,
        })
    }

    /// Whether it repeats a piece of a photo.
    pub fn is_from_photo(self) -> bool {
        self.pattern().is_some_and(Pattern::is_from_photo)
    }

    /// `star` is the position of the bird in the middle, or of the one that lends its shape.
    fn layout(self, word: &str, star: Option<usize>) -> Layout {
        match self {
            Self::Circle => Layout::Ring,
            Self::Group => Layout::Group,
            Self::Heart => Layout::Shape(Shape::Heart),
            Self::Guide => Layout::Plate,
            Self::Star => Layout::Stare(star),
            Self::Word => Layout::Shape(Shape::Text(word.into())),
            Self::Silhouette => Layout::Shape(Shape::Bird(star)),
            Self::Pairs => Layout::Pairs,
            Self::Class => Layout::Class,
            Self::Wires => Layout::Wires,
            Self::Branch => Layout::Branch,
            Self::Flock => Layout::FLOCK,
            Self::Wrapping => Layout::Repeat,
            _ => Layout::Packed,
        }
    }

    /// The design in which nobody has chosen a special bird.
    pub fn design(self) -> Design {
        match self.pattern() {
            Some(pattern) => Design::Pattern(pattern),
            None => Design::Layout(self.layout(WORD, None)),
        }
    }

    pub fn style(self) -> Style {
        Style::of(self.layout(WORD, None))
    }

    /// Whether every bird has one place on the paper, unless a person wants it several times.
    fn is_loose(self) -> bool {
        self.pattern().is_none() && !matches!(self, Self::Scene | Self::Word | Self::Wrapping)
    }

    /// Whether beaker finds a place that suits each bird: on the ground, on water, on a plant or in the air.
    pub fn has_ground(self) -> bool {
        self == Self::Scene
    }

    /// Whether its birds can move. A pattern is a single picture.
    pub fn can_move(self) -> bool {
        self.pattern().is_none()
    }

    /// Whether the birds lie on a sheet of paper in some shape, which has a color of its own.
    pub fn has_sheet(self) -> bool {
        matches!(
            self,
            Self::Heart | Self::Word | Self::Silhouette | Self::Class
        )
    }

    /// The word for making a bird the special one, if this design has one.
    pub fn star(self) -> Option<&'static str> {
        Some(match self {
            Self::Star => "Center",
            Self::Silhouette => "Its shape",
            Self::Mosaic => "The large one",
            // Birds that can be moved have other buttons.
            Self::Branch => return None,
            kind if kind.is_of_one() => "Use it",
            _ => return None,
        })
    }

    /// What the [special](Self::star) bird is, beside the birds from which it is chosen.
    pub fn which(self) -> Option<&'static str> {
        Some(match self {
            Self::Star => "In the middle",
            Self::Silhouette => "Its outline",
            Self::Mosaic => "The large one",
            kind if kind.is_of_one() => "Shown",
            _ => return None,
        })
    }

    /// Whether somebody has to choose special birds for this design if there are so many. A few birds all have room on a branch.
    pub fn has_special(self, count: usize) -> bool {
        self.which().is_some() && (self != Self::Branch || count > bough::MOST)
    }

    /// Whether the birds that beaker likes best make all of the picture, or those that a person has chosen.
    pub fn is_of_one(self) -> bool {
        matches!(
            self,
            Self::Branch
                | Self::Rosette
                | Self::Flower
                | Self::Kaleidoscope
                | Self::Ribbons
                | Self::Puzzle
                | Self::Counterchange
        )
    }

    pub fn has_names(self) -> bool {
        matches!(self, Self::Guide | Self::Class)
    }

    pub fn can_shuffle(self) -> bool {
        self != Self::Guide
    }

    /// Whether it has a knob that several designs have.
    fn has(self, knob: Knob) -> bool {
        use Kind::{
            Branch, Class, Counterchange, Flower, Guide, Kaleidoscope, Mosaic, Puzzle, Scene,
            Wires, Word,
        };
        match knob {
            Knob::Space => !matches!(
                self,
                Scene | Branch | Flower | Kaleidoscope | Mosaic | Counterchange
            ),
            Knob::Turn if self.pattern().is_some() => matches!(self, Puzzle | Counterchange),
            Knob::Turn => !matches!(self, Scene | Branch | Word | Class | Guide | Wires),
            Knob::Copies => self.pattern().is_some(),
            _ => false,
        }
    }

    /// What only this design has.
    pub fn dials(self) -> &'static [Dial] {
        if self == Self::Scene {
            return &Dial::OF_SCENE;
        }
        Dial::of(&match self.pattern() {
            Some(pattern) => Design::Pattern(pattern),
            None => Design::Layout(self.layout(WORD, None)),
        })
    }

    /// What is chosen from a few pictures, if this design has that.
    pub fn sorts(self) -> Option<Dial> {
        let sorts = [Dial::Letters, Dial::Frieze, Dial::Symmetry];
        sorts.into_iter().find(|dial| self.dials().contains(dial))
    }
}

/// The word until somebody writes another one.
pub const WORD: &str = "BIRD";
/// The time for a text grows quickly with its length.
pub const MOST_LETTERS: usize = 40;

/// Something to turn. All values are what the knob shows, such as percent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Knob {
    Turn,
    Space,
    Copies,
    Border,
    Shadow,
    Coarse,
    Inks,
    /// The size of the piece of the photo that a pattern repeats: how often `SMALLEST` was doubled.
    Piece,
    /// How far the piece is turned from where beaker found it. This goes round.
    Angle,
    /// How often and how much birds move, how fast, and how strong the wind is, compared with what is usual. The marks of these
    /// knobs are at the same distance from each other.
    Often,
    Speed,
    Much,
    Wind,
    /// How much of the light of a place its birds get.
    Light,
    /// How many birds a scene has at most.
    Most,
    /// What only some designs have.
    Own(Dial),
}

/// The smallest piece of a photo, as a fraction of its width.
pub const SMALLEST: f32 = 0.01;

impl Knob {
    pub fn title(self, kind: Kind) -> &'static str {
        match self {
            Self::Turn | Self::Angle => "Turn",
            Self::Piece => "Piece",
            Self::Space => "Space",
            Self::Copies => match kind {
                Kind::Flower => "Petals",
                Kind::Kaleidoscope => "Repeats",
                Kind::Ribbons => "Rows",
                _ => "How many",
            },
            Self::Border => "Border",
            Self::Shadow => "Shadow",
            Self::Coarse => "Coarse",
            Self::Inks => "Inks",
            Self::Often => "How often",
            Self::Speed => "Speed",
            Self::Much => "How much",
            Self::Wind => "Wind",
            Self::Light => "Light",
            Self::Most => "How many",
            Self::Own(dial) => match dial {
                Dial::Close => "Close-up",
                Dial::Face => "Fine face",
                Dial::Rings => "Rings",
                Dial::Lean => "Lean",
                Dial::Facing => "Bill to bill",
                Dial::Birds => "Kinds",
                Dial::Tones => "Light and dark",
                Dial::Frieze => "Rows",
                Dial::Symmetry => "Symmetry",
                Dial::Letters => "Font",
                Dial::Times => "Repeat",
                Dial::Middle => "Middle bird",
                Dial::Hole => "Open middle",
                Dial::Wires => "Wires",
                Dial::Rows => "Rows",
                Dial::Depth => "Depth",
                Dial::Sizes => "Sizes",
                Dial::Bough | Dial::Second => "Plants",
                Dial::Right => "From the right",
                Dial::Zoom => "Plant size",
                Dial::Size => "Bird size",
            },
        }
    }

    /// The least and the greatest value, and the step for keys.
    pub fn range(self, kind: Kind) -> [f32; 3] {
        if let Some(marks) = Marks::of(self) {
            return marks.range();
        }
        match self {
            Self::Most => [1.0, animation::MOST as f32, 1.0],
            Self::Turn if kind == Kind::Counterchange => [0.0, 180.0, 10.0],
            Self::Turn => [0.0, 90.0, 5.0],
            Self::Space => match kind {
                Kind::Rosette => [-40.0, 60.0, 5.0],
                Kind::Ribbons => [-30.0, 100.0, 5.0],
                Kind::Puzzle => [-20.0, 40.0, 2.0],
                _ => [-60.0, 60.0, 2.0],
            },
            Self::Copies => match kind {
                Kind::Rosette => [4.0, 40.0, 1.0],
                Kind::Flower => [3.0, 24.0, 1.0],
                Kind::Kaleidoscope => [1.0, 12.0, 1.0],
                Kind::Ribbons => [1.0, 24.0, 1.0],
                Kind::Mosaic => [60.0, 1200.0, 60.0],
                _ => [4.0, 80.0, 4.0],
            },
            Self::Border => [0.0, 8.0, 0.5],
            Self::Shadow => [0.0, 100.0, 10.0],
            Self::Coarse => [40.0, 300.0, 20.0],
            Self::Inks => [1.0, 4.0, 1.0],
            Self::Piece => [0.0, -SMALLEST.log2(), 0.1],
            Self::Angle => [-180.0, 180.0, 5.0],
            Self::Own(dial) => dial.facts().range,
            _ => [0.0, 100.0, 5.0],
        }
    }

    pub fn text(self, value: f32) -> String {
        if self == Self::Piece {
            let percent = 100.0 * SMALLEST * value.exp2();
            return match percent {
                ..9.5 => format!("{percent:.1}%"),
                _ => format!("{percent:.0}%"),
            };
        }
        if let Some(marks) = Marks::of(self) {
            return format!("{:.0}%", 100.0 * marks.value(value));
        }
        let value = value.round_ties_even();
        let scale = match self {
            Self::Turn | Self::Angle => Scale::Degrees,
            Self::Copies | Self::Inks | Self::Most => Scale::Count,
            Self::Own(dial) => dial.facts().scale,
            _ => Scale::Percent,
        };
        match scale {
            Scale::Degrees => format!("{value:.0}°"),
            Scale::Percent => format!("{value:.0}%"),
            Scale::Count | Scale::Words(_) => format!("{value:.0}"),
        }
    }

    /// The words of a choice that is not a number.
    pub fn words(self) -> &'static [&'static str] {
        match self {
            Self::Own(Dial::Sizes) => &["Equal", "Natural", "True"],
            _ => &[],
        }
    }

    /// Whether it is only on or off.
    pub fn is_switch(self) -> bool {
        matches!(self, Self::Own(dial) if dial.facts().scale == Scale::Words(&SWITCH))
    }
}

/// Where the birds look.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub enum Looks {
    #[default]
    Photo,
    Middle,
    Outward,
    OneWay,
    /// At this point, in fractions of the width and height.
    At(Point),
}

impl Looks {
    fn gaze(self) -> Gaze {
        match self {
            // Birds only turn to look at the point, because it must not move them.
            Self::Photo | Self::At(_) => Gaze::AsPhotographed,
            Self::Middle => Gaze::In,
            Self::Outward => Gaze::Out,
            Self::OneWay => Gaze::OneWay,
        }
    }
}

/// The background.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Paper {
    /// A color that suits the birds.
    #[default]
    Auto,
    Transparent,
    Color([u8; 3]),
    Picture(Scenery),
    /// One of the person's own photos, by its number in the collage. Settings don't keep it.
    Photo(u32),
}

impl Paper {
    /// Whether a picture is behind the birds, and not a color.
    pub fn is_picture(self) -> bool {
        matches!(self, Self::Picture(_) | Self::Photo(_))
    }
}

/// The shape and the size of the picture. The pixels of `Screen` are those of the screen in front of the person.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Format {
    Portrait,
    Square,
    Landscape,
    Screen,
    Story,
    Wide,
    A4,
    A4Landscape,
    Banner,
}

impl Format {
    pub const ALL: [Self; 9] = [
        Self::Portrait,
        Self::Square,
        Self::Landscape,
        Self::Screen,
        Self::Story,
        Self::Wide,
        Self::A4,
        Self::A4Landscape,
        Self::Banner,
    ];

    pub fn title(self, is_phone: bool) -> &'static str {
        match self {
            Self::Portrait => "4 : 5",
            Self::Square => "Square",
            Self::Landscape => "3 : 2",
            Self::Screen if is_phone => "This phone",
            Self::Screen => "This screen",
            Self::Story => "9 : 16",
            Self::Wide => "16 : 9",
            Self::A4 => "A4 upright",
            Self::A4Landscape => "A4 across",
            Self::Banner => "Banner",
        }
    }

    /// In pixels. Paper has 300 for each inch.
    pub fn size(self, screen: [u32; 2]) -> [u32; 2] {
        match self {
            Self::Portrait => [2400, 3000],
            Self::Square => [3000, 3000],
            Self::Landscape => [3000, 2000],
            Self::Screen => screen.map(|side| side.clamp(320, 4096)),
            Self::Story => [1440, 2560],
            Self::Wide => [3840, 2160],
            Self::A4 => [2480, 3508],
            Self::A4Landscape => [3508, 2480],
            Self::Banner => [3600, 1200],
        }
    }

    /// Whether only the exact number of pixels will do, so that small birds are enlarged.
    pub fn is_exact(self) -> bool {
        matches!(self, Self::Screen)
    }
}

/// What was changed about one design. `None` is the default of `beaker::collage`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tuning {
    pub turn: Option<f32>,
    pub space: Option<f32>,
    pub copies: Option<usize>,
    pub looks: Option<Looks>,
    pub dials: Dials,
    pub seed: u64,
}

/// How a title looks. See [`Title`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Lettering {
    pub font: Typeface,
    pub size: f32,
    pub color: Option<[u8; 3]>,
    pub spot: Spot,
    pub edge: Edge,
    pub is_capital: bool,
}

impl Default for Lettering {
    fn default() -> Self {
        let Title {
            font,
            size,
            color,
            spot,
            edge,
            ..
        } = Title::default();
        Self {
            font,
            size,
            color,
            spot,
            edge,
            is_capital: false,
        }
    }
}

/// Everything that a person chose, apart from the birds. It is kept in the settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Recipe {
    /// `None` for what suits the number of birds.
    pub kind: Option<Kind>,
    pub tuned: BTreeMap<Kind, Tuning>,
    pub word: String,
    /// `None` for what suits the screen.
    pub format: Option<Format>,
    pub paper: Paper,
    /// Whether flowers and kaleidoscopes have no photo around the bird, also if no color was chosen.
    pub is_cut_out: bool,
    /// The color of a heart, for example.
    pub sheet: Option<[u8; 3]>,
    /// In fractions, as in `Finish`. Patterns have none until somebody turns the knob.
    pub border: Option<f32>,
    pub shadow: Option<f32>,
    pub is_never_mirrored: bool,
    pub is_nameless: bool,
    pub title: String,
    pub lettering: Lettering,
    pub print: Option<Technique>,
    pub coarseness: f32,
    pub inks: Option<usize>,
    pub motion: Motion,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            kind: None,
            tuned: BTreeMap::new(),
            word: WORD.into(),
            format: None,
            paper: Paper::Auto,
            is_cut_out: false,
            sheet: None,
            border: None,
            shadow: None,
            is_never_mirrored: false,
            is_nameless: false,
            title: String::new(),
            lettering: Lettering::default(),
            print: None,
            coarseness: 1.0,
            inks: None,
            motion: Motion::default(),
        }
    }
}

impl Recipe {
    /// How many places a picture has for `expected` birds if new ones can come without moving the others, or 0. Patterns and
    /// prints are a single picture, and names are written anew when one changes.
    pub fn places(&self, kind: Kind, expected: usize) -> usize {
        let is_whole =
            kind.pattern().is_some() || kind == Kind::Wrapping || self.print_of(kind).is_some();
        match is_whole || kind.has_names() && !self.is_nameless {
            true => 0,
            false => expected,
        }
    }

    pub fn tuning(&self, kind: Kind) -> Tuning {
        self.tuned.get(&kind).cloned().unwrap_or_default()
    }

    pub fn tune(&mut self, kind: Kind) -> &mut Tuning {
        self.tuned.entry(kind).or_default()
    }

    /// How large the birds of a design are beside each other.
    pub fn sizes(&self, kind: Kind) -> Sizes {
        self.tuning(kind).dials.sizes().unwrap_or(match kind {
            Kind::Scene => Sizes::Natural,
            _ => kind.style().sizes(),
        })
    }

    /// How a design is printed. A print is a single picture, so birds move without it.
    pub fn print_of(&self, kind: Kind) -> Option<Technique> {
        let is_still = !kind.has_ground() && self.pace(kind) == Pace::Still;
        self.print.filter(|_| is_still)
    }

    /// How much the birds of a design move: as somebody has chosen, if it can do that. Otherwise, only scenes begin to move by
    /// themselves.
    pub fn pace(&self, kind: Kind) -> Pace {
        match self.motion.pace {
            _ if !kind.can_move() => Pace::Still,
            Some(own) => own,
            None if kind.has_ground() => Pace::Natural,
            None => Pace::Still,
        }
    }

    /// How the birds of a design move at its pace.
    pub fn motion(&self, kind: Kind) -> Motion {
        let mut motion = self.motion.clone();
        let [often, much] = self.pace(kind).times();
        motion.lively.often *= often;
        motion.lively.much *= much;
        motion
    }

    pub fn looks(&self, kind: Kind) -> Looks {
        let usual = match kind {
            Kind::Branch => Looks::Middle,
            _ => Looks::Photo,
        };
        self.tuning(kind).looks.unwrap_or(usual)
    }

    /// The background of a design. Birds on a branch have a painted sky if nobody has chosen anything.
    pub fn behind(&self, kind: Kind) -> Paper {
        match self.paper {
            Paper::Auto if kind == Kind::Branch && self.print_of(kind).is_none() => {
                // The same one while birds are still to come.
                Paper::Picture(backdrop::behind_boughs(&[], self.tuning(kind).seed))
            }
            paper => paper,
        }
    }

    /// The border and the shadow of the birds unless somebody turns the knobs.
    fn finish(&self, kind: Kind) -> Finish {
        Finish::of(&kind.layout(WORD, None), self.behind(kind).is_picture())
    }

    /// Whether every bird has one place, so that it can be moved by hand, and decorations can be beside it.
    pub fn is_loose(&self, kind: Kind) -> bool {
        let times = self.tuning(kind).dials.count(Dial::Times);
        kind.is_loose() && times.is_none_or(|times| times < 2)
    }

    pub fn max_turn(&self, kind: Kind) -> f32 {
        self.tuning(kind).turn.unwrap_or(kind.style().max_turn)
    }

    /// The value of a knob for a picture of this size, and whether somebody has turned it. A rosette decides the number of its
    /// birds and the space between them itself, and tells it with the picture.
    pub fn value(&self, knob: Knob, kind: Kind, size: [u32; 2]) -> (f32, bool) {
        let tuning = self.tuning(kind);
        let (own, usual) = match knob {
            Knob::Turn => (
                tuning.turn,
                match kind {
                    Kind::Puzzle => fit::Fit::default().turn,
                    Kind::Counterchange => fit::Fit::alternating(0).0.turn,
                    _ => kind.style().max_turn,
                },
            ),
            Knob::Space => (
                tuning.space.map(|space| 100.0 * space),
                match kind.pattern() {
                    None => 100.0 * kind.style().spacing,
                    Some(Pattern::Fit) => 100.0 * fit::Fit::default().space,
                    Some(Pattern::Border) => 100.0 * (Borders::DISTANCE - 1.0),
                    Some(_) => 0.0,
                },
            ),
            Knob::Copies => (
                tuning.copies.map(|copies| copies as f32),
                match kind {
                    Kind::Rosette => 14.0,
                    Kind::Flower => 9.0,
                    Kind::Kaleidoscope => 3.0,
                    Kind::Ribbons => Borders::filling(size) as f32,
                    Kind::Puzzle => fit::Look::default().count as f32,
                    Kind::Mosaic => Mosaic::USUAL as f32,
                    _ => 24.0,
                },
            ),
            Knob::Border => (self.border.map(|part| 100.0 * part), {
                let has = kind.pattern().is_none();
                if has {
                    100.0 * self.finish(kind).border
                } else {
                    0.0
                }
            }),
            Knob::Shadow => (
                self.shadow.map(|part| 100.0 * part),
                if kind.pattern().is_none() {
                    100.0 * self.finish(kind).shadow
                } else {
                    0.0
                },
            ),
            Knob::Coarse => (
                (self.coarseness != 1.0).then_some(100.0 * self.coarseness),
                100.0,
            ),
            Knob::Inks => (self.inks.map(|inks| inks as f32), 3.0),
            // The piece belongs to one photo, and not to the recipe: see `view::collages::piece`.
            Knob::Piece | Knob::Angle => (None, 0.0),
            Knob::Often | Knob::Speed | Knob::Much | Knob::Wind | Knob::Light => {
                let marks = Marks::of(knob).expect("it has marks");
                let [now, usual] = [self.motion.clone(), Motion::default()]
                    .map(|mut motion| marks.place(*motion.part(knob)));
                ((now != usual).then_some(now), usual)
            }
            Knob::Most => {
                let [now, usual] =
                    [self.motion.most, Motion::default().most].map(|most| most as f32);
                ((now != usual).then_some(now), usual)
            }
            Knob::Own(Dial::Sizes) => {
                (tuning.dials.own(Dial::Sizes), self.sizes(kind) as u8 as f32)
            }
            Knob::Own(dial) => (
                tuning.dials.own(dial),
                dial.facts().usual.unwrap_or(match dial {
                    Dial::Close => 100.0,
                    // So that there is more to find in other arrangements. See `Rosette::variant`.
                    Dial::Facing => (tuning.seed % 2) as f32,
                    Dial::Times => 1.0,
                    Dial::Right => 0.0,
                    Dial::Depth => 60.0,
                    _ => 3.0,
                }),
            ),
        };
        (own.unwrap_or(usual), own.is_some())
    }

    /// Turns a knob, or puts it back with `None`.
    pub fn turn(&mut self, knob: Knob, kind: Kind, value: Option<f32>) {
        let part = value.map(|value| value / 100.0);
        let count = value.map(|value| value.round().max(1.0) as usize);
        match knob {
            Knob::Turn => self.tune(kind).turn = value,
            Knob::Space => self.tune(kind).space = part,
            Knob::Copies => self.tune(kind).copies = count,
            Knob::Border => self.border = part,
            Knob::Shadow => self.shadow = part,
            Knob::Coarse => self.coarseness = part.unwrap_or(1.0),
            Knob::Inks => self.inks = count,
            Knob::Piece | Knob::Angle => {}
            Knob::Often | Knob::Speed | Knob::Much | Knob::Wind | Knob::Light => {
                let marks = Marks::of(knob).expect("it has marks");
                let usual = *Motion::default().part(knob);
                *self.motion.part(knob) = value.map_or(usual, |place| marks.value(place));
            }
            Knob::Most => self.motion.most = count.unwrap_or(Motion::default().most),
            Knob::Own(dial) => {
                let value = value.map(f32::round);
                self.tune(kind).dials.set(dial, value);
            }
        }
    }

    /// Whether flowers and kaleidoscopes are cut from the photo itself, and not from the bird on a color.
    pub fn is_of_photo(&self) -> bool {
        !self.is_cut_out && !matches!(self.paper, Paper::Color(_))
    }

    /// Takes the paper that somebody has chosen for a design. Flowers and kaleidoscopes can also have the photo, which is
    /// `None`.
    pub fn take_paper(&mut self, paper: Option<Paper>, kind: Kind) {
        let is_color = matches!(self.paper, Paper::Color(_));
        self.is_cut_out = paper.is_some() && (self.is_cut_out || kind.is_from_photo());
        self.paper = paper.unwrap_or(if is_color { Paper::Auto } else { self.paper });
    }

    /// Whether something can be behind the birds. The paper is a part of a print, and some patterns fill the picture.
    pub fn has_background(&self, kind: Kind) -> bool {
        self.print_of(kind).is_none() && !kind.pattern().is_some_and(Pattern::fills_canvas)
    }

    /// Whether a knob changes this design as it is now.
    pub fn turns(&self, knob: Knob, kind: Kind) -> bool {
        let (print, is_scene) = (self.print_of(kind), kind.has_ground());
        match knob {
            // Birds that look as in their photos don't turn.
            Knob::Turn if kind.pattern().is_none() => {
                kind.has(knob) && self.looks(kind) != Looks::Photo
            }
            Knob::Turn | Knob::Space | Knob::Copies => kind.has(knob),
            Knob::Piece | Knob::Angle => kind.is_from_photo(),
            Knob::Border | Knob::Shadow => {
                let has_none = kind.is_from_photo() || kind == Kind::Mosaic;
                print.is_none() && !is_scene && !has_none
            }
            Knob::Coarse => print.is_some(),
            Knob::Inks => !matches!(
                print,
                None | Some(Technique::Cyanotype | Technique::Engraving)
            ),
            Knob::Often | Knob::Speed | Knob::Much => self.pace(kind) != Pace::Still,
            Knob::Wind | Knob::Light | Knob::Most => is_scene,
            Knob::Own(dial) => kind.dials().contains(&dial),
        }
    }

    /// The title of a design, which has no text if nobody wrote one.
    pub fn title(&self, kind: Kind) -> Title {
        let Lettering {
            font,
            size,
            color,
            spot,
            edge,
            is_capital,
        } = self.lettering;
        let text = match kind.pattern() {
            None => self.title.trim(),
            Some(_) => "",
        };
        Title {
            text: match is_capital {
                true => text.to_uppercase(),
                false => text.into(),
            },
            font,
            size,
            color,
            spot,
            edge,
        }
    }

    /// The font of the word that the birds fill.
    pub fn word_font(&self, kind: Kind) -> Typeface {
        let chosen = self.tuning(kind).dials.get(Dial::Letters);
        Typeface::WIDE[chosen.unwrap_or(0.0) as usize]
    }

    /// The fonts that a design needs, apart from those of names.
    pub fn fonts(&self, kind: Kind) -> Vec<Typeface> {
        let title = self.title(kind);
        let title = (!title.text.is_empty()).then_some(title.font);
        let word = (kind == Kind::Word).then(|| self.word_font(kind));
        title.into_iter().chain(word).collect()
    }

    /// The first signs in the title or the word of a design that no font here has. They are not in the picture.
    pub fn unknown_letters(&self, kind: Kind) -> String {
        const MOST: usize = 8;
        let word = if kind == Kind::Word { &self.word } else { "" };
        let mut unknown = String::new();
        for letter in text::missing(&(self.title(kind).text + word)) {
            if !unknown.contains(letter) && unknown.chars().count() < MOST {
                unknown.push(letter);
            }
        }
        unknown
    }

    /// The word in letters that can be drawn.
    fn letters(&self) -> String {
        let missing = text::missing(&self.word);
        let letters = self.word.chars().filter(|c| !missing.contains(c));
        let word = String::from_iter(letters.take(MOST_LETTERS));
        if word.trim().is_empty() {
            WORD.into()
        } else {
            word
        }
    }
}

/// What a person did to a bird in a collage or a scene. Everything else about it is left to beaker.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Hand {
    /// In fractions of the width and height of the picture: the middle of the bird. In a scene, they are those of the whole
    /// background, and this is where the bird stands, or the middle of its way through the air.
    pub at: Option<Point>,
    /// How it was in a scene when somebody has put it there, so that it neither hops nor turns around.
    pub held: Option<Held>,
    /// Compared with the size that the bird would have there.
    pub grown: f32,
    /// How it is turned, wherever the others look. In a scene, it is upright.
    pub stance: Option<Stance>,
    /// What it does in a scene, if it can do that there.
    pub way: Option<beaker_animation::Way>,
    /// The bird that was changed last has the highest number, and is in front.
    pub raised: u32,
}

impl Default for Hand {
    fn default() -> Self {
        Self {
            at: None,
            held: None,
            grown: 1.0,
            stance: None,
            way: None,
            raised: 0,
        }
    }
}

/// How somebody holds a bird of a scene that stays where they let go of it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Held {
    /// The number of the bird. If another photo has taken its place, the rest isn't about that one.
    pub bird: u32,
    /// The point of the bird that is at the place, in its own units.
    pub at: Point,
    /// Whether it looks to the other side than in its photo.
    pub is_mirrored: bool,
}

impl Hand {
    /// Whether a person has done more than to touch it.
    pub fn is_changed(&self) -> bool {
        Self { raised: 0, ..*self } != Self::default()
    }
}

/// A decoration in the collage. A `Hand` can have changed its place, as for birds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Decorated {
    pub what: Decoration,
    /// It has a number like the birds.
    pub number: u32,
    /// Whether beaker chose it, so that it stays away if there is no room for it.
    pub is_optional: bool,
    /// Whether it is in front of the birds. `None` if beaker decides.
    pub is_in_front: Option<bool>,
}

/// Which birds beaker chooses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Source {
    /// One of each species, or if there are few species, all good birds in the best photo of each series.
    #[default]
    Auto,
    Species,
    Series,
    /// The person chooses all of them.
    Nobody,
}

/// What beaker has decided about a collage by itself. It decides early and only once, because a person looks at the collage while
/// more birds come, and nothing may change under their eyes. `view::collages::decide` says when it does, and what a person
/// has chosen always comes first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Decided {
    /// The seats of the best photos of all birds, which Shuffle takes. Otherwise the birds are those that came one after the other.
    pub seats: Option<Vec<u32>>,
    /// For how many birds the design was chosen. 0 if it is not decided yet, or if a person has put birds in or taken some out.
    pub count: usize,
    /// Colors that suit the birds: first the one for layouts, which is pale. Empty if they are not decided yet.
    pub colors: Vec<[u8; 3]>,
    /// The seats of the special birds of each design that has any, the best first. Patterns that repeat a few birds take as
    /// many as they [need](Choice::usual_stars). Empty if they are not decided yet.
    pub stars: BTreeMap<Kind, Vec<u32>>,
}

/// A collage as far as it can be undone. Birds are numbers, which stay the same as long as the photos are open.
///
/// Every bird has a seat with the number of the bird that was meant for it first. If beaker chose it, and it turns out to
/// have a missing part, another photo takes the seat (see `view::collages::cast`). So everything that belongs to a place in
/// the collage is stored by the number of the seat.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Choice {
    pub recipe: Recipe,
    pub source: Source,
    /// The seats, once the person has chosen a bird. `None` leaves them to beaker.
    pub seats: Option<Vec<u32>>,
    /// The seats of birds that the person has chosen. They stay whatever they look like.
    pub wanted: BTreeSet<u32>,
    /// The seats of birds that were in the collage when the person took another one out. They stay, although small and
    /// blurred birds are judged by the others, of which there are fewer now.
    pub kept: BTreeSet<u32>,
    /// The seats that beaker had left empty by then, and why. They stay empty until somebody touches their birds.
    pub empty: BTreeMap<u32, &'static str>,
    /// Birds that the person has taken out.
    pub out: Vec<u32>,
    pub hands: BTreeMap<u32, Hand>,
    /// Each of them once, in the order in which they get their places.
    pub decorations: Vec<Decorated>,
    /// The first decoration of each set that beaker has chosen, so that the next one begins with another.
    pub tried: Vec<Decoration>,
    /// The seats of the birds that the person has chosen in Adjust, in this order: the one in the middle, or those that a
    /// pattern repeats. A design uses as many of them as it [can](Self::most_stars). Without any, beaker chooses, and its own
    /// choice never gets in here, but in [`Decided::stars`].
    pub stars: Vec<u32>,
    /// The pieces of a photo that the person has chosen, and the number of the bird in that photo.
    pub pieces: BTreeMap<Kind, (u32, Kaleidoscope)>,
    /// What beaker has decided, for everything that the person has left open.
    pub decided: Decided,
    /// What the person has corrected about the joints of birds. By the number of the bird, not of its seat, because another
    /// photo has other joints.
    pub fixes: BTreeMap<u32, Fix>,
    /// The person's own photo behind a scene, by its number in the `Cast`. Without one, there is a picture of beaker.
    pub background: Option<u32>,
    /// The photos that were chosen for that, and where birds have a place in them.
    pub bands: BTreeMap<u32, animation::Bands>,
    /// How many times somebody has wanted the best places for the birds of a scene.
    pub arranged: u32,
    /// Another photo of a bird also gets its place in a scene. So this has the first bird of a seat if that is another one now.
    pub firsts: BTreeMap<u32, u32>,
}

impl Choice {
    /// The bird that had this seat first.
    pub fn first(&self, seat: u32) -> u32 {
        self.firsts.get(&seat).copied().unwrap_or(seat)
    }

    /// Gives a seat to another bird, with everything that was done to the one before.
    pub fn replace(&mut self, seat: u32, bird: u32) {
        for one in self.seats.iter_mut().flatten() {
            if *one == seat {
                *one = bird;
            }
        }
        self.wanted.remove(&seat);
        self.kept.remove(&seat);
        self.empty.remove(&seat);
        self.want(bird);
        if seat != bird {
            // If the one before comes back beside it, that has another place.
            let firsts = [(bird, self.first(seat)), (seat, self.first(bird))];
            self.firsts.extend(firsts);
            if let Some(hand) = self.hands.remove(&seat) {
                // On another photo it looks elsewhere.
                let stance = None;
                self.hands.insert(bird, Hand { stance, ..hand });
            }
            for stars in [&mut self.stars]
                .into_iter()
                .chain(self.decided.stars.values_mut())
            {
                stars.retain(|star| *star != bird);
                for star in stars.iter_mut().filter(|star| **star == seat) {
                    *star = bird;
                }
            }
        }
    }

    /// Forgets birds whose photos are not open any more.
    pub fn drop(&mut self, gone: &BTreeSet<u32>) {
        for birds in self.seats.iter_mut().chain([&mut self.out]) {
            birds.retain(|bird| !gone.contains(bird));
        }
        for birds in [&mut self.wanted, &mut self.kept] {
            birds.retain(|bird| !gone.contains(bird));
        }
        self.empty.retain(|bird, _| !gone.contains(bird));
        self.hands.retain(|bird, _| !gone.contains(bird));
        self.pieces.retain(|_, (bird, _)| !gone.contains(bird));
        let decided = &mut self.decided;
        let lists = decided.stars.values_mut().chain(&mut decided.seats);
        for seats in lists.chain([&mut self.stars]) {
            seats.retain(|seat| !gone.contains(seat));
        }
        self.fixes.retain(|bird, _| !gone.contains(bird));
        self.background = self.background.filter(|photo| !gone.contains(photo));
        if matches!(self.recipe.paper, Paper::Photo(photo) if gone.contains(&photo)) {
            self.recipe.paper = Paper::Auto;
        }
        self.bands.retain(|photo, _| !gone.contains(photo));
        (self.firsts).retain(|seat, first| !gone.contains(seat) && !gone.contains(first));
    }

    pub fn want(&mut self, bird: u32) {
        self.wanted.insert(bird);
        self.out.retain(|out| *out != bird);
    }

    /// Has these decorations. Those that were there before stay as they are.
    pub fn decorate(&mut self, new: Vec<Decorated>) {
        for old in std::mem::replace(&mut self.decorations, new) {
            let mut all = self.decorations.iter_mut();
            match all.find(|one| one.number == old.number) {
                Some(one) => one.is_in_front = old.is_in_front,
                None => _ = self.hands.remove(&old.number),
            }
        }
    }

    /// Changing motion alone neither changes the picture nor brings the bird to the front.
    pub fn on_paper(&self, seat: u32) -> Option<Hand> {
        let mut hand = *self.hands.get(&seat)?;
        hand.way = None;
        hand.is_changed().then_some(hand)
    }

    /// Whether the bird of a seat is shown whatever it looks like beside the others.
    pub fn stays(&self, seat: u32) -> bool {
        self.wanted.contains(&seat) || self.kept.contains(&seat)
    }
}

/// What buttons outside of the view ask for.
#[derive(Debug, Clone, PartialEq)]
pub enum Make {
    /// A collage of these birds.
    Of(Vec<Item>),
    /// Another photo in place of the bird that was touched.
    Swap(Item),
    Shuffle,
    Undo,
    Redo,
    /// For the bird that was touched.
    TakeOut,
    Flip,
    Grow(f32),
    /// Lets it be as beaker had it.
    Back,
    /// Puts it in the middle, or makes it the one whose shape is filled.
    Star,
    /// Puts a decoration in front of the birds or behind them.
    InFront(bool),
    /// Picture, film or website.
    Output(animation::FileKind),
    /// The file format of a picture.
    File(studio::Kind),
    /// The title of the page with the credits, and the sentence below it.
    Words([String; 2]),
    Animate(animation::Make),
}

/// What can be saved, for `sheets::collage`.
#[derive(Debug, Clone, Default)]
pub struct Offer {
    pub kinds: Vec<studio::Kind>,
    pub kind: studio::Kind,
    /// In pixels.
    pub size: Option<[u32; 2]>,
    /// The finished file. `None` while it is being made.
    pub file: Option<Arc<Vec<u8>>>,
    pub problem: Option<String>,
    pub name: String,
    /// The same collage in a terminal.
    pub command: String,
    /// What the command does differently.
    pub differs: Vec<&'static str>,
    /// Whether there is a title, or names.
    pub has_text: bool,
    /// What could not be loaded, and is not in the file.
    pub lacks: Vec<&'static str>,
}

/// The page with the credits, for `sheets::credits`.
#[derive(Clone, Default)]
pub struct Leaf {
    /// The title that the person has written, and a sentence below it.
    pub words: [String; 2],
    /// The title that the page has without one.
    pub title: String,
    /// The first page. It stays until the next one is made.
    pub picture: Option<egui::TextureHandle>,
    /// The finished file. `None` while it is being made.
    pub file: Option<Arc<Vec<u8>>>,
    pub pages: usize,
    /// Whether nobody knows who took some of the photos.
    pub has_own: bool,
    pub problem: Option<String>,
    pub name: String,
}

/// Everything that determines a picture, for `studio`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// The numbers of the birds.
    pub birds: Vec<u32>,
    /// How many places there are if more birds are still to come. Each gets a free one, and the others do not move.
    /// Otherwise this is 0.
    pub places: usize,
    pub wanted: Vec<u32>,
    /// The names of the birds, in the same order, if they stand below the birds or decide about their sizes. Without them, these
    /// are the names that beaker gave the birds when it cut them out. The studio knows the families and sizes of the species,
    /// and the page of the website may still be waiting for them.
    pub names: Vec<Option<Name>>,
    pub design: Design,
    pub style: Style,
    pub choices: Choices,
    /// Whether a piece is cut from the photo itself, and not from the cutout on a color.
    pub is_from_photo: bool,
    /// The size at which it is arranged and saved, in pixels.
    pub size: [u32; 2],
    pub paper: Paper,
    /// Its color is the one that beaker has decided on for `Paper::Auto`. Without any, it depends on the birds.
    pub finish: Finish,
    pub print: Option<Print>,
    /// Without text, there is none.
    pub title: Title,
    pub hands: Vec<(u32, Hand)>,
    /// What is around the birds, and what a person did to it.
    pub decorations: Vec<(Decorated, Hand)>,
    /// The picture with the sky in which some of them are, also while it is being downloaded.
    pub sky: Option<Scenery>,
    /// Where the birds look instead, in fractions.
    pub look: Option<Point>,
    /// Enlarge birds rather than make the picture smaller.
    pub is_exact: bool,
}

impl Choice {
    /// To change the bird of a seat, which comes to the front.
    pub fn hand(&mut self, seat: u32) -> &mut Hand {
        let others = self.hands.iter().filter(|(other, _)| **other != seat);
        let highest = others.map(|(_, hand)| hand.raised).max().unwrap_or(0);
        let hand = self.hands.entry(seat).or_default();
        hand.raised = highest + 1;
        hand
    }

    /// The design of a collage of so many birds: the person's or beaker's, which stays as long as it is possible.
    pub fn kind(&self, count: usize) -> Kind {
        let usual = Kind::usual(self.first_count(count));
        let mut all = self.recipe.kind.into_iter().chain([usual]);
        let known = all.find(|kind| kind.least() <= count);
        known.unwrap_or(Kind::usual(count))
    }

    /// The designs for so many birds, in an order that stays when others come.
    pub fn kinds(&self, count: usize) -> Vec<Kind> {
        Kind::suiting(count, self.first_count(count))
    }

    /// For how many birds beaker has decided, or would decide now.
    fn first_count(&self, count: usize) -> usize {
        match self.decided.count {
            0 => count,
            first => first,
        }
    }

    /// How many birds a person can choose in Adjust for a picture of this size.
    pub fn most_stars(&self, kind: Kind, size: [u32; 2]) -> usize {
        let copies = self.recipe.tuning(kind).copies;
        match kind.pattern() {
            Some(pattern) => pattern.most_stars(size, copies),
            None if kind == Kind::Branch => bough::MOST,
            None => 1,
        }
    }

    /// How many special birds a design has if nobody has chosen them.
    fn usual_stars(&self, kind: Kind, size: [u32; 2]) -> usize {
        let dials = self.recipe.tuning(kind).dials;
        match kind {
            Kind::Rosette => dials.count(Dial::Rings).unwrap_or(rosette::BIRDS),
            Kind::Puzzle => dials.count(Dial::Birds).unwrap_or(fit::BIRDS),
            Kind::Ribbons | Kind::Branch => self.most_stars(kind, size),
            _ => 1,
        }
    }

    /// The places that a design keeps for the birds of these seats if so many are expected. If it only shows special birds, no
    /// others come.
    pub fn places(&self, kind: Kind, size: [u32; 2], expected: usize, seats: &[u32]) -> usize {
        let has_own = kind.is_of_one() && !self.special(kind, size, seats).is_empty();
        match has_own {
            true => 0,
            false => self.recipe.places(kind, expected),
        }
    }

    /// The seats of the birds that are special in a design: those that the person has chosen, or beaker, as far as they are
    /// among these.
    pub fn special(&self, kind: Kind, size: [u32; 2], seats: &[u32]) -> Vec<u32> {
        let there = |some: &[u32], most: usize| {
            let there = some.iter().copied().filter(|seat| seats.contains(seat));
            Vec::from_iter(there.take(most))
        };
        let chosen = there(&self.stars, self.most_stars(kind, size));
        if !chosen.is_empty() {
            return chosen;
        }
        let decided = self.decided.stars.get(&kind);
        decided.map_or(Vec::new(), |some| there(some, self.usual_stars(kind, size)))
    }

    /// The picture of these birds in a design, which is not always the chosen one. The birds come with their seats.
    pub fn plan(&self, kind: Kind, birds: &[(u32, u32)], size: [u32; 2]) -> Plan {
        let recipe = &self.recipe;
        let tuning = recipe.tuning(kind);
        let own = self.pieces.get(&kind);
        let its = own.and_then(|(own, _)| birds.iter().position(|(_, bird)| bird == own));
        let place = |star: u32| birds.iter().position(|(seat, _)| *seat == star);
        let mut stars = match its {
            Some(its) => vec![its],
            None => {
                let seats = Vec::from_iter(birds.iter().map(|(seat, _)| *seat));
                let stars = self.special(kind, size, &seats);
                stars.into_iter().filter_map(place).collect()
            }
        };
        let is_own = its.is_some() || self.stars.iter().any(|star| place(*star).is_some());
        let few = Vec::from_iter(stars.iter().map(|star| birds[*star]));
        let birds = if kind.is_of_one() && !few.is_empty() {
            // The pattern arranges birds that a person has chosen in their order, and others as it likes.
            stars = (0..few.len()).filter(|_| is_own).collect();
            &few
        } else {
            birds
        };
        let layout = kind.layout(&recipe.letters(), stars.first().copied());
        let usual = Style::of(layout.clone());
        let style = Style {
            gaze: recipe.looks(kind).gaze(),
            max_turn: tuning.turn.unwrap_or(usual.max_turn),
            may_mirror: !recipe.is_never_mirrored,
            spacing: tuning.space.unwrap_or(usual.spacing),
            has_names: !recipe.is_nameless,
            dials: tuning.dials.clone(),
            seed: tuning.seed,
            ..usual
        };
        let design = match kind.design() {
            Design::Layout(_) => Design::Layout(layout),
            pattern => pattern,
        };
        let choices = Choices {
            ground: match recipe.paper {
                Paper::Auto => Ground::Suiting,
                Paper::Transparent | Paper::Picture(_) | Paper::Photo(_) => Ground::Transparent,
                Paper::Color(color) => Ground::Plain(color),
            },
            // The screen has whole pixels, so its shape is not quite that of the file, which must have as many rows.
            copies: match kind {
                Kind::Ribbons => tuning.copies.or(Some(Borders::filling(size))),
                _ => tuning.copies,
            },
            spacing: tuning.space,
            max_turn: tuning.turn,
            may_mirror: !recipe.is_never_mirrored,
            border: recipe.border.unwrap_or(0.0),
            shadow: recipe.shadow.unwrap_or(0.0),
            stars,
            piece: own.filter(|_| its.is_some()).map(|(_, piece)| *piece),
            repeat: None,
            seed: tuning.seed,
            dials: tuning.dials,
        };
        let paper = match recipe.behind(kind) {
            paper @ (Paper::Auto | Paper::Color(_)) => paper,
            _ if !recipe.has_background(kind) => Paper::Auto,
            paper => paper,
        };
        let usual = recipe.finish(kind);
        let finish = Finish {
            border: recipe.border.unwrap_or(usual.border),
            shadow: recipe.shadow.unwrap_or(usual.shadow),
            paper: recipe.sheet,
            ground: self.decided.colors.first().copied(),
            ..usual
        };
        let print = recipe.print_of(kind).map(|technique| Print {
            inks: recipe.inks.map_or(Inks::Auto, Inks::Count),
            paper: match recipe.paper {
                Paper::Color(color) => Some(color),
                _ => None,
            },
            coarseness: recipe.coarseness,
            seed: tuning.seed,
            ..Print::of(technique)
        });
        let is_layout = kind.pattern().is_none();
        let placed = birds.iter().filter(|_| is_layout);
        let mut hands =
            Vec::from_iter(placed.filter_map(|&(seat, bird)| Some((bird, self.on_paper(seat)?))));
        hands.order_by_key(|(_, hand)| hand.raised);
        let decorations = self.decorations.iter().filter(|_| recipe.is_loose(kind));
        let decorations = decorations.map(|one| {
            let hand = self.hands.get(&one.number);
            (*one, hand.copied().unwrap_or_default())
        });
        // Of many birds, only a few have room on a branch.
        let is_wanted = |(seat, _): &&(u32, u32)| match kind {
            Kind::Branch => !few.is_empty(),
            _ => self.stays(*seat),
        };
        let wanted = birds.iter().filter(is_wanted);
        Plan {
            decorations: decorations.collect(),
            sky: match paper {
                Paper::Picture(scenery) => Some(scenery),
                _ => None,
            },
            wanted: wanted.map(|(_, bird)| *bird).collect(),
            names: Vec::new(),
            hands,
            birds: birds.iter().map(|(_, bird)| *bird).collect(),
            places: 0,
            design,
            style,
            choices,
            is_from_photo: kind.is_from_photo() && recipe.is_of_photo(),
            size,
            paper,
            finish,
            print,
            title: recipe.title(kind),
            look: match recipe.looks(kind) {
                Looks::At(point) => Some(point),
                _ => None,
            },
            // Dots and lines hide the pixels.
            is_exact: recipe.print_of(kind).is_some()
                || recipe.format.is_some_and(Format::is_exact),
        }
    }
}

impl Plan {
    /// Whether a piece of a photo is repeated as wallpaper, and not as a flower.
    pub fn is_wallpaper(&self) -> bool {
        self.design == Design::Pattern(Pattern::Tiles)
    }

    /// The piece of a photo that is repeated, if it is known.
    pub fn piece(&self) -> Option<Kaleidoscope> {
        let choices = &self.choices;
        Some(choices.piece?.repeated(self.is_wallpaper(), choices))
    }

    /// The bird in the middle, or those that are special in another way, if a person has chosen them.
    pub fn stars(&self) -> Vec<u32> {
        let stars = match &self.design {
            Design::Layout(layout) => layout
                .clone()
                .star()
                .map(|star| *star)
                .into_iter()
                .collect(),
            Design::Pattern(_) => self.choices.stars.clone(),
        };
        let birds = stars.iter().filter_map(|star| self.birds.get(*star));
        birds.copied().collect()
    }

    /// Until the picture behind the birds is there, they are on its mean color. Nobody knows that of a photo yet.
    pub fn without_picture(&mut self) {
        (self.paper, self.choices.ground) = match self.paper {
            Paper::Picture(scenery) => {
                let color = scenery.origin().color;
                (Paper::Color(color), Ground::Plain(color))
            }
            Paper::Photo(_) => (Paper::Auto, Ground::Suiting),
            _ => return,
        };
    }

    /// Whether both are the same collage, apart from birds that are not in both, and from the background and the title.
    pub fn is_like(&self, other: &Self) -> bool {
        let key = |plan: &Self| {
            let mut style = plan.style.clone();
            let star = style
                .layout
                .star()
                .map(|star| plan.birds.get(std::mem::take(star)).copied());
            let is_pattern = matches!(plan.design, Design::Pattern(_));
            (
                style,
                star,
                plan.size,
                is_pattern.then(|| plan.own()),
                plan.print.is_some(),
            )
        };
        key(self) == key(other)
    }

    /// What a person, and not a bird that has come, can change about a pattern.
    fn own(&self) -> (Design, Choices, Vec<u32>) {
        let choices = Choices {
            stars: Vec::new(),
            ..self.choices.clone()
        };
        (self.design.clone(), choices, self.stars())
    }

    /// Whether a person has chosen something else since they chose this pattern. More birds for the same one don't count.
    pub fn is_replaced_by(&self, newer: &Self) -> bool {
        matches!(self.design, Design::Pattern(_)) && self.own() != newer.own()
    }

    /// Until a font is there, the title or the word is in the usual one.
    pub fn without_font(&mut self, font: Typeface) {
        if self.title.font == font {
            self.title.font = Typeface::default();
        }
        let word = Typeface::WIDE.iter().position(|wide| *wide == font);
        let dials = &mut self.style.dials;
        if word.is_some() && dials.own(Dial::Letters) == word.map(|word| word as f32) {
            dials.set(Dial::Letters, None);
        }
    }

    /// The options of the title.
    fn title_options(&self) -> Vec<String> {
        let (title, usual) = (&self.title, Title::default());
        if title.text.is_empty() {
            return Vec::new();
        }
        let color = title.color.map(|[r, g, b]| format!("{r},{g},{b}"));
        let options = [
            Some(format!("--title {}", quoted(&title.text))),
            (title.font != usual.font).then(|| format!("--font {}", title.font.name())),
            (title.size != usual.size).then(|| format!("--title-size {:.0}", 100.0 * title.size)),
            color.map(|color| format!("--title-color {color}")),
            (title.spot != usual.spot).then(|| format!("--title-place {}", title.spot.name())),
            (title.edge != usual.edge).then(|| format!("--title-edge {}", title.edge.name())),
        ];
        options.into_iter().flatten().collect()
    }

    /// The same picture as a command for the terminal, without what only the GUI can do. `main` are the photos
    /// of the [special birds](Self::stars).
    /// `behind` is the path of the photo behind the birds, if there is one.
    pub fn command(&self, photos: &[String], main: &[String], behind: &str) -> String {
        let usual = Style::of(self.style.layout.clone());
        let mut command = String::from("beaker collage");
        let mut add = |text: String| {
            command.push(' ');
            command.push_str(&text);
        };
        add(format!("--size {}x{}", self.size[0], self.size[1]));
        let percent = |part: f32| (100.0 * part).round();
        let color = |[r, g, b]: [u8; 3]| format!("{r},{g},{b}");
        let mut seed = self.style.seed;
        match &self.design {
            Design::Layout(layout) => {
                match layout {
                    Layout::Shape(Shape::Heart) => add("--layout heart".into()),
                    Layout::Shape(Shape::Bird(_)) => add("--layout silhouette".into()),
                    Layout::Shape(Shape::Text(text)) => {
                        add(format!("--layout text --text {}", quoted(text)));
                    }
                    _ => add(format!("--layout {}", layout.name())),
                }
                if let Some(look) = self.look {
                    add(format!("--gaze {:.2},{:.2}", look.x, look.y));
                } else if self.style.gaze != usual.gaze {
                    let gaze = match self.style.gaze {
                        Gaze::In => "in",
                        Gaze::Out => "out",
                        Gaze::Left => "left",
                        Gaze::Right => "right",
                        Gaze::Around => "around",
                        Gaze::AsPhotographed => "as-photographed",
                        Gaze::OneWay | Gaze::At(_) => "one-way",
                    };
                    add(format!("--gaze {gaze}"));
                }
                if self.style.max_turn != usual.max_turn {
                    add(format!("--max-turn {:.0}", self.style.max_turn));
                }
                if self.style.spacing != usual.spacing {
                    add(format!("--spacing {:.0}", percent(self.style.spacing)));
                }
                if !self.style.has_names {
                    add("--no-names".into());
                }
                if self.style.dials != usual.dials {
                    add(format!("--adjust {}", self.style.dials));
                }
                self.title_options().into_iter().for_each(&mut add);
                if self.print.is_none() {
                    let finish = Finish::of(layout, self.paper.is_picture());
                    if self.finish.border != finish.border {
                        add(format!("--border {:.1}", 100.0 * self.finish.border));
                    }
                    if self.finish.shadow != finish.shadow {
                        add(format!("--shadow {:.0}", percent(self.finish.shadow)));
                    }
                }
                if let Some(paper) = self.finish.paper {
                    add(format!("--paper {}", color(paper)));
                }
            }
            Design::Pattern(pattern) => {
                add(format!("--layout {}", pattern.name()));
                seed = self.choices.seed;
                if let Some(copies) = self.choices.copies {
                    add(format!("--copies {copies}"));
                }
                let piece = self.piece();
                let mut dials = self.choices.dials.clone();
                if piece.is_some() {
                    // It is a part of the piece.
                    dials.set(Dial::Symmetry, None);
                }
                if dials != Dials::default() {
                    add(format!("--adjust {dials}"));
                }
                if let Some(piece) = &piece {
                    let Kaleidoscope { at, side, .. } = piece;
                    let angle = piece.angle.rem_euclid(360.0);
                    let way = match piece.way {
                        Way::Flower(_) | Way::P6m => String::new(),
                        way => format!(",{}", way.name()),
                    };
                    add(format!(
                        "--piece {:.4},{:.4},{side:.4},{angle:.1}{way}",
                        at.x, at.y
                    ));
                    // It is only for finding a piece, and for the print.
                    if self.print.is_none() {
                        seed = 0;
                    }
                }
                if let Some(spacing) = self.choices.spacing {
                    add(format!("--spacing {:.0}", percent(spacing)));
                }
                if let Some(turn) = self.choices.max_turn {
                    add(format!("--max-turn {turn:.0}"));
                }
                if self.choices.border > 0.0 {
                    add(format!("--border {:.1}", 100.0 * self.choices.border));
                }
                if self.choices.shadow > 0.0 {
                    add(format!("--shadow {:.0}", percent(self.choices.shadow)));
                }
            }
        }
        // From a single photo, it is the only one anyway.
        for main in main.iter().filter(|_| photos.len() > 1) {
            add(format!("--main {}", quoted(main)));
        }
        if !self.style.may_mirror {
            add("--no-mirror".into());
        }
        match self.paper {
            Paper::Auto => {
                // Beaker chose it when the first birds came, and would choose another one for all of them.
                let is_layout = matches!(self.design, Design::Layout(_)) && self.print.is_none();
                if let Some(ground) = self.finish.ground.filter(|_| is_layout) {
                    add(format!("--background {}", color(ground)));
                }
            }
            Paper::Transparent => add("--background transparent".into()),
            Paper::Color(ground) => add(format!("--background {}", color(ground))),
            Paper::Picture(scenery) => add(format!("--background {}", scenery.name())),
            Paper::Photo(_) => add(format!("--background {}", quoted(behind))),
        }
        if !self.decorations.is_empty() {
            let names = self.decorations.iter().map(|(one, _)| one.what.name());
            add(format!("--decorations {}", Vec::from_iter(names).join(",")));
        }
        if let Some(print) = &self.print {
            add(format!("--print {}", print.technique.name()));
            if let Inks::Count(inks) = print.inks {
                if print.technique != Technique::Cyanotype {
                    add(format!("--inks {inks}"));
                }
            }
        }
        if seed != 0 {
            add(format!("--seed {seed}"));
        }
        for photo in photos {
            add(quoted(photo));
        }
        command
    }
}

fn quoted(text: &str) -> String {
    let is_plain = |c: char| c.is_ascii_alphanumeric() || "/._-+,:@%".contains(c);
    if !text.is_empty() && text.chars().all(is_plain) {
        text.into()
    } else {
        format!("'{}'", text.replace('\'', r"'\''"))
    }
}

/// How closely a picture shows a photo from which a piece is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Closeness {
    /// All of it, with few pixels.
    Whole,
    /// The bird and what is around it, as large as the picture on which a person drags the piece.
    Near,
    /// What the finished picture shows, with all the pixels that it needs.
    Sharp,
}

/// A part of a photo, in sRGB. The area is in widths of the photo.
#[derive(Debug, Clone)]
pub struct Detail {
    pub pixels: RgbImage,
    pub area: Rect,
}

impl Detail {
    pub fn of(photo: &Photo, area: Rect, density: f32) -> Self {
        let (pixels, area) = part_of(photo, area, density);
        Self { pixels, area }
    }

    /// Pixels per width of the photo.
    pub fn density(&self) -> f32 {
        self.pixels.width() as f32 / self.area.size().x
    }
}

/// Plain papers that suit everything.
pub const PAPERS: [(&str, [u8; 3]); 3] = [
    ("White", [255; 3]),
    ("Paper", ground::PAPER),
    ("Black", [0x22; 3]),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::collages::knobs;
    use beaker_cli::cli::{Cli, Command};
    use clap::Parser;

    /// Birds in the seats that were meant for them.
    fn seats(birds: std::ops::Range<u32>) -> Vec<(u32, u32)> {
        birds.map(|bird| (bird, bird)).collect()
    }

    #[test]
    fn changing_what_a_bird_does_keeps_the_same_picture() {
        let mut choice = Choice::default();
        let picture = |choice: &Choice| choice.plan(Kind::Circle, &seats(0..3), [900, 600]);
        let before = picture(&choice);
        choice.hands.entry(1).or_default().way = Some(beaker_animation::Way::Leave);
        assert_eq!(picture(&choice), before);
        choice.hand(1).grown = 1.5;
        let larger = picture(&choice);
        assert_ne!(larger, before);
        choice.hands.get_mut(&1).unwrap().way = None;
        assert_eq!(picture(&choice), larger);
    }

    #[test]
    fn every_design_has_the_chosen_pace_if_it_can() {
        let chosen = Pace::ALL.map(Some).into_iter().chain([None]);
        for (pace, kind) in chosen.flat_map(|pace| Kind::ALL.map(|kind| (pace, kind))) {
            let mut recipe = Recipe::default();
            recipe.motion.pace = pace;
            let now = recipe.pace(kind);
            let is_followed = pace.is_none_or(|pace| pace == now) || !kind.can_move();
            assert!(is_followed, "{kind:?} is {now:?} and not {pace:?}");
            assert!(kind.can_move() || now == Pace::Still);
        }
        let moving = &Pace::ALL[1..];
        for k in [0, 1] {
            assert!(moving.iter().map(|pace| pace.times()[k]).is_sorted());
        }
    }

    #[test]
    fn a_bird_that_takes_a_seat_gets_what_belongs_to_it() {
        let hand = Hand {
            grown: 2.0,
            ..Hand::default()
        };
        let mut choice = Choice {
            seats: Some(vec![1, 2, 3]),
            hands: [(2, hand)].into(),
            stars: vec![3, 2],
            out: vec![7],
            ..Choice::default()
        };
        choice.replace(2, 7);
        assert_eq!(choice.seats, Some(vec![1, 7, 3]));
        let plan = choice.plan(Kind::Page, &[(1, 1), (7, 5), (3, 3)], [300, 200]);
        // Until its picture is there, another bird is in its seat.
        assert_eq!((plan.birds, plan.hands), (vec![1, 5, 3], vec![(5, hand)]));
        assert_eq!((plan.wanted, plan.choices.stars), (vec![5], vec![2]));
        assert_eq!(choice.stars, [3, 7]);
        assert!(choice.out.is_empty() && choice.hands.contains_key(&7));
    }

    #[test]
    fn every_design_has_a_name_and_a_command_that_works() {
        let size = [3000, 2000];
        for kind in Kind::ALL {
            let mut choice = Choice::default();
            choice.recipe.kind = Some(kind);
            choice.recipe.word = "It's 2026".into();
            choice.recipe.paper = Paper::Color([1, 2, 3]);
            let piece = Kaleidoscope {
                way: Way::P4m,
                at: Point::new(0.25, 0.5),
                side: 0.125,
                angle: -90.0,
                scale: 1.0,
            };
            if kind.is_from_photo() {
                choice.pieces.insert(kind, (3, piece));
            }
            for (part, print) in [(0.0, None), (0.7, None), (1.0, Some(Technique::Lines))] {
                let own = kind.dials().iter().map(|dial| Knob::Own(*dial));
                let all = knobs().filter(|knob| choice.recipe.turns(*knob, kind));
                for knob in Vec::from_iter(all.chain(own)) {
                    let [least, most, _] = knob.range(kind);
                    let value = least + part * (most - least);
                    choice.recipe.turn(knob, kind, Some(value));
                }
                choice.recipe.print = print;
                choice.recipe.inks = print.map(|_| 2);
                if part > 0.0 {
                    choice.recipe.title = " It's May ".into();
                    choice.recipe.lettering = Lettering {
                        font: Typeface::Script,
                        size: 1.5,
                        color: Some([4, 5, 6]),
                        spot: Spot::BottomLeft,
                        edge: Edge::Shadow,
                        is_capital: print.is_some(),
                    };
                }
                choice.recipe.tune(kind).looks = Some(Looks::Outward);
                let plan = choice.plan(kind, &seats(0..7), size);
                let print = choice.recipe.print_of(kind);
                let command = plan.command(&["a bird.jpg".into()], &[], "");
                let words = shell_words(&command);
                let cli = Cli::try_parse_from(words).unwrap_or_else(|e| panic!("{command}: {e}"));
                let Command::Collage(args) = cli.command else {
                    panic!("{command}");
                };
                assert_eq!(args.size, size);
                assert_eq!(args.print, print);
                let has_title = part > 0.0 && kind.pattern().is_none();
                let title = args.title.title();
                assert_eq!(title, has_title.then_some(plan.title), "{command}");
                let text = title.map(|title| title.text);
                let other = if choice.recipe.lettering.is_capital {
                    "IT'S MAY"
                } else {
                    "It's May"
                };
                assert!(text.is_none_or(|text| text == other), "{command}");
                let is_it = |own: Kaleidoscope| own.at == piece.at && own.angle == 270.0;
                assert_eq!(args.piece.is_some_and(is_it), kind.is_from_photo());
                if kind == Kind::Kaleidoscope {
                    let ways = [(0.0, Way::P4m), (0.7, Way::P4), (1.0, Way::Pmm)];
                    assert!(ways.contains(&(part, args.piece.unwrap().way)), "{command}");
                } else {
                    let dials = Dials::from_iter(args.adjust.iter().copied());
                    assert_eq!(dials, choice.recipe.tuning(kind).dials);
                    assert_eq!(dials.all().len(), kind.dials().len());
                }
                match args.text {
                    Some(text) => assert_eq!((text.as_str(), kind), ("It's 2026", Kind::Word)),
                    None => assert_eq!(args.design(), Some(&plan.design)),
                }
            }
        }
    }

    #[test]
    fn the_command_says_which_bird_is_special() {
        let mut choice = Choice::default();
        let photos = ["a.jpg", "b c.jpg"].map(String::from);
        for kind in Kind::ALL {
            choice.stars = Vec::new();
            let plan = choice.plan(kind, &seats(0..7), [300, 200]);
            assert!(plan.stars().is_empty());
            choice.stars = vec![4, 1, 6, 0, 5];
            let plan = choice.plan(kind, &seats(0..7), [300, 200]);
            let count = match kind {
                Kind::Ribbons => 5,
                Kind::Puzzle => 4,
                Kind::Rosette => 3,
                kind => usize::from(kind.star().is_some()),
            };
            assert_eq!(plan.stars(), choice.stars[..count], "{kind:?}");
            let main = vec![photos[1].clone(); count];
            let command = plan.command(&photos, &main, "");
            assert_eq!(command.matches(" --main 'b c.jpg'").count(), count);
        }
    }

    #[test]
    fn a_flower_is_cut_from_the_photo_or_from_the_bird_on_a_color() {
        let mut recipe = Recipe::default();
        let mut take = |paper, kind| {
            recipe.take_paper(paper, kind);
            let choice = Choice {
                recipe: recipe.clone(),
                ..Choice::default()
            };
            let plan = choice.plan(Kind::Flower, &seats(0..1), [300, 200]);
            (plan.is_from_photo, recipe.paper)
        };
        let (auto, color) = (Paper::Auto, Paper::Color([1, 2, 3]));
        // Other designs don't change it, unless they get a color.
        assert_eq!(take(Some(auto), Kind::Ribbons), (true, auto));
        assert_eq!(take(Some(color), Kind::Ribbons), (false, color));
        assert_eq!(take(Some(auto), Kind::Ribbons), (true, auto));
        for paper in [auto, color] {
            assert_eq!(take(Some(paper), Kind::Flower), (false, paper));
            assert_eq!(take(Some(auto), Kind::Ribbons), (false, auto));
            assert_eq!(take(None, Kind::Flower), (true, auto));
        }
    }

    #[test]
    fn a_picture_is_behind_the_birds_unless_the_design_fills_the_canvas() {
        let (sea, size) = (Paper::Picture(Scenery::Sea), [3000, 2000]);
        let mut choice = Choice::default();
        choice.recipe.paper = sea;
        for kind in Kind::ALL {
            for print in [None, Some(Technique::Inks)] {
                choice.recipe.print = print;
                let mut plan = choice.plan(kind, &seats(0..7), size);
                let is_full = matches!(
                    kind,
                    Kind::Flower | Kind::Kaleidoscope | Kind::Counterchange
                );
                let has_picture = choice.recipe.print_of(kind).is_none() && !is_full;
                assert_eq!(plan.paper == sea, has_picture, "{kind:?} {print:?}");
                let command = plan.command(&["a.jpg".into()], &[], "");
                assert_eq!(command.contains("--background sea"), has_picture);
                // The command has the same defaults.
                assert!(!command.contains("--border"), "{command}");
                assert!(Cli::try_parse_from(shell_words(&command)).is_ok());
                let border = choice.recipe.value(Knob::Border, kind, size).0;
                if kind.pattern().is_none() && has_picture {
                    assert_eq!(border, 100.0 * plan.finish.border);
                    assert_eq!(border > 0.0, kind != Kind::Branch);
                    assert!(border < 100.0 * Finish::default().border);
                }
                plan.without_picture();
                assert_ne!(plan.paper, sea);
            }
        }
    }

    #[test]
    fn a_single_bird_is_a_pattern_or_plain() {
        assert_eq!(Choice::default().kind(1), Kind::Rosette);
        assert_eq!(
            [1, 2].map(|count| Kind::Guide.title(count)),
            ["One bird", "Field guide"]
        );
    }

    #[test]
    fn designs_of_few_birds_come_after_those_of_all() {
        let of_few = Kind::ALL.map(Kind::is_of_one);
        assert!(of_few.is_sorted(), "{of_few:?}");
        // Previews know a design by its number.
        assert!(Kind::ALL
            .iter()
            .enumerate()
            .all(|(k, kind)| *kind as usize == k));
        for kind in Kind::ALL {
            let has_button = kind.star().is_some() || kind == Kind::Branch;
            assert_eq!(has_button, kind.which().is_some(), "{kind:?}");
        }
    }

    #[test]
    fn a_pattern_of_one_bird_uses_the_chosen_one() {
        let choice = Choice {
            stars: vec![3],
            ..Choice::default()
        };
        for kind in Kind::ALL {
            let birds = choice.plan(kind, &seats(1..5), [300, 200]).birds;
            let is_alone = birds == [3];
            assert_eq!(is_alone, kind.is_of_one(), "{kind:?}: {birds:?}");
        }
    }

    #[test]
    fn another_choice_replaces_a_pattern_but_more_birds_do_not() {
        let plan = |kind, star, seed, count| {
            let mut choice = Choice {
                stars: Vec::from_iter(star),
                ..Choice::default()
            };
            choice.recipe.tune(kind).seed = seed;
            choice.plan(kind, &seats(0..count), [300, 200])
        };
        let puzzle = plan(Kind::Puzzle, None, 0, 3);
        assert!(!puzzle.is_replaced_by(&plan(Kind::Puzzle, None, 0, 4)));
        for other in [
            plan(Kind::Puzzle, Some(1), 0, 3),
            plan(Kind::Puzzle, None, 1, 3),
            plan(Kind::Page, None, 0, 3),
        ] {
            assert!(puzzle.is_replaced_by(&other));
        }
        let chosen = |star| plan(Kind::Counterchange, Some(star), 0, 3);
        assert!(chosen(1).is_replaced_by(&chosen(2)));
        let page = plan(Kind::Page, None, 0, 3);
        assert!(!page.is_replaced_by(&puzzle));
    }

    /// As a shell takes a command apart.
    fn shell_words(command: &str) -> Vec<String> {
        let (mut words, mut is_quoted, mut is_escaped) = (vec![String::new()], false, false);
        for c in command.chars() {
            let word = words.last_mut().unwrap();
            match c {
                _ if std::mem::take(&mut is_escaped) => word.push(c),
                '\'' => is_quoted = !is_quoted,
                '\\' if !is_quoted => is_escaped = true,
                ' ' if !is_quoted => words.push(String::new()),
                _ => word.push(c),
            }
        }
        words
    }

    #[test]
    fn knobs_go_where_they_are_turned_and_back() {
        for kind in Kind::ALL {
            let mut recipe = Recipe {
                print: Some(Technique::Inks),
                ..Recipe::default()
            };
            for knob in knobs() {
                // The piece of a photo is not in the recipe.
                let is_of_photo = matches!(knob, Knob::Piece | Knob::Angle);
                if is_of_photo || !recipe.turns(knob, kind) {
                    continue;
                }
                let [least, most, _] = knob.range(kind);
                let value = |recipe: &Recipe| recipe.value(knob, kind, [2400, 3000]);
                let (usual, is_own) = value(&recipe);
                assert!(
                    !is_own && least <= usual && usual <= most,
                    "{kind:?} {knob:?}"
                );
                recipe.turn(knob, kind, Some(most));
                assert!((value(&recipe).0 - most).abs() < 0.01);
                recipe.turn(knob, kind, None);
                assert_eq!(value(&recipe), (usual, false));
            }
        }
    }

    #[test]
    fn a_recipe_survives_being_stored() {
        let mut recipe = Recipe {
            kind: Some(Kind::Heart),
            ..Recipe::default()
        };
        recipe.tune(Kind::Heart).looks = Some(Looks::At(Point::new(0.2, 0.3)));
        let text = serde_json::to_string(&recipe).unwrap();
        assert_eq!(serde_json::from_str::<Recipe>(&text).unwrap(), recipe);
        assert_eq!(
            serde_json::from_str::<Recipe>("{}").unwrap(),
            Recipe::default()
        );
    }

    #[test]
    fn letters_without_a_font_are_known() {
        let recipe = Recipe {
            title: "Möwe 鳥鳥".into(),
            word: "птица 🐦".into(),
            ..Recipe::default()
        };
        assert_eq!(recipe.unknown_letters(Kind::Wrapping), "鳥");
        assert_eq!(recipe.unknown_letters(Kind::Word), "鳥🐦");
        assert_eq!(recipe.letters().trim(), "птица");
    }

    #[test]
    fn a_long_text_is_cut_off() {
        let recipe = Recipe {
            word: "a bird in the hand ".repeat(20),
            ..Recipe::default()
        };
        assert_eq!(recipe.letters().chars().count(), 40);
    }

    #[test]
    fn a_knob_shows_what_is_drawn_before_it_is_turned() {
        let recipe = Recipe::default();
        let copies = |kind| recipe.value(Knob::Copies, kind, [2400, 3000]).0;
        assert_eq!(copies(Kind::Puzzle), fit::Look::default().count as f32);
        let puzzle = |knob| recipe.value(knob, Kind::Puzzle, [2400, 3000]).0;
        assert_eq!([Knob::Space, Knob::Turn].map(puzzle), [12.0, 12.0]);
        assert_eq!(copies(Kind::Ribbons), 13.0);
        let value = |knob, kind| recipe.value(knob, kind, [2400, 3000]).0;
        assert_eq!(value(Knob::Space, Kind::Ribbons).round(), -28.0);
        assert_eq!(value(Knob::Turn, Kind::Counterchange), 180.0);
        // With the same values, each design looks as it did.
        let birds = beaker::collage::made_up::birds(4);
        let list = [(0, 0), (1, 1), (2, 2), (3, 3)];
        for (kind, knobs) in [
            (Kind::Ribbons, [Knob::Space, Knob::Copies]),
            (Kind::Counterchange, [Knob::Turn, Knob::Copies]),
            (Kind::Puzzle, [Knob::Turn, Knob::Space]),
        ] {
            let size = [240, 300];
            let draw = |choice: &Choice| {
                let choices = choice.plan(kind, &list, size).choices;
                let pattern = kind.pattern().unwrap();
                pattern.picture(&birds, size, &choices, &|_| true).unwrap()
            };
            let (usual, mut same) = (Choice::default(), Choice::default());
            for knob in knobs {
                let value = usual.recipe.value(knob, kind, size).0;
                same.recipe.turn(knob, kind, Some(value));
            }
            assert!(draw(&usual) == draw(&same), "{kind:?}");
        }
    }

    /// The screen has whole pixels, so its shape is not quite that of the file.
    #[test]
    fn ribbons_have_as_many_rows_on_the_screen_as_in_the_file() {
        let birds = beaker::collage::made_up::birds(3);
        let plan = Choice::default().plan(Kind::Ribbons, &[(0, 0), (1, 1), (2, 2)], [2400, 3000]);
        let rows = [[2400, 3000], [390, 487], [390, 488], [195, 243]]
            .map(|size| Borders::of(&birds, &[], size, plan.choices.copies).0.len());
        assert_eq!(rows, [rows[0]; 4]);
    }
}
