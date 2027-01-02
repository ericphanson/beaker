//! All settings of a piece. Each is one entry of a table, which says in which tab it is, for which pieces, and how it is shown. A phone and
//! a computer draw the same table, see `panels.rs`.

use beaker::collage::dial::Dial;
use egui::Ui;

use super::Collages;
use crate::collage::{Kind, Knob, Recipe};
use crate::view::Cx;

/// The tabs in their order. A tab without a setting that changes the piece isn't there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tab {
    /// Only on a phone. A computer has these settings around the picture.
    Design,
    Birds,
    Place,
    Movement,
    Title,
    Paper,
}

impl Tab {
    pub const ALL: [Self; 6] = [
        Self::Design,
        Self::Birds,
        Self::Place,
        Self::Movement,
        Self::Title,
        Self::Paper,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Design => "Design",
            Self::Birds => "Birds",
            Self::Place => "Place",
            Self::Movement => "Movement",
            Self::Title => "Title",
            Self::Paper => "Paper",
        }
    }
}

/// What decides which settings there are.
pub struct Piece<'a> {
    pub kind: Kind,
    pub recipe: &'a Recipe,
    /// Whether the place of a scene has light of its own, and something that moves in the wind.
    pub has_light: bool,
    pub has_wind: bool,
    /// Whether the place is a photo of the person.
    pub is_own_place: bool,
}

impl Piece<'_> {
    /// Whether birds are arranged on a page, and not in a place or a pattern.
    fn is_layout(&self) -> bool {
        self.kind.pattern().is_none() && !self.kind.has_ground()
    }

    fn is(&self, kinds: &[Kind]) -> bool {
        kinds.contains(&self.kind)
    }

    fn has_title(&self) -> bool {
        self.is_layout() && !self.recipe.title.trim().is_empty()
    }

    pub fn turns(&self, knob: Knob) -> bool {
        let has_cause = match knob {
            Knob::Light => self.has_light && !self.is_own_place,
            Knob::Wind => self.has_wind && self.recipe.turns(Knob::Often, self.kind),
            _ => true,
        };
        has_cause && self.recipe.turns(knob, self.kind)
    }
}

/// How a setting is shown.
#[derive(Clone, Copy)]
pub enum Shown {
    /// A knob, a switch or a few words, which are beside each other.
    Knob(Knob),
    /// A row with code of its own. A computer has the name above it, if it has one.
    Row(&'static str, fn(&mut Collages, &mut Ui, &mut Cx)),
    /// The photo on which a piece is dragged. The knobs for that are beside it.
    Picker,
}

pub struct Setting {
    pub tab: Tab,
    pub shown: Shown,
    /// Whether it changes this piece. About a knob, the recipe knows that.
    has_effect: fn(&Piece) -> bool,
    /// Whether it is behind "More" on a phone.
    pub is_rare: fn(Kind) -> bool,
}

impl Setting {
    pub fn has_effect(&self, piece: &Piece) -> bool {
        match self.shown {
            Shown::Knob(knob) => piece.turns(knob),
            _ => (self.has_effect)(piece),
        }
    }

    /// Only behind "More".
    const fn rare(self) -> Self {
        self.rare_for(|_| true)
    }

    /// Only behind "More" for these designs, which have more important settings.
    const fn rare_for(mut self, is_rare: fn(Kind) -> bool) -> Self {
        self.is_rare = is_rare;
        self
    }
}

const fn row(
    tab: Tab,
    name: &'static str,
    show: fn(&mut Collages, &mut Ui, &mut Cx),
    has_effect: fn(&Piece) -> bool,
) -> Setting {
    Setting {
        tab,
        shown: Shown::Row(name, show),
        has_effect,
        is_rare: |_| false,
    }
}

const fn knob(tab: Tab, knob: Knob) -> Setting {
    Setting {
        tab,
        shown: Shown::Knob(knob),
        has_effect: |_| true,
        is_rare: |_| false,
    }
}

const fn own(tab: Tab, dial: Dial) -> Setting {
    knob(tab, Knob::Own(dial))
}

const PICKER: Setting = Setting {
    tab: Tab::Birds,
    shown: Shown::Picker,
    has_effect: |piece| piece.kind.is_from_photo(),
    is_rare: |_| false,
};

/// In the order in which they are shown.
pub const SETTINGS: &[Setting] = {
    use Kind::{Branch, Kaleidoscope, Ribbons, Scene, Word};
    use Tab::{Birds, Design, Movement, Paper, Place, Title};
    &[
        row(Design, "Movement", Collages::paces, |p| p.kind.can_move()),
        row(Design, "Design", Collages::designs, |_| true),
        //
        PICKER,
        knob(Birds, Knob::Piece),
        knob(Birds, Knob::Angle),
        row(Birds, "Word", Collages::word, |p| p.is(&[Word])),
        row(Birds, "Font", Collages::sorts, |p| p.is(&[Word])),
        row(Birds, "Birds", Collages::people, |_| true)
            .rare_for(|kind| kind == Word || kind.is_from_photo()),
        row(Birds, "Rows", Collages::sorts, |p| p.is(&[Ribbons])).rare(),
        row(Birds, "Symmetry", Collages::sorts, |p| {
            p.is(&[Kaleidoscope])
        })
        .rare(),
        knob(Birds, Knob::Most),
        knob(Birds, Knob::Copies),
        knob(Birds, Knob::Space).rare_for(|kind| kind == Word),
        own(Birds, Dial::Close),
        own(Birds, Dial::Face),
        own(Birds, Dial::Size),
        own(Birds, Dial::Sizes),
        own(Birds, Dial::Times).rare(),
        own(Birds, Dial::Middle).rare(),
        own(Birds, Dial::Hole).rare(),
        own(Birds, Dial::Wires).rare(),
        own(Birds, Dial::Rows).rare(),
        own(Birds, Dial::Depth).rare(),
        own(Birds, Dial::Rings).rare(),
        own(Birds, Dial::Lean).rare(),
        own(Birds, Dial::Facing).rare(),
        own(Birds, Dial::Birds).rare(),
        own(Birds, Dial::Tones).rare(),
        knob(Birds, Knob::Turn).rare_for(|kind| kind.pattern().is_none()),
        row(Birds, "Birds look", Collages::looks, |p| p.is_layout()).rare_for(|kind| kind != Word),
        //
        row(Place, "Color", Collages::colors, |p| !p.kind.has_ground()),
        row(Place, "Background", Collages::backgrounds, |p| {
            p.kind.has_ground() || p.recipe.has_background(p.kind)
        }),
        row(Place, "", Collages::places_button, |p| {
            p.kind.has_ground() && p.is_own_place
        }),
        row(Place, "Plants", Collages::plants_of_piece, |p| {
            p.is(&[Scene, Branch])
        }),
        own(Place, Dial::Zoom).rare(),
        own(Place, Dial::Right).rare(),
        knob(Place, Knob::Light).rare(),
        row(Place, "Decorations", Collages::decoration_row, |p| {
            p.recipe.is_loose(p.kind)
        })
        .rare_for(|kind| kind == Branch),
        //
        knob(Movement, Knob::Often),
        knob(Movement, Knob::Speed),
        knob(Movement, Knob::Much),
        knob(Movement, Knob::Wind),
        row(Movement, "What they do", Collages::moves_of_birds, |p| {
            p.is_layout() && p.turns(Knob::Often)
        }),
        //
        row(Title, "Title", Collages::title, |p| p.is_layout()),
        row(Title, "Names", Collages::names_below, |p| {
            p.is_layout() && p.kind.has_names()
        }),
        row(Title, "Font", Collages::title_fonts, |p| p.has_title()),
        row(Title, "Letters", Collages::title_looks, |p| p.has_title()).rare_for(Kind::has_names),
        //
        row(Paper, "Print", Collages::prints, |p| {
            !p.kind.has_ground() && !p.turns(Knob::Often)
        }),
        row(Paper, "Format", Collages::formats, |_| true),
        row(Paper, "Color of the shape", Collages::sheets, |p| {
            p.kind.has_sheet() && p.recipe.print_of(p.kind).is_none()
        })
        .rare(),
        knob(Paper, Knob::Border).rare(),
        knob(Paper, Knob::Shadow).rare(),
        knob(Paper, Knob::Coarse).rare(),
        knob(Paper, Knob::Inks).rare(),
    ]
};

/// The tabs of a piece.
pub fn tabs(piece: &Piece, is_desk: bool) -> Vec<Tab> {
    let has = |tab: &Tab| {
        let mut all = SETTINGS.iter().filter(|setting| setting.tab == *tab);
        all.any(|setting| setting.has_effect(piece)) && !(is_desk && *tab == Tab::Design)
    };
    Tab::ALL.into_iter().filter(has).collect()
}

/// All knobs, in the order of the table.
#[cfg(test)]
pub fn knobs() -> impl Iterator<Item = Knob> {
    SETTINGS.iter().filter_map(|setting| match setting.shown {
        Shown::Knob(knob) => Some(knob),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use beaker::collage::print::Technique;

    use super::*;
    use crate::collage::animation::Pace;
    use crate::collage::Choice;

    /// Every design, still, in motion and printed, with and without what a place can have.
    fn pieces() -> Vec<(Kind, Recipe, bool)> {
        let mut all = Vec::new();
        for kind in Kind::ALL {
            for pace in [None, Some(Pace::Still), Some(Pace::Lively)] {
                for print in [None, Some(Technique::Inks), Some(Technique::Engraving)] {
                    for has_all in [false, true] {
                        let mut recipe = Recipe {
                            kind: Some(kind),
                            print,
                            ..Recipe::default()
                        };
                        recipe.motion.pace = pace;
                        all.push((kind, recipe, has_all));
                    }
                }
            }
        }
        all
    }

    fn piece((kind, recipe, has_all): &(Kind, Recipe, bool)) -> Piece<'_> {
        Piece {
            kind: *kind,
            recipe,
            has_light: *has_all,
            has_wind: *has_all,
            is_own_place: false,
        }
    }

    #[test]
    fn every_knob_is_in_one_tab_and_changes_the_pieces_that_have_it() {
        let pieces = pieces();
        let mut seen = BTreeSet::new();
        for setting in SETTINGS {
            let Shown::Knob(knob) = setting.shown else {
                continue;
            };
            assert!(seen.insert(knob), "{knob:?} is there twice");
            let has_it = |one: &&(Kind, Recipe, bool)| setting.has_effect(&piece(one));
            let mut all = pieces.iter().filter(has_it).peekable();
            assert!(all.peek().is_some(), "{knob:?} is for no piece");
            for (kind, recipe, _) in all {
                // The piece belongs to one photo, and not to the recipe.
                if matches!(knob, Knob::Piece | Knob::Angle) {
                    continue;
                }
                let made = |value: f32| {
                    let mut choice = Choice {
                        recipe: recipe.clone(),
                        ..Choice::default()
                    };
                    choice.recipe.turn(knob, *kind, Some(value));
                    let seats = [0, 1, 2, 3].map(|bird| (bird, bird));
                    let plan = choice.plan(*kind, &seats, [3000, 2000]);
                    (
                        plan,
                        choice.recipe.motion(*kind),
                        choice.recipe.sizes(*kind),
                    )
                };
                let [least, most, _] = knob.range(*kind);
                let differ = made(least) != made(most);
                assert!(differ, "{knob:?} changes nothing in {kind:?}");
            }
        }
        // The others are chosen from pictures.
        let pictures = Kind::ALL.iter().filter_map(|kind| kind.sorts());
        let pictures = BTreeSet::from_iter(pictures.chain([Dial::Bough, Dial::Second]));
        for dial in Dial::ALL {
            let is_knob = seen.contains(&Knob::Own(dial));
            assert!(is_knob != pictures.contains(&dial), "{dial:?}");
        }
    }

    #[test]
    fn every_tab_has_a_setting_that_a_phone_shows_first() {
        for one in pieces() {
            let piece = piece(&one);
            let all = tabs(&piece, false);
            assert_eq!(all[0], Tab::Design);
            assert_eq!(all[1..], tabs(&piece, true));
            let moves = piece.turns(Knob::Often);
            assert_eq!(all.contains(&Tab::Movement), moves, "{:?}", one.0);
            for tab in all {
                let its = SETTINGS.iter().filter(|setting| setting.tab == tab);
                let mut its = its.filter(|setting| setting.has_effect(&piece));
                let has_first = its.any(|setting| !(setting.is_rare)(one.0));
                assert!(has_first, "{tab:?} of {:?}", one.0);
            }
        }
    }
}
