//! The fonts that come with beaker: one for names and titles, others that a person can choose, and one with more alphabets.

use std::sync::{LazyLock, OnceLock};

use ab_glyph::{Font, FontRef};
use serde::{Deserialize, Serialize};

use crate::credit::{Credit, Role};
use crate::text::Line;

macro_rules! typefaces {
    ($($(#[$about:meta])* $face:ident $name:literal $family:literal $author:literal $source:literal;)*) => {
        /// A font for titles and for words that are filled with birds. They have the Latin alphabet with its accents.
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Typeface {
            $($(#[$about])* $face),*
        }

        impl Typeface {
            pub const ALL: &[Self] = &[$(Self::$face),*];

            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$face => $name),*
                }
            }

            /// The family that it is made from, its authors and its page.
            pub fn origin(self) -> [&'static str; 3] {
                match self {
                    $(Self::$face => [$family, $author, $source]),*
                }
            }

            /// The font in TrueType. A website has it as a file of its own.
            #[cfg(not(target_arch = "wasm32"))]
            pub fn file(self) -> &'static [u8] {
                match self {
                    $(Self::$face => include_bytes!(concat!("../fonts/", $name, ".ttf"))),*
                }
            }
        }
    };
}

typefaces![
    /// The one for names.
    #[default]
    Book "book" "Alegreya" "Juan Pablo del Peral" "https://github.com/huertatipografica/Alegreya";
    Antique "antique" "IM Fell English" "Igino Marini" "https://iginomarini.com/fell";
    Clean "clean" "Jost" "Owen Earl" "https://github.com/indestructible-type/Jost";
    Tall "tall" "Oswald" "the Oswald Project Authors" "https://github.com/googlefonts/OswaldFont";
    Poster "poster" "Abril Fatface" "TypeTogether" "https://fonts.google.com/specimen/Abril+Fatface";
    Slab "slab" "Alfa Slab One" "JM Solé" "https://fonts.google.com/specimen/Alfa+Slab+One";
    /// The one for words that are filled with birds.
    Sign "sign" "National Park" "the National Park Project Authors" "https://github.com/benhoepner/National-Park";
    Deco "deco" "Limelight" "Sorkin Type" "https://fonts.google.com/specimen/Limelight";
    Hand "hand" "Caveat" "the Caveat Project Authors" "https://github.com/googlefonts/caveat";
    Script "script" "Pacifico" "the Pacifico Project Authors" "https://github.com/googlefonts/Pacifico";
    Typewriter "typewriter" "Special Elite" "Astigmatic" "https://fonts.google.com/specimen/Special+Elite";
    Playful "playful" "Grandstander" "the Grandstander Project Authors" "https://github.com/Etcetera-Type-Co/Grandstander";
];

pub const NOTO_SANS: &[u8] = include_bytes!("../fonts/NotoSans-Regular.ttf");

/// It has more alphabets than the others.
pub(crate) static OTHER: LazyLock<FontRef> = LazyLock::new(|| parsed(NOTO_SANS));

static FONTS: [OnceLock<FontRef>; Typeface::ALL.len()] =
    [const { OnceLock::new() }; Typeface::ALL.len()];

fn parsed(file: &'static [u8]) -> FontRef<'static> {
    FontRef::try_from_slice(file).expect("a font of beaker is valid")
}

impl Typeface {
    /// Those with letters that are wide enough for birds. The first one is the usual one.
    pub const WIDE: [Self; 5] = [
        Self::Sign,
        Self::Poster,
        Self::Playful,
        Self::Tall,
        Self::Script,
    ];

    pub fn license(self) -> &'static str {
        match self {
            Self::Typewriter => "Apache License 2.0",
            _ => "SIL Open Font License",
        }
    }

    pub fn credit(self) -> Credit {
        let [family, author, source] = self.origin();
        Credit {
            title: Some(family.into()),
            author: Some(author.into()),
            license: Some(self.license().into()),
            source: Some(source.into()),
            ..Credit::of(Role::Font, self.name())
        }
    }

    /// Gives a website the file of a font, which it has downloaded.
    #[cfg(target_arch = "wasm32")]
    pub fn install(self, file: Vec<u8>) {
        FONTS[self as usize].get_or_init(|| parsed(file.leak()));
    }

    fn bundled(self) -> Option<&'static [u8]> {
        #[cfg(not(target_arch = "wasm32"))]
        return Some(self.file());
        #[cfg(target_arch = "wasm32")]
        match self {
            Self::Book => Some(include_bytes!("../fonts/book.ttf")),
            Self::Sign => Some(include_bytes!("../fonts/sign.ttf")),
            _ => None,
        }
    }

    /// The usual font until a website has installed this one.
    pub(crate) fn font(self) -> &'static FontRef<'static> {
        let font = &FONTS[self as usize];
        match self.bundled() {
            Some(file) => font.get_or_init(|| parsed(file)),
            None => font.get().unwrap_or_else(|| Self::Book.font()),
        }
    }

    /// By how much its letters have to be larger to look as large as those of the usual font.
    pub(crate) fn fit(self) -> f32 {
        let height = |face: Self| {
            let top = |letter: &str| -Line::new(letter, face).bounds().top;
            top("H") + top("x")
        };
        match self {
            Self::Book => 1.0,
            _ => height(Self::Book) / height(self),
        }
    }

    /// Whether it has all letters of a text. Otherwise, the text is written in Noto Sans.
    pub fn has_all(self, text: &str) -> bool {
        has_all(self.font(), text)
    }
}

pub(crate) fn has_all(font: &FontRef, text: &str) -> bool {
    let is_there = |letter: char| letter.is_whitespace() || font.glyph_id(letter).0 != 0;
    text.chars().all(is_there)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_typeface_can_write_the_names_of_birds() {
        for face in Typeface::ALL {
            let text = "ʻŌʻō & Rüppell’s Vulture, Pará Foliage-gleaner “1/2” (Ñ ç ã ö ē ī ū)?";
            assert!(face.has_all(text), "{face:?}");
            assert!(!face.has_all("Большая синица"), "{face:?}");
            assert!(face.file().len() < 150_000, "{face:?}");
            assert!(face.origin()[2].starts_with("https://"));
            let json = serde_json::to_string(face).unwrap();
            assert_eq!(json, format!("{:?}", face.name()));
        }
    }
}
