//! What the owner has set. It is kept in a file in the user's configuration folder.

#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::io;
use std::path::PathBuf;

use beaker::collage::page::Paper;
use serde::{Deserialize, Serialize};

use crate::collection::{KindOrder, PhotoOrder, Rules};
use crate::save::Plan;
use crate::sheets::rules::with_limit;
use crate::work::Options;

/// The size of tiles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Size {
    Large,
    #[default]
    Medium,
    Small,
}

impl Size {
    pub const ALL: [Size; 3] = [Size::Large, Size::Medium, Size::Small];

    pub fn title(self) -> &'static str {
        match self {
            Size::Large => "Large",
            Size::Medium => "Medium",
            Size::Small => "Small",
        }
    }

    /// Compared with `Medium`.
    pub fn scale(self) -> f32 {
        [1.5, 1.0, 0.72][self as usize]
    }

    /// The size after two fingers have moved apart (1) or together (-1).
    pub fn zoomed(self, by: i32) -> Self {
        let next = self as i32 - by;
        Self::ALL[next.clamp(0, 2) as usize]
    }
}

/// A part of what beaker found, drawn on photos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layer {
    Boxes,
    Outline,
    /// The arrows for where head and body point.
    Facing,
    /// The joints, with lines between them.
    Bones,
}

impl Layer {
    /// In the order of their switches. Their numbers, which are in the file of the settings, are in the order of the enum.
    pub const ALL: [Self; 4] = [Self::Boxes, Self::Outline, Self::Bones, Self::Facing];

    pub fn title(self) -> &'static str {
        match self {
            Layer::Boxes => "Boxes",
            Layer::Outline => "Outline",
            Layer::Facing => "Facing",
            Layer::Bones => "Bones",
        }
    }

    /// Whether it needs a cutout of the bird.
    pub fn is_slow(self) -> bool {
        matches!(self, Layer::Outline | Layer::Bones)
    }
}

/// The layers that are on, with a bit for each one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Layers(u8);

impl Default for Layers {
    /// Without outline and bones. Both need a cutout, which comes from a slow model, so they have to be asked for.
    fn default() -> Self {
        Self(1 << Layer::Boxes as u8 | 1 << Layer::Facing as u8)
    }
}

impl Layers {
    pub fn has(self, layer: Layer) -> bool {
        self.0 & 1 << layer as u8 != 0
    }
}

/// What the page with the credits of a collage looks like.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Credits {
    /// Who took the photos.
    pub name: String,
    pub is_white: bool,
    /// Otherwise, it is the usual one where the person lives.
    pub paper: Option<Paper>,
}

impl Credits {
    pub fn paper(&self) -> Paper {
        let usual = || usual_paper(&sys_locale::get_locale().unwrap_or_default());
        self.paper.unwrap_or_else(usual)
    }
}

/// The paper that most printers have in the country of a locale such as "en-US".
fn usual_paper(locale: &str) -> Paper {
    /// As in Unicode's CLDR.
    const LETTER: [&str; 14] = [
        "BZ", "CA", "CL", "CO", "CR", "GT", "MX", "NI", "PA", "PH", "PR", "SV", "US", "VE",
    ];
    let mut parts = locale.split(['-', '_', '.', '@']).skip(1);
    match parts.any(|part| LETTER.contains(&part)) {
        true => Paper::Letter,
        false => Paper::A4,
    }
}

/// Fields that a file from another version lacks get their defaults.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// How photos are analyzed.
    pub options: Options,
    /// The design of collages.
    pub collage: crate::collage::Recipe,
    pub credits: Credits,
    /// Whether somebody has found out that the birds of a collage can be touched.
    pub knows_collages: bool,
    /// The same for an animation.
    pub knows_animations: bool,
    /// Whether animations play although the device is set to reduce motion, because somebody has started one.
    pub plays: bool,
    /// How shots are chosen.
    pub rules: Rules,
    pub kinds: KindOrder,
    pub photos: PhotoOrder,
    pub size: Size,
    /// How close the tiles of photos are: 0 for the whole photo, 1 for the bird and 2 for its head.
    pub near: Option<f32>,
    /// Whether boxes around birds and heads, and arrows for where they point, are drawn on photos. Until somebody has
    /// chosen, only a single photo on a computer has them.
    pub boxes: Option<bool>,
    /// Whether the best shot of a series is shown beside the one in front. Until somebody has chosen, only a computer
    /// does that.
    pub compares: Option<bool>,
    /// Whether the animation shows how it is made: bones, tags and reasons.
    pub shows_bones: bool,
    /// What is drawn then.
    pub layers: Layers,
    /// Whether the GUI is always light (`false`) or dark, or follows the system.
    pub is_dark: Option<bool>,
    /// Which gray is behind single photos, an index into `style::STAGES`.
    pub stage: usize,
    /// How things were saved last.
    pub plan: Plan,
    /// The models that the owner has agreed to download, as `work::made_by` describes them.
    pub agreed_to: [String; 3],
    /// Whether the owner has stopped or refused their download. Then beaker neither starts it by itself nor asks again.
    pub has_declined: bool,
    #[serde(skip)]
    file: Option<PathBuf>,
}

/// The key of the settings in the storage of a browser.
#[cfg(target_arch = "wasm32")]
const KEY: &str = "beaker settings";

impl Settings {
    /// Switches a layer on or off. Without the last one, nothing is drawn on photos, and it comes back when they are shown
    /// again.
    pub fn switch(&mut self, layer: Layer) {
        let layers = Layers(self.layers.0 ^ 1 << layer as u8);
        if Layer::ALL.into_iter().any(|layer| layers.has(layer)) {
            self.layers = layers;
        } else {
            self.boxes = Some(false);
        }
    }

    /// The defaults if there is no file, or if it cannot be understood.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(file: Option<PathBuf>) -> Self {
        let text = file.as_ref().and_then(|file| fs::read_to_string(file).ok());
        let known: Self = serde_json::from_str(&text.unwrap_or_default()).unwrap_or_default();
        let rules = with_limit(known.rules, known.rules.detail);
        Self {
            file,
            rules,
            ..known
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn load(_: Option<PathBuf>) -> Self {
        let text = crate::web::stored(KEY).unwrap_or_default();
        let known: Self = serde_json::from_str(&text).unwrap_or_default();
        let rules = with_limit(known.rules, known.rules.detail);
        Self { rules, ..known }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn save(&self) -> io::Result<()> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        if let Some(folder) = file.parent() {
            fs::create_dir_all(folder)?;
        }
        fs::write(file, serde_json::to_string_pretty(self)?)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn save(&self) -> io::Result<()> {
        // In a private tab there may be no storage. Then the settings last as long as the page.
        crate::web::store(KEY, &serde_json::to_string(self)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_country_decides_about_the_paper() {
        for letter in ["en-US", "fr-CA", "es_MX.UTF-8", "es-419-CO"] {
            assert_eq!(usual_paper(letter), Paper::Letter, "{letter}");
        }
        for other in ["en-GB", "de", "zh-Hant-TW", "ca-ES", "C.UTF-8", ""] {
            assert_eq!(usual_paper(other), Paper::A4, "{other}");
        }
    }
}
