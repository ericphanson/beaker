//! What the owner has set. It is kept in a file in the user's configuration folder.

#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::io;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::collection::{KindOrder, PhotoOrder, Rules};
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

    /// How many tiles are beside each other on a phone.
    pub fn columns(self) -> usize {
        2 + self as usize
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

/// What a tile of a photo shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TileOf {
    Photo,
    Bird,
    Head,
}

impl TileOf {
    pub const ALL: [TileOf; 3] = [TileOf::Photo, TileOf::Bird, TileOf::Head];

    pub fn title(self) -> &'static str {
        match self {
            TileOf::Photo => "Photo",
            TileOf::Bird => "Bird",
            TileOf::Head => "Head",
        }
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
    /// Whether somebody has found out that the birds of a collage look at a finger.
    pub knows_collages: bool,
    /// How shots are chosen.
    pub rules: Rules,
    pub kinds: KindOrder,
    pub photos: PhotoOrder,
    pub size: Size,
    /// What tiles of photos show, if the owner chose it.
    pub tiles: Option<TileOf>,
    /// Which gray is behind single photos, an index into `style::STAGES`.
    pub stage: usize,
    /// The models that the owner has agreed to download, as `work::made_by` describes them.
    pub agreed_to: [String; 3],
    #[serde(skip)]
    file: Option<PathBuf>,
}

/// The key of the settings in the storage of a browser.
#[cfg(target_arch = "wasm32")]
const KEY: &str = "beaker settings";

impl Settings {
    /// The defaults if there is no file, or if it cannot be understood.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(file: Option<PathBuf>) -> Self {
        let text = file.as_ref().and_then(|file| fs::read_to_string(file).ok());
        let known: Self = serde_json::from_str(&text.unwrap_or_default()).unwrap_or_default();
        Self { file, ..known }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn load(_: Option<PathBuf>) -> Self {
        let text = crate::web::stored(KEY).unwrap_or_default();
        serde_json::from_str(&text).unwrap_or_default()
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
