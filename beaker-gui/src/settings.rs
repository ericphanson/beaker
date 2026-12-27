//! What the owner has set. It is kept in a file in the user's configuration folder.

use std::path::PathBuf;
use std::{fs, io};

use serde::{Deserialize, Serialize};

use crate::collection::{KindOrder, PhotoOrder, Rules};
use crate::work::Options;

/// Fields that a file from another version lacks get their defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// How photos are analyzed.
    pub options: Options,
    /// How shots are chosen.
    pub rules: Rules,
    pub kinds: KindOrder,
    pub photos: PhotoOrder,
    /// The size of tiles, from 0 to 1.
    pub tile_size: f32,
    /// Which gray is behind single photos, an index into `style::STAGES`.
    pub stage: usize,
    #[serde(skip)]
    file: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            options: Options::default(),
            rules: Rules::default(),
            kinds: KindOrder::default(),
            photos: PhotoOrder::default(),
            tile_size: 0.44,
            stage: 0,
            file: None,
        }
    }
}

impl Settings {
    /// The defaults if there is no file, or if it cannot be understood.
    pub fn load(file: Option<PathBuf>) -> Self {
        let text = file.as_ref().and_then(|file| fs::read_to_string(file).ok());
        let known: Self = serde_json::from_str(&text.unwrap_or_default()).unwrap_or_default();
        Self { file, ..known }
    }

    pub fn save(&self) -> io::Result<()> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        if let Some(folder) = file.parent() {
            fs::create_dir_all(folder)?;
        }
        fs::write(file, serde_json::to_string_pretty(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_a_restart_and_an_update() {
        let folder = tempfile::tempdir().unwrap();
        let file = Some(folder.path().join("beaker/settings.json"));
        let mut settings = Settings::load(file.clone());
        settings.tile_size = 0.8;
        settings.options.small_birds = true;
        settings.save().unwrap();
        assert_eq!(Settings::load(file.clone()), settings);
        fs::write(file.as_ref().unwrap(), r#"{"tile_size": 0.2, "other": 1}"#).unwrap();
        let settings = Settings::load(file);
        assert_eq!(
            (settings.tile_size, settings.options.small_birds),
            (0.2, false)
        );
    }
}
