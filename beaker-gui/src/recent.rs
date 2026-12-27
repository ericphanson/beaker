//! What was opened last.

use std::path::{Path, PathBuf};
use std::{fs, io};

use serde::{Deserialize, Serialize};

const MOST: usize = 10;

/// The last first.
#[derive(Default, Serialize, Deserialize)]
pub struct Recent {
    items: Vec<Vec<PathBuf>>,
    #[serde(skip)]
    file: Option<PathBuf>,
}

impl Recent {
    /// An empty list if there is no file, or if it cannot be understood.
    pub fn load(file: Option<PathBuf>) -> Self {
        let text = file.as_ref().and_then(|file| fs::read_to_string(file).ok());
        let text = text.unwrap_or_default();
        let known: Self = serde_json::from_str(&text).unwrap_or_default();
        Self { file, ..known }
    }

    pub fn items(&self) -> &[Vec<PathBuf>] {
        &self.items
    }

    /// Puts what was opened together at the top of the list.
    pub fn add(&mut self, paths: Vec<PathBuf>) -> io::Result<()> {
        self.items.retain(|known| *known != paths);
        self.items.insert(0, paths);
        self.items.truncate(MOST);
        let Some(file) = &self.file else {
            return Ok(());
        };
        fs::create_dir_all(file.parent().unwrap_or(Path::new("")))?;
        fs::write(file, serde_json::to_string_pretty(self)?)
    }
}

/// `/photos/a.jpg and 3 more`
pub fn title(paths: &[PathBuf]) -> String {
    let first = paths.first().map(|path| path.display().to_string());
    let first = first.unwrap_or_default();
    match paths.len() {
        0 | 1 => first,
        n => format!("{first} and {} more", n - 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_ten_are_known_the_next_time() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("beaker/recent.json");
        let mut recent = Recent::load(Some(file.clone()));
        for name in 0..12 {
            recent.add(vec![format!("/{name}").into()]).unwrap();
        }
        recent.add(vec!["/5".into()]).unwrap();
        let recent = Recent::load(Some(file.clone()));
        let titles: Vec<String> = recent.items().iter().map(|item| title(item)).collect();
        assert_eq!(titles[..3], ["/5", "/11", "/10"]);
        assert_eq!(titles.len(), MOST);
        fs::write(&file, r#"{"items": [{"path": "/old"}]}"#).unwrap();
        assert!(Recent::load(Some(file)).items().is_empty());
    }

    #[test]
    fn many_photos_have_a_short_title() {
        assert_eq!(title(&["a".into(), "b".into(), "c".into()]), "a and 2 more");
    }
}
