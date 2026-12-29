//! The photos that the site opens with. They are in the public domain. What beaker finds in them comes with the site, so
//! that nothing has to be downloaded or computed first. `scripts/examples.py` makes them, and a test checks that beaker
//! still finds the same.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use beaker::detector::Bird;
use beaker::geometry::PixelRect;
use beaker::photo::{Found, Source};
use beaker::record::Record;
use serde::Deserialize;

use crate::work::{Known, News, Post};

/// One photo, and where it comes from.
#[derive(Debug, Clone, Deserialize)]
pub struct Example {
    pub file: String,
    pub title: String,
    pub author: String,
    pub license: String,
    pub source: String,
    /// The part of the photo that its cutout shows.
    pub cutout: PixelRect,
}

/// What beaker found in the photos, in the same order.
#[derive(Debug, Default, Deserialize)]
struct Results {
    /// The models and options, as `work::made_by` describes them.
    #[cfg_attr(not(test), allow(dead_code))]
    made_by: Vec<String>,
    records: Vec<Record>,
}

pub fn list() -> &'static [Example] {
    static LIST: OnceLock<Vec<Example>> = OnceLock::new();
    LIST.get_or_init(|| {
        let text = include_str!("../examples/photos.json");
        serde_json::from_str(text).expect("the file is part of beaker")
    })
}

fn results() -> Results {
    let text = include_str!("../examples/results.json");
    serde_json::from_str(text).expect("the file is part of beaker")
}

/// The first bird of each photo that has only one: the name of the file, the place of its cutout, and what beaker found.
pub fn birds() -> Vec<(&'static str, &'static PixelRect, Bird)> {
    let one = |(example, record): (&'static Example, Record)| {
        let [bird] = <[Bird; 1]>::try_from(record.birds?).ok()?;
        Some((example.file.as_str(), &example.cutout, bird))
    };
    list()
        .iter()
        .zip(results().records)
        .filter_map(one)
        .collect()
}

/// The folder on the site, and that of the smaller versions in it.
pub const FOLDER: &str = "examples";
pub const SMALL: &str = "small";
/// The longest sides of the photos and of the smaller versions.
pub const SIDE: u32 = 1400;
pub const SMALL_SIDE: u32 = 640;

/// Opens the photos with everything that is known about them.
pub fn open(post: &Post) {
    let photos = list().iter().map(|example| Source {
        path: PathBuf::from(FOLDER).join(&example.file),
        relative: example.file.clone().into(),
    });
    post.send(News::Found(Arc::new(Found {
        photos: photos.collect(),
        ..Found::default()
    })));
    let records = results().records.into_iter().enumerate();
    post.send(News::Known(Known {
        records: records.collect(),
        ..Known::default()
    }));
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::mpsc::channel;

    use beaker::photo::Found;

    use super::*;
    use crate::kept::{Diary, Kept};
    use crate::work::{self, Options};

    #[test]
    fn every_photo_is_there_and_has_a_source_and_results() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join(FOLDER);
        let results = results();
        assert_eq!(list().len(), results.records.len());
        assert!(list().is_sorted_by_key(|example| &example.file));
        for (example, record) in list().iter().zip(results.records) {
            for (folder, side) in [(folder.clone(), SIDE), (folder.join(SMALL), SMALL_SIDE)] {
                let (width, height) = image::image_dimensions(folder.join(&example.file)).unwrap();
                assert_eq!(width.max(height), side, "{}", example.file);
            }
            assert!(example.source.starts_with("https://"));
            assert_eq!(record.photo, example.file);
            assert!(record.birds.is_some_and(|birds| !birds.is_empty()));
        }
    }

    /// Analyzes the photos. With `BEAKER_WRITE_EXAMPLES=1` it writes the results, and otherwise it compares them.
    #[test]
    #[ignore = "needs the models"]
    fn beaker_still_finds_the_same() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join(FOLDER);
        let paths = list().iter().map(|example| folder.join(&example.file));
        let (sender, news) = channel();
        let post = Post {
            news: sender,
            ctx: egui::Context::default(),
        };
        let options = Options::default();
        let (kept, diary) = (Arc::new(Kept::new(None)), Arc::new(Diary::new(None)));
        let _work = work::open(paths.collect(), options.clone(), true, kept, diary, post);
        let (mut found, mut records) = (Arc::new(Found::default()), Vec::new());
        loop {
            match news.recv().expect("it says when it has ended") {
                News::Found(all) => found = all,
                News::Analyzed(photo, record) => records.push((photo, record.unwrap())),
                News::Nameless(problem) => panic!("{problem}"),
                News::Ended(result) => break result.unwrap(),
                _ => {}
            }
        }
        for (photo, record) in &mut records {
            record.photo = found.photos[*photo].relative.display().to_string();
            record.relative = None;
        }
        records.sort_by(|(_, one), (_, other)| one.photo.cmp(&other.photo));
        let made_by = Vec::from(&work::made_by(&options)[..2]);
        if std::env::var_os("BEAKER_WRITE_EXAMPLES").is_some() {
            let lines = records
                .iter()
                .map(|(_, record)| serde_json::to_string(record));
            let lines = lines.collect::<Result<Vec<_>, _>>().unwrap().join(",\n");
            let made_by = serde_json::to_string(&made_by).unwrap();
            let text = format!("{{\"made_by\": {made_by}, \"records\": [\n{lines}\n]}}\n");
            return std::fs::write(folder.join("results.json"), text).unwrap();
        }
        let known = results();
        let again = "run `just examples`";
        assert_eq!(known.made_by, made_by, "{again}");
        for ((_, new), old) in records.iter().zip(&known.records) {
            let (name, new, old) = (&old.photo, new.birds.as_ref(), old.birds.as_ref());
            let (new, old) = (new.unwrap(), old.unwrap());
            assert_eq!(new.len(), old.len(), "{name}: {again}");
            for (new, old) in new.iter().zip(old) {
                // Processors round differently.
                let overlap = new.body.bbox.iou(&old.body.bbox);
                assert!(overlap > 0.97, "{name}: {overlap}. {again}");
                let first = |bird: &Bird| {
                    let guess = bird.species.as_ref()?.guesses.first()?;
                    Some(guess.scientific.clone())
                };
                assert_eq!(first(new), first(old), "{name}: {again}");
                let blur = |bird: &Bird| bird.sharpness.map(|one| one.sharpness.blur);
                if let Some((new, old)) = blur(new).zip(blur(old)) {
                    assert!((new - old).abs() < 3.0, "{name}: {new}, not {old}. {again}");
                }
            }
        }
    }
}
