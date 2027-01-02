//! The photos that the site opens with. They are in the public domain. What beaker finds in them comes with the site, so
//! that nothing has to be downloaded or computed first. `scripts/examples.py` makes them, and a test checks that beaker
//! still finds the same.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use beaker::collage::credit::{Credit, Role};
use beaker::detector::Bird;
use beaker::geometry::PixelRect;
use beaker::photo::{Found, Glance, Source};
use beaker::record::Record;
use image::codecs::webp::WebPDecoder;
use image::DynamicImage;
use serde::Deserialize;

use crate::work::{Known, News, Post, Want};

mod joints;
mod stages;

#[cfg(any(test, target_arch = "wasm32"))]
pub use joints::of as joints;
#[cfg(any(test, target_arch = "wasm32"))]
pub use stages::of as stage;

/// One photo, and where it comes from.
#[derive(Debug, Clone, Deserialize)]
pub struct Example {
    pub file: String,
    pub title: String,
    pub author: String,
    pub license: String,
    pub source: String,
    /// The part of the photo that the cutout of each bird shows.
    pub cutouts: Vec<PixelRect>,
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

/// The example with the name of this file. Somebody's own photo can have the same one.
pub fn at(path: &Path) -> Option<&'static Example> {
    let mut all = list().iter();
    all.find(|example| path.ends_with(&example.file))
}

fn results() -> Results {
    let text = include_str!("../examples/results.json");
    serde_json::from_str(text).expect("the file is part of beaker")
}

/// The first bird of each photo that has only one: the name of the file, the place of its cutout, and what beaker found.
pub fn birds() -> Vec<(&'static str, &'static PixelRect, Bird)> {
    let one = |(example, record): (&'static Example, Record)| {
        let [bird] = <[Bird; 1]>::try_from(record.birds?).ok()?;
        Some((example.file.as_str(), &example.cutouts[0], bird))
    };
    list()
        .iter()
        .zip(results().records)
        .filter_map(one)
        .collect()
}

/// The sizes and dates of the photos. Their files would have to be downloaded to find them out.
pub fn glances() -> Vec<(usize, Glance)> {
    let glance = |record: Record| Glance {
        size: record.width.zip(record.height).map(<[u32; 2]>::from),
        taken: record.taken,
    };
    let records = results().records.into_iter();
    records.map(glance).enumerate().collect()
}

#[cfg(test)]
pub fn all_birds() -> Vec<Vec<Bird>> {
    let records = results().records.into_iter();
    records.filter_map(|record| record.birds).collect()
}

/// Decodes one of the pictures that come with beaker. They are all in WebP, so the program of the website's page does not
/// need the decoders of other formats.
pub fn picture(file: &[u8]) -> Option<DynamicImage> {
    let decoder = WebPDecoder::new(Cursor::new(file)).ok()?;
    DynamicImage::from_decoder(decoder).ok()
}

/// The folder on the site, and that of the smaller versions in it.
pub const FOLDER: &str = "examples";
const SMALL: &str = "small";
/// The longest sides of the photos and of the smaller versions.
pub const SIDE: u32 = 1400;
pub const SMALL_SIDE: u32 = 640;

impl Example {
    pub fn credit(&self) -> Credit {
        Credit {
            author: Some(self.author.clone().into()),
            license: Some(self.license.clone().into()),
            source: Some(self.source.clone().into()),
            ..Credit::of(Role::Photo, "")
        }
    }

    /// The path of the photo on the site.
    pub fn path(&self) -> String {
        format!("{FOLDER}/{}", self.file)
    }

    /// The path of the smaller version, which takes a third of the time to download and a fifth to decode.
    pub fn small_path(&self) -> String {
        format!("{FOLDER}/{SMALL}/{}", self.file)
    }

    /// The path of the cutout of a bird, and the part of the photo that it shows.
    pub fn cutout(&self, bird: usize) -> Option<(String, &PixelRect)> {
        let stem = self.file.trim_end_matches(".webp");
        let end = match bird {
            0 => String::new(),
            _ => format!("-{}", bird + 1),
        };
        let part = self.cutouts.get(bird)?;
        Some((format!("{FOLDER}/cutouts/{stem}{end}.webp"), part))
    }
}

/// Whether the smaller version of an example is good enough for this picture. Otherwise it would look blurred.
pub fn is_small_enough(want: &Want) -> bool {
    let part = want.part.map_or(SIDE, |part| part.width.max(part.height));
    let pixels = part * SMALL_SIDE / SIDE;
    pixels * 4 >= want.width.max(want.height) * 3
}

/// The same part in the smaller version.
pub fn small_part(part: PixelRect) -> PixelRect {
    let scaled = |side: u32| side * SMALL_SIDE / SIDE;
    PixelRect {
        x: scaled(part.x),
        y: scaled(part.y),
        width: scaled(part.width).max(1),
        height: scaled(part.height).max(1),
    }
}

pub fn paths() -> impl Iterator<Item = PathBuf> {
    let files = list().iter().map(|example| &example.file);
    files.map(|file| Path::new(FOLDER).join(file))
}

/// Opens the photos with everything that is known about them.
pub fn open(post: &Post) {
    let photos = list().iter().zip(paths()).map(|(example, path)| Source {
        path,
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
            let size = |path: String| {
                let path = folder.with_file_name(path);
                let (width, height) = image::image_dimensions(path).unwrap();
                PixelRect {
                    x: 0,
                    y: 0,
                    width,
                    height,
                }
            };
            let (whole, small) = (size(example.path()), size(example.small_path()));
            assert_eq!(whole.width.max(whole.height), SIDE, "{}", example.file);
            // All parts of the photo have to be in the smaller version.
            let scaled = small_part(whole);
            let is_there = scaled.width <= small.width && scaled.height <= small.height;
            assert!(is_there, "{}: {scaled:?}", example.file);
            assert_eq!(scaled.width.max(scaled.height), SMALL_SIDE);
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
