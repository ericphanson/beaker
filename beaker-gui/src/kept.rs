//! What is kept between sessions.
//!
//! `Kept` is a cache: the records of analyzed photos and small copies of them, so that a folder opens at once. All of
//! it can be deleted at any time. `Diary` holds what cannot be computed again: the owner's decisions that are not in
//! XMP files yet, and corrected names.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::UNIX_EPOCH;
use std::{fs, io};

use beaker::detector::Bird;
use beaker::geometry::BBox;
use beaker::photo::{real, Source};
use beaker::record::Record;
use beaker::sort::Sort;
use beaker::species::Name;
use chrono::NaiveDateTime;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::collection::{Collection, Item, Own};

/// The cache is made smaller than this when beaker starts, by deleting the oldest copies.
pub const MOST_BYTES: u64 = 2_000_000_000;

pub struct Kept {
    /// `None` keeps the small copies in memory, for browsers and tests.
    folder: Option<PathBuf>,
    copies: Mutex<HashMap<String, Vec<u8>>>,
}

/// What is known about one photo. A part counts only as long as `*_by` says that it was made with the same model and
/// options that would be used now.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Line {
    /// The path, size and time of the photo; see `id`.
    pub id: String,
    pub found_by: String,
    pub named_by: String,
    pub scored_by: String,
    pub record: Record,
}

/// Identifies a photo and its present content, without reading it.
pub fn id(photo: &Path) -> String {
    let file = fs::metadata(photo).ok();
    let time = file
        .as_ref()
        .and_then(|file| file.modified().ok()?.duration_since(UNIX_EPOCH).ok());
    let parts = (
        file.map(|file| file.len()),
        time.map(|time| time.as_nanos()),
    );
    format!(
        "{:016x}",
        hash(format!("{} {parts:?}", photo.display()).as_bytes())
    )
}

/// FNV-1a. The hashes of the standard library can change with the version of Rust.
fn hash(bytes: &[u8]) -> u64 {
    let step = |hash: u64, &byte: &u8| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, step)
}

/// The lines of a file, without those that were cut off by a crash, which can happen in the middle of a letter.
fn lines_of<T: DeserializeOwned>(text: &[u8]) -> impl Iterator<Item = T> + '_ {
    let lines = text.split(|&byte| byte == b'\n');
    lines.filter_map(|line| serde_json::from_slice(line).ok())
}

/// Writes a file so that nobody ever sees half of it.
fn replace(file: &Path, bytes: &[u8]) -> io::Result<()> {
    fs::create_dir_all(file.parent().unwrap_or(Path::new("")))?;
    let temporary = file.with_extension(format!("{}.new", std::process::id()));
    fs::write(&temporary, bytes)?;
    fs::rename(&temporary, file)
}

/// Adds lines to a file. The line break in front is for a last line that was cut off by a crash.
fn append(file: &Path, lines: &str) -> io::Result<()> {
    fs::create_dir_all(file.parent().unwrap_or(Path::new("")))?;
    // One call, so that the lines of two windows do not mix.
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)?;
    file.write_all(format!("\n{lines}\n").as_bytes())
}

impl Kept {
    pub fn new(folder: Option<PathBuf>) -> Self {
        Self {
            folder,
            copies: Mutex::default(),
        }
    }

    pub fn folder(&self) -> Option<&Path> {
        self.folder.as_deref()
    }

    /// Photos of the same folder share a file.
    fn records_file(&self, photo: &Path) -> Option<PathBuf> {
        let folder = photo.parent().unwrap_or(Path::new(""));
        let name = format!(
            "records/{:016x}.jsonl",
            hash(folder.display().to_string().as_bytes())
        );
        Some(self.folder.as_ref()?.join(name))
    }

    /// The records of photos, by `id`.
    pub fn records(&self, photos: &[Source]) -> HashMap<String, Line> {
        let files = photos
            .iter()
            .filter_map(|photo| self.records_file(&photo.path));
        let files: HashSet<PathBuf> = files.collect();
        let mut records = HashMap::new();
        for file in files {
            let text = fs::read(&file).unwrap_or_default();
            let lines = lines_of::<Line>(&text);
            let own: HashMap<String, Line> = lines.map(|line| (line.id.clone(), line)).collect();
            // Photos that were analyzed again leave their old lines behind.
            let lines = text.split(|&byte| byte == b'\n');
            if lines.filter(|line| !line.is_empty()).count() > 200 + 2 * own.len() {
                let lines = own
                    .values()
                    .filter_map(|line| serde_json::to_string(line).ok());
                let _ = replace(&file, Vec::from_iter(lines).join("\n").as_bytes());
            }
            records.extend(own);
        }
        records
    }

    /// Failing to keep something is no error: it is computed again next time.
    pub fn keep_record(&self, photo: &Path, line: &Line) {
        if let (Some(file), Ok(text)) = (self.records_file(photo), serde_json::to_string(line)) {
            let _ = append(&file, &text);
        }
    }

    fn copy_file(&self, name: &str) -> Option<PathBuf> {
        let folder = self.folder.as_ref()?.join("photos").join(&name[..2]);
        Some(folder.join(format!("{name}.jpg")))
    }

    /// A small copy of a photo or a part of it, as JPEG.
    pub fn copy(&self, name: &str) -> Option<Vec<u8>> {
        match self.copy_file(name) {
            Some(file) => fs::read(file).ok(),
            None => self
                .copies
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(name)
                .cloned(),
        }
    }

    fn cutout_file(&self, name: &str) -> Option<PathBuf> {
        let folder = self.folder.as_ref()?.join("photos").join(&name[..2]);
        Some(folder.join(format!("{name}.cutout")))
    }

    /// A bird without its photo, as `Cutout::file` writes it.
    pub fn cutout(&self, name: &str) -> Option<Vec<u8>> {
        fs::read(self.cutout_file(name)?).ok()
    }

    pub fn keep_cutout(&self, name: &str, file: &[u8]) {
        if let Some(place) = self.cutout_file(name) {
            let _ = replace(&place, file);
        }
    }

    pub fn has_copy(&self, name: &str) -> bool {
        match self.copy_file(name) {
            Some(file) => file.exists(),
            None => self
                .copies
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains_key(name),
        }
    }

    pub fn keep_copy(&self, name: &str, jpeg: Vec<u8>) {
        match self.copy_file(name) {
            Some(file) => drop(replace(&file, &jpeg)),
            None => {
                let mut copies = self.copies.lock().unwrap_or_else(PoisonError::into_inner);
                copies.insert(name.into(), jpeg);
            }
        }
    }

    /// All files of the cache with their sizes and times.
    fn files(&self) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
        let Some(folder) = &self.folder else {
            return Vec::new();
        };
        let list = |folder: &Path| {
            let entries = fs::read_dir(folder).into_iter().flatten().flatten();
            Vec::from_iter(entries.map(|entry| entry.path()))
        };
        let copies = list(&folder.join("photos"))
            .into_iter()
            .flat_map(|folder| list(&folder));
        let files = list(&folder.join("records")).into_iter().chain(copies);
        let facts = |path: PathBuf| {
            let facts = fs::metadata(&path).ok()?;
            Some((path, facts.len(), facts.modified().ok()?))
        };
        files.filter_map(facts).collect()
    }

    pub fn bytes(&self) -> u64 {
        self.files().iter().map(|(_, bytes, _)| bytes).sum()
    }

    /// Deletes the oldest files until the rest take at most `most` bytes.
    pub fn shrink(&self, most: u64) {
        let mut files = self.files();
        let mut bytes: u64 = files.iter().map(|(_, bytes, _)| bytes).sum();
        files.order_by_key(|&(_, _, time)| time);
        for (path, size, _) in files {
            if bytes <= most {
                break;
            }
            bytes -= size;
            let _ = fs::remove_file(path);
        }
    }
}

/// The file with what the owner decided. Every change adds a line, and the last line about a photo counts.
#[derive(Default)]
pub struct Diary {
    file: Option<PathBuf>,
    /// Entries that are not in the file yet.
    waiting: Mutex<Vec<Entry>>,
    writing: Mutex<()>,
}

/// What the owner decided about one photo.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub photo: PathBuf,
    /// Tells it from other photos with the same path: cameras start their numbers again, and cards have the same path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    taken: Option<NaiveDateTime>,
    /// 0 if the owner left the choice to beaker again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stars: Option<u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    names: Vec<Corrected>,
}

impl Entry {
    pub fn is_of_another(&self, photo: &Record) -> bool {
        let times = self.taken.zip(photo.taken);
        times.is_some_and(|(this, other)| this != other)
    }
}

/// A bird is known by its box, because its number can be another one after the next analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Corrected {
    bbox: BBox,
    #[serde(flatten)]
    name: Name,
}

impl Diary {
    pub fn new(file: Option<PathBuf>) -> Self {
        Self {
            file,
            ..Self::default()
        }
    }

    pub fn entries(&self) -> HashMap<PathBuf, Entry> {
        let text = self.file.as_ref().and_then(|file| fs::read(file).ok());
        let text = text.unwrap_or_default();
        let entries = lines_of::<Entry>(&text);
        entries.map(|entry| (entry.photo.clone(), entry)).collect()
    }

    fn waiting(&self) -> MutexGuard<'_, Vec<Entry>> {
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn add(&self, entries: Vec<Entry>) {
        self.waiting().extend(entries);
    }

    /// Writes the entries that wait. Whoever calls it first writes first. If it fails, they wait for the next time.
    pub fn write(&self) -> io::Result<()> {
        let _turn = self.writing.lock();
        let entries = std::mem::take(&mut *self.waiting());
        let Some(file) = self.file.as_ref().filter(|_| !entries.is_empty()) else {
            return Ok(());
        };
        let lines = entries
            .iter()
            .map(|entry| serde_json::to_string(entry).unwrap_or_default());
        append(file, &Vec::from_iter(lines).join("\n")).inspect_err(|_| {
            self.waiting().splice(..0, entries);
        })
    }
}

/// The bird that had this name in an earlier analysis.
fn find(birds: &[Bird], corrected: &Corrected) -> Option<usize> {
    let same = |bird: &Bird| bird.body.bbox.iou(&corrected.bbox);
    let birds = birds.iter().map(same).enumerate();
    let best = birds.max_by(|a, b| a.1.total_cmp(&b.1));
    best.filter(|&(_, same)| same > 0.5).map(|(k, _)| k)
}

/// What the diary has to say about these photos now. Names in the entries `before` stay if their birds are not known
/// now, for example because the photo waits for another analysis.
pub fn entries(
    collection: &Collection,
    photos: &[usize],
    before: &HashMap<PathBuf, Entry>,
) -> Vec<Entry> {
    let own = collection.own();
    let entry = |&photo: &usize| {
        let one = &collection.photos[photo];
        let first = Item { photo, bird: None };
        let names = own
            .names
            .range(first..)
            .take_while(|(item, _)| item.photo == photo);
        let names = names.filter_map(|(item, name)| {
            Some(Corrected {
                bbox: one.birds().get(item.bird?)?.body.bbox,
                name: name.clone(),
            })
        });
        let path = real(&one.source.path);
        let before = before.get(&path);
        let before = before.filter(|entry| !entry.is_of_another(&one.record));
        let before = before.into_iter().flat_map(|entry| &entry.names);
        let unknown = before.filter(|corrected| find(one.birds(), corrected).is_none());
        Entry {
            taken: one.record.taken,
            stars: own.stars.get(&photo).map(|stars| stars.unwrap_or(0)),
            names: names.chain(unknown.cloned()).collect(),
            photo: path,
        }
    };
    photos.iter().map(entry).collect()
}

/// Matches the entries with some photos of a collection and their birds. Names of birds that are not known yet are left
/// out, so this is called again when the photo has been analyzed.
pub fn own(
    collection: &Collection,
    photos: impl IntoIterator<Item = usize>,
    entries: &HashMap<PathBuf, Entry>,
) -> Own {
    let mut own = Own::default();
    if entries.is_empty() {
        return own;
    }
    for i in photos {
        let photo = &collection.photos[i];
        let entry = entries.get(&real(&photo.source.path));
        let Some(entry) = entry.filter(|entry| !entry.is_of_another(&photo.record)) else {
            continue;
        };
        if let Some(stars) = entry.stars {
            own.stars.insert(i, Some(stars).filter(|&stars| stars > 0));
        }
        for corrected in &entry.names {
            if let Some(k) = find(photo.birds(), corrected) {
                own.names.insert(Item::bird(i, k), corrected.name.clone());
            }
        }
    }
    own
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::tests::day;
    use crate::collection::Edit;

    #[test]
    fn records_are_there_the_next_time_until_the_photo_changes() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.jpg");
        fs::write(&path, "one").unwrap();
        let kept = Kept::new(Some(folder.path().join("cache")));
        let photo = Source {
            relative: "a.jpg".into(),
            path: path.clone(),
        };
        let line = Line {
            id: id(&path),
            found_by: "model".into(),
            record: Record::new(&photo),
            ..Line::default()
        };
        kept.keep_record(&path, &line);
        let known = |kept: &Kept| {
            kept.records(std::slice::from_ref(&photo))
                .contains_key(&id(&path))
        };
        assert!(known(&kept));
        // Half a line, as after a crash, spoils nothing.
        let file = kept.records_file(&path).unwrap();
        append(&file, "{\"id\":").unwrap();
        assert!(known(&kept));
        fs::write(&path, "other").unwrap();
        assert!(!known(&kept));
    }

    #[test]
    fn the_oldest_copies_go_first() {
        let folder = tempfile::tempdir().unwrap();
        let kept = Kept::new(Some(folder.path().into()));
        for (age, name) in ["aa-old", "bb-new"].into_iter().enumerate() {
            kept.keep_copy(name, vec![0; 1000]);
            let file = fs::File::options()
                .write(true)
                .open(kept.copy_file(name).unwrap())
                .unwrap();
            let time = UNIX_EPOCH + std::time::Duration::from_secs(1000 * age as u64);
            file.set_modified(time).unwrap();
        }
        assert_eq!(kept.bytes(), 2000);
        kept.shrink(1500);
        assert_eq!(
            (kept.has_copy("aa-old"), kept.has_copy("bb-new")),
            (false, true)
        );
    }

    #[test]
    fn decisions_and_names_are_found_again() {
        let folder = tempfile::tempdir().unwrap();
        let diary = Diary::new(Some(folder.path().join("own/diary.jsonl")));
        let mut collection = day();
        let name = Name {
            scientific: "Pica pica".into(),
            english: Some("Eurasian Magpie".into()),
            probability: 1.0,
        };
        collection.edit(Edit {
            stars: vec![(0, Some(5)), (1, Some(2))],
            names: vec![(Item::bird(2, 0), Some(name))],
        });
        diary.add(entries_of(&collection, &[0, 1, 2]));
        diary.write().unwrap();
        assert_eq!(own(&day(), 0..7, &diary.entries()), *collection.own());
        // What is taken back is forgotten.
        collection.undo();
        diary.add(entries_of(&collection, &[0, 1, 2]));
        diary.write().unwrap();
        assert_eq!(own(&day(), 0..7, &diary.entries()), Own::default());
    }

    #[test]
    fn what_could_not_be_written_is_written_later() {
        let folder = tempfile::tempdir().unwrap();
        let own = folder.path().join("own");
        let diary = Diary::new(Some(own.join("diary.jsonl")));
        fs::write(&own, "no folder").unwrap();
        let mut collection = day();
        for (photo, stars) in [(0, 5), (0, 4)] {
            collection.edit(Edit {
                stars: vec![(photo, Some(stars))],
                ..Edit::default()
            });
            diary.add(entries_of(&collection, &[photo]));
            assert!(diary.write().is_err());
        }
        fs::remove_file(&own).unwrap();
        diary.write().unwrap();
        let known = super::own(&day(), 0..7, &diary.entries());
        assert_eq!(known.stars[&0], Some(4));
    }

    #[test]
    fn half_a_letter_spoils_only_its_line() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("diary.jsonl");
        let diary = Diary::new(Some(file.clone()));
        let mut collection = day();
        collection.edit(Edit {
            stars: vec![(0, Some(5)), (1, Some(2))],
            ..Edit::default()
        });
        diary.add(entries_of(&collection, &[0]));
        diary.write().unwrap();
        let cut_off = &"{\"photo\":\"/home/jörg".as_bytes()[..18];
        let mut bytes = fs::read(&file).unwrap();
        bytes.extend(cut_off);
        assert!(std::str::from_utf8(&bytes).is_err());
        fs::write(&file, bytes).unwrap();
        diary.add(entries_of(&collection, &[1]));
        diary.write().unwrap();
        assert_eq!(own(&day(), 0..7, &diary.entries()), *collection.own());
    }

    #[test]
    fn a_photo_that_was_taken_at_another_time_is_another_photo() {
        let mut collection = day();
        collection.edit(Edit {
            stars: vec![(0, Some(1)), (1, Some(1)), (2, Some(1))],
            ..Edit::default()
        });
        let entries = entries_of(&collection, &[0, 1, 2]);
        let entries = entries
            .into_iter()
            .map(|entry| (entry.photo.clone(), entry));
        let mut others = day();
        for (photo, taken) in [(0, day().photos[4].record.taken), (1, None)] {
            let record = Record {
                taken,
                ..others.photos[photo].record.clone()
            };
            others.note(photo, record);
        }
        let own = own(&others, 0..7, &entries.collect());
        assert_eq!(Vec::from_iter(own.stars.into_keys()), [1, 2]);
    }

    fn entries_of(collection: &Collection, photos: &[usize]) -> Vec<Entry> {
        entries(collection, photos, &HashMap::new())
    }
}
