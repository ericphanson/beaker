//! Finding photos and reading them.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io::{Cursor, Read as _};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;
use std::{fs, io, mem};

use anyhow::{anyhow, bail, ensure, Context, Result};
use chrono::{NaiveDate, NaiveDateTime};
use exif::experimental::Writer;
use exif::{Exif, Field, In, Tag, Value};
use glob::{MatchOptions, Pattern};
use image::metadata::Orientation;
use image::{
    imageops, DynamicImage, GrayImage, ImageBuffer, ImageDecoder, ImageError, ImageFormat,
    ImageReader, ImageResult, Pixel, RgbImage, Rgba, RgbaImage,
};
use rayon::prelude::*;

use crate::count;
use crate::geometry::{BBox, PixelRect};
use crate::mark::{id, made_from, MANY};
use crate::pipeline::Item;
use crate::record::{self, Record};
use crate::watch::{Event, Watch, WAKE};

/// Extensions of photos, in lower case.
const PHOTO: [&str; 9] = [
    "jpg", "jpeg", "jpe", "jfif", "png", "webp", "bmp", "tif", "tiff",
];
/// Extensions of camera RAW files, which are read through the JPEG preview they hold.
const RAW: [&str; 8] = ["cr2", "cr3", "nef", "arw", "dng", "raf", "orf", "rw2"];
/// Extensions of photos that beaker cannot read.
const UNREADABLE: [&str; 26] = [
    "heic", "heif", "hif", "avif", "jxl", "jp2", "gif", "psd", "crw", "pef", "srw", "nrw", "x3f",
    "3fr", "fff", "iiq", "rwl", "sr2", "srf", "mrw", "erf", "dcr", "kdc", "mef", "mos", "gpr",
];

/// What stands for standard input among the arguments, and names the photo that came from there.
pub const INPUT: &str = "-";

const INPUT_NAME: &str = "standard input";

/// The problem with a folder that has no photos but other folders, in which `find` did not look.
pub const ONLY_FOLDERS: &str = "no photos in this folder itself";

/// The problem with a pattern to which no file fits, whether beaker can read it or not.
pub const NO_MATCH: &str = "no photos match this pattern";

/// A larger photo is an error, not a reason to run out of memory.
const MOST_PIXELS: u64 = 400_000_000;
/// A RAW file's preview with a shorter long side than this is a thumbnail, not a photo.
const LEAST_PREVIEW: u32 = 1000;

/// What a CR3 file has after its first four bytes.
const CR3: &[u8] = b"ftypcrx ";

/// A photo to handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub path: PathBuf,
    /// The path below the folder the user named, or the bare file name. It is what is kept in a folder
    /// for results, so that subfolders do not collapse into one. The folder named by a pattern is the
    /// part before the first wildcard.
    pub relative: PathBuf,
}

impl Source {
    /// The folder the user named, or the one that holds the file they named.
    pub fn named(&self) -> &Path {
        let named = self.path.ancestors().nth(self.relative.iter().count());
        or_here(named.unwrap_or(Path::new("")))
    }
}

/// What the arguments led to.
#[derive(Debug, Default)]
pub struct Found {
    pub photos: Vec<Source>,
    /// What lines among the arguments say about some of the photos, by path.
    pub known: HashMap<PathBuf, Record>,
    /// Arguments that led to nothing, with the reason. Also folders below them that cannot be read, and
    /// photos in lines that are not there.
    pub problems: Vec<(String, anyhow::Error)>,
    /// Real paths of files that are not among the photos.
    pub left_out: BTreeMap<PathBuf, Why>,
    /// Those of the photos that beaker made from something else.
    pub made: HashSet<PathBuf>,
    /// The photo from standard input, which nobody can read again.
    pub input: Option<Vec<u8>>,
}

/// Why a file is left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    /// Beaker made it from another photo of the run.
    Made,
    /// It is in the folder for results.
    InResults,
    /// Its shot is there as a JPEG too.
    Twin,
    /// Beaker cannot read this kind of photo.
    Unreadable,
}

/// A decoded photo, upright.
#[derive(Debug, Clone)]
pub struct Photo {
    pub path: PathBuf,
    /// Transparent parts show mid grey.
    pub pixels: RgbImage,
    /// The file's own transparency, when it has any.
    pub alpha: Option<GrayImage>,
    /// Only ever an RGB profile; one for grey or CMYK would not fit `pixels`.
    pub icc_profile: Option<Vec<u8>>,
    /// Metadata for the pictures made from this photo.
    pub exif: Option<Vec<u8>>,
    /// When the shutter opened, by the camera's clock, with fractions of a second if recorded.
    pub taken: Option<NaiveDateTime>,
    pub focal_mm: Option<f32>,
    pub place: Option<Place>,
}

/// Where a photo was taken, in degrees; south and west are negative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub latitude: f64,
    pub longitude: f64,
}

impl Place {
    /// `None` for what is not on the map, and for 0,0, which cameras write while they search for
    /// satellites.
    pub fn new(latitude: f64, longitude: f64) -> Option<Self> {
        let is_on_map = latitude.abs() <= 90.0 && longitude.abs() <= 180.0;
        (is_on_map && (latitude, longitude) != (0.0, 0.0)).then_some(Self {
            latitude,
            longitude,
        })
    }
}

/// The photos that files, folders and glob patterns in `arguments` stand for, and those named in files of
/// lines; `-` stands for `input`, a photo or lines. They come in the order given, by name within a folder
/// or pattern, and each only once, as the last line about it says. What beaker made is taken only without
/// the photo that it comes from, and a RAW file only without its JPEG. A search that is told to stop fails.
pub fn find(
    arguments: &[PathBuf],
    recursive: bool,
    output_dir: Option<&Path>,
    input: Option<Input>,
    watch: &Watch,
) -> Result<Found> {
    watch.tell(Event::Searching { photos: 0 });
    let mut search = Search {
        recursive,
        output_dir,
        input,
        watch,
        photos: 0,
        told: Instant::now(),
        found: Found::default(),
    };
    let mut photos: Vec<Source> = Vec::new();
    let mut taken = HashMap::new();
    for argument in arguments {
        let (more, records) = search.argument(argument).unwrap_or_else(|problem| {
            let is_input = argument == Path::new(INPUT);
            let name = if is_input {
                Path::new(INPUT_NAME)
            } else {
                argument
            };
            search.report(name, problem);
            Default::default()
        });
        let is_known = !records.is_empty();
        for photo in more {
            let next = photos.len();
            let place = *taken.entry(real_or_same(&photo.path)).or_insert(next);
            if place == next {
                photos.push(photo);
            } else if is_known {
                photos[place] = photo;
            }
        }
        let by_path = records.into_iter().map(|r| (PathBuf::from(&r.photo), r));
        search.found.known.extend(by_path);
        watch.check()?;
    }
    let mut found = search.found;
    found.left_out.retain(|path, _| !taken.contains_key(path));

    // Opening each to see where it comes from takes longer than finding them.
    let (all, done) = (photos.len(), Mutex::new(0));
    let origin = |photo: Source| {
        let from = made_from(&photo.path);
        // Locked until it is told, so that the count only goes up.
        let mut done = done.lock().unwrap_or_else(PoisonError::into_inner);
        *done += 1;
        watch.tell(Event::Checking { done: *done, all });
        watch.check()?;
        Ok((photo, from))
    };
    let photos = photos.into_par_iter().map(origin);
    let mut photos = photos.collect::<Result<Vec<_>>>()?;
    let twins = take_twins(&mut photos);
    found.leave_out(twins, Why::Twin);
    // One that a line names is an error, for `read` to report.
    let is_found = |photo: &Source| !found.known.contains_key(&photo.path);
    let unreadable = photos.extract_if(.., |(photo, _)| {
        is_unreadable(&photo.path) && is_found(photo)
    });
    let unreadable = unreadable.map(|(photo, _)| photo).collect();
    found.leave_out(unreadable, Why::Unreadable);

    let ids = photos
        .iter()
        .map(|(photo, _)| id(&photo.path).to_lowercase());
    let ids: HashSet<String> = ids.collect();
    let made = photos.iter().filter(|(_, from)| from.is_some());
    found.made = made.map(|(photo, _)| photo.path.clone()).collect();
    let only_collages = photos.iter().all(|(_, from)| from.as_deref() == Some(MANY));
    let made = photos.extract_if(.., |(_, from)| match from {
        Some(from) if from == MANY => !only_collages,
        Some(from) => ids.contains(from),
        None => false,
    });
    let made = made.map(|(photo, _)| photo).collect();
    found.leave_out(made, Why::Made);
    found.photos = photos.into_iter().map(|(photo, _)| photo).collect();
    Ok(found)
}

impl Found {
    /// Leaves out what is no shot of its own when shots are compared: what beaker made, unless there is
    /// nothing else, and what is in the folder for `copies`.
    pub fn keep_shots(&mut self, copies: Option<&Path>) {
        let is_made = |photo: &Source| self.made.contains(&photo.path);
        if !self.photos.iter().all(is_made) {
            let made = self.photos.extract_if(.., |photo| is_made(photo));
            let made = made.collect();
            self.leave_out(made, Why::Made);
        }
        if let Some(folder) = copies {
            let mut old = take_results(&mut self.photos, folder);
            old.extend(take_copies(&mut self.photos, folder));
            self.leave_out(old, Why::InResults);
        }
    }

    fn leave_out(&mut self, files: Vec<Source>, why: Why) {
        let files = files.iter().map(|file| (real_or_same(&file.path), why));
        self.left_out.extend(files);
    }
}

/// Takes out what is in a folder for results, except when the user named that folder, or a folder or
/// file in it.
pub fn take_results(photos: &mut Vec<Source>, folder: &Path) -> Vec<Source> {
    let Ok(folder) = folder.canonicalize() else {
        return Vec::new(); // There is no such folder yet.
    };
    let is_in = |path: &Path| real_or_same(path).starts_with(&folder);
    photos
        .extract_if(.., |photo| {
            is_in(parent(&photo.path)) && !is_in(photo.named())
        })
        .collect()
}

/// Takes out copies in `folder` of photos that are elsewhere, though the user, or the shell, named them.
fn take_copies(photos: &mut Vec<Source>, folder: &Path) -> Vec<Source> {
    let folder = real(folder);
    let is_in = |photo: &Source| real_or_same(&photo.path).starts_with(&folder);
    // `cull` compares all bytes before it takes one for a copy of the other.
    let key = |photo: &Source| {
        let length = fs::metadata(&photo.path).ok()?.len();
        Some((photo.path.file_name()?.to_owned(), length))
    };
    let elsewhere = photos.iter().filter(|photo| !is_in(photo));
    let elsewhere: HashSet<_> = elsewhere.filter_map(key).collect();
    let is_copy = |photo: &Source| key(photo).is_some_and(|key| elsewhere.contains(&key));
    photos
        .extract_if(.., |photo| is_in(photo) && is_copy(photo))
        .collect()
}

/// Takes out RAW files, and others that beaker cannot read as they are, whose shot is among the
/// photos as a JPEG too. A picture that beaker made, such as a cutout, does not stand for the shot. What each
/// is made from comes with it.
fn take_twins(photos: &mut Vec<(Source, Option<String>)>) -> Vec<Source> {
    let shot = |photo: &Source| real_or_same(&photo.path).with_extension("");
    let plain = photos
        .iter()
        .filter(|(photo, from)| has_extension(&photo.path, &PHOTO) && from.is_none());
    let plain: HashSet<PathBuf> = plain.map(|(photo, _)| shot(photo)).collect();
    let is_raw = |photo: &Source| is_raw(&photo.path) || is_unreadable(&photo.path);
    photos
        .extract_if(.., |(photo, _)| {
            is_raw(photo) && plain.contains(&shot(photo))
        })
        .map(|(photo, _)| photo)
        .collect()
}

/// Bytes that come once, such as those of standard input.
pub type Input = Box<dyn io::Read + Send>;

/// Lines in place of photos, as they come from one source after the other.
pub struct Lines {
    /// How many there are, unless some are still to come.
    pub count: Option<usize>,
    records: Box<dyn Iterator<Item = Line> + Send>,
}

/// A record with the path of its photo, or the name of what broke off and why.
type Line = Result<Record, (String, anyhow::Error)>;

impl Iterator for Lines {
    type Item = Line;

    fn next(&mut self) -> Option<Line> {
        self.records.next()
    }
}

/// The lines that `arguments` hold: files, or `input`, for which `-` stands. `None` if any of them is
/// something else. Then `input` is as it was, and `find` takes them all.
///
/// Each record is there as soon as it was written, and none is kept. So a photo that is named twice comes
/// twice, nothing is left out, and `Record::problem` says whether the photo is there.
pub fn lines(
    arguments: &[PathBuf],
    input: &mut Option<Input>,
    watch: &Watch,
) -> Result<Option<Lines>> {
    let is_input = |path: &PathBuf| path == Path::new(INPUT);
    let may_hold_lines = |path: &PathBuf| {
        if is_input(path) {
            true
        } else if path.is_file() {
            !is_photo(path) && open_lines(path).is_ok()
        } else {
            // A pipe can be opened only once.
            path.exists() && !path.is_dir()
        }
    };
    if arguments.is_empty() || !arguments.iter().all(may_hold_lines) {
        return Ok(None);
    }
    let mut piped = None;
    if arguments.iter().any(is_input) {
        let bytes = input.take().unwrap_or_else(|| Box::new(io::empty()));
        let opened = watch.wait(|| record::Lines::open(bytes))?;
        match opened.context(INPUT_NAME)? {
            Ok(lines) => piped = Some(lines),
            Err(photo) => {
                *input = Some(photo);
                return Ok(None);
            }
        }
    }
    let mut count = Some(0);
    let mut streams = Vec::new();
    for path in arguments {
        let (mut name, mut folder, mut number) = (name_of(path), PathBuf::new(), None);
        let own_path = path.clone();
        let mut open: Box<dyn FnOnce() -> Result<record::Lines> + Send> =
            Box::new(move || open_lines(&own_path));
        if is_input(path) {
            let Some(lines) = piped.take() else {
                continue; // It was named twice.
            };
            name = INPUT_NAME.into();
            open = Box::new(|| Ok(lines));
        } else if path.is_file() {
            match look_through(path, watch) {
                Ok(found) => (number, folder) = (Some(found.0), found.1),
                Err(problem) => {
                    watch.check()?;
                    number = Some(1);
                    open = Box::new(|| Err(problem));
                }
            }
        }
        count = count.zip(number).map(|(count, number)| count + number);
        streams.push(Stream {
            name,
            folder,
            number: number.unwrap_or(usize::MAX),
            open,
        });
    }
    Ok(Some(Lines {
        count,
        records: Box::new(streams.into_iter().flat_map(Stream::records)),
    }))
}

/// Lines from one source.
struct Stream {
    name: String,
    /// Paths count from here.
    folder: PathBuf,
    /// No more than this many: the run may add its answers to the file that it reads.
    number: usize,
    open: Box<dyn FnOnce() -> Result<record::Lines> + Send>,
}

impl Stream {
    fn records(self) -> impl Iterator<Item = Line> {
        let (lines, problem) = match (self.open)() {
            Ok(lines) => (Some(lines), None),
            Err(problem) => (None, Some(Err(problem))),
        };
        let records = lines.into_iter().flatten().chain(problem);
        records.take(self.number).map(move |record| match record {
            Ok(record) => Ok(record.below(&self.folder)),
            Err(problem) => Err((self.name.clone(), problem)),
        })
    }
}

fn open_lines(path: &Path) -> Result<record::Lines> {
    let lines = record::Lines::open(Box::new(fs::File::open(path)?))?;
    lines.map_err(|_| neither())
}

/// How many lines a file has, and the folder from which their paths count.
fn look_through(path: &Path, watch: &Watch) -> Result<(usize, PathBuf)> {
    let mut count = 0;
    let lines = open_lines(path)?.inspect(|_| count += 1);
    let folder = home_of_lines(path, lines.filter_map(Result::ok), watch)?;
    Ok((count, folder))
}

/// The folder from which the paths in the lines of `file` count: that of the file, or the one in which
/// beaker runs, for which this gives an empty path.
fn home_of_lines(
    file: &Path,
    records: impl Iterator<Item = impl Borrow<Record>>,
    watch: &Watch,
) -> Result<PathBuf> {
    // Cameras give the same names again, so the folder in which beaker runs can hold other photos of
    // these names. And that of the window is none that its user knows.
    let folder = parent(file);
    let is_elsewhere = real(folder) != real(Path::new("."));
    let (mut wanted, mut is_beside, mut is_here) = (0, false, false);
    for record in records {
        watch.check()?;
        let record = record.borrow();
        if record.error.is_none() {
            wanted += 1;
            is_beside |= is_elsewhere && !is_beside && folder.join(&record.photo).exists();
            is_here |= !is_here && !is_beside && Path::new(&record.photo).exists();
        }
    }
    ensure!(
        wanted < 2 || is_beside || is_here,
        "none of the {wanted} photos in it is here or beside it; go to the folder where it was made, or put it there"
    );
    Ok(if is_beside {
        folder.into()
    } else {
        PathBuf::new()
    })
}

struct Search<'a> {
    recursive: bool,
    output_dir: Option<&'a Path>,
    input: Option<Input>,
    watch: &'a Watch<'a>,
    /// Met so far.
    photos: usize,
    /// When their number was told last.
    told: Instant,
    found: Found,
}

impl Search<'_> {
    /// The photos that an argument stands for, and what it says about them if it is lines.
    fn argument(&mut self, path: &Path) -> Result<(Vec<Source>, Vec<Record>)> {
        let input = self.input.as_mut().filter(|_| path == Path::new(INPUT));
        if let Some(input) = input {
            let input = mem::replace(input, Box::new(io::empty()));
            let read = || match record::Lines::open(input)? {
                Ok(lines) => Ok(Ok(Vec::from_iter(lines))),
                Err(mut other) => {
                    let mut bytes = Vec::new();
                    other.read_to_end(&mut bytes).map(|_| Err(bytes))
                }
            };
            let bytes = match self.watch.wait(read)?? {
                Ok(lines) => return self.lines(Path::new(INPUT_NAME), lines),
                Err(bytes) => bytes,
            };
            ensure!(may_be_photo(&bytes), neither());
            self.met();
            self.found.input = Some(bytes);
            let photo = Source {
                path: INPUT.into(),
                relative: INPUT.into(),
            };
            return Ok((vec![photo], Vec::new()));
        }
        if path.exists() && !path.is_dir() && !is_photo(path) {
            ensure!(!is_unreadable(path), neither());
            let other = match record::Lines::open(Box::new(fs::File::open(path)?))? {
                Ok(lines) => return self.lines(path, lines),
                Err(other) => other,
            };
            let mut start = Vec::new();
            other.take(1 << 12).read_to_end(&mut start)?;
            // A photo is read again later, which a pipe cannot be.
            ensure!(path.is_file() && may_be_photo(&start), neither());
        }
        Ok((self.photos(path)?, Vec::new()))
    }

    /// The photos in lines, up to the first broken one.
    fn lines(
        &mut self,
        path: &Path,
        lines: impl IntoIterator<Item = Result<Record>>,
    ) -> Result<(Vec<Source>, Vec<Record>)> {
        let mut records = Vec::new();
        for line in lines {
            self.watch.check()?;
            match line {
                Ok(record) => records.push(record),
                Err(problem) => self.report(path, problem),
            }
        }
        let folder = home_of_lines(path, records.iter(), self.watch)?;
        let records = records.into_iter().map(|record| record.below(&folder));
        let records = Vec::from_iter(records);
        let mut photos = Vec::new();
        for record in &records {
            self.watch.check()?;
            let photo = record.source();
            if let Some(problem) = record.problem() {
                self.report(&photo.path, anyhow!(problem));
            } else {
                photos.push(photo);
                self.met();
            }
        }
        if let Some(folder) = self.output_dir {
            let results = take_results(&mut photos, folder);
            self.found.leave_out(results, Why::InResults);
        }
        Ok((photos, records))
    }

    fn photos(&mut self, path: &Path) -> Result<Vec<Source>> {
        if path.is_dir() {
            let files = self.walk(path, Vec::new())?;
            let is_visible = |name: &OsStr| !name.as_encoded_bytes().starts_with(b".");
            let mut folders = entries(path)?.into_iter().filter(|entry| entry.is_folder);
            let has_folders = folders.any(|entry| is_visible(&entry.name));
            ensure!(
                !files.is_empty() || self.recursive || !has_folders,
                ONLY_FOLDERS
            );
            ensure!(!files.is_empty(), "no photos in this folder");
            self.choose(path, files)
        } else if path.exists() {
            self.met();
            Ok(vec![Source {
                path: path.into(),
                relative: path.file_name().context("not a file")?.into(),
            }])
        } else if text(path.as_os_str()).contains(['*', '?', '[']) {
            let base = path.ancestors().skip(1).find(|folder| folder.is_dir());
            let base = base.unwrap_or(Path::new(""));
            let levels = path.strip_prefix(base)?.iter();
            let pattern: Vec<Pattern> = levels
                .map(|level| Pattern::new(&text(level)))
                .collect::<Result<_, _>>()
                .context("no such file, nor a valid pattern")?;
            let files = self.walk(base, pattern)?;
            ensure!(!files.is_empty(), NO_MATCH);
            self.choose(base, files)
        } else {
            path.try_exists()?;
            bail!("no such file or folder")
        }
    }

    /// The photos below `base` that match `pattern`, which has an item for each level. A folder that
    /// matches stands for the photos in it. This does not leave the walk to `glob`, which panics at
    /// names that are not Unicode and gets lost where symlinks form circles.
    fn walk(&mut self, base: &Path, mut pattern: Vec<Pattern>) -> Result<Vec<PathBuf>> {
        if self.recursive {
            pattern.push(Pattern::new("**")?);
        }
        let options = MatchOptions {
            require_literal_leading_dot: true,
            ..MatchOptions::new()
        };
        let all = Pattern::new("*")?;
        let mut files = Vec::new();
        // Each with the number of levels that are left of the pattern.
        let mut folders = vec![(base.to_path_buf(), pattern.len())];
        // Symlinked folders come last, so that photos are found where they are, not through a link.
        let mut links = BTreeSet::new();
        let mut visited = HashSet::new();
        while let Some((folder, left)) = folders.pop().or_else(|| links.pop_first()) {
            if !visited.insert((real_or_same(or_here(&folder)), left)) {
                continue;
            }
            let entries = match entries(&folder) {
                Ok(entries) => entries,
                Err(problem) if folder == base => return Err(problem),
                Err(problem) => {
                    self.report(&folder, problem);
                    continue;
                }
            };
            let levels = &pattern[pattern.len() - left..];
            let is_any_depth = |level: &Pattern| level.as_str() == "**";
            let any_depth = levels.first().is_some_and(is_any_depth);
            if any_depth {
                folders.push((folder.clone(), left - 1));
            }
            let takes_files = !any_depth && levels.iter().skip(1).all(is_any_depth);
            for entry in entries {
                self.watch.check()?;
                let level = levels.first().unwrap_or(&all);
                if !level.matches_with(&text(&entry.name), options) {
                    continue;
                }
                let path = folder.join(&entry.name);
                if !entry.is_folder {
                    // A link that leads nowhere is a photo that cannot be read.
                    let is_file = || path.metadata().map_or(true, |found| found.is_file());
                    if takes_files && (is_photo(&path) || is_unreadable(&path)) && is_file() {
                        files.push(path);
                        self.met();
                    }
                } else if left > 0 {
                    let left = if any_depth { left } else { left - 1 };
                    if entry.is_link {
                        links.insert((path, left));
                    } else {
                        folders.push((path, left));
                    }
                }
            }
        }
        Ok(files)
    }

    fn met(&mut self) {
        self.photos += 1;
        if self.told.elapsed() >= WAKE {
            self.told = Instant::now();
            let photos = self.photos;
            self.watch.tell(Event::Searching { photos });
        }
    }

    /// Notes, once, what went wrong with an argument or a folder below it.
    fn report(&mut self, path: &Path, problem: anyhow::Error) {
        let path = name_of(path);
        let problems = &mut self.found.problems;
        if problems.iter().all(|(known, _)| *known != path) {
            problems.push((path, problem));
        }
    }

    /// The photos among `files`, which were found below `base`, by name.
    fn choose(&mut self, base: &Path, files: Vec<PathBuf>) -> Result<Vec<Source>> {
        let mut photos: Vec<Source> = files
            .into_iter()
            .map(|path| {
                let relative = path.strip_prefix(base).unwrap_or(&path).to_path_buf();
                Source { path, relative }
            })
            .collect();
        photos.sort_by_cached_key(|photo| natural_key(&photo.relative));

        if let Some(folder) = self.output_dir {
            let results = take_results(&mut photos, folder);
            self.found.leave_out(results, Why::InResults);
        }
        if photos.iter().all(|photo| is_unreadable(&photo.path)) {
            self.found.leave_out(photos, Why::Unreadable);
            bail!("no photos here, apart from those left out");
        }
        Ok(photos)
    }
}

struct Entry {
    name: OsString,
    is_folder: bool,
    is_link: bool,
}

/// Which files a run leaves out, and what to do about it.
pub fn left_out(files: &BTreeMap<PathBuf, Why>) -> Option<String> {
    let unreadable = files.iter().filter(|(_, why)| **why == Why::Unreadable);
    let kinds: BTreeSet<String> = unreadable
        .filter_map(|(path, _)| Some(path.extension()?.to_string_lossy().to_uppercase()))
        .collect();
    let kinds: Vec<String> = kinds.into_iter().collect();
    let kinds = format!("{} file", kinds.join("/"));
    let parts: Vec<String> = [
        (
            Why::Made,
            "image",
            "that beaker made (to use one, name it without photos)",
        ),
        (Why::InResults, "image", "in the folder for results"),
        (
            Why::Unreadable,
            &kinds,
            "that beaker cannot read (export them as JPEG)",
        ),
        (Why::Twin, "file", "beside a JPEG of the same name"),
    ]
    .into_iter()
    .filter_map(|(reason, noun, which)| {
        let number = files.values().filter(|&&why| why == reason).count();
        (number > 0).then(|| format!("{} {which}", count(number, noun)))
    })
    .collect();
    (!parts.is_empty()).then(|| format!("Left out {}", parts.join(", ")))
}

/// What is in a folder. A symlink to a folder counts as one.
fn entries(folder: &Path) -> Result<Vec<Entry>> {
    let entry = |entry: io::Result<fs::DirEntry>| {
        let entry = entry?;
        let kind = entry.file_type()?;
        Ok(Entry {
            name: entry.file_name(),
            is_folder: kind.is_dir() || (kind.is_symlink() && entry.path().is_dir()),
            is_link: kind.is_symlink(),
        })
    };
    fs::read_dir(or_here(folder))
        .and_then(|entries| entries.map(entry).collect())
        .map_err(|error| anyhow!("cannot read this folder: {error}"))
}

/// The path without symlinks; as it is if that fails, which is for `read` to report.
fn real_or_same(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.into())
}

/// The path without symlinks and `..`. Its last parts need not exist.
pub fn real(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| {
        let mut real = PathBuf::new();
        let path = std::path::absolute(path).unwrap_or_else(|_| path.into());
        for part in path.components() {
            if part == Component::ParentDir {
                real.pop();
            } else {
                real.push(part);
                real = real.canonicalize().unwrap_or(real);
            }
        }
        real
    })
}

pub fn parent(path: &Path) -> &Path {
    or_here(path.parent().unwrap_or(path))
}

pub(crate) fn text(name: &OsStr) -> String {
    name.to_string_lossy().into_owned()
}

/// A path as beaker prints it. Bytes that are not Unicode become `\xf6`, so that no two paths look the
/// same.
pub fn name_of(path: &Path) -> String {
    let mut name = String::new();
    for part in path.as_os_str().as_encoded_bytes().utf8_chunks() {
        name += part.valid();
        name.extend(part.invalid().iter().map(|byte| format!("\\x{byte:02x}")));
    }
    name
}

/// `folder`, or `.` when it is empty, as the parent of a bare file name is.
pub(crate) fn or_here(folder: &Path) -> &Path {
    if folder.as_os_str().is_empty() {
        Path::new(".")
    } else {
        folder
    }
}

pub fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|extension| extensions.contains(&extension.to_lowercase().as_str()))
}

pub fn is_raw(path: &Path) -> bool {
    has_extension(path, &RAW)
}

pub fn is_photo(path: &Path) -> bool {
    has_extension(path, &PHOTO) || is_raw(path)
}

pub fn is_unreadable(path: &Path) -> bool {
    has_extension(path, &UNREADABLE)
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    /// How many digits, and which, without leading zeros.
    Number(usize, String),
    Text(String),
}

/// Sorts IMG_2 before IMG_10, IMG_2 before IMG_2-1, and the photo a.jpg before those in the folder a.
fn natural_key(path: &Path) -> (Vec<Vec<Part>>, PathBuf) {
    let stem = path.with_extension("");
    let extension = [OsStr::new(""), path.extension().unwrap_or_default()];
    let names = stem.iter().chain(extension).map(|name| {
        let letters: Vec<char> = text(name).to_lowercase().chars().collect();
        letters
            .chunk_by(|a, b| a.is_ascii_digit() == b.is_ascii_digit())
            .map(|part| {
                if part[0].is_ascii_digit() {
                    let digits: String = part.iter().skip_while(|d| **d == '0').collect();
                    Part::Number(digits.len(), digits)
                } else {
                    Part::Text(part.iter().collect())
                }
            })
            .collect()
    });
    (names.collect(), path.into())
}

/// The format of a photo that has an ordinary one.
fn format_of(bytes: &[u8]) -> Option<ImageFormat> {
    use ImageFormat::{Bmp, Jpeg, Png, Tiff, WebP};
    let format = image::guess_format(bytes).ok();
    format.filter(|format| [Jpeg, Png, WebP, Tiff, Bmp].contains(format))
}

/// Whether a file that starts like this may be a photo.
fn may_be_photo(start: &[u8]) -> bool {
    // Most RAW files look like TIFF, but the number after these letters can be another one.
    let mut raw = [&b"II"[..], b"MM", b"FUJIFILM"].into_iter();
    format_of(start).is_some()
        || raw.any(|raw| start.starts_with(raw))
        || start.get(4..12) == Some(CR3)
}

fn neither() -> anyhow::Error {
    anyhow!(
        "neither a kind of photo beaker reads (JPEG, PNG, WebP, TIFF, BMP, and camera RAW: {}; export \
         others, such as HEIC, as JPEG) nor what it prints as JSON",
        RAW.join(", ").to_uppercase()
    )
}

/// Reads a photo.
pub fn read(path: &Path) -> Result<Photo> {
    let bytes = fs::read(path).map_err(|error| cannot_read(path, &error.into()))?;
    decode(&bytes, path)
}

/// Decodes the photo at `path`. The decoder is chosen by content. RAW files look like TIFF, so they are
/// known by extension or, if that is not one of a photo, by the large JPEG preview inside. That is what
/// is read of them.
///
/// Pictures made from the photo tell the name in `path`, and that of its folder if there is one.
pub fn decode(bytes: &[u8], path: &Path) -> Result<Photo> {
    let is_plain = || format_of(bytes).is_some_and(|format| format != ImageFormat::Tiff);
    let ordinary = || decode_ordinary(bytes, &exif_of(bytes));
    let photo = if bytes.iter().all(|&byte| byte == 0) {
        // An interrupted copy can leave a file of the right size with nothing in it.
        Err(anyhow!("the file is empty"))
    } else if is_raw(path) {
        decode_raw(bytes)
    } else if is_photo(path) || is_plain() {
        ordinary()
    } else if !may_be_photo(bytes) {
        Err(neither())
    } else {
        match decode_raw(bytes) {
            Err(_) if is_ordinary_tiff(bytes) => ordinary(),
            photo => photo,
        }
    };
    let photo = photo.map_err(|error| cannot_read(path, &error))?;
    Ok(Photo {
        path: path.into(),
        ..photo
    })
}

/// Whether a file that looks like TIFF is a photo in that format. Of a RAW file, the decoder would show a
/// thumbnail.
fn is_ordinary_tiff(bytes: &[u8]) -> bool {
    let blocks = exif_of(bytes);
    let number = |n| tag(&blocks, Tag(exif::Context::Tiff, n))?.get_uint(0);
    let [width, kind, dng_version] = [0x0100, 0x00fe, 0xc612].map(number);
    // The kind is 1 if the first image is a small copy of another one.
    width.is_some() && kind != Some(1) && dng_version.is_none()
}

fn cannot_read(path: &Path, error: &anyhow::Error) -> anyhow::Error {
    anyhow!("cannot read {}: {error}", path.display())
}

impl Item for Source {
    fn memory(&self) -> Result<f64> {
        let file = fs::File::open(&self.path)?;
        let size = file.metadata()?.len() as f64;
        let mut start = Vec::new();
        file.take(1 << 18).read_to_end(&mut start)?;
        let pixels = if let Some(jpeg) = jpeg_header(&start) {
            3.0 * f64::from(jpeg.width) * f64::from(jpeg.height)
        } else {
            // `decode` can hold them twice: as they are in the file, and as RGB with transparency.
            // There is no decoder for RAW files, whose preview takes about twice their size, or less.
            let decoder = ImageReader::open(&self.path)?.into_decoder();
            2.0 * decoder.map_or(size, |decoder| decoder.total_bytes() as f64)
        };
        Ok(size + pixels)
    }
}

/// Decodes a photo; the first of `blocks` that has a tag decides about it.
fn decode_ordinary(mut bytes: &[u8], blocks: &[Exif]) -> Result<Photo> {
    let format = format_of(bytes).context("its content is not JPEG, PNG, WebP, TIFF or BMP")?;
    // An interrupted copy can leave zeros in place of the rest, and the decoder of JPEG takes them for
    // blocks.
    while format == ImageFormat::Jpeg && bytes.last() == Some(&0) {
        bytes = &bytes[..bytes.len() - 1];
    }
    let mut decoder = decoder(bytes, format).map_err(explain)?;
    let (width, height) = decoder.dimensions();
    ensure!(
        u64::from(width) * u64::from(height) <= MOST_PIXELS,
        "{width} x {height} pixels are too many"
    );
    let icc_profile = decoder.icc_profile().ok().flatten();
    let image = DynamicImage::from_decoder(decoder).map_err(explain)?;
    ensure!(
        format != ImageFormat::Jpeg || !is_cut_short(bytes, &image),
        "the file is cut short"
    );
    let (pixels, alpha) = split_alpha(image);
    let orientation = orientation(blocks).unwrap_or(Orientation::NoTransforms);
    Ok(Photo {
        path: PathBuf::new(),
        pixels: upright(pixels, orientation),
        alpha: alpha.map(|alpha| upright(alpha, orientation)),
        icc_profile: icc_profile.filter(|profile| profile.get(16..20) == Some(b"RGB ")),
        exif: exif_for_results(blocks),
        taken: taken(blocks),
        focal_mm: focal_length(blocks),
        place: place(blocks),
    })
}

fn decoder(bytes: &[u8], format: ImageFormat) -> ImageResult<impl ImageDecoder + '_> {
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    // The default limit turns away phone photos of 200 megapixels.
    reader.no_limits();
    reader.into_decoder()
}

fn explain(error: ImageError) -> anyhow::Error {
    match error {
        ImageError::IoError(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            anyhow!("the file is cut short")
        }
        error => error.into(),
    }
}

/// Puts the photo on mid grey if any of it is transparent.
fn split_alpha(image: DynamicImage) -> (RgbImage, Option<GrayImage>) {
    if !image.color().has_alpha() {
        return (image.into_rgb8(), None);
    }
    let image = image.into_rgba8();
    let alpha = GrayImage::from_fn(image.width(), image.height(), |x, y| {
        [image.get_pixel(x, y)[3]].into()
    });
    if alpha.iter().all(|&a| a == 255) {
        return (DynamicImage::from(image).into_rgb8(), None);
    }
    let pixels = RgbImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b, a] = image.get_pixel(x, y).0.map(u32::from);
        [r, g, b]
            .map(|c| ((c * a + 128 * (255 - a) + 127) / 255) as u8)
            .into()
    });
    (pixels, Some(alpha))
}

impl Photo {
    /// A square round a box, with this margin as a share of the box; a rectangle where the photo is too small
    /// for it. Transparent parts show mid grey unless they are to stay `clear`. `None` if the box is outside.
    pub fn crop(&self, bbox: BBox, margin: f32, clear: bool) -> Option<DynamicImage> {
        let (width, height) = self.pixels.dimensions();
        let PixelRect {
            x,
            y,
            width,
            height,
        } = bbox.padded(margin).square_pixels(width, height)?;
        let clear = clear.then(|| self.with_alpha()).flatten();
        Some(match clear {
            Some(pixels) => imageops::crop_imm(&pixels, x, y, width, height)
                .to_image()
                .into(),
            None => imageops::crop_imm(&self.pixels, x, y, width, height)
                .to_image()
                .into(),
        })
    }

    /// The photo as it was before `split_alpha`, if any of it is transparent.
    pub fn with_alpha(&self) -> Option<RgbaImage> {
        let alpha = self.alpha.as_ref()?;
        Some(RgbaImage::from_fn(alpha.width(), alpha.height(), |x, y| {
            let a = alpha.get_pixel(x, y).0[0];
            let bare = |c: u8| 128 + (i32::from(c) - 128) * 255 / i32::from(a.max(1));
            let [r, g, b] = self.pixels.get_pixel(x, y).0;
            let [r, g, b] = [r, g, b].map(|c| bare(c).clamp(0, 255) as u8);
            Rgba([r, g, b, a])
        }))
    }
}

/// Turns the photo the way the camera was held.
fn upright<P>(mut image: ImageBuffer<P, Vec<u8>>, held: Orientation) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8> + 'static,
{
    match held {
        Orientation::NoTransforms => {}
        Orientation::Rotate180 => imageops::rotate180_in_place(&mut image),
        Orientation::FlipHorizontal => imageops::flip_horizontal_in_place(&mut image),
        Orientation::FlipVertical => imageops::flip_vertical_in_place(&mut image),
        Orientation::Rotate90 => return quarter_turn(&image, true, false),
        Orientation::Rotate270 => return quarter_turn(&image, false, true),
        Orientation::Rotate90FlipH => return quarter_turn(&image, false, false),
        Orientation::Rotate270FlipH => return quarter_turn(&image, true, true),
    }
    image
}

/// Swaps rows and columns, and then left and right, or top and bottom, if asked. It goes block by
/// block because `image` goes along the rows of a photo while filling the columns of another, which
/// misses the cache at each pixel and takes longer than decoding.
fn quarter_turn<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    mirror_x: bool,
    mirror_y: bool,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8> + 'static,
{
    const BLOCK: u32 = 64;
    let (width, height) = image.dimensions();
    let mut turned = ImageBuffer::new(height, width);
    for top in (0..height).step_by(BLOCK as usize) {
        for left in (0..width).step_by(BLOCK as usize) {
            for y in top..height.min(top + BLOCK) {
                for x in left..width.min(left + BLOCK) {
                    let to_x = if mirror_x { height - 1 - y } else { y };
                    let to_y = if mirror_y { width - 1 - x } else { x };
                    turned.put_pixel(to_x, to_y, *image.get_pixel(x, y));
                }
            }
        }
    }
    turned
}

fn exif_of(bytes: &[u8]) -> Vec<Exif> {
    lenient(|reader| reader.read_from_container(&mut Cursor::new(bytes)))
        .into_iter()
        .collect()
}

/// Reads EXIF, keeping what can be understood of a damaged block.
fn lenient(read: impl FnOnce(&exif::Reader) -> Result<Exif, exif::Error>) -> Option<Exif> {
    read(exif::Reader::new().continue_on_error(true))
        .or_else(|error| error.distill_partial_result(|_| ()))
        .ok()
}

/// The tag from the first block that has it. Canon CR3 files keep the tags that belong in the EXIF
/// directory in the main one of a separate block.
fn tag(blocks: &[Exif], tag: Tag) -> Option<&Value> {
    let places = [tag, Tag(exif::Context::Tiff, tag.number())];
    blocks.iter().find_map(|block| {
        let mut fields = places.iter().map(|&tag| block.get_field(tag, In::PRIMARY));
        Some(&fields.find_map(|field| field)?.value)
    })
}

fn orientation(blocks: &[Exif]) -> Option<Orientation> {
    let value = tag(blocks, Tag::Orientation)?.get_uint(0)?;
    Orientation::from_exif(value.try_into().ok()?)
}

fn taken(blocks: &[Exif]) -> Option<NaiveDateTime> {
    let ascii = |name| match tag(blocks, name)? {
        Value::Ascii(lines) => lines.first(),
        _ => None,
    };
    let mut time = exif::DateTime::from_ascii(ascii(Tag::DateTimeOriginal)?).ok()?;
    if let Some(fraction) = ascii(Tag::SubSecTimeOriginal) {
        let _ = time.parse_subsec(fraction);
    }
    NaiveDate::from_ymd_opt(time.year.into(), time.month.into(), time.day.into())?.and_hms_nano_opt(
        time.hour.into(),
        time.minute.into(),
        time.second.into(),
        time.nanosecond.unwrap_or(0),
    )
}

/// In millimetres, as the lens has it engraved.
fn focal_length(blocks: &[Exif]) -> Option<f32> {
    match tag(blocks, Tag::FocalLength)? {
        Value::Rational(values) => Some(values.first()?.to_f32()).filter(|f| f.is_normal()),
        _ => None,
    }
}

/// `None` unless both halves make sense: without its hemisphere, a place could be on the other side
/// of the world.
fn place(blocks: &[Exif]) -> Option<Place> {
    let degrees = |value, hemisphere, [positive, negative]: [u8; 2]| {
        let Value::Rational(parts) = tag(blocks, value)? else {
            return None;
        };
        let Value::Ascii(letters) = tag(blocks, hemisphere)? else {
            return None;
        };
        let part = |k| parts.get(k).map_or(0.0, exif::Rational::to_f64);
        let (minutes, seconds) = (part(1), part(2));
        // Also false for 0/0.
        if !(minutes <= 60.0 && seconds <= 60.0) {
            return None;
        }
        let size = parts.first()?.to_f64() + minutes / 60.0 + seconds / 3600.0;
        match letters.first()?.first()?.to_ascii_uppercase() {
            letter if letter == positive => Some(size),
            letter if letter == negative => Some(-size),
            _ => None,
        }
    };
    Place::new(
        degrees(Tag::GPSLatitude, Tag::GPSLatitudeRef, *b"NS")?,
        degrees(Tag::GPSLongitude, Tag::GPSLongitudeRef, *b"EW")?,
    )
}

/// Metadata for pictures made from the upright photo: when, how and by whom it was taken. What
/// describes the file is left out, such as the size, the thumbnail, and the notes of the camera's
/// maker, whose offsets hold only in the original.
fn exif_for_results(blocks: &[Exif]) -> Option<Vec<u8>> {
    use exif::Context::{Gps, Interop, Tiff};
    let mut kept = vec![Field {
        tag: Tag::Orientation,
        ifd_num: In::PRIMARY,
        value: Value::Short(vec![1]),
    }];
    for field in blocks.iter().flat_map(Exif::fields) {
        let tag = match field.tag {
            Tag(Gps | Interop, _) => field.tag,
            // The maker's notes, the size, and places in the photo.
            Tag(_, 0x927c | 0xa002 | 0xa003 | 0x9214 | 0xa214) => continue,
            // CR3 files have these tags in a block of their own.
            Tag(_, n @ (0x829a | 0x829d | 0x8822..=0x8833 | 0x9000..=0x9405 | 0xa000..=0xa500)) => {
                Tag(exif::Context::Exif, n)
            }
            // Description, camera, software, date, artist, copyright, rating, and Windows' tags.
            Tag(
                _,
                n @ (0x010e..=0x0110
                | 0x0131
                | 0x0132
                | 0x013b
                | 0x013c
                | 0x4746
                | 0x8298
                | 0x9c9b..=0x9c9f),
            ) => Tag(Tiff, n),
            _ => continue,
        };
        let is_new = kept.iter().all(|known| known.tag != tag);
        if is_new && field.ifd_num == In::PRIMARY && !matches!(field.value, Value::Unknown(..)) {
            kept.push(Field {
                tag,
                ..field.clone()
            });
        }
    }
    let mut writer = Writer::new();
    kept.iter().for_each(|field| writer.push_field(field));
    let mut block = Cursor::new(Vec::new());
    writer
        .write(&mut block, blocks.first()?.little_endian())
        .ok()?;
    // A JPEG has room for 64 KB, and the encoder does not check.
    Some(block.into_inner()).filter(|block| kept.len() > 1 && block.len() < 65_000)
}

/// What the start of a JPEG says.
struct JpegHeader {
    width: u32,
    height: u32,
    /// Whether the first scan holds all colours at full detail.
    has_one_scan: bool,
    /// Where the compressed pixels start.
    scan: usize,
}

/// `None` if it is no JPEG, or a lossless one, which is how some cameras store RAW data.
fn jpeg_header(jpeg: &[u8]) -> Option<JpegHeader> {
    let (mut at, mut size, mut colours) = (2, None, 0);
    loop {
        let &[0xff, marker, high, low] = jpeg.get(at..at + 4)? else {
            return None;
        };
        let segment = jpeg.get(at + 4..)?;
        match (marker, segment) {
            (0xc0..=0xc2, &[8, h1, h0, w1, w0, n, ..]) => {
                size = Some(([w1, w0], [h1, h0]));
                colours = if marker == 0xc2 { 0 } else { n };
            }
            (0xda, &[n, ..]) => {
                let (width, height) = size?;
                return Some(JpegHeader {
                    width: u16::from_be_bytes(width).into(),
                    height: u16::from_be_bytes(height).into(),
                    has_one_scan: n == colours,
                    scan: at,
                });
            }
            (0xc4 | 0xdb | 0xdd | 0xe0..=0xef | 0xfe, _) => {}
            _ => return None,
        }
        at += 2 + usize::from(u16::from_be_bytes([high, low]));
    }
}

/// Whether more than the end marker is missing of a JPEG that the decoder shows as `image`: it blurs
/// or greys what is not there, and does not tell.
fn is_cut_short(jpeg: &[u8], image: &DynamicImage) -> bool {
    let Some(header) = jpeg_header(jpeg) else {
        return false;
    };
    let mut pairs = jpeg[header.scan..].windows(2);
    if pairs.rposition(|pair| pair == [0xff, 0xd9]).is_some() {
        return false;
    }
    // At a sudden end the decoder drops the row of blocks it is in, and at the marker it fills the
    // row up. So the two agree only where nothing is missing.
    let ended = [jpeg, b"\xff\xd9"].concat();
    let again = decoder(&ended, ImageFormat::Jpeg).and_then(DynamicImage::from_decoder);
    !header.has_one_scan || again.ok().as_ref() != Some(image)
}

/// Reads the largest JPEG inside a RAW file. RAW formats differ in how they point to it, but all
/// store it in one piece.
fn decode_raw(bytes: &[u8]) -> Result<Photo> {
    let (jpeg, header) = bytes
        .windows(3)
        .enumerate()
        .filter(|(_, start)| *start == [0xff, 0xd8, 0xff])
        .filter_map(|(at, _)| Some((&bytes[at..], jpeg_header(&bytes[at..])?)))
        .max_by_key(|(_, header)| header.width * header.height)
        .context("this RAW file has no JPEG preview; export it as JPEG")?;
    ensure!(
        header.width.max(header.height) >= LEAST_PREVIEW,
        "this RAW file has only a small preview ({} x {}); export it as JPEG",
        header.width,
        header.height
    );
    let mut blocks = exif_of(jpeg);
    blocks.extend(raw_exif(bytes));
    decode_ordinary(jpeg, &blocks)
}

/// The metadata of a RAW file. Most are TIFF files, some with a magic number of their own; a CR3 file
/// has boxes that each hold a small TIFF file.
fn raw_exif(bytes: &[u8]) -> Vec<Exif> {
    let tiffs = if bytes.get(4..12) == Some(CR3) {
        let boxed = |name| {
            let start = bytes.windows(4).position(|here| here == name)? + 4;
            Some(bytes[start..].chunks(1 << 16).next()?.to_vec())
        };
        // The main tags, those of EXIF, and the place.
        [boxed(b"CMT1"), boxed(b"CMT2"), boxed(b"CMT4")]
    } else {
        [Some(bytes.to_vec()), None, None]
    };
    let read = |mut tiff: Vec<u8>| {
        match tiff.get(..2)? {
            b"II" => tiff.splice(2..4, [42, 0]),
            b"MM" => tiff.splice(2..4, [0, 42]),
            _ => return None,
        };
        lenient(|reader| reader.read_raw(tiff))
    };
    tiffs.into_iter().flatten().filter_map(read).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mark::Origin;
    use image::codecs::jpeg::JpegEncoder;
    use image::{ImageEncoder, Luma, Rgb};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use tempfile::{tempdir, TempDir};

    // --- find ---

    fn folder(files: &[&str]) -> TempDir {
        let folder = tempdir().unwrap();
        for file in files {
            let path = folder.path().join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "").unwrap();
        }
        folder
    }

    /// Finds with arguments below `folder` and an output folder `out`.
    fn find_in(folder: &TempDir, arguments: &[&str], recursive: bool) -> Found {
        let inside = arguments.iter().map(|name| folder.path().join(name));
        let arguments: Vec<PathBuf> = inside.collect();
        let out = folder.path().join("out");
        find(&arguments, recursive, Some(&out), None, &Watch::default()).unwrap()
    }

    fn relative(found: &Found) -> Vec<String> {
        let name = |photo: &Source| photo.relative.to_str().unwrap().replace('\\', "/");
        found.photos.iter().map(name).collect()
    }

    fn left_out(found: &Found, why: Why) -> Vec<String> {
        let files = found.left_out.iter().filter(|(_, is)| **is == why);
        let name = |path: &PathBuf| text(path.file_name().unwrap());
        files.map(|(path, _)| name(path)).collect()
    }

    #[test]
    fn photos_come_in_the_order_given_and_by_natural_name() {
        let names = [
            "day/IMG_10.jpg",
            "day/IMG_2.JPG",
            "day/IMG_2-1.jpg",
            "day/img_3.png",
            "day/IMG_002.tif",
            "day/notes.txt",
            "z.jpg",
            "a.jpg",
        ];
        let sorted = [
            "IMG_2.JPG",
            "IMG_002.tif",
            "IMG_2-1.jpg",
            "img_3.png",
            "IMG_10.jpg",
        ];
        let folder = folder(&names);
        let found = find_in(&folder, &["z.jpg", "day", "a.jpg"], false);
        assert_eq!(relative(&found)[1..6], sorted);
        assert_eq!(relative(&found)[0], "z.jpg");
        assert_eq!(relative(&found).pop().unwrap(), "a.jpg");
        assert_eq!(found.photos[1].path, folder.path().join("day/IMG_2.JPG"));
        assert!(found.problems.is_empty());
        assert_eq!(relative(&find_in(&folder, &["day/*"], false)), sorted);
    }

    #[test]
    fn a_search_that_is_stopped_fails() {
        let folder = folder(&["a.jpg", "b.jpg"]);
        let checking = Event::Checking { done: 1, all: 2 };
        for last in [Event::Searching { photos: 0 }, checking] {
            let stop = AtomicBool::new(false);
            let watch = Watch {
                tell: &|event| {
                    stop.fetch_or(event == last, Ordering::Relaxed);
                },
                stop: &stop,
            };
            let found = find(&[folder.path().into()], false, None, None, &watch);
            assert_eq!(found.unwrap_err().to_string(), "stopped");
        }
    }

    #[test]
    fn a_search_that_waits_for_lines_can_be_stopped() {
        let (silent, _writer) = io::pipe().unwrap();
        let stop = AtomicBool::new(false);
        let watch = Watch {
            stop: &stop,
            ..Watch::default()
        };
        let found = thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(WAKE / 2);
                stop.store(true, Ordering::Relaxed);
            });
            find(&["-".into()], false, None, Some(Box::new(silent)), &watch)
        });
        assert_eq!(found.unwrap_err().to_string(), "stopped");
    }

    #[cfg(unix)]
    #[test]
    fn each_photo_comes_once() {
        let folder = folder(&["day/a.jpg", "day/b.jpg"]);
        std::os::unix::fs::symlink(folder.path().join("day/b.jpg"), folder.path().join("b.jpg"))
            .unwrap();
        let arguments = ["b.jpg", "day", "day/../day/a.jpg", "day/*.jpg", "day"];
        let found = find_in(&folder, &arguments, false);
        assert_eq!(relative(&found), ["b.jpg", "a.jpg"]);
        assert!(found.problems.is_empty(), "{:?}", found.problems);
    }

    #[cfg(unix)]
    #[test]
    fn subfolders_are_searched_only_with_recursive_and_some_never() {
        let folder = folder(&[
            "day/a.jpg",
            "day/x/b.jpg",
            "day/x/y/c.jpg",
            "day/._a.jpg",
            "day/.trash/d.jpg",
            "elsewhere/e.jpg",
            "out/f.jpg",
        ]);
        let found = find_in(&folder, &["day"], false);
        assert_eq!(relative(&found), ["a.jpg"]);
        let below = ["a.jpg", "x/b.jpg", "x/y/c.jpg"];
        assert_eq!(relative(&find_in(&folder, &["day"], true)), below);
        assert_eq!(relative(&find_in(&folder, &["day/**/*.jpg"], false)), below);
        let all = find_in(&folder, &[""], true);
        assert_eq!(
            relative(&all),
            [
                "day/a.jpg",
                "day/x/b.jpg",
                "day/x/y/c.jpg",
                "elsewhere/e.jpg"
            ]
        );
        // The output folder is searched when it is named.
        assert_eq!(relative(&find_in(&folder, &["out"], false)), ["f.jpg"]);
    }

    #[test]
    fn a_folder_comes_whole_after_the_photo_of_its_name() {
        let folder = folder(&["a/b.jpg", "a/z.jpg", "a.jpg", "a-1.jpg"]);
        assert_eq!(
            relative(&find_in(&folder, &[""], true)),
            ["a.jpg", "a/b.jpg", "a/z.jpg", "a-1.jpg"]
        );
    }

    #[test]
    fn patterns_go_level_by_level() {
        let folder = folder(&[
            "day/a.jpg",
            "day/b.JPG",
            "day/x/a.jpg",
            "day/x/y/a.jpg",
            "day/.trash/a.jpg",
            "day/x.txt",
        ]);
        let matches = |pattern| find_in(&folder, &[pattern], false);
        assert_eq!(relative(&matches("day/*.jpg")), ["a.jpg"]);
        assert_eq!(relative(&matches("day/*/a.*")), ["x/a.jpg"]);
        assert_eq!(relative(&matches("day/?")), ["x/a.jpg"]);
        assert_eq!(relative(&matches("day/.t*/*")), [".trash/a.jpg"]);
        assert_eq!(relative(&matches("d*/**/y/*")), ["day/x/y/a.jpg"]);
        let all = ["a.jpg", "b.JPG", "x/a.jpg", "x/y/a.jpg"];
        assert_eq!(relative(&matches("day/**")), all);
        assert_eq!(relative(&matches("day/**/*")), all);
    }

    #[test]
    fn a_leading_dot_is_no_folder_to_keep() {
        // Tests run in the package's folder, and the example photos are beside it.
        let pattern = ["./../example*.jpg".into()];
        let found = find(&pattern, false, None, None, &Watch::default()).unwrap();
        assert!(
            relative(&found).iter().any(|name| name == "example.jpg"),
            "{found:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_name_that_is_not_unicode_is_found() {
        use std::os::unix::ffi::OsStrExt;
        let folder = folder(&["a.jpg"]);
        let odd = folder.path().join(OsStr::from_bytes(b"a\xff.jpg"));
        fs::write(&odd, "").unwrap();
        for argument in ["", "*", "**/a*.jpg"] {
            let found = find_in(&folder, &[argument], false);
            assert_eq!(found.photos.len(), 2, "{argument}");
            assert_eq!(found.photos[1].path, odd);
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_folders_are_followed() {
        let folder = folder(&["day/z.jpg", "elsewhere/e.jpg"]);
        let link = folder.path().join("day/card");
        std::os::unix::fs::symlink(folder.path().join("elsewhere"), link).unwrap();
        for pattern in ["day", "day/**", "day/**/*.jpg"] {
            let found = find_in(&folder, &[pattern], true);
            assert_eq!(relative(&found), ["card/e.jpg", "z.jpg"], "{pattern}");
        }
        let found = find_in(&folder, &["day/*/*.jpg"], false);
        assert_eq!(relative(&found), ["card/e.jpg"]);
        // A photo is found where it is, though the link comes first by name.
        let found = find_in(&folder, &[""], true);
        assert_eq!(relative(&found), ["day/z.jpg", "elsewhere/e.jpg"]);
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_in_a_circle_come_to_an_end() {
        let folder = folder(&["day/a.jpg", "day/x/b.jpg"]);
        for name in ["day/1", "day/2", "day/x/3"] {
            std::os::unix::fs::symlink(folder.path(), folder.path().join(name)).unwrap();
        }
        for argument in ["day", "day/**/*.jpg", "day/**"] {
            let found = find_in(&folder, &[argument], true);
            assert_eq!(relative(&found), ["a.jpg", "x/b.jpg"], "{argument}");
        }
    }

    #[test]
    fn what_beaker_made_is_left_out_beside_its_photo() {
        let folder = folder(&[
            "day/a.jpg",
            "day/a_cutout.png",
            "day/x.jpg",
            "day/x_cutout.png",
            "late/a.jpg",
        ]);
        let path = |name: &str| folder.path().join(name);
        // By their marks, whatever the names.
        for (file, photo) in [
            ("day/x_cutout.png", "day/x.jpg"),
            ("day/head.png", "day/x.jpg"),
            ("crops/a.jpg", "day/a.jpg"),
            ("crops/gone.jpg", "day/gone.jpg"),
        ] {
            fs::create_dir_all(parent(&path(file))).unwrap();
            let origin = Origin::new(Some(&path(file)), &path(photo), None);
            fs::write(path(file), origin.mark(b"")).unwrap();
        }
        let all = ["day/a.jpg", "day/a_cutout.png", "day/x.jpg"];
        let results = ["a.jpg", "head.png", "x_cutout.png"];
        for arguments in [
            &["day", "crops"][..],
            &["**/*.*g"],
            &[
                "crops/gone.jpg",
                "crops/a.jpg",
                "day/head.png",
                "day/a.jpg",
                "day/a_cutout.png",
                "day/x.jpg",
                "day/x_cutout.png",
            ],
        ] {
            let found = find_in(&folder, arguments, false);
            let mut photos: Vec<String> = found
                .photos
                .iter()
                .map(|photo| photo.path.strip_prefix(folder.path()).unwrap())
                .map(|path| path.to_str().unwrap().replace('\\', "/"))
                .collect();
            photos.sort();
            photos.retain(|photo| photo != "late/a.jpg");
            assert_eq!(photos, [&["crops/gone.jpg"], &all[..]].concat());
            assert_eq!(left_out(&found, Why::Made), results);
        }
        // Without their photos they are photos like others; `late/a.jpg` is another one.
        let found = find_in(&folder, &["day/head.png", "crops", "late"], false);
        assert_eq!(relative(&found), ["head.png", "a.jpg", "gone.jpg", "a.jpg"]);
        assert!(found.left_out.is_empty());
    }

    #[test]
    fn a_result_that_took_the_place_of_its_photo_is_a_photo() {
        let folder = folder(&["b.jpg"]);
        let photo = folder.path().join("a.jpg");
        fs::write(&photo, Origin::new(Some(&photo), &photo, None).mark(b"")).unwrap();
        assert_eq!(
            relative(&find_in(&folder, &[""], false)),
            ["a.jpg", "b.jpg"]
        );
    }

    #[test]
    fn a_collage_is_left_out_beside_photos() {
        let folder = folder(&["a.jpg"]);
        let collage = folder.path().join("collage.png");
        fs::write(collage, Origin::many().mark(b"")).unwrap();
        for arguments in [&[""][..], &["collage.png", "a.jpg"]] {
            assert_eq!(relative(&find_in(&folder, arguments, false)), ["a.jpg"]);
        }
        let found = find_in(&folder, &["collage.png"], false);
        assert_eq!(relative(&found), ["collage.png"]);
    }

    #[test]
    fn what_lines_say_of_no_photo_decides_nothing_about_the_photos() {
        let folder = folder(&["a.CR2", "birds.jsonl"]);
        let path = |name: &str| folder.path().join(name);
        let crop = path("b_crop.jpg");
        let mark = Origin::new(Some(&crop), &path("b.jpg"), None).mark(b"");
        fs::write(&crop, mark).unwrap();
        let line = |name, error| serde_json::json!({"photo": path(name), "error": error});
        let lines = [
            line("a.jpg", Some("no such file or folder")),
            line("b.jpg", Some("no such file or folder")),
            line("birds.jsonl", Some("line 3 is broken")),
            line("a.CR2", None),
            line("b_crop.jpg", None),
        ];
        let lines = lines.map(|line| line.to_string()).concat();
        let input = Box::new(Cursor::new(lines));
        let mut found = find(&["-".into()], false, None, Some(input), &Watch::default()).unwrap();
        assert_eq!(relative(&found), ["a.CR2", "b_crop.jpg"]);
        assert_eq!((found.problems.len(), found.known.len()), (3, 5));
        assert_eq!(found.problems[2].1.to_string(), "line 3 is broken");
        found.photos.remove(0);
        found.keep_shots(None);
        assert_eq!(relative(&found), ["b_crop.jpg"]);
        // Nobody reads standard input unasked.
        let found = find(&["-".into()], false, None, None, &Watch::default()).unwrap();
        assert!(found.problems[0].1.to_string().contains("no such file"));
    }

    #[test]
    fn lines_also_name_photos_from_the_folder_of_their_file() {
        let folder = folder(&["day/b/a.jpg", "birds.jsonl"]);
        let line = r#"{"photo":"day/b/a.jpg","relative":"b/a.jpg","width":600}{"photo":"-"}"#;
        fs::write(folder.path().join("birds.jsonl"), line).unwrap();
        let found = find_in(&folder, &["birds.jsonl"], false);
        let photo = folder.path().join("day/b/a.jpg");
        assert_eq!(found.photos[0].path, photo);
        assert_eq!(found.photos[0].relative, Path::new("b/a.jpg"));
        assert_eq!(found.known[&photo].width, Some(600));
        let [(name, problem)] = &found.problems[..] else {
            panic!("{:?}", found.problems);
        };
        assert_eq!(name, INPUT);
        assert!(problem.to_string().contains("standard input"), "{problem}");

        // This one is also where the tests run.
        let folder = self::folder(&["example.jpg", "day/birds.jsonl"]);
        let lines = folder.path().join("day/birds.jsonl");
        fs::write(lines, r#"{"photo":"../example.jpg"}"#).unwrap();
        let found = find_in(&folder, &["day/birds.jsonl"], false);
        assert!(Path::new("../example.jpg").exists());
        assert!(found.photos[0].path.starts_with(folder.path()));
    }

    /// What `lines` gives for arguments below `folder`, and how many it promised.
    fn lines_in(folder: &TempDir, arguments: &[&str], input: &str) -> (Option<usize>, Vec<String>) {
        let place = |name: &&str| match *name {
            INPUT => INPUT.into(),
            name => folder.path().join(name),
        };
        let arguments: Vec<PathBuf> = arguments.iter().map(place).collect();
        let mut input: Option<Input> = Some(Box::new(Cursor::new(input.to_string())));
        let lines = lines(&arguments, &mut input, &Watch::default())
            .unwrap()
            .unwrap();
        let count = lines.count;
        let told = lines.map(|line| match line {
            Ok(record) => record.photo.replace('\\', "/"),
            Err((name, problem)) => format!(
                "{}: {problem}",
                name_of(Path::new(&name).file_name().unwrap().as_ref())
            ),
        });
        (count, told.collect())
    }

    #[test]
    fn lines_come_one_by_one_and_all_of_them() {
        let folder = folder(&["day/a.jpg"]);
        let write = |name: &str, lines: &str| fs::write(folder.path().join(name), lines).unwrap();
        write("day/two.jsonl", r#"{"photo":"a.jpg"}{"photo":"a.jpg"}"#);
        write("broken.jsonl", "{\"photo\":\"b.jpg\"}\noops");
        write(
            "elsewhere.jsonl",
            r#"{"photo":"x/a.jpg"}{"photo":"x/b.jpg"}"#,
        );
        let a = folder.path().join("day/a.jpg").display().to_string();
        let a = a.replace('\\', "/");
        let broken = "broken.jsonl: line 2 is broken, so nothing from there on counts: expected value at column 1";
        let files = ["day/two.jsonl", "broken.jsonl", "elsewhere.jsonl"];
        let (count, told) = lines_in(&folder, &files, "");
        assert_eq!(
            (count, &told[..4]),
            (
                Some(5),
                &[a.clone(), a.clone(), "b.jpg".into(), broken.into()][..]
            )
        );
        assert!(
            told[4].starts_with("elsewhere.jsonl: none of the 2 photos"),
            "{told:?}"
        );
        let (count, told) = lines_in(
            &folder,
            &["-", "day/two.jsonl", "-"],
            r#"{"photo":"c.jpg"}"#,
        );
        assert_eq!((count, told), (None, vec!["c.jpg".into(), a.clone(), a]));
    }

    #[test]
    fn a_photo_among_the_arguments_leaves_the_input_as_it_was() {
        let folder = folder(&["a.jpg", "birds.jsonl"]);
        let photo = b"\xff\xd8\xff\xe0 and more";
        for (arguments, bytes) in [
            (&["-"][..], &photo[..]),
            (&["a.jpg", "-"], b"{}"),
            (&["birds.jsonl", ""], b""),
        ] {
            let place = |name: &&str| {
                if *name == INPUT {
                    INPUT.into()
                } else {
                    folder.path().join(name)
                }
            };
            let arguments: Vec<PathBuf> = arguments.iter().map(place).collect();
            let mut input: Option<Input> = Some(Box::new(Cursor::new(bytes.to_vec())));
            assert!(lines(&arguments, &mut input, &Watch::default())
                .unwrap()
                .is_none());
            let mut rest = Vec::new();
            input.unwrap().read_to_end(&mut rest).unwrap();
            assert_eq!(rest, bytes);
        }
    }

    #[test]
    fn the_folder_for_results_is_left_out_unless_named() {
        let folder = folder(&["day/a.jpg", "out/b.jpg", "out/x/c.jpg"]);
        let found = find_in(&folder, &[""], true);
        assert_eq!(relative(&found), ["day/a.jpg"]);
        assert_eq!(left_out(&found, Why::InResults), ["b.jpg", "c.jpg"]);
        assert_eq!(relative(&find_in(&folder, &["out/x"], true)), ["c.jpg"]);
        let found = find_in(&folder, &["out", "out/b.jpg"], true);
        assert_eq!(relative(&found), ["b.jpg", "x/c.jpg"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_leads_nowhere_is_not_passed_over() {
        let folder = folder(&["a.jpg"]);
        std::os::unix::fs::symlink("gone.jpg", folder.path().join("b.jpg")).unwrap();
        let found = find_in(&folder, &[""], false);
        assert_eq!(relative(&found), ["a.jpg", "b.jpg"]);
    }

    #[test]
    fn a_raw_file_gives_way_to_the_jpeg_beside_it() {
        let folder = folder(&["a.CR2", "a.JPG", "b.CR2", "sub/a.nef"]);
        let found = find_in(&folder, &[""], true);
        assert_eq!(relative(&found), ["a.JPG", "b.CR2", "sub/a.nef"]);
        assert_eq!(left_out(&found, Why::Twin), ["a.CR2"]);
        let found = find_in(&folder, &["*.CR2"], false);
        assert_eq!(relative(&found), ["a.CR2", "b.CR2"]);
        let found = find_in(&folder, &["a.CR2", "a.JPG"], false);
        assert_eq!(relative(&found), ["a.JPG"], "also when both are named");
        fs::write(folder.path().join("a"), b"\xff\xd8\xff").unwrap();
        let found = find_in(&folder, &["a", "a.JPG"], false);
        assert_eq!(relative(&found), ["a", "a.JPG"], "this is no RAW file");
    }

    #[test]
    fn a_raw_file_does_not_give_way_to_what_beaker_made() {
        let folder = folder(&["a.CR2", "b.CR2"]);
        let path = |name: &str| folder.path().join(name);
        // The last one comes from another folder.
        for (file, photo) in [
            ("a.png", "a.CR2"),
            ("a.jpg", "a.CR2"),
            ("b.png", "card/b.CR2"),
        ] {
            let origin = Origin::new(Some(&path(file)), &path(photo), None);
            fs::write(path(file), origin.mark(b"")).unwrap();
        }
        for arguments in [&[""][..], &["*.CR2", "*.jpg", "*.png"]] {
            let mut found = find_in(&folder, arguments, false);
            found.keep_shots(None);
            assert_eq!(relative(&found), ["a.CR2", "b.CR2"]);
            assert_eq!(left_out(&found, Why::Made), ["a.jpg", "a.png", "b.png"]);
        }
    }

    #[test]
    fn kinds_that_beaker_cannot_read_are_noted() {
        let folder = folder(&[
            "a.jpg",
            "a.HEIC",
            "b.HEIC",
            "c.avif",
            "c.txt",
            "only/d.heic",
        ]);
        let found = find_in(&folder, &["", "*"], false);
        assert_eq!(relative(&found), ["a.jpg"]);
        assert_eq!(
            left_out(&found, Why::Unreadable),
            ["b.HEIC", "c.avif", "d.heic"]
        );
        assert_eq!(left_out(&found, Why::Twin), ["a.HEIC"], "exported already");
        fs::write(folder.path().join("lines"), r#"{"photo":"b.HEIC"}"#).unwrap();
        assert_eq!(relative(&find_in(&folder, &["lines"], false)), ["b.HEIC"]);
        let found = find_in(&folder, &["only"], false);
        assert_eq!(found.problems.len(), 1);
        assert_eq!(left_out(&found, Why::Unreadable), ["d.heic"]);
    }

    #[test]
    fn what_leads_to_nothing_is_a_problem_and_the_rest_goes_on() {
        let folder = folder(&["a.jpg", "b.heic", "empty/x.txt", "outer/inner/c.jpg"]);
        let arguments = [
            "missing.jpg",
            "b.heic",
            "empty",
            "outer",
            "*.png",
            "a[.jpg",
            "a.jpg",
        ];
        let found = find_in(&folder, &arguments, false);
        assert_eq!(relative(&found), ["a.jpg"]);
        let problems: Vec<String> = found
            .problems
            .iter()
            .map(|(argument, problem)| {
                let name = Path::new(argument).file_name().unwrap().to_str().unwrap();
                format!("{name}: {problem}")
            })
            .collect();
        let expected = [
            "missing.jpg: no such file or folder",
            "b.heic: neither a kind of photo beaker reads (JPEG",
            "empty: no photos in this folder",
            "outer: no photos in this folder itself",
            "*.png: no photos match this pattern",
            "a[.jpg: no such file, nor a valid pattern",
        ];
        assert_eq!(problems.len(), expected.len(), "{problems:?}");
        for (problem, expected) in problems.iter().zip(expected) {
            assert!(problem.starts_with(expected), "{problem}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_subfolder_is_reported_and_the_rest_found() {
        use std::os::unix::fs::PermissionsExt;
        let folder = folder(&["a.jpg", "locked/b.jpg", "x/c.jpg"]);
        let locked = folder.path().join("locked");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let as_root = fs::read_dir(&locked).is_ok();
        let arguments = ["", "**/*.jpg", "**/*"];
        let searches = arguments.map(|argument| find_in(&folder, &[argument], true));
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        for found in searches.iter().filter(|_| !as_root) {
            assert_eq!(relative(found), ["a.jpg", "x/c.jpg"]);
            assert_eq!(found.problems.len(), 1, "{:?}", found.problems);
            let (argument, problem) = &found.problems[0];
            assert!(argument.ends_with("locked"));
            assert!(problem.to_string().contains("Permission denied"));
        }
    }

    #[test]
    fn names_with_wildcards_are_files_first() {
        // Windows allows brackets, but no stars
        let folder = folder(&["a[1].jpg", "a1.jpg", "[2024]/d.jpg", "2/d.jpg"]);
        let found = find_in(&folder, &["a[1].jpg", "[2024]/*.jpg"], false);
        assert_eq!(relative(&found), ["a[1].jpg", "d.jpg"]);
        assert!(found.problems.is_empty());
    }

    // --- read ---

    /// Left half red, right half blue.
    fn red_blue(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, _| {
            Rgb(if x < width / 2 {
                [250, 10, 10]
            } else {
                [10, 10, 250]
            })
        })
    }

    fn jpeg(pixels: &RgbImage) -> Vec<u8> {
        let mut bytes = Vec::new();
        let encoder = JpegEncoder::new_with_quality(&mut bytes, 95);
        pixels.write_with_encoder(encoder).unwrap();
        bytes
    }

    fn png<P>(pixels: &ImageBuffer<P, Vec<P::Subpixel>>, icc_profile: Vec<u8>) -> Vec<u8>
    where
        P: image::PixelWithColorType,
        [P::Subpixel]: image::EncodableLayout,
    {
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
        encoder.set_icc_profile(icc_profile).unwrap();
        pixels.write_with_encoder(encoder).unwrap();
        bytes
    }

    fn ascii(tag: Tag, text: &str) -> Field {
        let value = Value::Ascii(vec![text.into()]);
        let ifd_num = In::PRIMARY;
        Field {
            tag,
            ifd_num,
            value,
        }
    }

    fn turned(orientation: u16) -> Field {
        Field {
            tag: Tag::Orientation,
            ifd_num: In::PRIMARY,
            value: Value::Short(vec![orientation]),
        }
    }

    fn exif_block(fields: &[Field], little_endian: bool) -> Vec<u8> {
        let mut writer = Writer::new();
        fields.iter().for_each(|field| writer.push_field(field));
        let mut block = Cursor::new(Vec::new());
        writer.write(&mut block, little_endian).unwrap();
        block.into_inner()
    }

    fn with_exif(jpeg: &[u8], fields: &[Field]) -> Vec<u8> {
        let block = [b"Exif\0\0", &exif_block(fields, false)[..]].concat();
        let length = (block.len() as u16 + 2).to_be_bytes();
        [&jpeg[..2], &[0xff, 0xe1], &length, &block, &jpeg[2..]].concat()
    }

    fn read_bytes(name: &str, bytes: &[u8]) -> Result<Photo> {
        let folder = tempdir().unwrap();
        let path = folder.path().join(name);
        fs::write(&path, bytes).unwrap();
        read(&path)
    }

    fn time(fraction_ms: u32) -> Option<NaiveDateTime> {
        NaiveDate::from_ymd_opt(2025, 7, 25)?.and_hms_milli_opt(15, 14, 38, fraction_ms)
    }

    fn is_red(pixels: &RgbImage, x: u32, y: u32) -> bool {
        let [r, _, b] = pixels.get_pixel(x, y).0;
        r > 200 && b < 60
    }

    #[test]
    fn a_turned_photo_is_read_upright_with_its_time() {
        let bytes = with_exif(
            &jpeg(&red_blue(32, 16)),
            &[
                turned(6),
                ascii(Tag::DateTimeOriginal, "2025:07:25 15:14:38"),
                ascii(Tag::SubSecTimeOriginal, "07"),
            ],
        );
        // The extension is wrong on purpose.
        let photo = read_bytes("a.png", &bytes).unwrap();
        assert_eq!(photo.pixels.dimensions(), (16, 32));
        assert!(is_red(&photo.pixels, 8, 2) && !is_red(&photo.pixels, 8, 30));
        assert_eq!(photo.taken, time(70));
        assert!(photo.alpha.is_none());
    }

    #[test]
    fn all_orientations_agree_with_the_image_crate() {
        let pixels = RgbImage::from_fn(70, 41, |x, y| Rgb([x as u8, y as u8, 0]));
        for held in (1..=8).filter_map(Orientation::from_exif) {
            let mut expected = DynamicImage::from(pixels.clone());
            expected.apply_orientation(held);
            let turned = upright(pixels.clone(), held);
            assert!(turned == expected.into_rgb8(), "{held:?}");
        }
    }

    #[test]
    fn a_senseless_time_or_orientation_is_no_error() {
        let fields = [
            turned(0),
            ascii(Tag::DateTimeOriginal, "0000:00:00 00:00:00"),
        ];
        let photo = read_bytes("a.jpg", &with_exif(&jpeg(&red_blue(32, 16)), &fields)).unwrap();
        assert_eq!(photo.pixels.dimensions(), (32, 16));
        assert_eq!(photo.taken, None);
    }

    /// The four tags of a place. `context` is where they are.
    fn gps(context: exif::Context, refs: [&str; 2], parts: [[(u32, u32); 3]; 2]) -> Vec<Field> {
        let field = |number, value| Field {
            tag: Tag(context, number),
            ifd_num: In::PRIMARY,
            value,
        };
        let letter = |k: usize| Value::Ascii(vec![refs[k].into()]);
        let numbers = |k: usize| Value::Rational(parts[k].map(exif::Rational::from).to_vec());
        vec![
            field(1, letter(0)),
            field(2, numbers(0)),
            field(3, letter(1)),
            field(4, numbers(1)),
        ]
    }

    const SYDNEY: [[(u32, u32); 3]; 2] =
        [[(33, 1), (513, 10), (0, 1)], [(151, 1), (12, 1), (36, 1)]];

    fn place_of(refs: [&str; 2], parts: [[(u32, u32); 3]; 2]) -> Option<(f64, f64)> {
        let fields = gps(exif::Context::Gps, refs, parts);
        let photo = read_bytes("a.jpg", &with_exif(&jpeg(&red_blue(32, 16)), &fields)).unwrap();
        let round = |degrees: f64| (degrees * 1000.0).round() / 1000.0;
        photo.place.map(|p| (round(p.latitude), round(p.longitude)))
    }

    #[test]
    fn a_place_is_in_its_hemisphere() {
        for (refs, place) in [
            (["S", "E"], (-33.855, 151.21)),
            (["N", "W"], (33.855, -151.21)),
            (["s", "e"], (-33.855, 151.21)),
        ] {
            assert_eq!(place_of(refs, SYDNEY), Some(place), "{refs:?}");
        }
    }

    #[test]
    fn a_senseless_place_is_none() {
        let zero = [[(0, 1); 3]; 2];
        let off = |latitude, longitude| {
            let part = |degrees| [degrees, (0, 1), (0, 1)];
            [part(latitude), part(longitude)]
        };
        for (refs, parts) in [
            (["N", "E"], zero),
            (["N", "E"], [[(0, 0); 3]; 2]),
            (["N", "E"], off((91, 1), (5, 1))),
            (["N", "E"], off((52, 1), (181, 1))),
            (["N", "E"], off((52, 1), (5, 0))),
            (["N", "E"], [[(52, 1), (99, 1), (0, 1)], SYDNEY[1]]),
            (["", "E"], SYDNEY),
            (["?", "E"], SYDNEY),
            (["E", "N"], SYDNEY),
        ] {
            assert_eq!(place_of(refs, parts), None, "{refs:?} {parts:?}");
        }
        assert_eq!(place_of(["N", "E"], off((0, 1), (9, 1))), Some((0.0, 9.0)));
        assert_eq!(Place::new(f64::NAN, 5.0), None);
    }

    #[test]
    fn transparency_shows_mid_grey_and_is_kept() {
        let pixels =
            image::RgbaImage::from_fn(3, 1, |x, _| Rgba([200, 0, 100, [0, 128, 255][x as usize]]));
        let photo = read_bytes("a.png", &png(&pixels, vec![])).unwrap();
        let expected = [128, 128, 128, 164, 64, 114, 200, 0, 100];
        assert_eq!(photo.pixels.into_raw(), expected);
        assert_eq!(photo.alpha.unwrap().into_raw(), [0, 128, 255]);

        let opaque = image::RgbaImage::from_pixel(2, 2, Rgba([1, 2, 3, 255]));
        let photo = read_bytes("a.png", &png(&opaque, vec![])).unwrap();
        assert_eq!(photo.pixels.get_pixel(1, 1).0, [1, 2, 3]);
        assert!(photo.alpha.is_none());
    }

    #[test]
    fn grey_and_16_bits_become_8_bit_rgb() {
        let grey = ImageBuffer::from_pixel(2, 2, Luma([0x8080_u16]));
        let photo = read_bytes("a.png", &png(&grey, vec![])).unwrap();
        assert_eq!(photo.pixels.get_pixel(0, 0).0, [128, 128, 128]);
        let deep = ImageBuffer::from_pixel(2, 2, Rgb([0_u16, 0x4040, 0xffff]));
        let photo = read_bytes("a.png", &png(&deep, vec![])).unwrap();
        assert_eq!(photo.pixels.get_pixel(0, 0).0, [0, 64, 255]);
    }

    #[test]
    fn only_an_rgb_profile_is_kept() {
        let profile = |space: &[u8]| [&[0; 16], space, &[0; 108]].concat();
        for (space, kept) in [(b"RGB ", true), (b"GRAY", false), (b"CMYK", false)] {
            let bytes = png(&red_blue(4, 4), profile(space));
            let photo = read_bytes("a.png", &bytes).unwrap();
            assert_eq!(photo.icc_profile, kept.then(|| profile(space)));
        }
    }

    #[test]
    fn a_cmyk_jpeg_has_the_right_colours() {
        // Red, written by Pillow, which like Photoshop stores the inks inverted.
        let bytes =
            b"\xff\xd8\xff\xee\0\x0e\x41\x64\x6f\x62\x65\0\x64\0\0\0\0\0\xff\xdb\0\x43\0\x03\x02\
            \x02\x03\x02\x02\x03\x03\x03\x03\x04\x03\x03\x04\x05\x08\x05\x05\x04\x04\x05\x0a\x07\
            \x07\x06\x08\x0c\x0a\x0c\x0c\x0b\x0a\x0b\x0b\x0d\x0e\x12\x10\x0d\x0e\x11\x0e\x0b\x0b\
            \x10\x16\x10\x11\x13\x14\x15\x15\x15\x0c\x0f\x17\x18\x16\x14\x18\x12\x14\x15\x14\xff\
            \xc0\0\x14\x08\0\x08\0\x08\x04\x43\x11\0\x4d\x11\0\x59\x11\0\x4b\x11\0\xff\xc4\0\x14\
            \0\x01\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x09\xff\xc4\0\x14\x10\x01\0\0\0\0\0\0\0\0\0\0\0\
            \0\0\0\0\0\xff\xda\0\x0e\x04\x43\0\x4d\0\x59\0\x4b\0\0\x3f\0\x54\xc5\x50\xaa\x2a\x6f\
            \xff\xd9";
        let photo = read_bytes("a.jpg", bytes).unwrap();
        let [r, g, b] = photo.pixels.get_pixel(4, 4).0;
        assert!(r > 250 && g < 5 && b < 5, "{r} {g} {b}");
    }

    #[test]
    fn errors_name_the_file_and_the_reason() {
        let whole = with_exif(&jpeg(&red_blue(64, 64)), &[turned(1)]);
        let png = png(&red_blue(64, 64), vec![]);
        for (bytes, reason) in [
            (&whole[..whole.len() * 9 / 10], "the file is cut short"),
            (&whole[..100], ""),
            (&png[..png.len() / 2], "the file is cut short"),
            (b"Not a photo", "its content is not JPEG"),
        ] {
            let error = read_bytes("a.jpg", bytes).unwrap_err().to_string();
            assert!(error.starts_with("cannot read "), "{error}");
            assert!(error.contains(&format!("a.jpg: {reason}")), "{error}");
        }
        for (name, bytes) in [("a.jpg", &b""[..]), ("a.raf", b""), ("a.raf", &[0; 5000])] {
            let error = read_bytes(name, bytes).unwrap_err().to_string();
            assert!(error.contains("the file is empty"), "{name}: {error}");
        }
        let error = read(Path::new("nowhere/a.jpg")).unwrap_err().to_string();
        assert!(error.starts_with("cannot read nowhere/a.jpg: "), "{error}");
    }

    #[test]
    fn a_jpeg_without_its_end_marker_is_read() {
        let whole = jpeg(&red_blue(64, 64));
        let pixels = read_bytes("a.jpg", &whole).unwrap().pixels;
        // An interrupted copy can leave zeros where the rest of the file should be.
        for zeros in [0, 5000] {
            let short = |missing| {
                let kept = &whole[..whole.len() - missing];
                read_bytes("a.jpg", &[kept, &vec![0; zeros]].concat())
            };
            assert!(short(2).unwrap().pixels == pixels);
            for missing in [3, 4, 5, 10, 50, 80] {
                let error = short(missing).unwrap_err().to_string();
                assert!(
                    error.contains("the file is cut short"),
                    "{missing}: {error}"
                );
            }
        }
        // Of a progressive one, all of the last pass could be missing.
        let frame = whole.windows(2).position(|pair| pair == [0xff, 0xc0]);
        let mut progressive = whole.clone();
        progressive[frame.unwrap() + 1] = 0xc2;
        assert!(!jpeg_header(&progressive).unwrap().has_one_scan);
        assert!(jpeg_header(&whole).unwrap().has_one_scan);
    }

    #[test]
    fn the_start_of_a_photo_tells_how_much_memory_it_takes() {
        let folder = tempdir().unwrap();
        let turned = with_exif(&jpeg(&red_blue(640, 480)), &[turned(6)]);
        let cutout = png(&RgbaImage::new(640, 480), vec![]);
        for (name, bytes, pixels) in [
            ("a.jpg", &turned[..], 3 * 640 * 480),
            ("a.png", &cutout, 2 * 4 * 640 * 480),
            ("a.nef", b"No photo", 2 * 8),
        ] {
            let path = folder.path().join(name);
            fs::write(&path, bytes).unwrap();
            let relative = name.into();
            let memory = Source { path, relative }.memory().unwrap();
            assert_eq!(memory, (bytes.len() + pixels) as f64, "{name}");
        }
    }

    #[test]
    fn metadata_for_results_fits_the_new_picture() {
        let mut fields = vec![
            turned(6),
            ascii(Tag::Model, "EOS R5"),
            ascii(Tag::Copyright, "B. Bird"),
            ascii(Tag::DateTimeOriginal, "2025:07:25 15:14:38"),
            ascii(Tag::LensModel, "RF 100-500"),
            ascii(Tag::GPSLatitudeRef, "N"),
            ascii(Tag::MakerNote, "offsets"),
        ];
        let pixels = |tag, side| Field {
            tag,
            ifd_num: In::PRIMARY,
            value: Value::Long(vec![side]),
        };
        fields.push(pixels(Tag::PixelXDimension, 16));
        fields.push(Field {
            ifd_num: In::THUMBNAIL,
            ..ascii(Tag::Model, "of the thumbnail")
        });
        let bytes = with_exif(&jpeg(&red_blue(32, 16)), &fields);
        let block = read_bytes("a.jpg", &bytes).unwrap().exif.unwrap();
        let exif = exif::Reader::new().read_raw(block).unwrap();
        let kept: Vec<String> = exif
            .fields()
            .map(|field| format!("{} {}", field.tag, field.display_value()))
            .collect();
        let expected = [
            "Model \"EOS R5\"",
            "Orientation row 0 at top and column 0 at left",
            "Copyright \"B. Bird\"",
            "DateTimeOriginal 2025-07-25 15:14:38",
            "LensModel \"RF 100-500\"",
            "GPSLatitudeRef N",
        ];
        assert_eq!(kept, expected);

        // More than a JPEG has room for.
        fields.push(ascii(Tag::ImageDescription, &"x".repeat(65_100)));
        let png = {
            let mut bytes = Vec::new();
            let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
            encoder
                .set_exif_metadata(exif_block(&fields, false))
                .unwrap();
            red_blue(4, 4).write_with_encoder(encoder).unwrap();
            bytes
        };
        assert_eq!(read_bytes("a.png", &png).unwrap().exif, None);
        assert_eq!(
            read_bytes("a.jpg", &jpeg(&red_blue(4, 4))).unwrap().exif,
            None
        );
    }

    // --- RAW ---

    #[test]
    fn a_raw_file_is_read_through_its_largest_preview() {
        let thumbnail = jpeg(&red_blue(160, 120));
        let preview = jpeg(&red_blue(1200, 800));
        // Sensor data as a lossless JPEG, larger than the preview.
        let sensor = b"\xff\xd8\xff\xc3\x00\x0e\x0e\x10\x00\x20\x00\x02\x01\x00\x00\x00\xff\xda";
        let when = ascii(Tag::DateTimeOriginal, "2025:07:25 15:14:38");
        let cases = [
            ("a.CR2", *b"II*\0"),
            ("a.orf", *b"IIRO"),
            ("a.rw2", *b"IIU\0"),
        ];
        for (name, magic) in cases {
            let mut tiff = exif_block(&[turned(8), when.clone()], true);
            tiff[..4].copy_from_slice(&magic);
            let file = [&tiff, &thumbnail, &preview, &sensor[..], &[7; 999]].concat();
            let photo = read_bytes(name, &file).unwrap();
            assert_eq!(photo.pixels.dimensions(), (800, 1200), "{name}");
            assert!(is_red(&photo.pixels, 400, 1190), "{name}");
            assert_eq!(photo.taken, time(0), "{name}");
            // From standard input it has no extension.
            let nameless = decode(&file, Path::new(INPUT)).unwrap();
            assert!(may_be_photo(&file), "{name}");
            assert_eq!(nameless.pixels, photo.pixels, "{name}");
        }
        let mut tiff = Cursor::new(Vec::new());
        let picture = red_blue(60, 40);
        picture.write_to(&mut tiff, ImageFormat::Tiff).unwrap();
        let ordinary = decode(tiff.get_ref(), Path::new(INPUT)).unwrap();
        assert_eq!(ordinary.pixels, picture);

        let small = [&exif_block(&[when], false), &thumbnail[..]].concat();
        for name in ["a.nef", "a"] {
            let error = read_bytes(name, &small).unwrap_err().to_string();
            assert!(
                error.contains("only a small preview (160 x 120)"),
                "{error}"
            );
        }
        // The first image of these is a thumbnail.
        for sign in [0x00fe, 0xc612] {
            let number = |tag, value| Field {
                tag: Tag(exif::Context::Tiff, tag),
                ifd_num: In::PRIMARY,
                value: Value::Long(vec![value]),
            };
            let raw = exif_block(&[number(sign, 1), number(0x0100, 160)], true);
            let error = read_bytes("a", &raw).unwrap_err().to_string();
            assert!(error.contains("no JPEG preview"), "{error}");
        }
        let error = read_bytes("a.dng", sensor).unwrap_err().to_string();
        assert!(error.contains("no JPEG preview"), "{error}");
    }

    #[test]
    fn a_picture_inside_another_kind_of_file_is_no_photo() {
        let picture = jpeg(&red_blue(1200, 800));
        for start in [&b"%PDF-1.7"[..], b"PK\x03\x04", b"GIF89a"] {
            let error = decode(&[start, &picture].concat(), "upload".as_ref()).unwrap_err();
            assert!(error.to_string().contains("neither a kind of photo"));
        }
    }

    #[test]
    fn metadata_of_cr3_and_raf_files_is_found() {
        let preview = jpeg(&red_blue(1200, 800));
        let time_tag = Tag(exif::Context::Tiff, Tag::DateTimeOriginal.number());
        let when = |tag| ascii(tag, "2025:07:25 15:14:38");
        let cr3 = [
            b"\0\0\0\x18ftypcrx \0\0\0\x01crx isom....CMT1",
            &exif_block(&[turned(6)], true)[..],
            b"....CMT2",
            &exif_block(&[when(time_tag)], true),
            b"....CMT4",
            &exif_block(&gps(exif::Context::Tiff, ["S", "E"], SYDNEY), true),
            &preview,
        ];
        let turned_preview = with_exif(&preview, &[turned(6), when(Tag::DateTimeOriginal)]);
        let raf = [b"FUJIFILMCCD-RAW 0201", &turned_preview[..]];
        for (name, bytes) in [("a.cr3", cr3.concat()), ("a.raf", raf.concat())] {
            let photo = read_bytes(name, &bytes).unwrap();
            assert_eq!(photo.place.is_some(), name == "a.cr3");
            assert_eq!(photo.pixels.dimensions(), (800, 1200), "{name}");
            assert_eq!(photo.taken, time(0), "{name}");
            let blocks = [exif::Reader::new().read_raw(photo.exif.unwrap()).unwrap()];
            assert_eq!(orientation(&blocks), Some(Orientation::NoTransforms));
            let field = blocks[0].get_field(Tag::DateTimeOriginal, In::PRIMARY);
            assert!(field.is_some() && taken(&blocks) == time(0), "{name}");
        }
    }
}
