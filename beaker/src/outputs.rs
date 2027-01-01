//! Choosing the names of output files, and writing them without overwriting anything else.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::hash::BuildHasher;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::{fs, io, process};

use anyhow::{anyhow, ensure, Context, Result};
use chrono::NaiveDateTime;
use flate2::Crc;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{DynamicImage, ImageEncoder};

use crate::collage::page::ROOM;
use crate::mark::{is_free, made_from, Origin};
use crate::photo::{is_photo, is_raw, is_unreadable, or_here, parent, real, Photo, Source, INPUT};
use crate::sort::Sort;

const JPEG_QUALITY: u8 = 95;

/// Chooses the paths of the output files of a run. An output path is never one of the inputs, and never a file that
/// beaker did not create from the same photo. Two inputs never share an output path, not even on file systems where
/// `a.jpg` and `A.JPG` are the same file.
///
/// Outputs are named after the photo without its extension. If this is ambiguous, the extension is kept, so the cutouts
/// of `a.jpg` and `a.png` are `a.jpg_cutout.png` and `a.png_cutout.png`. All photos in the directory are considered, not
/// only those of the run, so that the names do not change between runs. Images created by beaker are ignored, unless
/// they are part of the input. If there is a RAW file and a JPEG of the same photo, the JPEG gets the short name.
///
/// If photos from different directories have the same name, the output directory gets a subdirectory for each of them,
/// as in `day1/a_cutout.png` and `day2/a_cutout.png`. A photo from stdin has no name, so its output is called
/// `photo_cutout.png`, or `photo-2_cutout.png` if there are already files for another photo.
#[derive(Debug)]
pub struct Outputs {
    /// The output directory. `None` if the outputs are saved next to the photos.
    folder: Option<PathBuf>,
    /// By path of the photo.
    places: HashMap<PathBuf, Place>,
    /// Keys of the photos.
    inputs: HashSet<String>,
    /// Keys of the output names chosen for the photos, including their directory.
    names: HashSet<String>,
    has_warned: Arc<AtomicBool>,
    listing: Arc<Mutex<Listing>>,
}

/// The photos in the directory that was read last, by the `start` of their names. The next photo of a run is usually in
/// the same directory, and reading a large directory again for each photo would be slow.
#[derive(Debug, Default)]
struct Listing {
    folder: PathBuf,
    photos: HashMap<String, Vec<PathBuf>>,
}

impl Listing {
    /// Reads `folder`, unless it was the last one read and all of `photos` are in the listing.
    fn read(&mut self, folder: &Path, photos: &HashSet<&Path>) {
        let is_known = |photo: &&Path| {
            let namesakes = self.photos.get(&start(photo));
            namesakes.is_some_and(|files| files.iter().any(|file| file == photo))
        };
        if self.folder == folder && photos.iter().all(is_known) {
            return;
        }
        self.folder = folder.into();
        self.photos.clear();
        for photo in files_in(folder).filter(|file| is_photo(file)) {
            self.photos.entry(start(&photo)).or_default().push(photo);
        }
    }
}

#[derive(Debug)]
struct Place {
    /// The path returned by `here`.
    photo: PathBuf,
    folder: PathBuf,
    /// The same directory with symlinks resolved, for keys.
    real_folder: PathBuf,
    /// Index of the name that was chosen for the photo. See `name`.
    choice: usize,
    /// Number of photos with this file name, ignoring case. Each of them uses every n-th numbered name.
    namesakes: usize,
    /// Whether this is a RAW file next to a single JPEG of the same photo.
    is_twin: bool,
}

impl Place {
    fn new(photo: PathBuf, folder: PathBuf, real_folder: PathBuf) -> Self {
        Place {
            photo,
            real_folder,
            // Removes a trailing slash.
            folder: folder.components().collect(),
            choice: 0,
            namesakes: 1,
            is_twin: false,
        }
    }

    fn key(&self, choice: usize) -> String {
        key(&self.real_folder.join(name(&self.photo, choice)))
    }
}

impl Outputs {
    pub fn new(sources: &[Source], output_dir: Option<&Path>) -> Self {
        let paths = sources.iter().map(|source| &source.path);
        let folders = match output_dir {
            Some(output_dir) => folders_in(output_dir, sources),
            None => paths.map(|path| path.with_file_name("")).collect(),
        };
        Self::in_folders(sources, folders, output_dir, Arc::default())
    }

    /// The outputs for the next photo of a streamed run, in the directory chosen by `Folders`. This cannot overwrite
    /// photos that come later, because only files that beaker created from this photo are ever replaced.
    pub fn of_next(&self, source: &Source, folder: PathBuf) -> Self {
        let (source, listing) = (std::slice::from_ref(source), self.listing.clone());
        Self {
            has_warned: self.has_warned.clone(),
            ..Self::in_folders(source, vec![folder], self.folder.as_deref(), listing)
        }
    }

    fn in_folders(
        sources: &[Source],
        folders: Vec<PathBuf>,
        output_dir: Option<&Path>,
        listing: Arc<Mutex<Listing>>,
    ) -> Self {
        let paths = || sources.iter().map(|source| &source.path);
        let mut places: Vec<Place> = paths()
            .zip(folders)
            .map(|(path, folder)| {
                let real_folder = real(or_here(&folder));
                let is_input = path == Path::new(INPUT);
                let photo = is_input.then(|| name_of_input(&real_folder));
                Place::new(here(photo.as_ref().unwrap_or(path)), folder, real_folder)
            })
            .collect();
        let inputs = paths().map(|path| real(path));
        let inputs = inputs.chain(places.iter().map(|place| place.photo.clone()));
        let inputs = inputs.map(|path| key(&path)).collect();

        // Names are first chosen among all photos in a directory, and then among the photos of the run in the output
        // directory.
        let homes: HashSet<&Path> = places.iter().map(|place| parent(&place.photo)).collect();
        let own: HashSet<&Path> = places.iter().map(|place| place.photo.as_path()).collect();
        let starts: HashSet<String> = own.iter().map(|photo| start(photo)).collect();
        let stem = |photo: &Path| name(photo, 0).to_lowercase();
        let stems: HashSet<String> = own.iter().map(|photo| stem(photo)).collect();
        // Files are only opened if they would affect the name of a photo of the run.
        let is_result = |file: &Path| {
            !own.contains(file) && stems.contains(&stem(file)) && made_from(file).is_some()
        };
        let mut all: Vec<Place> = Vec::new();
        for home in homes {
            let mut listing = listing.lock().unwrap_or_else(PoisonError::into_inner);
            listing.read(home, &own);
            let photos = starts.iter().filter_map(|start| listing.photos.get(start));
            let photos = photos.flatten().filter(|file| !is_result(file)).cloned();
            all.extend(photos.map(|photo| Place::new(photo, home.into(), home.into())));
        }
        let mut names = choose_names(&mut all);
        let mut all: HashMap<_, _> = all.into_iter().map(|p| (p.photo.clone(), p)).collect();
        for place in &mut places {
            if let Some(chosen) = all.remove(&place.photo) {
                place.choice = chosen.choice;
                place.namesakes = chosen.namesakes;
                place.is_twin = chosen.is_twin;
            }
        }
        names.extend(choose_names(&mut places));
        Outputs {
            folder: output_dir.map(Path::to_path_buf),
            places: paths().cloned().zip(places).collect(),
            inputs,
            names,
            has_warned: Arc::default(),
            listing,
        }
    }

    /// The path of an output file. For `photo.jpg`, the suffix `_cutout` and the extension `png` it is
    /// `photo_cutout.png`, or the next free name, next to the photo or in the output directory. `source` has to be one of
    /// the sources passed to `new`, and `taken` is the capture time in its metadata.
    pub fn path(
        &self,
        source: &Source,
        taken: Option<NaiveDateTime>,
        suffix: &str,
        extension: &str,
    ) -> PathBuf {
        let place = &self.places[&source.path];
        let mut choice = place.choice;
        let mut kept = None;
        loop {
            let file = format!("{}{suffix}.{extension}", name(&place.photo, choice));
            let is_input = self.inputs.contains(&key(&place.real_folder.join(&file)));
            let is_anothers = choice != place.choice && self.names.contains(&place.key(choice));
            choice += place.namesakes;
            if is_input || is_anothers {
                continue;
            }
            let path = place.folder.join(file);
            if !Origin::new(Some(&path), &source.path, taken).may_write(&path) {
                kept.get_or_insert(path);
                continue;
            }
            if let Some(kept) = kept.filter(|_| !self.has_warned.swap(true, Ordering::Relaxed)) {
                log::warn!(
                    "Not overwriting {}, because it is read-only, has been edited, or was not created by beaker from \
                     {}. Using the name {} instead",
                    kept.display(),
                    source.path.display(),
                    path.display()
                );
            }
            return path;
        }
    }

    /// The output directory for this photo.
    pub fn folder(&self, source: &Source) -> &Path {
        &self.places[&source.path].folder
    }

    /// Creates the subdirectory for this photo in the output directory. The output directory itself was created with
    /// `create_folder` at the start. If it no longer exists, it or one of its parents was renamed in the meantime, and
    /// this returns an error instead of creating it again.
    pub fn create_subfolder(&self, source: &Source) -> Result<()> {
        let Some(folder) = &self.folder else {
            return Ok(());
        };
        ensure!(
            folder.is_dir(),
            "cannot save to {}: the directory no longer exists",
            folder.display()
        );
        let folder = self.folder(source);
        fs::create_dir_all(folder).with_context(|| format!("cannot create {}", folder.display()))
    }

    /// The path of the XMP sidecar, where other programs look for metadata. A RAW file and the JPEG next to it share one
    /// sidecar.
    pub fn sidecar(&self, source: &Source) -> PathBuf {
        let place = &self.places[&source.path];
        let choice = if place.is_twin { 0 } else { place.choice };
        let name = name(&place.photo, choice);
        place.folder.join(format!("{name}.xmp"))
    }

    /// The path of the sidecar of `a.jpg` if there is another photo named `a`, such as `a.tif`. `None` if this path is
    /// the sidecar of a different photo, namely `a.jpg.png`.
    pub fn long_sidecar(&self, source: &Source) -> Option<PathBuf> {
        let place = &self.places[&source.path];
        let is_anothers = place.choice != 1 && self.names.contains(&place.key(1));
        let name = name(&place.photo, 1);
        (!is_anothers).then(|| place.folder.join(format!("{name}.xmp")))
    }
}

/// Chooses a unique name for each photo, and returns the keys of these names.
fn choose_names(places: &mut [Place]) -> HashSet<String> {
    let mut namesakes: HashMap<String, usize> = HashMap::new();
    for place in places.iter() {
        *namesakes.entry(place.key(1)).or_default() += 1;
    }
    for place in places.iter_mut() {
        place.namesakes = place.namesakes.max(namesakes[&place.key(1)]);
    }
    loop {
        let mut photos_by_name: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, place) in places.iter().enumerate() {
            photos_by_name
                .entry(place.key(place.choice))
                .or_default()
                .push(i);
        }
        if photos_by_name.len() == places.len() {
            return photos_by_name.into_keys().collect();
        }
        for photos in photos_by_name
            .values_mut()
            .filter(|photos| photos.len() > 1)
        {
            // Sorted, so that the result does not depend on the order of the input.
            photos.order_by(|&a, &b| places[a].photo.cmp(&places[b].photo));
            // A name with an extension goes to the first photo that chose it. A name without an extension goes to the
            // only photo that is not a RAW file, if there is exactly one.
            let mut plain = photos.iter().filter(|&&i| !is_raw(&places[i].photo));
            let owner = photos.iter().find(|&&i| places[i].choice > 0);
            let owner = owner
                .or(plain.next().filter(|_| plain.next().is_none()))
                .copied();
            for &i in photos.iter().filter(|&&i| Some(i) != owner) {
                places[i].is_twin =
                    photos.len() == 2 && owner.is_some_and(|i| places[i].choice == 0);
                places[i].choice += 1;
            }
        }
    }
}

/// The names to try for the outputs of `a.jpg`, in this order: `a`, `a.jpg`, `a.jpg-2`, `a.jpg-3`...
fn name(photo: &Path, choice: usize) -> String {
    let text = |name: Option<&OsStr>| name.unwrap_or_default().to_string_lossy().into_owned();
    match choice {
        0 => text(photo.file_stem()),
        1 => text(photo.file_name()),
        n => format!("{}-{n}", text(photo.file_name())),
    }
}

/// The part of the name before the first dot. Only files with the same start can have conflicting output names.
fn start(photo: &Path) -> String {
    let name = name(photo, 1).to_lowercase();
    name.split('.').next().unwrap_or_default().to_string()
}

/// The name for the outputs of a photo from stdin: the first of `photo`, `photo-2`, `photo-3`... that no file in the
/// directory uses yet. This way all outputs of one photo have the same name, which differs from those of other photos.
fn name_of_input(folder: &Path) -> PathBuf {
    let files = Vec::from_iter(files_in(folder).map(|file| name(&file, 1).to_lowercase()));
    let is_free = |name: &String| {
        !files
            .iter()
            .any(|file| file.starts_with(&format!("{name}_")))
    };
    let mut names = (1..).map(|n| name(Path::new("photo"), n));
    names.find(is_free).unwrap_or_default().into()
}

/// The files in a directory. Empty if it cannot be read.
fn files_in(folder: &Path) -> impl Iterator<Item = PathBuf> {
    let entries = fs::read_dir(folder).into_iter().flatten().flatten();
    entries.map(|entry| entry.path())
}

/// A key that is equal for paths that are the same on case-insensitive file systems.
fn key(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

/// The path of the photo with symlinks in the directory resolved, and with the file name spelled as on disk. On macOS
/// and Windows, the user can spell it with different capitalization.
fn here(photo: &Path) -> PathBuf {
    let here = real(parent(photo)).join(photo.file_name().unwrap_or_default());
    let real = Some(real(photo)).filter(|real| key(real) == key(&here));
    real.unwrap_or(here)
}

/// The output directory of each photo. This is `output_dir`, followed by the path of the photo below the directory given
/// by the user. If photos from different directories would collide, the names of as many parent directories as necessary
/// are inserted in between.
fn folders_in(output_dir: &Path, sources: &[Source]) -> Vec<PathBuf> {
    let homes = Vec::from_iter(sources.iter().map(Home::new));
    let keeps_apart = |&above: &usize| {
        let mut owners = HashMap::new();
        homes.iter().zip(sources).all(|(home, source)| {
            let output = home.output(above, source);
            *owners.entry(output).or_insert(home) == home
        })
    };
    let most = homes.iter().map(|home| home.named.iter().count()).max();
    let most = most.unwrap_or(0);
    let above = (0..most).find(keeps_apart).unwrap_or(most);
    homes
        .iter()
        .map(|home| output_dir.join(home.folder(above)))
        .collect()
}

/// Chooses the output directory for photos that are streamed one by one. If an earlier photo from a different directory
/// has the same name, the name of the photo's directory is kept.
#[derive(Debug, Default)]
pub struct Folders {
    output_dir: Option<PathBuf>,
    /// The directory of the photo for each output name. Only hashes are stored, because there can be a million photos.
    owners: HashMap<u64, u64>,
}

impl Folders {
    pub fn new(output_dir: Option<&Path>) -> Self {
        Self {
            output_dir: output_dir.map(Path::to_path_buf),
            ..Self::default()
        }
    }

    pub fn next(&mut self, source: &Source) -> PathBuf {
        let Some(output_dir) = &self.output_dir else {
            return source.path.with_file_name("");
        };
        let home = Home::new(source);
        let id = self.owners.hasher().hash_one(&home);
        let most = home.named.iter().count();
        let above = (0..most).find(|&above| {
            let output = self.owners.hasher().hash_one(home.output(above, source));
            *self.owners.entry(output).or_insert(id) == id
        });
        output_dir.join(home.folder(above.unwrap_or(most)))
    }
}

/// The directory of a photo.
#[derive(PartialEq, Eq, Hash)]
struct Home {
    /// The directory given by the user, with symlinks resolved.
    named: PathBuf,
    /// The subdirectories below it.
    below: PathBuf,
}

impl Home {
    fn new(source: &Source) -> Self {
        Self {
            named: real(source.named()),
            below: source.relative.parent().unwrap_or(Path::new("")).into(),
        }
    }

    /// The subdirectory to use in the output directory: the last `above` components of `named`, followed by `below`.
    fn folder(&self, above: usize) -> PathBuf {
        let mut names: Vec<Component> = self.named.components().rev().take(above).collect();
        names.retain(|name| matches!(name, Component::Normal(_)));
        names.iter().rev().collect::<PathBuf>().join(&self.below)
    }

    /// The key of the photo's output name in this directory.
    fn output(&self, above: usize, source: &Source) -> String {
        key(&self.folder(above).join(name(&source.path, 0)))
    }
}

/// Encodes an image as JPEG or PNG, with a mark that identifies it as created by beaker. If it was created from a single
/// `photo`, it gets the color profile and metadata of the photo. Without a photo, it is marked as created from several
/// photos. `file` is the path where the image will be saved, if it is known.
pub fn encode(
    picture: &DynamicImage,
    extension: &str,
    photo: Option<&Photo>,
    file: Option<&Path>,
) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    // A mask is grayscale, so the color profile does not apply to it, and the metadata would be of little use.
    let about = photo.filter(|_| picture.color().has_color());
    let extension = extension.to_lowercase();
    if extension == "png" {
        // This uses the encoder's default, which is its fast setting. It takes 0.4 s instead of 13 s for 24 megapixels,
        // and the files are about 20% larger.
        write(PngEncoder::new(&mut bytes), picture, about)?;
    } else {
        ensure!(
            ["jpg", "jpeg"].contains(&extension.as_str()),
            "the extension has to be .jpg or .png"
        );
        write(
            JpegEncoder::new_with_quality(&mut bytes, JPEG_QUALITY),
            picture,
            about,
        )?;
    }
    let origin = photo.map(|photo| Origin::new(file, &photo.path, photo.taken));
    let mark = origin.unwrap_or_else(Origin::many).mark(&bytes);
    // In a JPEG, the mark is a comment after the first 20 bytes. In a PNG, it is the "Software" text after the first 33
    // bytes, in an iTXt chunk because that supports Unicode.
    let (at, mark) = if bytes.starts_with(b"\xff") {
        let length = (mark.len() as u16 + 2).to_be_bytes();
        (20, [b"\xff\xfe", &length[..], mark.as_bytes()].concat())
    } else {
        let chunk = [b"iTXtSoftware\0\0\0\0\0", mark.as_bytes()].concat();
        let length = (chunk.len() as u32 - 4).to_be_bytes();
        let mut crc = Crc::new();
        crc.update(&chunk);
        (33, [&length[..], &chunk, &crc.sum().to_be_bytes()].concat())
    };
    bytes.splice(at..at, mark);
    Ok(bytes)
}

fn write(
    mut encoder: impl ImageEncoder,
    picture: &DynamicImage,
    photo: Option<&Photo>,
) -> Result<()> {
    if let Some(profile) = photo.and_then(|photo| photo.icc_profile.clone()) {
        encoder.set_icc_profile(profile)?;
    }
    if let Some(exif) = photo.and_then(|photo| photo.exif.clone()) {
        encoder.set_exif_metadata(exif)?;
    }
    Ok(picture.write_with_encoder(encoder)?)
}

/// Saves an image as JPEG or PNG, depending on the extension of `path`, if `may_write` allows it.
pub fn save(
    path: &Path,
    picture: &DynamicImage,
    photo: Option<&Photo>,
    may_write: impl Fn(&Path) -> bool,
) -> Result<()> {
    let extension = path.extension().unwrap_or_default().to_string_lossy();
    let bytes = encode(picture, &extension, photo, Some(path))
        .with_context(|| format!("cannot save {}", path.display()))?;
    save_bytes(path, &bytes, may_write)
}

/// Saves vector graphics that show birds of several photos, if `may_write` allows it.
pub fn save_svg(path: &Path, svg: &str, may_write: impl Fn(&Path) -> bool) -> Result<()> {
    // The mark is in a comment inside of the outermost element.
    let (start, rest) = svg.split_once('\n').unwrap_or((svg, ""));
    let (start, rest) = (format!("{start}\n<!-- "), format!("-->\n{rest}"));
    let mark = Origin::many().mark(format!("{start}{rest}").as_bytes());
    save_bytes(path, format!("{start}{mark}{rest}").as_bytes(), may_write)
}

/// Marks an animated GIF that shows birds of several photos as created by beaker.
pub fn marked_gif(mut gif: Vec<u8>) -> Vec<u8> {
    // The mark is a comment after the header and the palette, whose size is in the eleventh byte.
    let palette = match gif.get(10) {
        Some(about) if about & 0x80 != 0 => 3 << ((about & 7) + 1),
        _ => 0,
    };
    let mark = Origin::many().mark(&gif);
    let comment = [&[0x21, 0xfe, mark.len() as u8], mark.as_bytes(), &[0]].concat();
    let at = (13 + palette).min(gif.len());
    gif.splice(at..at, comment);
    gif
}

/// Marks a script, or a page with one, that shows birds of several photos as created by beaker. The mark is a line of the comment
/// with which the script begins.
pub fn marked_script(mut script: Vec<u8>) -> Vec<u8> {
    const FIRST: &[u8] = b"Made with beaker";
    let first = script.windows(FIRST.len()).position(|part| part == FIRST);
    let Some(first) = first else { return script };
    let line = script[first..].iter().position(|byte| *byte == b'\n');
    let at = first + line.map_or(0, |line| line + 1);
    script.splice(at..at, *b" * ");
    let mark = Origin::many().mark(&script);
    script.splice(at + 3..at + 3, mark.into_bytes());
    script
}

/// Marks a page of [`collage::page`](crate::collage::page) as created by beaker. It has room for the mark, because the other
/// parts of a PDF must stay where they are.
pub fn marked_pdf(mut pdf: Vec<u8>) -> Vec<u8> {
    let room = [b' '; ROOM];
    if let Some(at) = pdf.windows(ROOM).position(|part| part == room) {
        let mark = |rest: &[u8]| Origin::many().mark(rest);
        let end = at + mark(&[]).len();
        let mark = mark(&[&pdf[..at], &pdf[end..]].concat());
        pdf[at..end].copy_from_slice(mark.as_bytes());
    }
    pdf
}

/// Creates the output directory, and checks that it is writable. This is only meant for the start of a run. If a parent
/// directory is renamed later, the old path should not be created again.
pub fn create_folder(folder: &Path) -> Result<()> {
    let probe = folder.join(format!(".beaker-{}.tmp", process::id()));
    fs::create_dir_all(folder)
        .and_then(|()| fs::write(&probe, ""))
        .and_then(|()| fs::remove_file(&probe))
        .map_err(|error| {
            let folder = folder.display();
            anyhow!("cannot write to {folder}: {error}; choose another output directory")
        })
}

/// Writes to a temporary file in the same directory and then renames it, so that no other program sees a partial file and
/// the old file is kept if there is an error. `may_write` is called just before the file is renamed, because another
/// process may have created a file since the name was chosen.
pub fn save_bytes(path: &Path, bytes: &[u8], may_write: impl Fn(&Path) -> bool) -> Result<()> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    let temporary = parent(path).join(format!(".beaker-{}-{count}.tmp", process::id()));
    fs::write(&temporary, bytes)
        .and_then(|()| match may_write(path) {
            true => fs::rename(&temporary, path),
            false => Err(io::Error::other(
                "another file with this name was created in the meantime; run beaker again",
            )),
        })
        .inspect_err(|_| {
            let _ = fs::remove_file(&temporary);
        })
        .with_context(|| format!("cannot save {}", path.display()))
}

/// The paths for copies of the photos in `folder`. Use `create_folder` to create it first.
pub fn copies(sources: &[Source], folder: &Path) -> Result<Outputs> {
    let copies = Outputs::new(sources, Some(folder));
    let mut sources = sources.iter();
    ensure!(
        !sources.any(|source| real(&copy_of(source, &copies)) == real(&source.path)),
        "the photos are already in {}; choose another output directory",
        folder.display()
    );
    Ok(copies)
}

/// Copies a photo, and the RAW files next to it with the same name.
pub fn copy_shot(source: &Source, copies: &Outputs) -> Result<()> {
    copies.create_subfolder(source)?;
    copy_shot_as(source, &copy_of(source, copies))
}

/// Copies a photo to a path with another name, and the RAW files next to it with the same name.
pub fn copy_shot_as(source: &Source, to: &Path) -> Result<()> {
    copy(&source.path, to)?;
    for raw in raw_twins(&source.path) {
        copy(
            &raw,
            &to.with_extension(raw.extension().unwrap_or_default()),
        )?;
    }
    Ok(())
}

pub fn has_copy(source: &Source, copies: &Outputs) -> bool {
    is_copy(&source.path, &copy_of(source, copies)).unwrap_or(false)
}

/// The path of the copy of a photo.
fn copy_of(source: &Source, copies: &Outputs) -> PathBuf {
    copies
        .folder(source)
        .join(source.path.file_name().unwrap_or_default())
}

pub fn is_copy(from: &Path, to: &Path) -> io::Result<bool> {
    Ok(fs::metadata(from)?.len() == fs::metadata(to)?.len() && fs::read(from)? == fs::read(to)?)
}

/// Copies a file. Does nothing if the copy already exists, and fails if there is a different file with this name.
fn copy(from: &Path, to: &Path) -> Result<()> {
    if !is_free(to) {
        ensure!(
            is_copy(from, to).unwrap_or(false),
            "{} already exists and is a different file, so the photo was not copied",
            to.display()
        );
        return Ok(());
    }
    let bytes = fs::read(from).with_context(|| format!("cannot read {}", from.display()))?;
    save_bytes(to, &bytes, is_free)
}

/// The RAW files that belong to a JPEG, including formats that beaker cannot read.
fn raw_twins(path: &Path) -> Vec<PathBuf> {
    let mut twins: Vec<PathBuf> = files_in(parent(path))
        .filter(|other| is_raw(other) || is_unreadable(other))
        .filter(|other| other.file_stem() == path.file_stem())
        .filter(|other| other.file_name() != path.file_name())
        .collect();
    twins.order_by(Ord::cmp);
    twins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mark::{id, made_from, may_replace};
    use crate::photo::{self, text};
    use beaker_animation::gif::{Colors, Film};
    use image::{GenericImageView, GrayImage, Rgb, RgbImage, Rgba, RgbaImage};
    use tempfile::{tempdir, TempDir};

    fn folder(files: &[&str]) -> TempDir {
        let folder = tempdir().unwrap();
        for file in files {
            let path = folder.path().join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "").unwrap();
        }
        folder
    }

    /// Writes a stand-in for a file that beaker created from `photo`.
    fn make(folder: &TempDir, file: &str, photo: &str) {
        let [file, photo] = [file, photo].map(|name| folder.path().join(name));
        fs::create_dir_all(parent(&file)).unwrap();
        fs::write(&file, Origin::new(Some(&file), &photo, None).mark(b"")).unwrap();
    }

    /// The paths of the cutouts for the photos in `arguments`, relative to the directory.
    fn cutouts(folder: &TempDir, arguments: &[&str], output_dir: Option<&str>) -> Vec<String> {
        let inside = |name: &&str| folder.path().join(name);
        let arguments: Vec<PathBuf> = arguments.iter().map(inside).collect();
        let output_dir = output_dir.map(|name| inside(&name));
        let watch = crate::watch::Watch::default();
        let photos = photo::find(&arguments, true, output_dir.as_deref(), None, &watch);
        let photos = photos.unwrap().photos;
        let outputs = Outputs::new(&photos, output_dir.as_deref());
        photos
            .iter()
            .map(|photo| {
                let path = outputs.path(photo, None, "_cutout", "png");
                let path = path.strip_prefix(folder.path()).unwrap();
                path.to_str().unwrap().replace('\\', "/")
            })
            .collect()
    }

    #[test]
    fn outputs_go_beside_the_photo_or_into_the_same_subfolder() {
        let folder = folder(&["day/a.jpg", "day/x/a.jpg", "day/x/b.c.jpg"]);
        let beside = [
            "day/a_cutout.png",
            "day/x/a_cutout.png",
            "day/x/b.c_cutout.png",
        ];
        assert_eq!(cutouts(&folder, &["day"], None), beside);
        let apart = [
            "out/a_cutout.png",
            "out/x/a_cutout.png",
            "out/x/b.c_cutout.png",
        ];
        assert_eq!(cutouts(&folder, &["day"], Some("out")), apart);
    }

    #[test]
    fn photos_that_differ_in_extension_keep_it() {
        let folder = folder(&["a.jpg", "a.png", "a.jpg.webp", "c.jpg"]);
        let names = [
            "a.jpg_cutout.png",
            "a.png_cutout.png",
            "a.jpg.webp_cutout.png",
            "c_cutout.png",
        ];
        assert_eq!(cutouts(&folder, &[""], None), names);
        let inside = names.map(|name| format!("out/{name}"));
        assert_eq!(cutouts(&folder, &[""], Some("out")), inside);
        // The names are the same in the next run, whatever its photos are.
        for (name, photo) in names.iter().zip(["a.jpg", "a.png", "a.jpg.webp", "c.jpg"]) {
            make(&folder, name, photo);
            assert_eq!(cutouts(&folder, &[photo], None), [*name]);
            let inside = format!("out/{name}");
            assert_eq!(cutouts(&folder, &[photo], Some("out")), [inside]);
        }
        assert_eq!(cutouts(&folder, &[""], None), names);
    }

    /// On macOS and Windows, both photos cannot be in the same directory.
    #[cfg(target_os = "linux")]
    #[test]
    fn photos_that_differ_in_case_get_different_names_on_any_system() {
        let folder = folder(&["b.jpg", "B.JPG"]);
        let names = ["B.JPG_cutout.png", "b.jpg-2_cutout.png"];
        assert_eq!(cutouts(&folder, &[""], None), names);
        for (name, photo) in names.iter().zip(["B.JPG", "b.jpg"]) {
            make(&folder, name, photo);
            assert_eq!(cutouts(&folder, &[photo], None), [*name]);
        }
        assert_eq!(cutouts(&folder, &[""], None), names);
    }

    #[test]
    fn a_raw_file_leaves_the_short_name_to_its_jpeg() {
        let folder = folder(&["a.jpg", "a.CR2", "b.CR2", "c.CR2", "c.dng"]);
        let sidecars = |names: &[&str]| -> Vec<String> {
            let path = |name: &&str| Source {
                path: folder.path().join(name),
                relative: name.into(),
            };
            let sources: Vec<Source> = names.iter().map(path).collect();
            let outputs = Outputs::new(&sources, None);
            let file = |source| outputs.sidecar(source).file_name().unwrap().to_owned();
            let files = sources.iter().map(file);
            files.map(|name| name.into_string().unwrap()).collect()
        };
        // Images created by beaker do not count as photos, whatever their name is.
        for (file, photo) in [("a.png", "a.jpg"), ("b.jpg", "b.CR2"), ("c.png", "a.jpg")] {
            make(&folder, file, photo);
        }
        assert_eq!(cutouts(&folder, &["a.jpg"], None), ["a_cutout.png"]);
        assert_eq!(cutouts(&folder, &["a.CR2"], None), ["a.CR2_cutout.png"]);
        assert_eq!(cutouts(&folder, &["b.CR2"], None), ["b_cutout.png"]);
        assert_eq!(cutouts(&folder, &["c.CR2"], None), ["c.CR2_cutout.png"]);
        // Lightroom looks for a.xmp.
        assert_eq!(sidecars(&["a.jpg"]), ["a.xmp"]);
        assert_eq!(sidecars(&["a.CR2", "b.CR2"]), ["a.xmp", "b.xmp"]);
        assert_eq!(sidecars(&["c.CR2", "c.dng"]), ["c.CR2.xmp", "c.dng.xmp"]);
    }

    #[test]
    fn a_file_that_beaker_did_not_make_from_the_photo_stays() {
        let folder = folder(&["d1/a.jpg", "d2/a.jpg", "d1/a_cutout.png"]);
        assert_eq!(
            cutouts(&folder, &["d1/a.jpg"], None),
            ["d1/a.jpg_cutout.png"]
        );
        make(&folder, "d1/a_cutout.png", "d1/b.jpg");
        assert_eq!(
            cutouts(&folder, &["d1/a.jpg"], None),
            ["d1/a.jpg_cutout.png"]
        );
        make(&folder, "d1/a_cutout.png", "d1/a.jpg");
        assert_eq!(cutouts(&folder, &["d1/a.jpg"], None), ["d1/a_cutout.png"]);

        make(&folder, "out/a_cutout.png", "d1/a.jpg");
        let [first, second] = ["d1", "d2"].map(|day| cutouts(&folder, &[day], Some("out")));
        assert_eq!(first, ["out/a_cutout.png"]);
        assert_eq!(second, ["out/a.jpg_cutout.png"]);
        // This also holds for directories.
        fs::create_dir(folder.path().join("d2/a_cutout.png")).unwrap();
        assert_eq!(
            cutouts(&folder, &["d2/a.jpg"], None),
            ["d2/a.jpg_cutout.png"]
        );
    }

    #[test]
    fn a_photo_is_known_by_its_name_in_any_case() {
        let folder = folder(&["IMG_1.JPG"]);
        if folder.path().join("img_1.jpg").exists() {
            assert_eq!(cutouts(&folder, &["img_1.jpg"], None), ["IMG_1_cutout.png"]);
        }
    }

    #[test]
    fn photos_from_different_folders_keep_the_name_of_theirs() {
        let folder = folder(&[
            "may/day1/a.jpg",
            "may/day2/a.jpg",
            "may/day2/x/b.jpg",
            "june/day1/c.jpg",
            "june/day1/a.jpg",
        ]);
        assert_eq!(
            cutouts(&folder, &["may/day1", "may/day2"], Some("out")),
            [
                "out/day1/a_cutout.png",
                "out/day2/a_cutout.png",
                "out/day2/x/b_cutout.png"
            ]
        );
        assert_eq!(
            cutouts(&folder, &["may/day1/a.jpg", "june/day1/a.jpg"], Some("out")),
            ["out/may/day1/a_cutout.png", "out/june/day1/a_cutout.png"]
        );
        // There are no collisions here.
        assert_eq!(
            cutouts(&folder, &["may/day1", "june/day1/c.jpg"], Some("out")),
            ["out/a_cutout.png", "out/c_cutout.png"]
        );
    }

    #[test]
    fn a_photo_that_came_meanwhile_counts_for_the_names_of_the_next() {
        let folder = folder(&["a.jpg"]);
        let run = Outputs::new(&[], Some(Path::new("out")));
        let name = |photo: &str| {
            let source = Source {
                path: folder.path().join(photo),
                relative: photo.into(),
            };
            let outputs = run.of_next(&source, "out".into());
            let path = outputs.path(&source, None, "_cutout", "png");
            path.file_name().unwrap().to_str().unwrap().to_string()
        };
        assert_eq!(name("a.jpg"), "a_cutout.png");
        fs::write(folder.path().join("a.png"), "").unwrap();
        assert_eq!(name("a.png"), "a.png_cutout.png");
        assert_eq!(name("a.jpg"), "a.jpg_cutout.png");
    }

    #[test]
    fn no_output_replaces_a_photo_of_the_run() {
        let folder = folder(&["a.jpg", "a_cutout.png", "a.jpg.png"]);
        let arguments = ["a.jpg", "a_cutout.png"];
        // The name `a.jpg` is already used for `a.jpg.png`.
        let safe = ["a.jpg-2_cutout.png", "a_cutout_cutout.png"];
        assert_eq!(cutouts(&folder, &arguments, None), safe);
        // Also if the output directory is the directory of the photos, spelled differently.
        let spelled = cutouts(&folder, &arguments, Some("nowhere/.."));
        assert_eq!(spelled, safe.map(|name| format!("nowhere/../{name}")));
        assert_eq!(
            cutouts(&folder, &["a.jpg", "a_cutout.png", "a.jpg.png"], None),
            [
                "a.jpg-2_cutout.png",
                "a_cutout_cutout.png",
                "a.jpg_cutout.png"
            ]
        );
    }

    #[test]
    fn whatever_the_names_no_output_is_a_photo_or_anothers_output() {
        let names = [
            "a.jpg",
            "A.JPG",
            "a.png",
            "a.jpg.png",
            "a_cutout.png",
            "a.jpg_cutout.png",
            "a.jpg-2.webp",
            "a.jpg-2_cutout.png",
        ];
        let lower = |path: PathBuf| path.to_str().unwrap().to_lowercase();
        for chosen in 0..1 << names.len() {
            let paths = names
                .iter()
                .enumerate()
                .filter(|(i, _)| chosen >> i & 1 == 1);
            let sources: Vec<Source> = paths
                .map(|(_, name)| Source {
                    path: Path::new("/nowhere").join(name),
                    relative: name.into(),
                })
                .collect();
            let inputs: HashSet<String> = sources.iter().map(|s| lower(s.path.clone())).collect();
            for output_dir in [None, Some(Path::new("/nowhere"))] {
                let outputs = Outputs::new(&sources, output_dir);
                let mut seen = HashSet::new();
                for source in &sources {
                    for suffix in ["_cutout", "_mask"] {
                        let output = lower(outputs.path(source, None, suffix, "png"));
                        assert!(!inputs.contains(&output), "{output} from {sources:?}");
                        assert!(seen.insert(output.clone()), "{output} from {sources:?}");
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn no_output_replaces_a_photo_reached_through_a_symlink() {
        use std::os::unix::fs::symlink;
        let folder = folder(&["day/a.jpg", "day/a_cutout.png"]);
        symlink(folder.path().join("day"), folder.path().join("link")).unwrap();
        assert_eq!(
            cutouts(&folder, &["link/a.jpg", "day/a_cutout.png"], None),
            ["link/a.jpg_cutout.png", "day/a_cutout_cutout.png"]
        );
        let file = folder.path().join("a_cutout.png");
        symlink(folder.path().join("day/a_cutout.png"), file).unwrap();
        fs::write(folder.path().join("a.jpg"), "").unwrap();
        assert_eq!(
            cutouts(&folder, &["a.jpg", "a_cutout.png"], None)[0],
            "a.jpg_cutout.png"
        );
    }

    /// A photo to take the name, profile and metadata from.
    fn photo(path: &Path, icc_profile: Option<Vec<u8>>, exif: Option<Vec<u8>>) -> Photo {
        Photo {
            path: path.into(),
            pixels: RgbImage::new(1, 1),
            alpha: None,
            icc_profile,
            exif,
            taken: None,
            focal_mm: None,
            place: None,
        }
    }

    fn save_from(path: &Path, picture: impl Into<DynamicImage>, photo: &Photo) -> Result<()> {
        let origin = Origin::new(Some(path), &photo.path, None);
        save(path, &picture.into(), Some(photo), |path| {
            origin.may_write(path)
        })
    }

    #[test]
    fn saved_images_keep_pixels_profile_and_metadata_and_contain_their_origin() {
        let folder = tempdir().unwrap();
        let profile = [&[0; 16], &b"RGB "[..], &[7; 70_000]].concat();
        // Orientation 1 and Model "bird".
        let exif = b"II*\0\x08\0\0\0\x02\0\x10\x01\x02\0\x05\0\0\0\x26\0\0\0\
            \x12\x01\x03\0\x01\0\0\0\x01\0\0\0\0\0\0\0bird\0";
        let from = photo(
            &folder.path().join("Müller\n鳥.jpg"),
            Some(profile.clone()),
            Some(exif.to_vec()),
        );
        // One-pixel stripes are only preserved in a JPEG with full color resolution.
        let pixels = RgbImage::from_fn(64, 64, |x, _| {
            Rgb([[200, 60, 60], [60, 60, 200]][x as usize % 2])
        });
        for name in ["a.JPG", "a.png"] {
            let path = folder.path().join(name);
            save_from(&path, pixels.clone(), &from).unwrap();
            assert_eq!(
                made_from(&path),
                Some(id(&from.path).to_lowercase()),
                "{name}"
            );
            let origin = Origin::new(Some(&path), &from.path, None);
            assert!(origin.may_write(&path), "{name}");
            let read = photo::read(&path).unwrap();
            assert_eq!(read.icc_profile.as_ref(), Some(&profile), "{name}");
            let kept = exif::Reader::new().read_raw(read.exif.unwrap()).unwrap();
            let model = kept.get_field(exif::Tag::Model, exif::In::PRIMARY).unwrap();
            assert_eq!(model.display_value().to_string(), "\"bird\"", "{name}");
            let pairs = read.pixels.iter().zip(pixels.iter());
            let worst = pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            assert!(
                worst <= if name == "a.png" { 0 } else { 12 },
                "{name}: {worst}"
            );
        }
        let path = folder.path().join("a.png");
        let clear = RgbaImage::from_pixel(2, 2, Rgba([9, 8, 7, 100]));
        save_from(&path, clear, &from).unwrap();
        assert_eq!(
            image::open(&path).unwrap().get_pixel(1, 1),
            Rgba([9, 8, 7, 100])
        );
        save_from(&path, GrayImage::from_pixel(2, 2, [99].into()), &from).unwrap();
        assert_eq!(image::open(&path).unwrap().color(), image::ColorType::L8);
        assert!(photo::read(&path).unwrap().exif.is_none());
        assert!(made_from(&path).is_some());
        let error = save_from(&folder.path().join("a.gif"), pixels, &from).unwrap_err();
        assert!(format!("{error:#}").ends_with("a.gif: the extension has to be .jpg or .png"));
    }

    #[test]
    fn an_edited_image_is_recognized_but_not_replaced() {
        let folder = tempdir().unwrap();
        let from = photo(&folder.path().join("photo.jpg"), None, None);
        // Blocks of the maximum size in a JPEG, and the same amount of text in a PNG.
        let block = |start: &[u8]| [start, &[b' '; 65_533][..]].concat();
        let in_jpeg = [0xe1, 0xe1, 0xe2, 0xed].map(|kind| block(&[0xff, kind, 0xff, 0xff]));
        let in_png = block(&[0, 0, 0xff, 0xf9, b't', b'E', b'X', b't']);
        for (name, at, metadata) in [("a.jpg", 20, in_jpeg.concat()), ("a.png", 33, in_png)] {
            let path = folder.path().join(name);
            save_from(&path, RgbImage::new(9, 9), &from).unwrap();
            let mut bytes = fs::read(&path).unwrap();
            bytes.splice(at..at, metadata);
            fs::write(&path, bytes).unwrap();
            assert_eq!(made_from(&path), Some(id(&from.path).to_lowercase()));
            assert!(!may_replace(&path), "{name}");
        }
    }

    #[test]
    fn a_collage_replaces_any_output_but_other_images_only_those_of_the_same_photo() {
        let folder = tempdir().unwrap();
        let picture = DynamicImage::from(RgbImage::from_pixel(300, 200, Rgb([9, 8, 7])));
        for name in ["a.png", "a.jpg"] {
            let path = folder.path().join(name);
            let photo = photo(&folder.path().join("photo.jpg"), None, None);
            save_from(&path, picture.clone(), &photo).unwrap();
            for _ in 0..2 {
                save(&path, &picture, None, may_replace).unwrap();
            }
            let error = save_from(&path, picture.clone(), &photo).unwrap_err();
            let error = format!("{error:#}");
            assert!(error.contains("another file with this name"), "{error}");
            assert_eq!(photo::read(&path).unwrap().pixels.dimensions(), (300, 200));
        }
    }

    #[test]
    fn an_animation_has_a_mark_and_can_be_replaced_until_somebody_edits_it() {
        let frames = [[200, 30, 30, 255], [30, 30, 200, 255]]
            .map(|color| RgbaImage::from_fn(40, 30, |x, _| Rgba(color.map(|c| c - x as u8 / 4))));
        let colors = Colors::of(&frames);
        let mut film = Film::new(Vec::new(), [40, 30], 4, colors).unwrap();
        frames.iter().for_each(|frame| film.add(frame).unwrap());
        let gif = marked_gif(film.finish().unwrap());

        let folder = tempdir().unwrap();
        let file = folder.path().join("birds.gif");
        save_bytes(&file, &gif, may_replace).unwrap();
        assert!(made_from(&file).is_some() && may_replace(&file));
        for (at, name) in [(5, "the header"), (gif.len() - 2, "the last frame")] {
            let mut edited = gif.clone();
            edited[at] ^= 1;
            fs::write(&file, edited).unwrap();
            assert!(!may_replace(&file), "{name}");
        }
    }

    #[test]
    fn the_mark_of_a_script_is_in_its_comment() {
        let script = "/* Two birds. Made with beaker, https://github.com/ericphanson/beaker\n * Pictures:\n */\nplay();\n";
        let page = format!("<style>/* as wide as the window */ canvas {{ width: 9px }}</style><script>\n{script}</script>");
        let folder = tempdir().unwrap();
        for (name, text) in [("birds.js", script), ("birds.html", &page)] {
            let marked = String::from_utf8(marked_script(text.into())).unwrap();
            let lines = Vec::from_iter(marked.lines().filter(|line| !text.contains(line)));
            assert!(
                lines.len() == 1 && lines[0].starts_with(" * beaker: made from"),
                "{lines:?}"
            );
            assert!(marked.contains("beaker\n * beaker: made from"), "{marked}");
            let file = folder.path().join(name);
            save_bytes(&file, marked.as_bytes(), may_replace).unwrap();
            assert!(made_from(&file).is_some() && may_replace(&file));
            fs::write(&file, marked.replace("play", "pause")).unwrap();
            assert!(!may_replace(&file), "{name}");
        }
    }

    #[test]
    fn photos_from_stdin_never_share_output_files() {
        let folder = tempdir().unwrap();
        let input = Source {
            path: INPUT.into(),
            relative: INPUT.into(),
        };
        let name = || {
            let outputs = Outputs::new(std::slice::from_ref(&input), Some(folder.path()));
            let path = outputs.path(&input, None, "_cutout", "png");
            text(path.file_name().unwrap())
        };
        assert_eq!(name(), "photo_cutout.png");
        // All outputs of one photo have the same name.
        for (file, next) in [
            ("Photo_mask.png", "photo-2_cutout.png"),
            ("photo-2_crop-head.jpg", "photo-3_cutout.png"),
        ] {
            fs::write(folder.path().join(file), "").unwrap();
            assert_eq!(name(), next);
        }
    }

    #[test]
    fn a_directory_renamed_during_the_run_is_not_created_again() {
        let folder = folder(&["day/x/a.jpg"]);
        let [day, results] = ["day", "day/crops"].map(|name| folder.path().join(name));
        let photo = Source {
            path: day.join("x/a.jpg"),
            relative: "x/a.jpg".into(),
        };
        let outputs = Outputs::new(std::slice::from_ref(&photo), Some(&results));
        create_folder(&results).unwrap();
        outputs.create_subfolder(&photo).unwrap();
        assert!(results.join("x").is_dir());
        fs::rename(&day, folder.path().join("moved")).unwrap();
        assert!(outputs.create_subfolder(&photo).is_err());
        assert!(!day.exists());
    }

    #[test]
    fn a_failed_save_leaves_no_trace_and_says_where() {
        let folder = folder(&["file", "taken/x.txt"]);
        for name in ["file/a.txt", "taken"] {
            let error = save_bytes(&folder.path().join(name), b"new", |_| true).unwrap_err();
            assert!(error.to_string().contains(name), "{error}");
        }
        assert!(save_bytes(&folder.path().join("gone/a.txt"), b"new", |_| true).is_err());
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 2);
        save_bytes(&folder.path().join("file"), b"new", |_| true).unwrap();
        assert_eq!(fs::read(folder.path().join("file")).unwrap(), b"new");
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_read_only_directory_is_a_clear_error() {
        use std::os::unix::fs::PermissionsExt;
        let folder = folder(&["day/a_cutout.png"]);
        let day = folder.path().join("day");
        fs::set_permissions(&day, fs::Permissions::from_mode(0o555)).unwrap();
        let as_root = fs::write(day.join("probe"), "").is_ok();
        let result = save_bytes(&day.join("a_cutout.png"), b"new", |_| true);
        let folders = [&day, &day.join("new")].map(|folder| create_folder(folder));
        fs::set_permissions(&day, fs::Permissions::from_mode(0o755)).unwrap();
        if !as_root {
            for error in folders.map(|created| created.unwrap_err().to_string()) {
                assert!(error.contains("cannot write to"), "{error}");
                assert!(error.contains("Permission denied"), "{error}");
            }
            let error = format!("{:#}", result.unwrap_err());
            assert!(error.contains("a_cutout.png: Permission denied"), "{error}");
            assert_eq!(fs::read(day.join("a_cutout.png")).unwrap(), b"");
        }
    }

    #[test]
    fn a_copy_never_replaces_another_photo() {
        let folder = tempfile::tempdir().unwrap();
        let [a, b, to] = ["a", "b", "c"].map(|name| folder.path().join(name));
        fs::write(&a, "1").unwrap();
        fs::write(&b, "2").unwrap();
        copy(&a, &to).unwrap();
        copy(&a, &to).unwrap();
        assert!(copy(&b, &to).is_err());
        assert_eq!(fs::read_to_string(&to).unwrap(), "1");
    }

    #[test]
    fn the_raw_file_of_a_jpeg_is_found() {
        let folder = tempfile::tempdir().unwrap();
        for name in ["a.jpg", "a.CR3", "a.PEF", "ab.CR3", "a.xmp"] {
            fs::write(folder.path().join(name), "").unwrap();
        }
        let twins = raw_twins(&folder.path().join("a.jpg"));
        assert_eq!(
            twins,
            ["a.CR3", "a.PEF"].map(|name| folder.path().join(name))
        );
        assert_eq!(raw_twins(&twins[0]), twins[1..]);
    }
}
