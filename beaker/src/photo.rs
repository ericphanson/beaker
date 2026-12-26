//! Finding photos and reading them.

use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{fs, io};

use anyhow::{anyhow, bail, ensure, Context, Result};
use chrono::{NaiveDate, NaiveDateTime};
use exif::{Exif, In, Tag, Value};
use glob::{MatchOptions, Pattern};
use image::metadata::Orientation;
use image::{
    imageops, DynamicImage, GrayImage, ImageBuffer, ImageDecoder, ImageError, ImageFormat,
    ImageReader, ImageResult, Pixel, RgbImage,
};

/// Extensions of photos, in lower case.
const PHOTO: [&str; 7] = ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"];
/// Extensions of camera RAW files, which are read through the JPEG preview they hold.
const RAW: [&str; 8] = ["cr2", "cr3", "nef", "arw", "dng", "raf", "orf", "rw2"];

/// A larger photo is an error, not a reason to run out of memory.
const MOST_PIXELS: u64 = 400_000_000;
/// A RAW file's preview with a shorter long side than this is a thumbnail, not a photo.
const LEAST_PREVIEW: u32 = 1000;

/// A photo to handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub path: PathBuf,
    /// The path below the folder the user named, or the bare file name. It is what is kept under
    /// `--output-dir`, so that subfolders do not collapse into one. The folder named by a pattern
    /// is the part before the first wildcard.
    pub relative: PathBuf,
}

/// What the arguments led to.
#[derive(Debug, Default)]
pub struct Found {
    pub photos: Vec<Source>,
    /// Arguments that led to nothing, with the reason. Also folders below them that cannot be read.
    pub problems: Vec<(String, anyhow::Error)>,
    /// Files left out because an earlier run of beaker wrote them.
    pub own_outputs: usize,
    /// RAW files left out because the camera's own JPEG of the same shot was found beside them.
    pub raw_twins: usize,
}

/// A decoded photo, upright.
#[derive(Debug, Clone)]
pub struct Photo {
    /// Transparent parts show mid grey.
    pub pixels: RgbImage,
    /// The file's own transparency, when it has any.
    pub alpha: Option<GrayImage>,
    /// Only ever an RGB profile; one for grey or CMYK would not fit `pixels`.
    pub icc_profile: Option<Vec<u8>>,
    /// When the shutter opened, by the camera's clock, with fractions of a second if recorded.
    pub taken: Option<NaiveDateTime>,
    pub focal_mm: Option<f32>,
    /// Seconds spent reading and decoding.
    pub seconds: f64,
}

/// The photos that files, folders and glob patterns in `arguments` stand for: in the order given,
/// by name within a folder or pattern, and each only once. What beaker wrote itself is taken only
/// when the file is named.
pub fn find(arguments: &[String], recursive: bool, output_dir: Option<&Path>) -> Found {
    let mut search = Search {
        recursive,
        output_dir: output_dir.and_then(|folder| folder.canonicalize().ok()),
        taken: HashSet::new(),
        own_outputs: HashSet::new(),
        raw_twins: HashSet::new(),
        names: HashMap::new(),
        found: Found::default(),
    };
    for argument in arguments {
        if let Err(problem) = search.argument(argument) {
            search.found.problems.push((argument.clone(), problem));
        }
    }
    search.found.own_outputs = search.own_outputs.difference(&search.taken).count();
    search.found.raw_twins = search.raw_twins.difference(&search.taken).count();
    search.found
}

struct Search {
    recursive: bool,
    output_dir: Option<PathBuf>,
    // Real paths of the photos found, and of those left out.
    taken: HashSet<PathBuf>,
    own_outputs: HashSet<PathBuf>,
    raw_twins: HashSet<PathBuf>,
    /// By folder, the names of the photos in it, with and without extension.
    names: HashMap<PathBuf, HashSet<String>>,
    found: Found,
}

impl Search {
    fn argument(&mut self, argument: &str) -> Result<()> {
        let path = Path::new(argument);
        if path.is_dir() {
            let mut files = Vec::new();
            let subfolders = self.list(path, &mut files)?;
            let hint = if subfolders && !self.recursive {
                "; --recursive also looks in the folders inside it"
            } else {
                ""
            };
            ensure!(!files.is_empty(), "no photos in this folder{hint}");
            self.add_all(path, files)
        } else if path.exists() {
            ensure!(
                is_photo(path),
                "not a kind of file beaker reads: JPEG, PNG, WebP, TIFF, BMP or camera RAW ({}); \
                 export others, such as HEIC, as JPEG",
                RAW.join(", ").to_uppercase()
            );
            let relative = path.file_name().context("not a file")?.into();
            self.add(path.into(), relative);
            Ok(())
        } else if argument.contains(['*', '?', '[']) {
            let base = path.ancestors().skip(1).find(|folder| folder.is_dir());
            let base = base.unwrap_or(Path::new(""));
            let levels = path.strip_prefix(base)?.iter();
            let pattern: Vec<Pattern> = levels
                .map(|level| Pattern::new(&text(level)))
                .collect::<Result<_, _>>()
                .context("no such file, nor a valid pattern")?;
            let mut files = Vec::new();
            self.matches(base, &pattern, &mut files)?;
            ensure!(!files.is_empty(), "no photos match this pattern");
            self.add_all(base, files)
        } else {
            path.try_exists()?;
            bail!("no such file or folder")
        }
    }

    /// Collects the photos in `folder`, leaving out hidden files and folders and symlinked folders.
    /// Returns whether there are folders in it.
    fn list(&mut self, folder: &Path, files: &mut Vec<PathBuf>) -> Result<bool> {
        let mut subfolders = false;
        for (name, is_folder) in entries(folder)? {
            let path = folder.join(&name);
            if name.as_encoded_bytes().starts_with(b".") {
                continue;
            } else if is_folder {
                subfolders = true;
                if self.recursive {
                    let listed = self.list(&path, files);
                    self.report(&path, listed);
                }
            } else if is_photo(&path) && path.is_file() {
                files.push(path);
            }
        }
        Ok(subfolders)
    }

    /// Collects the photos below `folder` that match `pattern`, which has an item for each level.
    /// A folder that matches stands for the photos in it. This does not leave the walk to `glob`,
    /// which panics at names that are not Unicode and gets lost where symlinks form circles.
    fn matches(
        &mut self,
        folder: &Path,
        pattern: &[Pattern],
        files: &mut Vec<PathBuf>,
    ) -> Result<()> {
        let Some((level, below)) = pattern.split_first() else {
            return self.list(folder, files).map(drop);
        };
        let any_depth = level.as_str() == "**";
        if any_depth {
            self.matches(folder, below, files)?;
        }
        let options = MatchOptions {
            require_literal_leading_dot: true,
            ..MatchOptions::new()
        };
        for (name, is_folder) in entries(folder)? {
            let path = folder.join(&name);
            if !level.matches_with(&text(&name), options) {
                continue;
            } else if is_folder {
                let matched = self.matches(&path, if any_depth { pattern } else { below }, files);
                self.report(&path, matched);
            } else if below.is_empty() && is_photo(&path) && path.is_file() {
                files.push(path);
            }
        }
        Ok(())
    }

    /// Notes, once, what went wrong with a folder that the user did not name.
    fn report<T>(&mut self, folder: &Path, result: Result<T>) {
        let folder = folder.display().to_string();
        let problems = &mut self.found.problems;
        if let Err(problem) = result {
            if problems.iter().all(|(known, _)| *known != folder) {
                problems.push((folder, problem));
            }
        }
    }

    /// Adds `files`, found below `base`, by name.
    fn add_all(&mut self, base: &Path, files: Vec<PathBuf>) -> Result<()> {
        let twins: HashSet<PathBuf> = files
            .iter()
            .filter(|file| !is_raw(file))
            .map(|file| file.with_extension(""))
            .collect();
        let mut sources: Vec<Source> = files
            .into_iter()
            .map(|path| {
                let relative = path.strip_prefix(base).unwrap_or(&path).to_path_buf();
                Source { path, relative }
            })
            .collect();
        sources.sort_by_cached_key(|source| natural_key(&source.relative));

        let real_base = or_here(base).canonicalize()?;
        let output_dir = self
            .output_dir
            .clone()
            .filter(|folder| folder.starts_with(&real_base) && *folder != real_base);
        let mut any = false;
        for Source { path, relative } in sources {
            let real = real_or_same(&path);
            if output_dir.as_ref().is_some_and(|dir| real.starts_with(dir))
                || self.is_own_output(base, &relative)
            {
                self.own_outputs.insert(real);
            } else if is_raw(&path) && twins.contains(&path.with_extension("")) {
                self.raw_twins.insert(real);
            } else {
                any = true;
                self.add(path, relative);
            }
        }
        ensure!(
            any,
            "beaker wrote all the photos here; to use them, name the files"
        );
        Ok(())
    }

    fn add(&mut self, path: PathBuf, relative: PathBuf) {
        if self.taken.insert(real_or_same(&path)) {
            self.found.photos.push(Source { path, relative });
        }
    }

    /// Whether the name is that of another photo plus one of beaker's suffixes. The other photo is
    /// in the same folder, or in the matching one if `--output-dir` was a folder below `base`.
    fn is_own_output(&mut self, base: &Path, relative: &Path) -> bool {
        let stem = relative.file_stem().unwrap_or_default().to_string_lossy();
        let folder = relative.parent().unwrap_or(Path::new(""));
        stem.match_indices('_')
            .filter(|&(at, _)| is_output_suffix(&stem[at..]))
            .any(|(at, _)| {
                let photo = &stem[..at];
                // `Outputs` numbers whole file names, as in `a.jpg-2`.
                let numbered = photo
                    .rsplit_once('-')
                    .filter(|(file, last)| is_number(last) && is_photo(Path::new(file)));
                (0..=folder.components().count()).any(|outer| {
                    let folder: PathBuf = folder.components().skip(outer).collect();
                    let names = self.names_in(base.join(folder));
                    names.contains(photo) || numbered.is_some_and(|(file, _)| names.contains(file))
                })
            })
    }

    fn names_in(&mut self, folder: PathBuf) -> &HashSet<String> {
        self.names.entry(folder).or_insert_with_key(|folder| {
            let entries = fs::read_dir(or_here(folder)).into_iter().flatten();
            let paths = entries.flatten().map(|entry| entry.path());
            paths
                .filter(|path| is_photo(path))
                .flat_map(|path| [path.file_stem().map(text), path.file_name().map(text)])
                .flatten()
                .collect()
        })
    }
}

/// The names in a folder, and whether they are folders, which symlinks to folders are not.
fn entries(folder: &Path) -> Result<Vec<(OsString, bool)>> {
    let entry = |entry: io::Result<fs::DirEntry>| {
        let entry = entry?;
        Ok((entry.file_name(), entry.file_type()?.is_dir()))
    };
    fs::read_dir(or_here(folder))
        .and_then(|entries| entries.map(entry).collect())
        .map_err(|error| anyhow!("cannot read this folder: {error}"))
}

/// The path without symlinks; as it is if that fails, which is for `read` to report.
fn real_or_same(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.into())
}

fn text(name: &OsStr) -> String {
    name.to_string_lossy().into_owned()
}

/// `folder`, or `.` when it is empty, as the parent of a bare file name is.
pub(crate) fn or_here(folder: &Path) -> &Path {
    if folder.as_os_str().is_empty() {
        Path::new(".")
    } else {
        folder
    }
}

fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|extension| extensions.contains(&extension.to_lowercase().as_str()))
}

pub fn is_raw(path: &Path) -> bool {
    has_extension(path, &RAW)
}

fn is_photo(path: &Path) -> bool {
    has_extension(path, &PHOTO) || is_raw(path)
}

fn is_number(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

/// Whether beaker, or a version before 0.7, appends this to a photo's name.
fn is_output_suffix(suffix: &str) -> bool {
    let Some(crop) = suffix.strip_prefix("_crop") else {
        return ["_cutout", "_mask", "_boxes", "_bounding-box"].contains(&suffix);
    };
    let class = match crop.rsplit_once('-') {
        Some((class, last)) if is_number(last) => class,
        _ => crop,
    };
    class.is_empty()
        || class
            .strip_prefix(['-', '_'])
            .is_some_and(|class| ["bird", "head", "eye", "eyes", "beak"].contains(&class))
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

/// Reads a photo. The decoder is chosen by content, except that RAW files, which look like TIFF, are
/// known by extension; what is read of them is the largest JPEG preview inside.
pub fn read(path: &Path) -> Result<Photo> {
    let start = Instant::now();
    let photo = fs::read(path)
        .map_err(anyhow::Error::from)
        .and_then(|bytes| {
            if is_raw(path) {
                decode_raw(&bytes)
            } else {
                decode(&bytes, &exif_of(&bytes))
            }
        })
        .map_err(|error| anyhow!("cannot read {}: {error}", path.display()))?;
    Ok(Photo {
        seconds: start.elapsed().as_secs_f64(),
        ..photo
    })
}

/// Decodes a photo; the first of `blocks` that has a tag decides about it.
fn decode(bytes: &[u8], blocks: &[Exif]) -> Result<Photo> {
    ensure!(!bytes.is_empty(), "the file is empty");
    use ImageFormat::{Bmp, Jpeg, Png, Tiff, WebP};
    let format = image::guess_format(bytes)
        .ok()
        .filter(|format| [Jpeg, Png, WebP, Tiff, Bmp].contains(format))
        .context("its content is not JPEG, PNG, WebP, TIFF or BMP")?;
    let mut decoder = decoder(bytes, format).map_err(explain)?;
    let (width, height) = decoder.dimensions();
    ensure!(
        u64::from(width) * u64::from(height) <= MOST_PIXELS,
        "{width} x {height} pixels are too many"
    );
    let icc_profile = decoder.icc_profile().ok().flatten();
    let image = DynamicImage::from_decoder(decoder).map_err(explain)?;
    ensure!(
        format != Jpeg || !is_cut_short(bytes, &image),
        "the file is cut short"
    );
    let (pixels, alpha) = split_alpha(image);
    let orientation = orientation(blocks).unwrap_or(Orientation::NoTransforms);
    Ok(Photo {
        pixels: upright(pixels, orientation),
        alpha: alpha.map(|alpha| upright(alpha, orientation)),
        icc_profile: icc_profile.filter(|profile| profile.get(16..20) == Some(b"RGB ")),
        taken: taken(blocks),
        focal_mm: focal_length(blocks),
        seconds: 0.0,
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
    decode(jpeg, &blocks)
}

/// The metadata of a RAW file. Most are TIFF files, some with a magic number of their own; a CR3 file
/// has boxes that each hold a small TIFF file.
fn raw_exif(bytes: &[u8]) -> Vec<Exif> {
    let tiffs = if bytes.get(4..12) == Some(b"ftypcrx ") {
        let boxed = |name| {
            let start = bytes.windows(4).position(|here| here == name)? + 4;
            Some(bytes[start..].chunks(1 << 16).next()?.to_vec())
        };
        [boxed(b"CMT1"), boxed(b"CMT2")]
    } else {
        [Some(bytes.to_vec()), None]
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
    use exif::experimental::Writer;
    use exif::Field;
    use image::codecs::jpeg::JpegEncoder;
    use image::{ImageEncoder, Luma, Rgb, Rgba};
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
        let inside = |name: &str| folder.path().join(name).to_str().unwrap().to_string();
        let arguments: Vec<String> = arguments.iter().map(|name| inside(name)).collect();
        find(&arguments, recursive, Some(&folder.path().join("out")))
    }

    fn relative(found: &Found) -> Vec<String> {
        let name = |photo: &Source| photo.relative.to_str().unwrap().replace('\\', "/");
        found.photos.iter().map(name).collect()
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
        let link = folder.path().join("day/link");
        std::os::unix::fs::symlink(folder.path().join("elsewhere"), link).unwrap();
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
        let found = find(&["./../example*.jpg".into()], false, None);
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
    fn symlinks_in_a_circle_are_not_followed() {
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
    fn beakers_own_outputs_are_left_out_unless_named() {
        let folder = folder(&[
            "a.jpg",
            "a_cutout.png",
            "a_crop-head-12.jpg",
            "a_crop_eyes-3.jpg",
            "a_bounding-box.jpg",
            "a.jpg_mask.png",
            "a.jpg-2_mask.png",
            "b_cutout.png",
            "a_crop-nest.jpg",
            "a_mask-2.png",
            "old/a_boxes.jpg",
            "old/b_boxes.jpg",
        ]);
        let photos = ["a.jpg", "a_crop-nest.jpg", "a_mask-2.png", "b_cutout.png"];
        let found = find_in(&folder, &[""], false);
        assert_eq!(relative(&found), photos);
        assert_eq!(found.own_outputs, 6);

        // `old` was an --output-dir.
        let found = find_in(&folder, &[""], true);
        assert_eq!(relative(&found)[4..], ["old/b_boxes.jpg"]);
        assert_eq!(found.own_outputs, 7);

        let found = find_in(&folder, &["*.png", "a_cutout.png"], false);
        assert_eq!(
            relative(&found),
            ["a_mask-2.png", "b_cutout.png", "a_cutout.png"]
        );
        assert_eq!(found.own_outputs, 2);

        let found = find_in(&folder, &["*_bounding-box.jpg"], false);
        assert!(found.photos.is_empty());
        assert!(found.problems[0].1.to_string().contains("name the files"));
    }

    #[test]
    fn a_raw_file_gives_way_to_the_jpeg_beside_it() {
        let folder = folder(&["a.CR2", "a.JPG", "b.CR2", "sub/a.nef"]);
        let found = find_in(&folder, &[""], true);
        assert_eq!(relative(&found), ["a.JPG", "b.CR2", "sub/a.nef"]);
        assert_eq!(found.raw_twins, 1);
        let found = find_in(&folder, &["*.CR2"], false);
        assert_eq!(relative(&found), ["a.CR2", "b.CR2"]);
        let found = find_in(&folder, &["a.JPG", "a.CR2"], false);
        assert_eq!(relative(&found), ["a.JPG", "a.CR2"]);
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
            "b.heic: not a kind of file beaker reads: JPEG",
            "empty: no photos in this folder",
            "outer: no photos in this folder; --recursive",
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
        let folder = folder(&["a[1].jpg", "a1.jpg", "b*.jpg", "bc.jpg", "[2024]/d.jpg"]);
        let arguments = ["a[1].jpg", "b*.jpg", "[2024]/*.jpg"];
        let found = find_in(&folder, &arguments, false);
        assert_eq!(relative(&found), ["a[1].jpg", "b*.jpg", "d.jpg"]);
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
        assert!(photo.alpha.is_none() && photo.seconds > 0.0);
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
            (b"", "the file is empty"),
            (b"Not a photo", "its content is not JPEG"),
        ] {
            let error = read_bytes("a.jpg", bytes).unwrap_err().to_string();
            assert!(error.starts_with("cannot read /"), "{error}");
            assert!(error.contains(&format!("a.jpg: {reason}")), "{error}");
        }
        let error = read(Path::new("nowhere/a.jpg")).unwrap_err().to_string();
        assert!(error.starts_with("cannot read nowhere/a.jpg: "), "{error}");
    }

    #[test]
    fn a_jpeg_without_its_end_marker_is_read() {
        let whole = jpeg(&red_blue(64, 64));
        let pixels = read_bytes("a.jpg", &whole).unwrap().pixels;
        let short = |missing| read_bytes("a.jpg", &whole[..whole.len() - missing]);
        assert!(short(2).unwrap().pixels == pixels);
        for missing in [3, 4, 5, 10, 50, 80] {
            let error = short(missing).unwrap_err().to_string();
            assert!(
                error.contains("the file is cut short"),
                "{missing}: {error}"
            );
        }
        // Of a progressive one, all of the last pass could be missing.
        let frame = whole.windows(2).position(|pair| pair == [0xff, 0xc0]);
        let mut progressive = whole.clone();
        progressive[frame.unwrap() + 1] = 0xc2;
        assert!(!jpeg_header(&progressive).unwrap().has_one_scan);
        assert!(jpeg_header(&whole).unwrap().has_one_scan);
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
        }

        let small = [&exif_block(&[when], false), &thumbnail[..]].concat();
        let error = read_bytes("a.nef", &small).unwrap_err().to_string();
        assert!(
            error.contains("only a small preview (160 x 120)"),
            "{error}"
        );
        let error = read_bytes("a.dng", sensor).unwrap_err().to_string();
        assert!(error.contains("no JPEG preview"), "{error}");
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
            &preview,
        ];
        let turned_preview = with_exif(&preview, &[turned(6), when(Tag::DateTimeOriginal)]);
        let raf = [b"FUJIFILMCCD-RAW 0201", &turned_preview[..]];
        for (name, bytes) in [("a.cr3", cr3.concat()), ("a.raf", raf.concat())] {
            let photo = read_bytes(name, &bytes).unwrap();
            assert_eq!(photo.pixels.dimensions(), (800, 1200), "{name}");
            assert_eq!(photo.taken, time(0), "{name}");
        }
    }
}
