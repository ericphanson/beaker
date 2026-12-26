//! Names of output files, and saving them safely.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{fs, io, process};

use anyhow::{anyhow, bail, Result};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{DynamicImage, ExtendedColorType, GrayImage, ImageEncoder, RgbImage, RgbaImage};

use crate::photo::{or_here, Source};

const JPEG_QUALITY: u8 = 95;

/// EXIF with one entry, "Software".
const COLLAGE: &[u8] =
    b"II*\0\x08\0\0\0\x01\0\x31\x01\x02\0\x0f\0\0\0\x1a\0\0\0\0\0\0\0beaker collage\0";

/// Decides where the outputs of a run go. No output path is ever an input of the run, and no two
/// inputs share an output, not even where `a.jpg` and `A.JPG` are the same file.
///
/// Outputs are named after the photo without its extension. Where that is ambiguous, the extension
/// stays: `a.jpg` and `a.png` lead to `a.jpg_cutout.png` and `a.png_cutout.png`. Where photos from
/// different folders would meet in the output folder, all photos keep the name of their folder too:
/// `day1/a_cutout.png` and `day2/a_cutout.png`.
#[derive(Debug, Clone)]
pub struct Outputs {
    /// By path of the photo.
    places: HashMap<PathBuf, Place>,
    /// Keys of the photos.
    inputs: HashSet<String>,
    /// Keys of the folders with the names chosen for the photos.
    names: HashSet<String>,
}

#[derive(Debug, Clone)]
struct Place {
    folder: PathBuf,
    /// The same folder without symlinks, for keys.
    real_folder: PathBuf,
    /// Which of the possible names is the photo's own; see `name`.
    choice: usize,
    /// How many photos have this file name but for case. They take turns at the numbered names.
    namesakes: usize,
}

impl Place {
    fn new(folder: PathBuf) -> Self {
        Place {
            real_folder: real(or_here(&folder)),
            folder,
            choice: 0,
            namesakes: 1,
        }
    }

    fn key(&self, photo: &Path, choice: usize) -> String {
        key(&self.real_folder.join(name(photo, choice)))
    }
}

impl Outputs {
    pub fn new(sources: &[Source], output_dir: Option<&Path>) -> Self {
        let paths = sources.iter().map(|source| &source.path);
        let folders = match output_dir {
            Some(output_dir) => folders_in(output_dir, sources),
            None => paths.clone().map(|path| path.with_file_name("")).collect(),
        };
        let places = folders.into_iter().map(Place::new);
        let mut places: Vec<(&PathBuf, Place)> = paths.clone().zip(places).collect();
        Outputs {
            names: choose_names(&mut places),
            inputs: paths.flat_map(|path| input_keys(path)).collect(),
            places: places
                .into_iter()
                .map(|(path, place)| (path.clone(), place))
                .collect(),
        }
    }

    /// `path(photo.jpg, "_cutout", "png")` is `photo_cutout.png`, next to the photo or in the
    /// output folder. `source` must be one of those given to `new`.
    pub fn path(&self, source: &Source, suffix: &str, extension: &str) -> PathBuf {
        let place = &self.places[&source.path];
        let mut choice = place.choice;
        loop {
            let file = format!("{}{suffix}.{extension}", name(&source.path, choice));
            let is_input = self.inputs.contains(&key(&place.real_folder.join(&file)));
            let is_anothers =
                choice != place.choice && self.names.contains(&place.key(&source.path, choice));
            if !is_input && !is_anothers {
                return place.folder.join(file);
            }
            choice += place.namesakes;
        }
    }
}

/// Gives each photo a name that no other has, and returns the keys of these names.
fn choose_names(places: &mut [(&PathBuf, Place)]) -> HashSet<String> {
    let mut namesakes: HashMap<String, usize> = HashMap::new();
    for (path, place) in places.iter() {
        *namesakes.entry(place.key(path, 1)).or_default() += 1;
    }
    for (path, place) in places.iter_mut() {
        place.namesakes = namesakes[&place.key(path, 1)];
    }
    loop {
        let mut photos_by_name: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, (path, place)) in places.iter().enumerate() {
            let name = place.key(path, place.choice);
            photos_by_name.entry(name).or_default().push(i);
        }
        if photos_by_name.len() == places.len() {
            return photos_by_name.into_keys().collect();
        }
        for photos in photos_by_name.values().filter(|photos| photos.len() > 1) {
            // A name with an extension stays with the first photo that chose it.
            let owner = photos.iter().find(|&&i| places[i].1.choice > 0).copied();
            for &i in photos.iter().filter(|&&i| Some(i) != owner) {
                places[i].1.choice += 1;
            }
        }
    }
}

/// The names to try for the outputs of `a.jpg`, in order: `a`, `a.jpg`, `a.jpg-2`, `a.jpg-3`...
fn name(photo: &Path, choice: usize) -> String {
    let text = |name: Option<&OsStr>| name.unwrap_or_default().to_string_lossy().into_owned();
    match choice {
        0 => text(photo.file_stem()),
        1 => text(photo.file_name()),
        n => format!("{}-{n}", text(photo.file_name())),
    }
}

/// The same for paths that some file systems take for the same.
fn key(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

/// Where the photo is and, if that is a symlink, where it leads.
fn input_keys(photo: &Path) -> [String; 2] {
    let name = photo.file_name().unwrap_or_default();
    [real(photo), real(parent(photo)).join(name)].map(|path| key(&path))
}

fn parent(path: &Path) -> &Path {
    or_here(path.parent().unwrap_or(path))
}

/// The path without symlinks and `..`. Its last parts need not exist.
fn real(path: &Path) -> PathBuf {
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

/// The folder for each photo's outputs: `output_dir`, then as many folders above the one the user
/// named as it takes to keep photos of different folders apart (mostly none), then the folders below
/// it.
fn folders_in(output_dir: &Path, sources: &[Source]) -> Vec<PathBuf> {
    // Each photo's folder, as the real path of the one the user named and the rest.
    let homes: Vec<(PathBuf, &Path)> = sources
        .iter()
        .map(|Source { path, relative }| {
            let named = path.ancestors().nth(relative.iter().count());
            let below = relative.parent().unwrap_or(Path::new(""));
            (real(or_here(named.unwrap_or(Path::new("")))), below)
        })
        .collect();
    let place = |above: usize, (named, below): &(PathBuf, &Path)| -> PathBuf {
        let mut names: Vec<Component> = named.components().rev().take(above).collect();
        names.retain(|name| matches!(name, Component::Normal(_)));
        names.iter().rev().collect::<PathBuf>().join(below)
    };
    let keeps_apart = |&above: &usize| {
        let mut owners = HashMap::new();
        homes.iter().zip(sources).all(|(home, source)| {
            let output = key(&place(above, home).join(name(&source.path, 0)));
            *owners.entry(output).or_insert(home) == home
        })
    };
    let most = homes.iter().map(|(named, _)| named.iter().count()).max();
    let most = most.unwrap_or(0);
    let above = (0..most).find(keeps_apart).unwrap_or(most);
    homes
        .iter()
        .map(|home| output_dir.join(place(above, home)))
        .collect()
}

/// Saves as JPEG or PNG, by the extension of `path`, keeping the colour profile.
pub fn save_rgb(path: &Path, pixels: &RgbImage, icc_profile: Option<&[u8]>) -> Result<()> {
    let color = ExtendedColorType::Rgb8;
    save(path, pixels, pixels.dimensions(), color, icc_profile, None)
}

/// Saves a PNG with transparency, keeping the colour profile.
pub fn save_rgba(path: &Path, pixels: &RgbaImage, icc_profile: Option<&[u8]>) -> Result<()> {
    let color = ExtendedColorType::Rgba8;
    save(path, pixels, pixels.dimensions(), color, icc_profile, None)
}

/// Saves a grey PNG, such as a mask.
pub fn save_gray(path: &Path, pixels: &GrayImage) -> Result<()> {
    let color = ExtendedColorType::L8;
    save(path, pixels, pixels.dimensions(), color, None, None)
}

/// Saves as JPEG or PNG, with a mark for `is_collage`.
pub fn save_collage(path: &Path, picture: &DynamicImage) -> Result<()> {
    let size = (picture.width(), picture.height());
    let color = picture.color().into();
    save(path, picture.as_bytes(), size, color, None, Some(COLLAGE))
}

/// Whether this is a picture that `save_collage` made.
pub fn is_collage(path: &Path) -> bool {
    let mut start = Vec::new();
    let read = fs::File::open(path).and_then(|file| file.take(1024).read_to_end(&mut start));
    read.is_ok() && start.windows(COLLAGE.len()).any(|part| part == COLLAGE)
}

fn save(
    path: &Path,
    pixels: &[u8],
    size: (u32, u32),
    color: ExtendedColorType,
    icc_profile: Option<&[u8]>,
    exif: Option<&[u8]>,
) -> Result<()> {
    let mut bytes = Vec::new();
    let extension = path.extension().unwrap_or_default().to_ascii_lowercase();
    match extension.to_str() {
        Some("jpg" | "jpeg") => {
            let encoder = JpegEncoder::new_with_quality(&mut bytes, JPEG_QUALITY);
            encode(encoder, pixels, size, color, icc_profile, exif)
        }
        // The encoder's default is its fast setting: on 24 megapixels 0.4 s instead of 13 s, for
        // files about 20 % larger.
        Some("png") => {
            let encoder = PngEncoder::new(&mut bytes);
            encode(encoder, pixels, size, color, icc_profile, exif)
        }
        _ => bail!("cannot save {}: neither .jpg nor .png", path.display()),
    }
    .map_err(|error| anyhow!("cannot save {}: {error}", path.display()))?;
    save_bytes(path, &bytes)
}

fn encode(
    mut encoder: impl ImageEncoder,
    pixels: &[u8],
    (width, height): (u32, u32),
    color: ExtendedColorType,
    icc_profile: Option<&[u8]>,
    exif: Option<&[u8]>,
) -> Result<()> {
    if let Some(profile) = icc_profile {
        encoder.set_icc_profile(profile.to_vec())?;
    }
    if let Some(exif) = exif {
        encoder.set_exif_metadata(exif.to_vec())?;
    }
    Ok(encoder.write_image(pixels, width, height, color)?)
}

/// Writes a file under a temporary name in the same folder and then renames it, so that a reader
/// never sees half of it and a failure leaves the old one. Creates the folder.
pub fn save_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let folder = parent(path);
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    let temporary = folder.join(format!(".beaker-{}-{count}.tmp", process::id()));
    fs::create_dir_all(folder)
        .and_then(|()| fs::write(&temporary, bytes))
        .and_then(|()| fs::rename(&temporary, path))
        .map_err(|error| {
            let _ = fs::remove_file(&temporary);
            let hint = match error.kind() {
                io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem => {
                    "; use --output-dir to write elsewhere"
                }
                _ => "",
            };
            anyhow!("cannot save {}: {error}{hint}", path.display())
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::photo;
    use image::{GenericImageView, Rgb, Rgba};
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

    /// Where the cutouts of the photos that `arguments` lead to go, below the folder.
    fn cutouts(folder: &TempDir, arguments: &[&str], output_dir: Option<&str>) -> Vec<String> {
        let inside = |name: &&str| folder.path().join(name);
        let arguments: Vec<String> = arguments
            .iter()
            .map(|name| inside(name).to_str().unwrap().into())
            .collect();
        let output_dir = output_dir.map(|name| inside(&name));
        let photos = photo::find(&arguments, true, output_dir.as_deref()).photos;
        let outputs = Outputs::new(&photos, output_dir.as_deref());
        photos
            .iter()
            .map(|photo| {
                let path = outputs.path(photo, "_cutout", "png");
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
        // They are recognised in the next run.
        for name in names {
            fs::write(folder.path().join(name), "").unwrap();
        }
        assert_eq!(cutouts(&folder, &[""], None), names);
    }

    /// Macs and Windows cannot keep both photos in one folder.
    #[cfg(target_os = "linux")]
    #[test]
    fn photos_that_differ_in_case_get_different_names_on_any_system() {
        let folder = folder(&["b.jpg", "B.JPG"]);
        let names = ["B.JPG_cutout.png", "b.jpg-2_cutout.png"];
        assert_eq!(cutouts(&folder, &[""], None), names);
        for name in names {
            fs::write(folder.path().join(name), "").unwrap();
        }
        assert_eq!(cutouts(&folder, &[""], None), names);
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
        // Nothing meets here.
        assert_eq!(
            cutouts(&folder, &["may/day1", "june/day1/c.jpg"], Some("out")),
            ["out/a_cutout.png", "out/c_cutout.png"]
        );
    }

    #[test]
    fn no_output_replaces_a_photo_of_the_run() {
        let folder = folder(&["a.jpg", "a_cutout.png", "a.jpg.png"]);
        let arguments = ["a.jpg", "a_cutout.png"];
        let safe = ["a.jpg_cutout.png", "a_cutout_cutout.png"];
        assert_eq!(cutouts(&folder, &arguments, None), safe);
        // Also when the output folder is the photos' own, spelled differently.
        let spelled = cutouts(&folder, &arguments, Some("nowhere/.."));
        assert_eq!(spelled, safe.map(|name| format!("nowhere/../{name}")));
        // `a.jpg` is the name of the third photo already.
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
                    for (suffix, extension) in [("_cutout", "png"), ("_mask", "png"), ("", "toml")]
                    {
                        let output = lower(outputs.path(source, suffix, extension));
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

    #[test]
    fn saved_photos_keep_pixels_and_profile() {
        let folder = tempdir().unwrap();
        let profile = [&[0; 16], &b"RGB "[..], &[7; 70_000]].concat();
        // One-pixel stripes survive in a JPEG only at full colour resolution.
        let pixels = RgbImage::from_fn(64, 64, |x, _| {
            Rgb([[200, 60, 60], [60, 60, 200]][x as usize % 2])
        });
        for name in ["new/folder/a.JPG", "a.png"] {
            let path = folder.path().join(name);
            save_rgb(&path, &pixels, Some(&profile)).unwrap();
            let photo = photo::read(&path).unwrap();
            assert_eq!(photo.icc_profile.as_ref(), Some(&profile), "{name}");
            let pairs = photo.pixels.iter().zip(pixels.iter());
            let worst = pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            assert!(
                worst <= if name == "a.png" { 0 } else { 12 },
                "{name}: {worst}"
            );
        }
        let path = folder.path().join("a.png");
        let clear = RgbaImage::from_pixel(2, 2, Rgba([9, 8, 7, 100]));
        save_rgba(&path, &clear, None).unwrap();
        assert_eq!(
            image::open(&path).unwrap().get_pixel(1, 1),
            Rgba([9, 8, 7, 100])
        );
        save_gray(&path, &GrayImage::from_pixel(2, 2, [99].into())).unwrap();
        assert_eq!(image::open(&path).unwrap().color(), image::ColorType::L8);
        let error = save_rgb(&folder.path().join("a.gif"), &pixels, None).unwrap_err();
        assert!(error.to_string().ends_with("a.gif: neither .jpg nor .png"));
    }

    #[test]
    fn collages_are_recognised() {
        let folder = tempdir().unwrap();
        let picture = RgbImage::from_pixel(300, 200, Rgb([9, 8, 7]));
        for name in ["a.png", "a.jpg"] {
            let path = folder.path().join(name);
            assert!(!is_collage(&path));
            save_rgb(&path, &picture, None).unwrap();
            assert!(!is_collage(&path));
            save_collage(&path, &picture.clone().into()).unwrap();
            assert!(is_collage(&path));
            assert_eq!(photo::read(&path).unwrap().pixels.dimensions(), (300, 200));
        }
    }

    #[test]
    fn a_failed_save_leaves_no_trace_and_says_where() {
        let folder = folder(&["file", "taken/x.txt"]);
        for name in ["file/a.txt", "taken"] {
            let error = save_bytes(&folder.path().join(name), b"new").unwrap_err();
            assert!(error.to_string().contains(name), "{error}");
        }
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 2);
        save_bytes(&folder.path().join("file"), b"new").unwrap();
        assert_eq!(fs::read(folder.path().join("file")).unwrap(), b"new");
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_read_only_folder_is_a_clear_error() {
        use std::os::unix::fs::PermissionsExt;
        let folder = folder(&["day/a_cutout.png"]);
        let day = folder.path().join("day");
        fs::set_permissions(&day, fs::Permissions::from_mode(0o555)).unwrap();
        let as_root = fs::write(day.join("probe"), "").is_ok();
        let result = save_bytes(&day.join("a_cutout.png"), b"new");
        fs::set_permissions(&day, fs::Permissions::from_mode(0o755)).unwrap();
        if !as_root {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("a_cutout.png: Permission denied"), "{error}");
            assert!(error.contains("--output-dir"), "{error}");
            assert_eq!(fs::read(day.join("a_cutout.png")).unwrap(), b"");
        }
    }
}
