//! The mark in each file created by beaker. It records which photo the file was created from, and contains a checksum
//! that shows whether the file has been modified since.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process;
use std::sync::LazyLock;
#[cfg(not(target_arch = "wasm32"))]
use std::time::SystemTime;

use chrono::NaiveDateTime;
use flate2::Crc;
#[cfg(target_arch = "wasm32")]
use web_time::SystemTime;

use crate::photo::{is_raw, parent, real, text, INPUT};

const MARK: &str = "beaker: made from ";
/// Used in place of a photo name for collages.
pub(crate) const MANY: &str = "many photos";
/// The mark is within this many bytes of the start of a file, even if another program has inserted EXIF data, XMP,
/// IPTC and a color profile before it, which are blocks of up to 64 KB each. Reading this much is cheap compared to
/// the photos, which have several megabytes.
const START: usize = 5 * 64 * 1024;

/// The photo that a file is created from.
pub struct Origin {
    /// The name of the photo, preceded by the name of its directory unless the file is in the same directory.
    name: String,
    /// Distinguishes the photo from others with the same name. This is the capture time or, if there is none and the
    /// file is in a different directory, the path of the photo's directory. The file only contains a checksum of it,
    /// because a path can contain private information that should not end up in shared images.
    details: String,
}

/// Identifies this run. A later run cannot tell whether it gets the same photo from stdin.
static RUN: LazyLock<String> =
    LazyLock::new(|| format!("{:?}", (SystemTime::now(), process::id())));

impl Origin {
    /// The origin of an image created from `photo`. `file` is the path where the image will be saved, if it is known.
    /// If it is not, and `photo` is a bare file name, as for a photo decoded from memory, the mark does not contain the
    /// name of a directory.
    pub fn new(file: Option<&Path>, photo: &Path, taken: Option<NaiveDateTime>) -> Self {
        if photo == Path::new(INPUT) {
            return Origin {
                name: "standard input".into(),
                details: RUN.clone(),
            };
        }
        let folder = real(parent(photo));
        let is_beside = file.is_some_and(|file| real(parent(file)) == folder);
        let id = id(photo);
        let is_bare = file.is_none() && photo.parent() == Some(Path::new(""));
        let name = id.rsplit('/').next().filter(|_| is_beside || is_bare);
        Origin {
            name: name.unwrap_or(&id).to_string(),
            details: match taken {
                Some(taken) => taken.to_string(),
                None if is_beside => String::new(),
                None => text(folder.as_os_str()),
            },
        }
    }

    /// The origin of a file created from several photos.
    pub fn many() -> Self {
        Origin {
            name: MANY.into(),
            details: String::new(),
        }
    }

    /// The mark for a file whose other contents are `rest`.
    pub fn mark(&self, rest: &[u8]) -> String {
        format!("{}{:08x}\n", self.start(), checksum(rest))
    }

    /// The mark without the checksum of the rest of the file.
    fn start(&self) -> String {
        let details = checksum(self.details.as_bytes());
        format!("{MARK}{} #{details:08x}-", self.name)
    }

    /// Whether beaker may write to `file` without destroying anything. This is the case if the file does not exist, or
    /// if beaker created it from the same photo and it has not been modified or made read-only since.
    pub fn may_write(&self, file: &Path) -> bool {
        let start = self.start().to_lowercase();
        is_free(file) || unchanged(file).is_some_and(|mark| mark.starts_with(&start))
    }
}

/// Like [`Origin::may_write`], but the file may have been created from any photo. Used for files that the user
/// specified explicitly.
pub fn may_replace(file: &Path) -> bool {
    is_free(file) || unchanged(file).is_some()
}

pub(crate) fn is_free(file: &Path) -> bool {
    file.symlink_metadata().is_err()
}

/// The mark of a file in lowercase, if the file has not been modified or made read-only.
fn unchanged(file: &Path) -> Option<String> {
    let is_read_only = file.metadata().ok()?.permissions().readonly();
    let bytes = fs::read(file).ok()?;
    let line = line(&bytes[..bytes.len().min(START)])?;
    // Number of bytes before and after the line that also belong to the mark. See `encode` in `outputs`.
    let (before, after) = match bytes[0] {
        0xff => (4, 0),
        0x89 => (21, 4),
        b'G' => (3, 1),
        _ => (0, 0),
    };
    let start = &bytes[..line.start.saturating_sub(before)];
    let end = bytes.get(line.end + after..).unwrap_or_default();
    let rest = checksum(&[start, end].concat());
    let mark = String::from_utf8_lossy(&bytes[line]).to_lowercase();
    (mark.ends_with(&format!("-{rest:08x}\n")) && !is_read_only).then_some(mark)
}

fn checksum(bytes: &[u8]) -> u32 {
    let mut check = Crc::new();
    check.update(bytes);
    check.sum()
}

/// The position of the mark.
fn line(start: &[u8]) -> Option<std::ops::Range<usize>> {
    let is_mark = |part: &[u8]| part == MARK.as_bytes();
    let from = start.windows(MARK.len()).position(is_mark)?;
    let length = start[from..].iter().position(|&byte| byte == b'\n')? + 1;
    Some(from..from + length)
}

/// The `id` in lowercase of the photo that a file was created from, or `MANY`. This also works if the file has been
/// modified. `None` if beaker did not create the file, or if the file has replaced that photo.
pub(crate) fn made_from(file: &Path) -> Option<String> {
    if is_raw(file) {
        return None; // Beaker does not create RAW files, so there is no need to open them.
    }
    let mut start = Vec::with_capacity(START);
    let opened = File::open(file).ok()?;
    opened.take(START as u64).read_to_end(&mut start).ok()?;
    let line = String::from_utf8_lossy(&start[line(&start)?]).into_owned();
    let from = line[MARK.len()..].rsplit_once(" #")?.0;
    let from = match from {
        MANY => from.to_string(),
        from if from.contains('/') => from.to_lowercase(),
        name => id(&file.with_file_name(name)).to_lowercase(),
    };
    Some(from).filter(|from| *from != id(file).to_lowercase())
}

/// The name of the photo's directory and of the photo, such as `day1/a.jpg`.
pub(crate) fn id(photo: &Path) -> String {
    let folder = real(parent(photo));
    let [folder, name] = [folder.file_name(), photo.file_name()].map(Option::unwrap_or_default);
    format!("{}/{}", text(folder), text(name)).replace(char::is_control, "?")
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use std::path::PathBuf;
    use tempfile::tempdir;

    /// Writes a stand-in for a file created by beaker.
    fn make(file: &Path, photo: &Path, taken: Option<NaiveDateTime>) {
        fs::create_dir_all(parent(file)).unwrap();
        let mark = Origin::new(Some(file), photo, taken).mark(b"# results");
        fs::write(file, format!("# {mark}results")).unwrap();
    }

    #[test]
    fn only_an_unchanged_file_from_the_same_photo_may_be_replaced() {
        let folder = tempdir().unwrap();
        let path = |name: &str| folder.path().join(name);
        let (file, photo) = (path("a_cutout.png"), path("a.jpg"));
        let origin = Origin::new(Some(&file), &photo, None);
        assert!(origin.may_write(&file) && may_replace(&file), "it is free");
        make(&file, &photo, None);
        assert!(origin.may_write(&file) && may_replace(&file));
        assert!(!Origin::new(Some(&file), &path("b.jpg"), None).may_write(&file));

        let whole = fs::read_to_string(&file).unwrap();
        for changed in [
            whole.replace("results", "Results"),
            whole.clone() + "more",
            format!("# My note\n{whole}"),
            whole.lines().next().unwrap().to_string(),
            String::new(),
        ] {
            fs::write(&file, &changed).unwrap();
            assert!(!origin.may_write(&file), "{changed}");
            assert!(!may_replace(&file), "{changed}");
        }
        fs::write(&file, whole).unwrap();
        let mut permissions = fs::metadata(&file).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&file, permissions).unwrap();
        assert!(!may_replace(&file), "it is read-only");
        fs::create_dir(path("folder")).unwrap();
        assert!(!may_replace(&path("folder")));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_leads_nowhere_is_not_replaced() {
        let folder = tempdir().unwrap();
        let link = folder.path().join("sheet.html");
        std::os::unix::fs::symlink("/nowhere/sheet.html", &link).unwrap();
        assert!(!may_replace(&link));
    }

    #[test]
    fn a_photo_from_stdin_has_no_directory() {
        let mark = Origin::new(None, Path::new("upload.jpg"), None).mark(b"");
        assert!(mark.starts_with("beaker: made from upload.jpg #"), "{mark}");
    }

    #[test]
    fn photos_of_one_name_are_told_apart_by_time_or_place() {
        let folder = tempdir().unwrap();
        let path = |name: &str| folder.path().join(name);
        let day = |day| NaiveDate::from_ymd_opt(2026, 5, day)?.and_hms_opt(6, 0, 0);
        let may = |file: &PathBuf, photo, taken| {
            Origin::new(Some(file), &path(photo), taken).may_write(file)
        };
        let far = path("out/a_cutout.png");
        make(&far, &path("card1/100/a.jpg"), None);
        assert!(may(&far, "card1/100/a.jpg", None));
        assert!(!may(&far, "card2/100/a.jpg", None));
        make(&far, &path("card1/100/a.jpg"), day(1));
        assert!(may(&far, "card2/100/a.jpg", day(1)), "the folder was moved");
        assert!(!may(&far, "card1/100/a.jpg", day(2)));

        // Next to the photo, the directory is not part of the mark, so that it can be moved.
        make(&path("day/a_cutout.png"), &path("day/a.jpg"), None);
        fs::rename(path("day"), path("moved")).unwrap();
        assert!(may(&path("moved/a_cutout.png"), "moved/a.jpg", None));
        assert!(!may(&path("moved/a_cutout.png"), "moved/a.jpg", day(1)));
        assert_eq!(
            made_from(&path("moved/a_cutout.png")).unwrap(),
            "moved/a.jpg"
        );
    }
}
