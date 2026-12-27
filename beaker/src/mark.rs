//! The line in each file that beaker makes. It tells what the file is made from, and whether it still
//! is as beaker left it.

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
/// What stands for the photos of a collage.
pub(crate) const MANY: &str = "many photos";
/// The mark is within this many bytes from the start of a file, also in a JPEG in which another program
/// put the EXIF data, XMP, IPTC and colour profile before it: four blocks of up to 64 KB. To read as much
/// costs little beside the photos, which have megabytes.
const START: usize = 5 * 64 * 1024;

/// What a file is made from.
pub struct Origin {
    /// The photo's name, after that of its folder unless the file is known to be in the same one.
    name: String,
    /// What tells the photo from others of that name: its time or else, in another folder, its place.
    /// The file has only a checksum of it, because a path tells more about the user than belongs in a
    /// picture to share.
    details: String,
}

/// Stands for this run. A later one cannot know whether standard input gives it the same photo.
static RUN: LazyLock<String> =
    LazyLock::new(|| format!("{:?}", (SystemTime::now(), process::id())));

impl Origin {
    /// Of what is made from `photo`, and saved as `file` if beaker knows where that will be. If it does not, and
    /// the photo has a bare name, as one that came as bytes, there is no folder to tell.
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

    /// Of a file made from the photos of a run.
    pub fn many() -> Self {
        Origin {
            name: MANY.into(),
            details: String::new(),
        }
    }

    /// The line for a file that is `rest` without it.
    pub fn mark(&self, rest: &[u8]) -> String {
        format!("{}{:08x}\n", self.start(), checksum(rest))
    }

    /// The mark up to the checksum of the rest of the file.
    fn start(&self) -> String {
        let details = checksum(self.details.as_bytes());
        format!("{MARK}{} #{details:08x}-", self.name)
    }

    /// Whether nothing is lost when beaker writes `file`: there is none, or beaker made it from the
    /// same photo and nobody changed it or made it read-only.
    pub fn may_write(&self, file: &Path) -> bool {
        let start = self.start().to_lowercase();
        is_free(file) || unchanged(file).is_some_and(|mark| mark.starts_with(&start))
    }
}

/// The same for a file that the user named, whatever it was made from.
pub fn may_replace(file: &Path) -> bool {
    is_free(file) || unchanged(file).is_some()
}

pub(crate) fn is_free(file: &Path) -> bool {
    file.symlink_metadata().is_err()
}

/// The mark of a file, in lower case, if that still is as beaker left it.
fn unchanged(file: &Path) -> Option<String> {
    let is_read_only = file.metadata().ok()?.permissions().readonly();
    let bytes = fs::read(file).ok()?;
    let line = line(&bytes[..bytes.len().min(START)])?;
    // What belongs to the mark before and after its line: see `encode` in `outputs`.
    let (before, after) = match bytes[0] {
        0xff => (4, 0),
        0x89 => (21, 4),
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

/// Where the mark is.
fn line(start: &[u8]) -> Option<std::ops::Range<usize>> {
    let is_mark = |part: &[u8]| part == MARK.as_bytes();
    let from = start.windows(MARK.len()).position(is_mark)?;
    let length = start[from..].iter().position(|&byte| byte == b'\n')? + 1;
    Some(from..from + length)
}

/// What beaker made a file from, also if it was changed since: the `id` of a photo in lower case, or
/// `MANY`. `None` if beaker did not make it, or if it took the place of that photo.
pub(crate) fn made_from(file: &Path) -> Option<String> {
    if is_raw(file) {
        return None; // Beaker makes none, so there is no need to open them.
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

/// The photo's name after that of its folder.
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

    /// Writes what stands for a file that beaker made.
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
    fn a_photo_that_came_as_bytes_has_no_folder() {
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

        // Beside the photo, the folder does not matter, so that it can be moved.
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
