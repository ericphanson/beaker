//! The line in each file that beaker makes. It tells what the file is made from, and whether it still
//! is as beaker left it.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use chrono::NaiveDateTime;
use flate2::Crc;

use crate::photo::{parent, real, text};

const MARK: &str = "beaker: made from ";
/// What stands for the photos of a collage.
pub(crate) const MANY: &str = "many photos";
/// The mark is within this many bytes from the start of a file, also in a JPEG in which another program
/// put the EXIF data, XMP, IPTC and colour profile before it: four blocks of up to 64 KB. To read as much
/// costs little beside the photos, which have megabytes.
const START: usize = 5 * 64 * 1024;

/// What a file is made from.
pub struct Origin {
    /// The photo's name, after that of its folder if the file is in another one.
    name: String,
    /// What tells the photo from others of that name: its time or else, in another folder, its place.
    /// It is part of the checksum only, because a path tells more about the user than belongs in a
    /// picture to share.
    details: String,
}

impl Origin {
    /// Of a `file` made from `photo`.
    pub fn new(file: &Path, photo: &Path, taken: Option<NaiveDateTime>) -> Self {
        let folder = real(parent(photo));
        let is_beside = folder == real(parent(file));
        let id = id(photo);
        let name = id.rsplit('/').next().filter(|_| is_beside);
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
        let mut check = Crc::new();
        check.update(self.details.as_bytes());
        check.update(rest);
        format!("{MARK}{} #{:08x}\n", self.name, check.sum())
    }

    /// Whether nothing is lost when beaker writes `file`: there is none, or beaker made it from the
    /// same photo and nobody changed it or made it read-only.
    pub fn may_write(&self, file: &Path) -> bool {
        let Ok(metadata) = file.symlink_metadata() else {
            return true;
        };
        let bytes = fs::read(file).unwrap_or_default();
        let Some(line) = line(&bytes[..bytes.len().min(START)]) else {
            return false;
        };
        // What belongs to the mark before and after its line: see `save` in `outputs`.
        let (before, after) = match bytes[0] {
            0xff => (4, 0),
            0x89 => (21, 4),
            _ => (0, 0),
        };
        let start = &bytes[..line.start.saturating_sub(before)];
        let end = bytes.get(line.end + after..).unwrap_or_default();
        let found = String::from_utf8_lossy(&bytes[line]).to_lowercase();
        found == self.mark(&[start, end].concat()).to_lowercase()
            && !metadata.permissions().readonly()
    }
}

/// Where the mark is.
fn line(start: &[u8]) -> Option<std::ops::Range<usize>> {
    let is_mark = |part: &[u8]| part == MARK.as_bytes();
    let from = start.windows(MARK.len()).position(is_mark)?;
    let length = start[from..].iter().position(|&byte| byte == b'\n')? + 1;
    Some(from..from + length)
}

/// What beaker made a file from, also if it was changed since: the `id` of a photo in lower case, or
/// `MANY`. `None` if beaker did not make it.
pub(crate) fn made_from(file: &Path) -> Option<String> {
    let mut start = Vec::with_capacity(START);
    let opened = File::open(file).ok()?;
    opened.take(START as u64).read_to_end(&mut start).ok()?;
    let line = String::from_utf8_lossy(&start[line(&start)?]).into_owned();
    let from = line[MARK.len()..].rsplit_once(" #")?.0;
    if from == MANY || from.contains('/') {
        return Some(from.to_lowercase());
    }
    Some(id(&file.with_file_name(from)).to_lowercase())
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
        let mark = Origin::new(file, photo, taken).mark(b"# results");
        fs::write(file, format!("# {mark}results")).unwrap();
    }

    #[test]
    fn only_an_unchanged_file_from_the_same_photo_may_be_replaced() {
        let folder = tempdir().unwrap();
        let path = |name: &str| folder.path().join(name);
        let (file, photo) = (path("a_cutout.png"), path("a.jpg"));
        let origin = Origin::new(&file, &photo, None);
        assert!(origin.may_write(&file), "there is no such file");
        make(&file, &photo, None);
        assert!(origin.may_write(&file));
        assert!(!Origin::new(&file, &path("b.jpg"), None).may_write(&file));
        assert!(!Origin::many().may_write(&file));

        let whole = fs::read_to_string(&file).unwrap();
        for changed in [
            whole.replace("results", "Results"),
            whole.replace("a.jpg", "b.jpg"),
            whole.clone() + "more",
            format!("# My note\n{whole}"),
            whole.lines().next().unwrap().to_string(),
            String::new(),
        ] {
            fs::write(&file, &changed).unwrap();
            assert!(!origin.may_write(&file), "{changed}");
        }
        fs::write(&file, whole).unwrap();
        let mut permissions = fs::metadata(&file).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&file, permissions).unwrap();
        assert!(!origin.may_write(&file), "it is read-only");
        fs::create_dir(path("folder")).unwrap();
        assert!(!origin.may_write(&path("folder")));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_leads_nowhere_is_not_replaced() {
        let folder = tempdir().unwrap();
        let link = folder.path().join("sheet.html");
        std::os::unix::fs::symlink("/nowhere/sheet.html", &link).unwrap();
        assert!(!Origin::many().may_write(&link));
    }

    #[test]
    fn photos_of_one_name_are_told_apart_by_time_or_place() {
        let folder = tempdir().unwrap();
        let path = |name: &str| folder.path().join(name);
        let day = |day| NaiveDate::from_ymd_opt(2026, 5, day)?.and_hms_opt(6, 0, 0);
        let may =
            |file: &PathBuf, photo, taken| Origin::new(file, &path(photo), taken).may_write(file);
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
