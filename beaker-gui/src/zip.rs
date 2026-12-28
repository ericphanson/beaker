//! Archives of files that are stored as they are, for browsers: photos cannot be made smaller, and what is between the
//! files is all that has to be computed. The browser puts the parts together, so the files need not be in memory.

use chrono::{Datelike, NaiveDateTime, Timelike};

const VERSION: u16 = 20;
/// Names are UTF-8.
const FLAGS: u16 = 0x0800;

#[derive(Debug, Default)]
pub struct Zip {
    /// The list of all files, for the end.
    list: Vec<u8>,
    files: usize,
    /// How long the archive is so far.
    length: usize,
}

impl Zip {
    /// What comes before the contents of the next file.
    pub fn next(&mut self, name: &str, taken: Option<NaiveDateTime>, contents: &[u8]) -> Vec<u8> {
        let [time, date] = taken.map_or([0, 0x21], time);
        let size = (contents.len() as u32).to_le_bytes();
        let mut about = Vec::new();
        for number in [VERSION, FLAGS, 0, time, date] {
            about.extend(number.to_le_bytes());
        }
        about.extend(crc32fast::hash(contents).to_le_bytes());
        about.extend([size, size].concat());
        about.extend((name.len() as u16).to_le_bytes());
        about.extend([0; 2]);

        self.list.extend(b"PK\x01\x02");
        self.list.extend(VERSION.to_le_bytes());
        self.list.extend(&about);
        self.list.extend([0; 10]);
        self.list.extend((self.length as u32).to_le_bytes());
        self.list.extend(name.as_bytes());

        let start = [b"PK\x03\x04", &about[..], name.as_bytes()].concat();
        self.files += 1;
        self.length += start.len() + contents.len();
        start
    }

    /// What comes after the last file, or `None` if the archive is too large for this format.
    pub fn end(&self) -> Option<Vec<u8>> {
        let files = u16::try_from(self.files).ok()?.to_le_bytes();
        let [size, start] = [self.list.len(), self.length];
        u32::try_from(size + start).ok()?;
        let [size, start] = [size, start].map(|number| (number as u32).to_le_bytes());
        let end = [files, files].concat();
        let end = [b"PK\x05\x06\0\0\0\0", &end[..], &size, &start, &[0; 2]].concat();
        Some([&self.list[..], &end].concat())
    }
}

/// The time and the date as in MS-DOS, which has steps of 2 seconds.
fn time(taken: NaiveDateTime) -> [u16; 2] {
    let time = (taken.hour() << 11) | (taken.minute() << 5) | (taken.second() / 2);
    let year = taken.year().clamp(1980, 2107) as u32 - 1980;
    let date = (year << 9) | (taken.month() << 5) | taken.day();
    [time as u16, date as u16]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_can_read_an_archive() {
        let taken = NaiveDateTime::parse_from_str("2026-05-04 07:08:10", "%Y-%m-%d %H:%M:%S");
        let files = [("Möwe/a.jpg", &b"first"[..]), ("b.txt", b"")];
        let mut zip = Zip::default();
        let mut bytes = Vec::new();
        for (name, contents) in files {
            bytes.extend(zip.next(name, taken.ok(), contents));
            bytes.extend(contents);
        }
        bytes.extend(zip.end().unwrap());
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("a.zip");
        std::fs::write(&file, bytes).unwrap();
        let program =
            "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None; \
            print([(i.filename, i.date_time, z.read(i)) for i in z.infolist()])";
        let mut python = std::process::Command::new("python3");
        let read = python.args(["-c", program]).arg(file).output().unwrap();
        let text = String::from_utf8(read.stdout).unwrap();
        let expected = "[('Möwe/a.jpg', (2026, 5, 4, 7, 8, 10), b'first'), ('b.txt', (2026, 5, 4, 7, 8, 10), b'')]\n";
        assert_eq!(text, expected);
    }
}
