//! What is known about a photo, as a line of JSON: what every command prints with `--json`, and takes in
//! place of the photo. `docs/json.md` describes the fields.

use std::borrow::Cow;
use std::io;
use std::path::{Component, PathBuf};

use anyhow::{ensure, Error, Result};
use chrono::NaiveDateTime;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::ser::{Formatter, Serializer};
use serde_json::{Map, Value};

use crate::detector::{or_default, Bird};
use crate::geometry::PixelRect;
use crate::photo::{name_of, Photo, Source};
use crate::series::Place;
use crate::sharpness::Sharpness;
use crate::species::PlaceFrom;

/// Why a record does not fit its photo any more.
pub const CHANGED: &str = "the photo changed after its birds were found";

/// A part is `None` until a command has looked for it. But where `width` is known, so are `taken` and
/// `focal_mm`, and a bird without `sharpness` has none, as far as the photo tells.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// The path from the folder in which beaker runs.
    pub photo: String,
    /// The path below the folder that the user named, unless that is just the file's name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative: Option<String>,
    /// Of the upright photo, in pixels.
    #[serde(
        default,
        deserialize_with = "whole",
        skip_serializing_if = "Option::is_none"
    )]
    pub width: Option<u32>,
    #[serde(
        default,
        deserialize_with = "whole",
        skip_serializing_if = "Option::is_none"
    )]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taken: Option<NaiveDateTime>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub focal_mm: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub birds: Option<Vec<Bird>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub place: Option<PlaceFrom>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cull: Option<Place>,
    /// The picture with boxes drawn on it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boxes: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cutout: Option<Cutout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collage: Option<InCollage>,
    /// Of the whole photo, from 0 to 100, higher is better.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<f32>,
    /// Of the whole photo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sharpness: Option<Sharpness>,
    /// Why the photo could not be handled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// What the user added.
    #[serde(flatten)]
    pub others: Map<String, Value>,
}

/// What was cut out of a photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cutout {
    pub file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    /// The subject's share of the photo.
    pub share: f64,
    /// The subject's place in the photo.
    pub bounds: PixelRect,
}

/// What a collage shows of a photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InCollage {
    pub file: String,
    /// Of the photo's birds in the collage. Birds that overlap share one.
    pub places: Vec<PixelRect>,
    /// Why other birds are not in the collage.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub left_out: Vec<String>,
}

impl Record {
    pub fn new(source: &Source) -> Self {
        let is_name = source.path.file_name() == Some(source.relative.as_os_str());
        let relative = (!is_name).then_some(&source.relative);
        Self {
            photo: name_of(&source.path),
            relative: relative.map(|path| name_of(path)),
            ..Self::default()
        }
    }

    pub fn source(&self) -> Source {
        let path = PathBuf::from(&self.photo);
        let relative = self.relative.as_ref().map(PathBuf::from);
        // Another one could lead out of the folder for results.
        let is_inner = |part: Component| matches!(part, Component::Normal(_));
        let relative = relative
            .filter(|relative| path.ends_with(relative) && relative.components().all(is_inner));
        let name = || path.file_name().unwrap_or(path.as_os_str()).into();
        Source {
            relative: relative.unwrap_or_else(name),
            path,
        }
    }

    pub fn birds(&self) -> &[Bird] {
        self.birds.as_deref().unwrap_or_default()
    }

    /// Not if somebody looked and found none.
    pub fn may_have_birds(&self) -> bool {
        self.birds.as_ref().is_none_or(|birds| !birds.is_empty())
    }

    /// Fails if the birds are not in the photo, or it is not the one that the record is about.
    pub fn check(&self, photo: &Photo) -> Result<()> {
        let (width, height) = photo.pixels.dimensions();
        if let (Some(old_width), Some(old_height)) = (self.width, self.height) {
            if (width, height) != (old_width, old_height) {
                let sizes =
                    format!("{width} x {height} pixels now, not {old_width} x {old_height}");
                return Err(Error::msg(CHANGED).context(format!("it is {sizes}")));
            }
        }
        for (k, bird) in self.birds().iter().enumerate() {
            let inside = bird.body.bbox.clipped(width, height);
            // Other programs give boxes as shares of the photo, from 0 to 1.
            ensure!(
                inside.width() > 1.0 && inside.height() > 1.0,
                "the box of bird {} is not in the photo, which has {width} x {height} pixels; give x1, \
                 y1, x2 and y2 in pixels",
                k + 1
            );
        }
        Ok(())
    }

    /// Notes what the photo itself says, unless that is known.
    pub fn note(&mut self, photo: &Photo) {
        if self.width.is_none() || self.height.is_none() {
            let (width, height) = photo.pixels.dimensions();
            (self.width, self.height) = (Some(width), Some(height));
            self.taken = self.taken.or(photo.taken);
            self.focal_mm = self.focal_mm.or(photo.focal_mm);
        }
    }

    /// Forgets what `beaker detect` finds, and what hangs on that.
    pub fn forget_birds(&mut self) {
        *self = Self {
            width: None,
            height: None,
            birds: None,
            place: None,
            cull: None,
            boxes: None,
            cutout: None,
            collage: None,
            error: None,
            ..std::mem::take(self)
        };
    }

    /// What is left to say of a photo that cannot be handled.
    pub fn failed(&self, error: String) -> Self {
        Self {
            photo: self.photo.clone(),
            relative: self.relative.clone(),
            error: Some(error),
            others: self.others.clone(),
            ..Self::default()
        }
    }

    /// One line of ASCII, which survives every shell, with its line break.
    pub fn line(&self) -> String {
        let mut line = Vec::new();
        self.serialize(&mut Serializer::with_formatter(&mut line, Ascii))
            .expect("a record can be written");
        String::from_utf8(line).expect("it is ASCII") + "\n"
    }
}

/// Writes other letters as `\u00f6`.
struct Ascii;

impl Formatter for Ascii {
    fn write_string_fragment<W>(&mut self, writer: &mut W, fragment: &str) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        for letter in fragment.chars() {
            if letter.is_ascii() {
                writer.write_all(&[letter as u8])?;
            } else {
                for unit in letter.encode_utf16(&mut [0; 2]) {
                    write!(writer, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}

/// Reads records one after the other, however they are spaced, up to the first that is broken. The line
/// in which that begins comes with the error.
pub fn read(bytes: &[u8]) -> (Vec<Record>, Option<(usize, serde_json::Error)>) {
    let bytes = utf8(bytes);
    let mut records = Vec::new();
    let mut stream = serde_json::Deserializer::from_slice(&bytes).into_iter();
    while let Some(record) = stream.next() {
        match record {
            Ok(record) => records.push(record),
            Err(error) => {
                let rest = bytes[stream.byte_offset()..].trim_ascii_start();
                let before = &bytes[..bytes.len() - rest.len()];
                let line = before.iter().filter(|&&byte| byte == b'\n').count() + 1;
                return (records, Some((line, error)));
            }
        }
    }
    (records, None)
}

/// Whether a file that starts like this holds records, or nothing.
pub fn is_lines(start: &[u8]) -> bool {
    matches!(utf8(start).trim_ascii_start(), [] | [b'{', ..])
}

/// Without a byte-order mark. Windows PowerShell saves what a program prints as UTF-16.
fn utf8(bytes: &[u8]) -> Cow<'_, [u8]> {
    let from_utf16 = |unit: fn([u8; 2]) -> u16| {
        let units = bytes.as_chunks().0.iter().map(|&pair| unit(pair));
        let letters = char::decode_utf16(units.skip_while(|&unit| unit == 0xfeff));
        let text = letters.map(|letter| letter.unwrap_or(char::REPLACEMENT_CHARACTER));
        Cow::from(text.collect::<String>().into_bytes())
    };
    match bytes {
        [0xef, 0xbb, 0xbf, rest @ ..] => Cow::from(rest),
        [0xff, 0xfe, ..] | [_, 0, ..] => from_utf16(u16::from_le_bytes),
        [0xfe, 0xff, ..] | [0, _, ..] => from_utf16(u16::from_be_bytes),
        _ => Cow::from(bytes),
    }
}

/// Also takes `1280.0`, which pandas makes of 1280 if another photo has none.
fn whole<'de, D: Deserializer<'de>>(input: D) -> Result<Option<u32>, D::Error> {
    let whole = |number: f64| {
        let is_whole = f64::from(number as u32) == number;
        let error = || D::Error::custom(format!("{number} is no number of pixels"));
        is_whole.then_some(number as u32).ok_or_else(error)
    };
    Option::deserialize(input)?.map(whole).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: &str = r#"{"photo":"day/M\u00f6we \ud83d\udc26.jpg","relative":"b/a.jpg","width":6000,"height":4000,"taken":"2026-05-01T06:00:00.120","focal_mm":600.1,"birds":[{"number":1,"bbox":{"x1":0.1,"y1":2.0,"x2":1234.5677,"y2":3999.9},"confidence":0.95,"angle_degrees":323.7,"head":{"bbox":{"x1":1.0,"y1":2.0,"x2":3.0,"y2":4.0},"confidence":0.7},"sharpness":{"part":"head","verdict":"too_small","blur":43.8,"resolved":40.8,"pixels":50,"detail":83.6},"species":{"rank":"species","scientific":"Pica pica","english":"Eurasian Magpie","probability":0.99,"guesses":[{"scientific":"Pica pica","probability":0.99}]},"crops":["day/a_crop-head.jpg"],"ring":"K7"},{"number":2,"bbox":{"x1":1.0,"y1":2.0,"x2":3.0,"y2":4.0},"confidence":0.5,"species":{"rank":"bird","guesses":[]}}],"place":"photo","cull":{"series":3,"rank":1,"of":5,"keep":true,"lacks_detail":false},"boxes":"day/a_boxes.jpg","cutout":{"file":"day/a_cutout.png","share":0.21,"bounds":{"x":1,"y":2,"width":3,"height":4}},"collage":{"file":"c.png","places":[{"x":1,"y":2,"width":3,"height":4}],"left_out":["too small"]},"quality":71.2,"sharpness":{"blur":43.8,"resolved":40.8,"pixels":4000},"zoo":null,"id":12345678901234567,"note":{"b":[1.0,2],"a":0.1}}"#;

    fn one(line: &str) -> Record {
        let (mut records, error) = read(line.as_bytes());
        assert!(error.is_none(), "{error:?}");
        assert_eq!(records.len(), 1);
        records.remove(0)
    }

    #[test]
    fn a_line_comes_back_as_it_was_with_what_the_user_added() {
        let record = one(FULL);
        assert_eq!(record.photo, "day/Möwe 🐦.jpg");
        assert_eq!(
            record.birds.as_ref().unwrap()[0].others["ring"],
            Value::from("K7")
        );
        assert_eq!(record.line(), format!("{FULL}\n"));
    }

    #[test]
    fn null_is_absent_and_a_box_is_enough_for_a_bird() {
        let record = one(
            r#"{"photo":"a.jpg","width":null,"height":960.0,"cull":null,"birds":[
            {"bbox":{"x1":1,"y1":2,"x2":3,"y2":4},"confidence":null,"head":null,"eyes":null,"crops":null}]}"#,
        );
        let size = (record.width, record.height);
        assert_eq!((size, record.cull), ((None, Some(960)), None));
        let bird = &record.birds.unwrap()[0];
        // A box that somebody drew is no doubtful bird.
        assert_eq!((bird.body.confidence, bird.is_doubtful()), (1.0, false));
        assert_eq!((bird.head, bird.eyes.len(), bird.crops.len()), (None, 0, 0));
        assert!(bird.others.is_empty() && record.others.is_empty());
    }

    #[test]
    fn a_name_by_hand_is_certain() {
        for probability in ["", r#","probability":null"#] {
            let name = r#""scientific":"Pica pica","english":"Eurasian Magpie""#;
            let record = one(&format!(
                r#"{{"photo":"a.jpg","birds":[{{"bbox":{{"x1":1,"y1":2,"x2":3,"y2":4}},"species":{{"rank":"species",{name}{probability}}}}}]}}"#
            ));
            let species = record.birds()[0].species.clone().unwrap();
            assert_eq!(species.name.unwrap().probability, 1.0);
        }
    }

    #[test]
    fn lines_are_read_however_they_are_spaced_and_encoded() {
        let text = "{\"photo\":\"ö.jpg\"}\r\n\r\n{ \"photo\" :\n\"b.jpg\" }{\"photo\":\"c.jpg\"}";
        let wide = |unit: fn(u16) -> [u8; 2]| Vec::from_iter(text.encode_utf16().flat_map(unit));
        let (little, big) = (wide(u16::to_le_bytes), wide(u16::to_be_bytes));
        for bytes in [
            text.as_bytes().to_vec(),
            [&[0xef, 0xbb, 0xbf], text.as_bytes()].concat(),
            [&[0xff, 0xfe], &little[..]].concat(),
            [&[0xfe, 0xff], &big[..]].concat(),
            little,
            big,
        ] {
            assert!(is_lines(&bytes));
            let (records, error) = read(&bytes);
            assert!(error.is_none(), "{error:?}");
            let names = Vec::from_iter(records.iter().map(|record| &record.photo));
            assert_eq!(names, ["ö.jpg", "b.jpg", "c.jpg"]);
        }
        assert!(is_lines(b"") && is_lines(b" \n"));
        assert!(!is_lines(b"\xff\xd8\xff\xe0") && !is_lines(b"[1]") && !is_lines(b"photo"));
    }

    #[test]
    fn what_comes_before_a_broken_line_counts() {
        for (broken, place) in [
            (r#"{"photo":"b.j"#, "line 2 column 13"),
            // The parser notices only in the next line.
            (
                "{\"photo\":\"b.jpg\",\"width\":12\n{\"photo\":\"c.jpg\"}",
                "line 3",
            ),
            (r#"{"width":3}"#, "missing field `photo`"),
            (r#"{"photo":"b.jpg","quality":"high"}"#, "line 2"),
            (r#"{"photo":"b.jpg","width":12.5}"#, "12.5 is no number"),
            (
                r#"{"photo":"b.jpg","birds":[{"bbox":{"x1":1,"y1":2,"x2":3,"y2":4},"species":{"rank":"species","english":"Magpie"}}]}"#,
                "missing field `scientific`",
            ),
            ("oops", "line 2 column 1"),
        ] {
            let (records, error) = read(format!("{{\"photo\":\"a.jpg\"}}\n{broken}").as_bytes());
            let (line, error) = error.unwrap();
            assert!(error.to_string().contains(place), "{error}");
            assert_eq!((records.len(), line), (1, 2));
        }
    }

    #[test]
    fn a_photo_keeps_its_place_below_the_folder_that_was_named() {
        for (path, relative) in [("day/x/a.jpg", "x/a.jpg"), ("day/a.jpg", "a.jpg")] {
            let source = Source {
                path: path.into(),
                relative: relative.into(),
            };
            let record = Record::new(&source);
            assert_eq!(record.relative.is_some(), relative.contains('/'));
            assert_eq!(one(&record.line()).source(), source);
        }
        for stray in ["../../a.jpg", "../day/a.jpg", "b/a.jpg"] {
            let line = format!(r#"{{"photo":"../day/a.jpg","relative":"{stray}"}}"#);
            assert_eq!(one(&line).source().relative.to_str(), Some("a.jpg"));
        }
    }

    #[test]
    fn a_failure_keeps_what_is_the_user_s() {
        let failed = one(FULL).failed("it is cut short".into());
        let line = r#"{"photo":"day/M\u00f6we \ud83d\udc26.jpg","relative":"b/a.jpg","error":"it is cut short","zoo":null,"id":12345678901234567,"note":{"b":[1.0,2],"a":0.1}}"#;
        assert_eq!(failed.line(), format!("{line}\n"));
    }
}
