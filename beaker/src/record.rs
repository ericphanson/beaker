//! The JSON record of a photo. Every command prints one record per line with `--json`, and accepts records as input in
//! place of photos. The fields are described in `docs/guide/json.md`.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{self, BufReader, Cursor, Read};
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, ensure, Error, Result};
use beaker_animation::scene::Stage;
use beaker_animation::{Way, Wish};
use beaker_collage::Reason;
use chrono::NaiveDateTime;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::ser::{Formatter, Serializer};
use serde_json::{json, Map, Value};

use crate::collage::{Credit, Decoration, Scenery};
use crate::detector::{or_default, Bird, Detections};
use crate::geometry::PixelRect;
use crate::models;
use crate::photo::{is_photo, name_of, Input, Photo, Source, INPUT};
use crate::scene::{Habitat, Label};
use crate::series::Place;
use crate::session::ModelRun;
use crate::sharpness::Sharpness;
use crate::species::LocationSource;

/// The error for a record whose photo does not exist.
pub const MISSING: &str = "no such file";

/// The error for a record that no longer matches its photo.
pub const CHANGED: &str = "the photo has changed since its birds were detected";

/// How the results of a command were computed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MadeBy {
    /// The version of beaker.
    pub version: String,
    /// See [`models::id`].
    pub model: String,
    /// The options that were used and change the results.
    #[serde(flatten)]
    pub options: Map<String, Value>,
}

/// The results for one photo. A field is `None` until a command has computed it. If `width` is set, the metadata has
/// been read, so `taken` and `focal_mm` are only `None` if the photo does not have them. In the same way, if a bird has
/// no `sharpness`, it could not be measured.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// The path of the photo, absolute or relative to the current directory.
    pub photo: String,
    /// The path relative to the directory given by the user, unless this is just the file name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative: Option<String>,
    /// Width in pixels, after applying the EXIF orientation.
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
    /// `None` even if the detector has been run, if the habitat is uncertain or there are no birds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub habitat: Option<Label<Habitat>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_source: Option<LocationSource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cull: Option<Place>,
    /// File name of the copy with bounding boxes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boxes: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cutout: Option<Cutout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collage: Option<InCollage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub animation: Option<InAnimation>,
    /// Technical quality of the whole photo, from 0 to 100. Higher is better.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<f32>,
    /// Sharpness of the whole photo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sharpness: Option<Sharpness>,
    /// How the results of each command, such as `detect`, were computed.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub made_by: BTreeMap<String, MadeBy>,
    /// Who took the photo, and what others may do with it. Somebody who knows it adds it to the record.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credit: Option<Credit>,
    /// Why the photo could not be processed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Fields that beaker does not know. They are passed through unchanged.
    #[serde(flatten)]
    pub others: Map<String, Value>,
}

/// The result of `beaker cutout` for a photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cutout {
    pub file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    /// Fraction of the photo that the subject covers.
    pub fraction: f64,
    /// Bounding box of the subject.
    pub bounds: PixelRect,
}

/// The result of `beaker collage` for a photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InCollage {
    pub file: String,
    /// The picture behind the birds, if it is one of beaker's.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Option::is_none"
    )]
    pub background: Option<Scenery>,
    /// What is around the birds of all photos.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub decorations: Vec<Decoration>,
    /// Where the background, the decorations and the font of the title come from.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub credits: Vec<Credit>,
    /// The files with the pages that show the birds and the credits.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub credits_files: Vec<String>,
    /// Which of the birds that a person has chosen for a pattern or as the special one are from this photo, counted from 1.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub main: Vec<usize>,
    /// Where the birds of this photo are in the collage. Birds that overlap are cut out together and share one place.
    pub places: Vec<PlaceInCollage>,
    /// Why other birds of this photo are left out.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub left_out: Vec<Reason>,
}

/// Where a bird is in a collage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaceInCollage {
    /// The bounding box of the bird, without its border.
    #[serde(flatten)]
    pub bounds: PixelRect,
    /// How far the bird is turned clockwise.
    #[serde(default, deserialize_with = "or_default")]
    pub turned_degrees: f32,
    /// Whether left and right are swapped, which is done before turning.
    #[serde(default, deserialize_with = "or_default")]
    pub mirrored: bool,
    /// Why the bird would have been left out if there were enough others.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flaw: Option<String>,
    /// Why it is there, so large, and turned like that, the most important reason first.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub reasons: Vec<Reason>,
}

/// The result of `beaker animate` for a photo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InAnimation {
    /// Empty if it could not be saved, for example because no bird has a place in it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub file: String,
    /// The name of the picture behind the birds, or the path of a photo. `None` for a plain color.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    /// Where the background and the plants in front come from.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub credits: Vec<Credit>,
    /// The files of the page with the credits, like those of a collage.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub credits_files: Vec<String>,
    /// Where the sky, the water and the ground are, if the background is a photo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<Stage>,
    /// The birds of this photo that move. Birds that overlap are cut out together and move together.
    pub birds: Vec<Moving>,
    /// Why other birds of this photo are left out.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub left_out: Vec<Reason>,
    /// The reasons for what is the same for all photos, such as the background.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub reasons: Vec<Reason>,
}

/// What a bird does in an animation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Moving {
    /// The name of its species, or of its genus or family if the species is uncertain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// What it does in a scene, in one or two words, for example `circles`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verb: Option<String>,
    /// The same as one of the values of `--way`, and those that are possible for this bird in this scene or collage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub way: Option<Way>,
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub ways: Vec<Way>,
    /// What is wrong with it in a scene. It is there because there are few others.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flaw: Option<String>,
    /// Where it is if it stays in its place in a collage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub place: Option<PlaceInCollage>,
    /// What somebody wanted of this bird.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wish: Option<Wish>,
    /// What chance decides about this bird depends on this number and on `--seed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
    /// Why it does that. The most important reason is the first one.
    #[serde(default, deserialize_with = "or_default")]
    pub reasons: Vec<Reason>,
    /// When it flies away and comes back, and how it reacts to what happens if the animation has an input.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub events: Vec<Reaction>,
}

/// Something that a bird does, and why.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Reaction {
    pub seconds: f32,
    pub text: String,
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
        // Other values could point outside of the output directory.
        let is_inner = |part: Component| matches!(part, Component::Normal(_));
        let relative = relative
            .filter(|relative| path.ends_with(relative) && relative.components().all(is_inner));
        let name = || path.file_name().unwrap_or(path.as_os_str()).into();
        Source {
            relative: relative.unwrap_or_else(name),
            path,
        }
    }

    /// Converts a path relative to `folder` to one relative to the current directory.
    pub(crate) fn below(mut self, folder: &Path) -> Self {
        if self.photo != INPUT {
            self.photo = name_of(&folder.join(&self.photo));
        }
        self
    }

    /// Why the photo cannot be opened, or `None` if it exists.
    pub fn problem(&self) -> Option<String> {
        let path = Path::new(&self.photo);
        let is_input = path == Path::new(INPUT);
        // A record can also contain the error for an argument that was not a photo.
        let is_one = self.error.is_none() || is_photo(path);
        let missing = if is_input {
            "this photo was read from stdin and cannot be read again; save it to a file first"
        } else {
            MISSING
        };
        let is_there = is_one && !is_input && path.is_file();
        (!is_there).then(|| self.error.clone().unwrap_or(missing.into()))
    }

    pub fn birds(&self) -> &[Bird] {
        self.birds.as_deref().unwrap_or_default()
    }

    /// False if the detector has been run and found no birds.
    pub fn may_have_birds(&self) -> bool {
        self.birds.as_ref().is_none_or(|birds| !birds.is_empty())
    }

    /// Fails if the size of the photo does not match the record, or if a bird is outside the photo.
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
            // Some programs write boxes as fractions of the photo size, from 0 to 1.
            ensure!(
                inside.width() > 1.0 && inside.height() > 1.0,
                "the bounding box of bird {} is empty or outside the photo ({width} x {height} pixels); x1, y1, x2 \
                 and y2 have to be in pixels",
                k + 1
            );
        }
        Ok(())
    }

    /// Adds the size and metadata of the photo, unless the record already has them.
    pub fn note(&mut self, photo: &Photo) {
        if self.width.is_none() || self.height.is_none() {
            let (width, height) = photo.pixels.dimensions();
            (self.width, self.height) = (Some(width), Some(height));
            self.taken = self.taken.or(photo.taken);
            self.focal_mm = self.focal_mm.or(photo.focal_mm);
        }
    }

    /// Adds the results of the detector.
    pub fn set_detections(&mut self, found: Detections) {
        (self.birds, self.habitat) = (Some(found.birds), found.habitat);
    }

    /// Notes how the results of `command` were computed: with this version of beaker, a model, and the options that
    /// change the results, such as [`detector::Options`](crate::detector::Options). An option that was not used is
    /// null, false, 0 or empty.
    pub fn set_made_by(&mut self, command: &str, model: &ModelRun, options: impl Serialize) {
        let options = serde_json::to_value(options).unwrap_or_default();
        let mut options = options.as_object().cloned().unwrap_or_default();
        let unused = [json!(null), json!(false), json!(0), json!([])];
        options.retain(|_, value| !unused.contains(value));
        let made_by = MadeBy {
            version: env!("CARGO_PKG_VERSION").into(),
            model: models::id(&model.name, &model.md5),
            options,
        };
        self.made_by.insert(command.into(), made_by);
    }

    /// Removes the results of `beaker detect`, and all results that depend on them.
    pub fn forget_birds(&mut self) {
        self.made_by.retain(|command, _| command == "quality");
        *self = Self {
            width: None,
            height: None,
            birds: None,
            habitat: None,
            location_source: None,
            cull: None,
            boxes: None,
            cutout: None,
            collage: None,
            animation: None,
            error: None,
            ..std::mem::take(self)
        };
    }

    /// The record of a photo that could not be processed.
    pub fn failed(&self, error: String) -> Self {
        Self {
            photo: self.photo.clone(),
            relative: self.relative.clone(),
            error: Some(error),
            others: self.others.clone(),
            ..Self::default()
        }
    }

    /// The record as one line of JSON, including the line break. It only contains ASCII characters, so that shells
    /// with other encodings do not corrupt it.
    pub fn line(&self) -> String {
        let mut line = Vec::new();
        self.serialize(&mut Serializer::with_formatter(&mut line, Ascii))
            .expect("a record can be written");
        String::from_utf8(line).expect("it is ASCII") + "\n"
    }
}

/// Escapes all other characters, as in `\u00f6`.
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

/// Reads records from a stream, up to the first invalid one. The whitespace between them does not matter. Each record
/// is returned as soon as its last byte has arrived, because the program that writes them may wait for a response
/// before it sends the next one.
pub struct Lines {
    text: Text,
    has_some: bool,
    is_over: bool,
}

impl Lines {
    /// Checks the start of `input`. If it contains something other than JSON records, returns the unchanged input as
    /// an error. Empty input is accepted.
    pub fn open(input: Input) -> io::Result<Result<Self, Input>> {
        let mut input = BufReader::new(input);
        let mut start = Vec::new();
        for byte in input.by_ref().bytes() {
            let byte = byte?;
            start.push(byte);
            let is_letter = !byte.is_ascii_whitespace();
            if start.len() >= 4 && is_letter && !utf8(&start).trim_ascii_start().is_empty() {
                break;
            }
        }
        let text = utf8(&start);
        if !matches!(text.trim_ascii_start(), [] | [b'{', ..]) {
            return Ok(Err(Box::new(Cursor::new(start).chain(input))));
        }
        let bytes: Input = if let Cow::Owned(_) = text {
            input.read_to_end(&mut start)?;
            Box::new(Cursor::new(utf8(&start).into_owned()))
        } else {
            Box::new(Cursor::new(text.into_owned()).chain(input))
        };
        Ok(Ok(Self {
            text: Text { bytes, line: 1 },
            has_some: false,
            is_over: false,
        }))
    }
}

impl Iterator for Lines {
    type Item = Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_over {
            return None;
        }
        let is_space = |byte: &io::Result<u8>| byte.as_ref().is_ok_and(u8::is_ascii_whitespace);
        #[expect(clippy::unbuffered_bytes, reason = "`text` holds a buffer")]
        let first = self.text.by_ref().bytes().find(|byte| !is_space(byte))?;
        let line = self.text.line;
        let record = first.map_err(Error::from).and_then(|first| {
            let first = [first];
            let text = first.chain(&mut self.text);
            let mut letters = serde_json::Deserializer::from_reader(text);
            Ok(Record::deserialize(&mut letters)?)
        });
        self.is_over = record.is_err();
        let record = record.map_err(|error| {
            let error = error.to_string();
            // This is probably valid JSON from another program.
            if !self.has_some && error.starts_with("missing field `photo`") {
                return anyhow!("not a JSON record from beaker: the field `photo` is missing");
            }
            // The parser counts lines from the start of the record, so its line number is dropped.
            let error = match error.rsplit_once(" at line ") {
                Some((error, place)) => match place.strip_prefix("1 ") {
                    Some(column) => format!("{error} at {column}"),
                    None => error.to_string(),
                },
                None => error,
            };
            anyhow!("line {line} is invalid, so the rest of the input is ignored: {error}")
        });
        self.has_some = true;
        Some(record)
    }
}

/// Counts lines while reading.
struct Text {
    bytes: Input,
    line: usize,
}

impl Read for Text {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let read = self.bytes.read(buffer)?;
        self.line += buffer[..read].iter().filter(|&&byte| byte == b'\n').count();
        Ok(read)
    }
}

/// Converts to UTF-8 and removes a byte order mark. Windows PowerShell saves the output of programs as UTF-16.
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

/// Also accepts `1280.0`, since pandas converts integers to floats if the column has missing values.
fn whole<'de, D: Deserializer<'de>>(input: D) -> Result<Option<u32>, D::Error> {
    let whole = |number: f64| {
        let is_whole = f64::from(number as u32) == number;
        let error = || D::Error::custom(format!("{number} is not a whole number of pixels"));
        is_whole.then_some(number as u32).ok_or_else(error)
    };
    Option::deserialize(input)?.map(whole).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    const FULL: &str = r#"{"photo":"day/M\u00f6we \ud83d\udc26.jpg","relative":"b/a.jpg","width":6000,"height":4000,"taken":"2026-05-01T06:00:00.120","focal_mm":600.1,"birds":[{"number":1,"bbox":{"x1":0.1,"y1":2.0,"x2":1234.5677,"y2":3999.9},"confidence":0.95,"angle_degrees":323.7,"pose":{"name":"in_vegetation","confidence":0.93},"head":{"bbox":{"x1":1.0,"y1":2.0,"x2":3.0,"y2":4.0},"confidence":0.7},"sharpness":{"part":"head","verdict":"too_small","blur":43.8,"resolved":40.8,"pixels":30,"detail":8.25},"species":{"rank":"species","scientific":"Pica pica","english":"Eurasian Magpie","probability":0.99,"family":{"scientific":"Corvidae","english":"Crows, Jays, and Magpies","order":"Passeriformes"},"guesses":[{"scientific":"Pica pica","probability":0.99}]},"crops":["day/a_crop-head.jpg"],"ring":"K7"},{"number":2,"bbox":{"x1":1.0,"y1":2.0,"x2":3.0,"y2":4.0},"confidence":0.5,"species":{"rank":"bird","guesses":[]}}],"habitat":{"name":"open_water","confidence":0.8},"location_source":"photo","cull":{"series":3,"rank":1,"of":5,"keep":true,"lacks_detail":false},"boxes":"day/a_boxes.jpg","cutout":{"file":"day/a_cutout.png","fraction":0.21,"bounds":{"x":1,"y":2,"width":3,"height":4}},"collage":{"file":"c.png","decorations":["reeds","moon"],"credits":[{"role":"decoration","name":"moon","kind":"photo","title":"Full Moon"}],"places":[{"x":1,"y":2,"width":3,"height":4,"turned_degrees":-12.5,"mirrored":true,"flaw":"Blurred","reasons":[{"known":"Few pixels","from":"photo","so":"Smaller than most others"}]}],"left_out":[{"known":"Too small","from":"photo","so":"Not in the collage"}]},"quality":71.2,"sharpness":{"blur":43.8,"resolved":40.8,"pixels":4000},"zoo":null,"id":12345678901234567,"note":{"b":[1.0,2],"a":0.1}}"#;

    fn open(bytes: &[u8]) -> Option<Lines> {
        let input = Box::new(Cursor::new(bytes.to_vec()));
        Lines::open(input).unwrap().ok()
    }

    fn one(line: &str) -> Record {
        let mut records = Vec::from_iter(open(line.as_bytes()).unwrap());
        assert_eq!(records.len(), 1);
        records.remove(0).unwrap()
    }

    #[test]
    fn a_line_comes_back_as_it_was_with_what_the_user_added() {
        let record = one(FULL);
        assert_eq!(record.photo, "day/Möwe 🐦.jpg");
        assert_eq!(
            record.birds.as_ref().unwrap()[0].others["ring"],
            Value::from("K7")
        );
        // Traits are added from the table, and not from the input.
        let line = record.line();
        let (before, traits) = line.split_once(r#","traits":{"#).unwrap();
        let (_, after) = traits.split_once(r#"},"guesses":"#).unwrap();
        assert_eq!(
            format!(r#"{before},"guesses":{after}"#),
            format!("{FULL}\n")
        );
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
        // A box without a confidence, for example one drawn by hand, is not a doubtful bird.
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
            let records = open(&bytes).unwrap();
            let names = Vec::from_iter(records.map(|record| record.unwrap().photo));
            assert_eq!(names, ["ö.jpg", "b.jpg", "c.jpg"]);
        }
        for nothing in [&b""[..], b" \n"] {
            assert_eq!(open(nothing).unwrap().count(), 0);
        }
    }

    #[test]
    fn input_without_records_is_returned_unchanged() {
        for other in [&b"\xff\xd8\xff\xe0 a photo"[..], b"[1]", b"\n photo", b"x"] {
            let mut input = Lines::open(Box::new(Cursor::new(other)))
                .unwrap()
                .err()
                .unwrap();
            let mut bytes = Vec::new();
            input.read_to_end(&mut bytes).unwrap();
            assert_eq!(bytes, other);
        }
    }

    #[test]
    fn a_record_does_not_wait_for_the_next() {
        let (reader, mut writer) = io::pipe().unwrap();
        for end in ["", "\n"] {
            write!(writer, "{{\"photo\":\"a.jpg\"}}{end}").unwrap();
        }
        let mut records = Lines::open(Box::new(reader)).unwrap().ok().unwrap();
        for _ in 0..2 {
            assert_eq!(records.next().unwrap().unwrap().photo, "a.jpg");
        }
        write!(writer, "{{\"photo\":\"b.jpg\"}}").unwrap();
        assert_eq!(records.next().unwrap().unwrap().photo, "b.jpg");
        drop(writer);
        assert!(records.next().is_none());
    }

    #[test]
    fn what_comes_before_a_broken_line_counts() {
        for (broken, place) in [
            (r#"{"photo":"b.j"#, "at column 13"),
            // The parser only notices this in the next line.
            (
                "{\"photo\":\"b.jpg\",\"width\":12\n{\"photo\":\"c.jpg\"}",
                "expected `,` or `}`",
            ),
            (r#"{"width":3}"#, "missing field `photo`"),
            (r#"{"photo":"b.jpg","quality":"high"}"#, "expected f32"),
            (
                r#"{"photo":"b.jpg","width":12.5}"#,
                "12.5 is not a whole number",
            ),
            (
                r#"{"photo":"b.jpg","birds":[{"bbox":{"x1":1,"y1":2,"x2":3,"y2":4},"species":{"rank":"species","english":"Magpie"}}]}"#,
                "missing field `scientific`",
            ),
            ("oops", "expected value at column 1"),
        ] {
            let lines = format!("{{\"photo\":\"a.jpg\"}}\n{broken}");
            let mut records = Vec::from_iter(open(lines.as_bytes()).unwrap());
            let error = records.pop().unwrap().unwrap_err().to_string();
            assert!(error.starts_with("line 2 is invalid"), "{error}");
            assert!(
                error.contains(place) && !error.contains("at line"),
                "{error}"
            );
            assert_eq!(records.len(), 1);
            assert!(records[0].is_ok());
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
