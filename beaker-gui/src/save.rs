//! What can be saved of photos: which files that makes, how large they are, and how the command does the same. `work`
//! makes the files in the background.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use beaker::count;
use beaker::cutout::{on_background, Subject};
use beaker::detector::{crops, Class};
use beaker::geometry::BBox;
use beaker::models::Role;
use beaker::overlay;
use beaker::photo::Photo;
#[cfg(not(target_arch = "wasm32"))]
use beaker::photo::Source;
use beaker::record::Record;
use beaker::series::{GAP, KEEP};
use beaker::sidecar::Sidecar;
use beaker::sort::Sort;
use beaker::species::{keywords, Rank, SURE};
use image::{DynamicImage, GrayImage};
use serde::{Deserialize, Serialize};

use crate::collection::{Collection, Item, Rules};
use crate::work::Options;

/// The longest side of a copy with boxes, as with `beaker boxes`.
const BOXES: u32 = 2048;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum What {
    /// The files themselves.
    #[default]
    Photos,
    Birds,
    Heads,
    Cutouts,
    Boxes,
    Names,
    /// XMP files.
    Ratings,
    /// JSON Lines, for the command and other programs.
    Data,
}

impl What {
    pub const ALL: [What; 8] = [
        What::Photos,
        What::Birds,
        What::Heads,
        What::Cutouts,
        What::Boxes,
        What::Names,
        What::Ratings,
        What::Data,
    ];

    pub fn title(self) -> &'static str {
        match self {
            What::Photos => "Photos",
            What::Birds => "Birds",
            What::Heads => "Heads",
            What::Cutouts => "Cutouts",
            What::Boxes => "Boxes",
            What::Names => "Names",
            What::Ratings => "Ratings",
            What::Data => "Data",
        }
    }

    /// Whether this makes one file or more for each photo, whose name can begin with the species.
    pub fn is_picture(self) -> bool {
        !matches!(self, What::Names | What::Ratings | What::Data)
    }

    /// What a folder or an archive with it is called.
    fn folder(self) -> &'static str {
        match self {
            What::Photos => "photos",
            What::Birds => "birds",
            What::Heads => "heads",
            What::Cutouts => "cutouts",
            What::Boxes => "boxes",
            What::Names => "names",
            What::Ratings => "ratings",
            What::Data => "results",
        }
    }
}

/// What the files are called.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Called {
    #[default]
    AsBefore,
    /// `Great Egret IMG_2041.jpg`
    BySpecies,
    /// `Great Egret/IMG_2041.jpg`
    InFolders,
}

/// Which of the photos that are shown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Part {
    #[default]
    All,
    /// Those that the owner keeps, and those that beaker suggests for the rest.
    Best,
    Others,
}

impl Part {
    pub const ALL: [Part; 3] = [Part::All, Part::Best, Part::Others];
}

/// How to save.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Plan {
    pub what: What,
    pub called: Called,
    pub part: Part,
    /// The margin around birds and heads, as a fraction of the longer side.
    pub margin: f32,
    /// What is behind a cutout. `None` is transparent.
    pub background: Option<[u8; 3]>,
    /// Whether a cutout is as large as the bird, and not as large as the photo.
    pub is_trimmed: bool,
    pub has_mask: bool,
    /// Names as a text, and not as a table.
    pub is_text: bool,
    /// What XMP files contain.
    pub stars: bool,
    pub keywords: bool,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            what: What::Photos,
            called: Called::AsBefore,
            part: Part::All,
            margin: 0.25,
            background: None,
            is_trimmed: true,
            has_mask: false,
            is_text: false,
            stars: true,
            keywords: true,
        }
    }
}

/// A photo of which something is saved.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Shot {
    pub photo: usize,
    pub path: PathBuf,
    relative: PathBuf,
    /// What beaker found, with the names that the owner gave.
    pub record: Record,
    /// Which of its birds.
    birds: Vec<usize>,
    pub stars: Option<u8>,
    pub is_decided: bool,
    /// The name of the best of these birds.
    species: Option<String>,
}

impl Shot {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn source(&self) -> Source {
        Source {
            path: self.path.clone(),
            relative: self.relative.clone(),
        }
    }

    /// The boxes of the birds, for the model that cuts them out.
    pub fn boxes(&self) -> Vec<BBox> {
        let birds = self.birds.iter().map(|&bird| &self.record.birds()[bird]);
        birds.map(|bird| bird.body.bbox).collect()
    }

    fn file_name(&self) -> String {
        let name = self.path.file_name().unwrap_or_default();
        name.to_string_lossy().into_owned()
    }

    /// The XMP file that describes the photo.
    #[cfg(target_arch = "wasm32")]
    pub fn sidecar(&self, plan: &Plan) -> Sidecar {
        let mut sidecar = Sidecar::default();
        self.fill(plan, &mut sidecar);
        sidecar
    }

    /// Writes what is wanted into an XMP file that may exist.
    pub fn fill(&self, plan: &Plan, sidecar: &mut Sidecar) {
        if plan.stars {
            (sidecar.stars, sidecar.is_decided) = (self.stars, self.is_decided);
        }
        if plan.keywords {
            sidecar.keywords = keywords(self.record.birds());
        }
    }
}

/// The photos to save, with everything that is needed for it.
pub fn shots(collection: &Collection, items: &[Item], plan: &Plan) -> Vec<Shot> {
    let mut chosen: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for item in items {
        let birds = chosen.entry(item.photo).or_default();
        birds.extend(item.bird.filter(|bird| !birds.contains(bird)));
    }
    let shot = |(photo, mut birds): (usize, Vec<usize>)| {
        let one = &collection.photos[photo];
        let fate = collection.fate(photo);
        if plan.part != Part::All && collection.keeps(photo) != (plan.part == Part::Best) {
            return None;
        }
        let mut record = one.record.clone();
        for (k, bird) in record.birds.iter_mut().flatten().enumerate() {
            if let Some(name) = collection.own().names.get(&Item::bird(photo, k)) {
                let mut answer = bird.species.take().unwrap_or(beaker::species::Answer {
                    rank: Rank::Species,
                    name: None,
                    guesses: Vec::new(),
                });
                (answer.rank, answer.name) = (Rank::Species, Some(name.clone()));
                bird.species = Some(answer);
            }
        }
        birds.order_by(Ord::cmp);
        let best = one.best_bird().filter(|best| birds.contains(best));
        let best = best.or(birds.first().copied());
        let species = best.map(|bird| collection.title_of(Item::bird(photo, bird)));
        Some(Shot {
            photo,
            path: one.source.path.clone(),
            relative: one.source.relative.clone(),
            record,
            birds,
            stars: fate.as_ref().and_then(|fate| fate.stars),
            is_decided: fate.as_ref().is_some_and(|fate| fate.is_decided),
            species,
        })
    };
    let shots = chosen.into_iter().filter_map(shot);
    // A photo without birds can be saved, but there is nothing to cut out of it.
    let shots = shots.filter(|shot| match plan.what {
        What::Photos | What::Names | What::Data => true,
        What::Ratings => {
            plan.stars && shot.stars.is_some()
                || plan.keywords && !keywords(shot.record.birds()).is_empty()
        }
        _ => !plan.ends(shot).is_empty(),
    });
    shots.collect()
}

/// What is added to the name of the photo for a file, and its extension.
type End = (String, &'static str);

impl Plan {
    /// The files that are made from a photo.
    fn ends(&self, shot: &Shot) -> Vec<End> {
        let has_birds = !shot.birds.is_empty();
        let class = match self.what {
            What::Birds => Class::Bird,
            What::Heads => Class::Head,
            What::Cutouts if has_birds => {
                let extension = if self.background.is_some() {
                    "jpg"
                } else {
                    "png"
                };
                let mut ends = vec![("_cutout".to_string(), extension)];
                ends.extend(self.has_mask.then(|| ("_mask".to_string(), "png")));
                return ends;
            }
            What::Boxes if has_birds => return vec![("_boxes".into(), "jpg")],
            _ => return Vec::new(),
        };
        let crops = crops(shot.record.birds(), |other| other == class);
        let crops = crops
            .into_iter()
            .filter(|crop| shot.birds.contains(&crop.bird));
        crops.map(|crop| (crop.suffix, "jpg")).collect()
    }

    /// Makes the pictures of `ends`, in the same order. `mask` is what the model for cutouts says.
    pub fn pictures(
        &self,
        shot: &Shot,
        photo: &Photo,
        mask: Option<GrayImage>,
    ) -> Result<Vec<(End, DynamicImage)>> {
        let birds = shot.record.birds();
        let pictures = match self.what {
            What::Birds | What::Heads => {
                let class = [Class::Bird, Class::Head][usize::from(self.what == What::Heads)];
                let crops = crops(birds, |other| other == class).into_iter();
                let crops = crops.filter(|crop| shot.birds.contains(&crop.bird));
                let crops = crops.map(|crop| photo.crop(crop.bbox, self.margin, false));
                let crops: Option<Vec<DynamicImage>> = crops.collect();
                crops.context("the photo is not the one that beaker has seen")?
            }
            What::Cutouts => {
                let mask = mask.context("there is no mask")?;
                let subject = Subject::new(&photo.pixels, mask, self.is_trimmed);
                let subject = subject.context("beaker found nothing to cut out")?;
                let mut pictures = vec![match self.background {
                    Some(color) => on_background(&subject.pixels, color).into(),
                    None => subject.pixels.into(),
                }];
                pictures.extend(self.has_mask.then(|| subject.mask.into()));
                pictures
            }
            What::Boxes => {
                let labels = Vec::from_iter(birds.iter().map(overlay::label));
                vec![overlay::draw(&photo.pixels, birds, &labels, BOXES).into()]
            }
            _ => Vec::new(),
        };
        Ok(self.ends(shot).into_iter().zip(pictures).collect())
    }

    /// The names of all files for each photo. If something is made of all photos together, the first one has it.
    pub fn names(&self, shots: &[Shot]) -> Vec<Vec<String>> {
        let mut taken = HashSet::new();
        let mut free = |name: String| {
            let (stem, extension) = name.rsplit_once('.').unwrap_or((&name, ""));
            let others = (2..).map(|k| format!("{stem}-{k}.{extension}"));
            let mut all = std::iter::once(name.clone()).chain(others);
            let is_free = |name: &String| taken.insert(name.to_lowercase());
            all.find(is_free).unwrap_or_default()
        };
        if let Some((name, _)) = self.sum(&[]) {
            let first = (!shots.is_empty()).then(|| vec![name]);
            return first.into_iter().collect();
        }
        let names = shots.iter().map(|shot| {
            let name = shot.file_name();
            let stem = Path::new(&name).file_stem().unwrap_or_default();
            let stem = stem.to_string_lossy();
            let names = match self.what {
                What::Photos => vec![name.clone()],
                What::Ratings => vec![format!("{stem}.xmp")],
                _ => {
                    let ends = self.ends(shot).into_iter();
                    ends.map(|(end, extension)| format!("{stem}{end}.{extension}"))
                        .collect()
                }
            };
            let names = names.into_iter();
            names.map(|name| free(self.called(shot) + &name)).collect()
        });
        names.collect()
    }

    /// What comes before the name of a file.
    fn called(&self, shot: &Shot) -> String {
        let species = shot.species.as_deref().unwrap_or("No bird");
        // Names have no slashes, but hybrids in a list of the owner's may.
        let species = species.replace(['/', '\\', ':'], "-");
        match self.called {
            Called::BySpecies if self.what.is_picture() && shot.species.is_some() => {
                format!("{species} ")
            }
            Called::InFolders if self.what.is_picture() => format!("{species}/"),
            _ => String::new(),
        }
    }

    /// The name and the contents of a file about all photos.
    pub fn sum(&self, shots: &[Shot]) -> Option<(String, Vec<u8>)> {
        let (name, text) = match self.what {
            What::Names if self.is_text => ("names.txt", list(shots)),
            What::Names => ("names.csv", table(shots)),
            What::Data => (
                "birds.jsonl",
                shots.iter().map(|shot| shot.record.line()).collect(),
            ),
            _ => return None,
        };
        Some((name.into(), text.into_bytes()))
    }

    /// The name of an archive with all files.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn archive(&self) -> String {
        format!("{}.zip", self.what.folder())
    }

    /// About how many bytes the files have. Nobody knows this before they are made.
    pub fn bytes(&self, shots: &[Shot]) -> u64 {
        let of = |shot: &Shot| {
            let [width, height] = [shot.record.width, shot.record.height];
            let photo = f64::from(width.unwrap_or(0)) * f64::from(height.unwrap_or(0));
            let area = |bbox: BBox, margin: f32| {
                let side = bbox.width().max(bbox.height()) * (1.0 + 2.0 * margin);
                f64::from(side * side).min(photo)
            };
            let birds = shot.birds.iter().map(|&bird| &shot.record.birds()[bird]);
            // Bytes for each pixel, measured on the photos in our evaluation.
            match self.what {
                What::Photos => 0.35 * photo,
                What::Birds => birds
                    .map(|bird| 0.5 * area(bird.body.bbox, self.margin))
                    .sum(),
                What::Heads => {
                    let heads = birds.filter_map(|bird| bird.head);
                    heads.map(|head| 0.5 * area(head.bbox, self.margin)).sum()
                }
                What::Cutouts => {
                    let boxes = birds.map(|bird| bird.body.bbox);
                    let birds: f64 = boxes.map(|bbox| f64::from(bbox.area())).sum();
                    birds * if self.background.is_some() { 0.4 } else { 1.6 }
                }
                What::Boxes => 0.6 * photo.min(f64::from(BOXES * BOXES) * 0.7),
                What::Ratings => 700.0,
                What::Names | What::Data => 0.0,
            }
        };
        match self.sum(shots) {
            Some((_, text)) => text.len() as u64,
            None => shots.iter().map(of).sum::<f64>() as u64,
        }
    }

    /// The model that has to be opened for this.
    pub fn role(&self) -> Option<Role> {
        (self.what == What::Cutouts).then_some(Role::Cutout)
    }

    /// `3 cutouts`, for buttons.
    pub fn count(&self, shots: &[Shot]) -> String {
        let files = |noun| {
            let files = shots.iter().map(|shot| self.ends(shot).len());
            count(files.sum(), noun)
        };
        match self.what {
            What::Photos => count(shots.len(), "photo"),
            What::Birds => files("bird"),
            What::Heads => files("head"),
            What::Cutouts => count(shots.len(), "cutout"),
            What::Boxes => count(shots.len(), "photo"),
            What::Names if self.is_text => "the list".into(),
            What::Names => "the table".into(),
            What::Ratings => count(shots.len(), "XMP file"),
            What::Data => "the results".into(),
        }
    }

    /// Whether the owner has decided something about these photos that the command does not know.
    pub fn is_by_hand(&self, collection: &Collection, photos: &[usize]) -> bool {
        let own = collection.own();
        let is_rated = |photo: &usize| match self.what {
            What::Photos => collection.stars(*photo).is_some(),
            // It does not change the stars that are in XMP files already.
            What::Ratings => self.stars && own.stars.contains_key(photo),
            _ => false,
        };
        let has_names = match self.what {
            What::Names | What::Data => true,
            What::Ratings => self.keywords,
            _ => false,
        };
        let mut named = own.names.keys().filter(|_| has_names);
        photos.iter().any(is_rated) || named.any(|item| photos.contains(&item.photo))
    }

    /// How the command does the same with these photos or folders, if it can.
    pub fn command(&self, paths: &[PathBuf], options: &Options, rules: &Rules) -> Option<String> {
        if self.what == What::Ratings && self.stars && self.keywords {
            // Two commands, which leave each other's part of the XMP files alone.
            let [stars, keywords] = [true, false].map(|stars| Self {
                stars,
                keywords: !stars,
                ..self.clone()
            });
            let [stars, keywords] =
                [stars, keywords].map(|plan| plan.command(paths, options, rules));
            return Some(format!("{} && {}", stars?, keywords?));
        }
        // The command chooses among photos only to copy them, and then it copies the best.
        let is_all = self.part == Part::All;
        if is_all == (self.what == What::Photos) || self.part == Part::Others {
            return None;
        }
        let to = self.what.folder();
        let mut words: Vec<String> = Vec::new();
        let mut say = |text: &str| words.extend(text.split(' ').map(String::from));
        let mut names = false;
        match self.what {
            // It does not name copies after birds.
            What::Photos if self.called != Called::AsBefore => return None,
            What::Photos => say("beaker cull -o best"),
            What::Birds | What::Heads => {
                let part = [Class::Bird, Class::Head][usize::from(self.what == What::Heads)];
                say(&format!("beaker crop --part {} -o {to}", part.name()));
                if self.margin != Self::default().margin {
                    say(&format!("--padding {}", self.margin));
                }
            }
            What::Cutouts => {
                say(&format!("beaker cutout -o {to}"));
                if self.is_trimmed {
                    say("--trim");
                }
                if self.has_mask {
                    say("--mask");
                }
                if let Some([r, g, b]) = self.background {
                    say(&format!("--background {r},{g},{b}"));
                }
            }
            What::Boxes => say(&format!("beaker boxes -o {to}")),
            What::Names => (names, _) = (true, say("beaker identify")),
            What::Data => {
                (names, _) = (
                    options.names,
                    say(["beaker detect --json", "beaker identify --json"]
                        [usize::from(options.names)]),
                )
            }
            What::Ratings if self.stars => say("beaker cull --xmp"),
            What::Ratings => (names, _) = (true, say("beaker identify --xmp")),
        }
        if self.what == What::Photos || self.what == What::Ratings && self.stars {
            if rules.gap != GAP {
                say(&format!("--gap {}", rules.gap));
            }
            if rules.by_pose {
                say("--by-pose");
            }
            if rules.keep == u16::MAX {
                say("--keep all");
            } else if rules.keep != KEEP {
                say(&format!("--keep {}", rules.keep));
            }
            if let Some(least) = rules.detail {
                say(&format!("--min-detail {least}"));
            }
        }
        if names {
            if options.anywhere {
                say("--ignore-location");
            } else if let Some([latitude, longitude]) = options.near {
                say(&format!("--location {latitude},{longitude}"));
            }
            if options.sure != SURE {
                say(&format!("--accuracy {}", options.sure));
            }
        }
        if let Some(confidence) = options.confidence {
            say(&format!("--confidence {confidence}"));
        }
        if options.small_birds {
            say("--small-birds");
        }
        if options.close_ups > 0 {
            say("--close-ups");
        }
        // The GUI opens folders with everything that is inside them.
        if paths.iter().any(|path| path.is_dir()) {
            words.push("--recursive".into());
        }
        words.extend(paths.iter().map(|path| quoted(&path.to_string_lossy())));
        if self.what == What::Data {
            words.push("> birds.jsonl".into());
        }
        Some(words.join(" "))
    }
}

/// A word for a shell.
fn quoted(text: &str) -> String {
    let is_plain = |c: char| c.is_alphanumeric() || "/._-+,@%".contains(c);
    if !text.is_empty() && !text.starts_with('-') && text.chars().all(is_plain) {
        return text.into();
    }
    let text = text.replace('\'', r"'\''");
    let dash = if text.starts_with('-') { "./" } else { "" };
    format!("'{dash}{text}'")
}

/// A table with a line for each bird, for spreadsheets.
fn table(shots: &[Shot]) -> String {
    let cell = |text: &str| match text.contains([',', '"', '\n']) {
        true => format!("\"{}\"", text.replace('"', "\"\"")),
        false => text.to_string(),
    };
    // Excel reads other letters correctly only if the file begins with this mark.
    let mut table = String::from(
        "\u{feff}Photo,Taken,Bird,Name,Scientific name,Rank,Probability,Sharpness,Detail,Stars\n",
    );
    for shot in shots {
        let taken = shot
            .record
            .taken
            .map(|taken| taken.format("%Y-%m-%d %H:%M:%S"));
        let [file, taken] = [
            shot.file_name(),
            taken.map_or(String::new(), |t| t.to_string()),
        ];
        let stars = shot.stars.map_or(String::new(), |stars| stars.to_string());
        let mut line = |cells: [String; 7]| {
            let all = [&file, &taken].into_iter().chain(&cells).chain([&stars]);
            table.push_str(&(Vec::from_iter(all.map(|text| cell(text))).join(",") + "\n"));
        };
        for &number in &shot.birds {
            let bird = &shot.record.birds()[number];
            let (rank, name) = match &bird.species {
                Some(answer) => (answer.rank, answer.name.as_ref()),
                None => (Rank::Bird, None),
            };
            let sharpness = bird.sharpness.map(|judged| judged.verdict.to_string());
            let detail = bird.sharpness.and_then(|judged| judged.sharpness.detail);
            line([
                (number + 1).to_string(),
                name.and_then(|name| name.english.clone())
                    .unwrap_or_default(),
                name.map(|name| name.scientific.clone()).unwrap_or_default(),
                name.map(|_| rank_name(rank).into()).unwrap_or_default(),
                name.map(|name| format!("{:.2}", name.probability))
                    .unwrap_or_default(),
                sharpness.unwrap_or_default(),
                detail
                    .map(|detail| format!("{detail:.1}"))
                    .unwrap_or_default(),
            ]);
        }
        if shot.birds.is_empty() {
            line(Default::default());
        }
    }
    table
}

fn rank_name(rank: Rank) -> &'static str {
    match rank {
        Rank::Species => "species",
        Rank::Genus => "genus",
        Rank::Family => "family",
        Rank::Bird => "",
    }
}

/// All species in the order of field guides, with the number of their photos.
fn list(shots: &[Shot]) -> String {
    let mut kinds: BTreeMap<(usize, String), (String, HashSet<usize>)> = BTreeMap::new();
    for shot in shots {
        for &bird in &shot.birds {
            let Some(answer) = &shot.record.birds()[bird].species else {
                continue;
            };
            let Some(name) = answer
                .name
                .as_ref()
                .filter(|_| answer.rank == Rank::Species)
            else {
                continue;
            };
            let text = match &name.english {
                Some(english) => format!("{english} ({})", name.scientific),
                None => name.scientific.clone(),
            };
            let kind = kinds.entry((name.position(), name.scientific.clone()));
            let kind = kind.or_insert_with(|| (text, HashSet::new()));
            kind.1.insert(shot.photo);
        }
    }
    let line = |(name, photos): &(String, HashSet<usize>)| match photos.len() {
        1 => format!("{name}\n"),
        photos => format!("{name}, {}\n", count(photos, "photo")),
    };
    kinds.values().map(line).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::Edit;

    fn collection() -> Collection {
        let source = |name: &str| Source {
            path: PathBuf::from("/photos").join(name),
            relative: name.into(),
        };
        let names = ["a.jpg", "a.png", "it's, two.jpg", "none.jpg"];
        let mut collection = Collection::new(names.map(source).to_vec());
        let bird = |number: &str, name: &str| {
            let name = match name {
                "" => String::new(),
                name => format!(
                    r#","species":{{"rank":"species","scientific":"{name}","english":"The {name}","probability":0.9}}"#
                ),
            };
            format!(
                r#"{{{number}"bbox":{{"x1":10,"y1":10,"x2":60,"y2":50}},"confidence":0.9,
                "head":{{"bbox":{{"x1":10,"y1":10,"x2":20,"y2":20}},"confidence":0.9}}{name}}}"#
            )
        };
        let [first, second] = [r#""number":1,"#, r#""number":2,"#];
        let birds = [
            bird("", "Ardea alba"),
            bird("", "Pica pica"),
            bird(first, "Ardea alba") + "," + &bird(second, ""),
            String::new(),
        ];
        for (photo, birds) in birds.iter().enumerate() {
            let record = &collection.photos[photo].record;
            let text = format!(
                r#"{{"photo":"{}","width":100,"height":80,"birds":[{birds}]}}"#,
                record.photo
            );
            let record = serde_json::from_str(&text).unwrap();
            collection.note(photo, record);
        }
        collection.refresh();
        collection
    }

    fn all(collection: &Collection) -> Vec<Item> {
        (0..4).flat_map(|photo| collection.items(photo)).collect()
    }

    fn files(plan: &Plan) -> Vec<String> {
        let collection = collection();
        let shots = shots(&collection, &all(&collection), plan);
        plan.names(&shots).concat()
    }

    #[test]
    fn files_have_the_names_that_the_command_gives_them() {
        let plan = |what| Plan {
            what,
            ..Plan::default()
        };
        let photos = ["a.jpg", "a.png", "it's, two.jpg", "none.jpg"];
        assert_eq!(files(&plan(What::Photos)), photos);
        let heads = [
            "a_crop-head.jpg",
            "a_crop-head-2.jpg",
            "it's, two_crop-head-01.jpg",
            "it's, two_crop-head-02.jpg",
        ];
        assert_eq!(files(&plan(What::Heads)), heads);
        let cutouts = Plan {
            has_mask: true,
            called: Called::InFolders,
            ..plan(What::Cutouts)
        };
        assert_eq!(
            files(&cutouts)[..2],
            ["The Ardea alba/a_cutout.png", "The Ardea alba/a_mask.png"]
        );
        let named = Plan {
            called: Called::BySpecies,
            ..plan(What::Photos)
        };
        assert_eq!(
            files(&named)[2..],
            ["The Ardea alba it's, two.jpg", "none.jpg"]
        );
        assert_eq!(files(&plan(What::Names)), ["names.csv"]);
        assert_eq!(files(&plan(What::Ratings))[..2], ["a.xmp", "a-2.xmp"]);
    }

    #[test]
    fn the_best_and_the_others_are_all_photos() {
        let mut collection = collection();
        collection.edit(Edit {
            stars: vec![(0, Some(5)), (3, Some(4)), (1, Some(1))],
            ..Edit::default()
        });
        let photos = |part| {
            let plan = Plan {
                part,
                ..Plan::default()
            };
            let shots = shots(&collection, &all(&collection), &plan);
            Vec::from_iter(shots.iter().map(|shot| shot.photo))
        };
        assert_eq!(photos(Part::Best), [0, 3]);
        assert_eq!(photos(Part::Others), [1, 2]);
        assert_eq!(photos(Part::All), [0, 1, 2, 3]);
    }

    #[test]
    fn names_are_a_table_or_a_list() {
        let collection = collection();
        let plan = Plan {
            what: What::Names,
            ..Plan::default()
        };
        let shots = shots(&collection, &all(&collection), &plan);
        let table = String::from_utf8(plan.sum(&shots).unwrap().1).unwrap();
        let lines = Vec::from_iter(table.lines());
        assert_eq!(lines.len(), 6, "{table}");
        assert!(lines[1].starts_with("a.jpg,,1,The Ardea alba,Ardea alba,species,0.90,"));
        assert!(lines[4].starts_with("\"it's, two.jpg\",,2,,,,,"), "{table}");
        let expected = "The Ardea alba (Ardea alba), 2 photos\nThe Pica pica (Pica pica)\n";
        assert_eq!(list(&shots), expected);
    }

    #[test]
    fn the_command_does_the_same() {
        let command = |plan: Plan, paths: &[&str]| {
            let options = Options {
                small_birds: true,
                ..Options::default()
            };
            let paths = Vec::from_iter(paths.iter().map(PathBuf::from));
            plan.command(&paths, &options, &Rules::default())
        };
        let cutouts = Plan {
            what: What::Cutouts,
            background: Some([255; 3]),
            ..Plan::default()
        };
        assert_eq!(
            command(cutouts, &["/my photos"]).unwrap(),
            "beaker cutout -o cutouts --trim --background 255,255,255 --small-birds '/my photos'"
        );
        let heads = Plan {
            what: What::Heads,
            margin: 0.0,
            ..Plan::default()
        };
        let heads = command(heads, &["a.jpg", "it's, two.jpg"]).unwrap();
        assert_eq!(
            heads,
            r"beaker crop --part head -o heads --padding 0 --small-birds a.jpg 'it'\''s, two.jpg'"
        );
        let best = Plan {
            part: Part::Best,
            ..Plan::default()
        };
        assert_eq!(
            command(best.clone(), &["a"]).unwrap(),
            "beaker cull -o best --small-birds a"
        );
        assert_eq!(command(Plan::default(), &["a.jpg"]), None);
        let names = |part| Plan {
            what: What::Names,
            part,
            ..Plan::default()
        };
        assert_eq!(command(names(Part::Best), &["a"]), None);
        assert!(command(names(Part::All), &["a"]).is_some());
        let rules = Rules {
            gap: 30.0,
            by_pose: true,
            keep: u16::MAX,
            detail: Some(11.5),
        };
        let best = best.command(&["a".into()], &Options::default(), &rules);
        assert_eq!(
            best.unwrap(),
            "beaker cull -o best --gap 30 --by-pose --keep all --min-detail 11.5 a"
        );
        let ratings = Plan {
            what: What::Ratings,
            stars: true,
            keywords: false,
            ..Plan::default()
        };
        let rules = Rules {
            by_pose: true,
            ..Rules::default()
        };
        let ratings = ratings.command(&["a".into()], &Options::default(), &rules);
        assert_eq!(ratings.unwrap(), "beaker cull --xmp --by-pose a");
    }

    #[test]
    fn the_command_does_the_same_with_folders_and_ratings() {
        let rules = Rules {
            keep: KEEP + 1,
            ..Rules::default()
        };
        let command = |plan: &Plan, path: &Path| {
            plan.command(&[path.into()], &Options::default(), &rules)
                .unwrap()
        };
        let folder = tempfile::tempdir().unwrap();
        let best = Plan {
            part: Part::Best,
            ..Plan::default()
        };
        let path = folder.path().display();
        assert_eq!(
            command(&best, folder.path()),
            format!("beaker cull -o best --keep 2 --recursive {path}")
        );
        let ratings = |stars, keywords| Plan {
            what: What::Ratings,
            stars,
            keywords,
            ..Plan::default()
        };
        let stars = "beaker cull --xmp --keep 2 a.jpg";
        let names = "beaker identify --xmp a.jpg";
        let photo = Path::new("a.jpg");
        assert_eq!(command(&ratings(true, false), photo), stars);
        assert_eq!(command(&ratings(false, true), photo), names);
        assert_eq!(
            command(&ratings(true, true), photo),
            format!("{stars} && {names}")
        );
    }
}
