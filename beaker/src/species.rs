//! Which species a bird is, from its picture and from what lives where the photo was taken.
//! `identify/README.md` describes the model.

use std::collections::{HashMap, HashSet};

use anyhow::{ensure, Context, Result};
use chrono::{Datelike, NaiveDateTime};
use image::{imageops, Rgb, RgbImage};
use ndarray::{concatenate, Array2, Axis};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::count;
use crate::detector::{certain, or_certain, or_default, Bird};
use crate::families;
pub use crate::families::Family;
use crate::geometry::BBox;
use crate::photo::{Photo, Place};
use crate::session::{image_input, numbers, Model};

/// How many of 100 names should be right, unless told otherwise.
pub const SURE: &str = "98";

/// Birds that the model sees at a time: a flock at once would need gigabytes.
const BATCH: usize = 8;
const GUESSES: usize = 5;
/// A larger square round a bird, which one as long as a panorama would need, is cut from a smaller
/// copy of the photo. This is 24 times what the model sees, so no detail is lost.
const LARGEST: f64 = 8192.0;

/// How finely a bird is named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Rank {
    Species,
    Genus,
    Family,
    /// Not even the family is sure.
    Bird,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Name {
    pub scientific: String,
    /// Some genera have none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub english: Option<String>,
    /// A name that somebody wrote is certain if nothing else is said.
    #[serde(default = "certain", deserialize_with = "or_certain")]
    pub probability: f32,
}

impl Name {
    /// `None` if beaker does not know the bird, which can only happen with names that it did not give itself.
    pub fn family(&self) -> Option<&'static Family> {
        families::find(&self.scientific).map(|(family, _)| family)
    }

    /// The position in taxonomic sequence, to sort by. A family comes just before its genera, and a genus before
    /// its species. Birds without a `family` come last.
    pub fn position(&self) -> usize {
        families::find(&self.scientific).map_or(usize::MAX, |(_, position)| position)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    /// The finest rank that is sure enough.
    pub rank: Rank,
    /// `None` for `Rank::Bird`. JSON also has its `family`, which is not read back.
    #[serde(
        flatten,
        serialize_with = "with_family",
        deserialize_with = "name_if_any"
    )]
    pub name: Option<Name>,
    /// The most probable species, sure or not.
    #[serde(default, deserialize_with = "or_default")]
    pub guesses: Vec<Name>,
}

fn with_family<S: Serializer>(name: &Option<Name>, output: S) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct WithFamily<'a> {
        #[serde(flatten)]
        name: &'a Name,
        #[serde(skip_serializing_if = "Option::is_none")]
        family: Option<&'static Family>,
    }
    let name = name.as_ref().map(|name| WithFamily {
        name,
        family: name.family(),
    });
    name.serialize(output)
}

/// By itself, a flattened `Option` takes a name with a mistake for none.
fn name_if_any<'de, D: Deserializer<'de>>(input: D) -> Result<Option<Name>, D::Error> {
    let fields = Map::deserialize(input)?;
    let is_said = |key| fields.get(key).is_some_and(|value| !value.is_null());
    if !is_said("scientific") && !is_said("english") {
        return Ok(None);
    }
    let name = Name::deserialize(Value::from(fields));
    name.map(Some).map_err(D::Error::custom)
}

/// Where the place comes from by which birds were named. The place itself is nobody's business but the
/// photographer's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlaceFrom {
    Photo,
    /// The user said near what the photo was taken.
    Near,
    Unknown,
}

pub struct Namer {
    pub model: Model,
    facts: Facts,
}

impl Namer {
    /// `sure` is how many of 100 names should be right, one of those the model has thresholds for.
    pub fn new(model: Model, sure: &str) -> Result<Self> {
        ensure!(
            model.input_ranks() == [4, 2] && model.output_ranks() == [2],
            "{} does not name birds",
            model.run.name
        );
        let facts = Facts::new(|key| model.metadata(key), sure)
            .with_context(|| format!("beaker cannot use the model {}", model.run.name))?;
        Ok(Self { model, facts })
    }

    /// Names the birds of a photo, by when it was `taken`, and by where as the photo tells, unless that is
    /// `anywhere`, or else by what is `near`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn name(
        &self,
        photo: &Photo,
        taken: Option<NaiveDateTime>,
        birds: &mut [Bird],
        near: Option<Place>,
        anywhere: bool,
    ) -> Result<PlaceFrom> {
        crate::ask::now(self.name_async(photo, taken, birds, near, anywhere))
    }

    /// `name` for a browser, where running a model does not block.
    pub async fn name_async(
        &self,
        photo: &Photo,
        taken: Option<NaiveDateTime>,
        birds: &mut [Bird],
        near: Option<Place>,
        anywhere: bool,
    ) -> Result<PlaceFrom> {
        let boxes = Vec::from_iter(birds.iter().map(|bird| bird.body.bbox));
        let own = photo.place.filter(|_| !anywhere);
        let day = taken.map(|time| time.ordinal());
        let answers = self
            .answers(&photo.pixels, &boxes, own.or(near), day)
            .await?;
        for (bird, answer) in birds.iter_mut().zip(answers) {
            bird.species = Some(answer);
        }
        Ok(match (own, near) {
            (Some(_), _) => PlaceFrom::Photo,
            (None, Some(_)) => PlaceFrom::Near,
            (None, None) => PlaceFrom::Unknown,
        })
    }

    /// The scientific names of the species that one of `wanted` fits, and of each genus and family in
    /// which one fits every species. Fails if one fits no species.
    pub fn only(&self, wanted: &[String]) -> Result<HashSet<String>> {
        self.facts.only(wanted)
    }

    /// `day` is the day of the year; it says nothing without a place.
    async fn answers(
        &self,
        pixels: &RgbImage,
        birds: &[BBox],
        place: Option<Place>,
        day: Option<u32>,
    ) -> Result<Vec<Answer>> {
        let Self { model, facts } = self;
        let size = (facts.side, facts.side);
        let here = place.map_or([f32::NAN; 3], |place| {
            let day = day.map_or(f32::NAN, |day| day as f32);
            [place.latitude as f32, place.longitude as f32, day]
        });
        let mut answers = Vec::new();
        for birds in birds.chunks(BATCH) {
            let inputs = birds.iter().map(|&bird| {
                let square = facts.square(pixels, bird);
                image_input(&square, None, size, facts.mean, facts.sd)
            });
            let inputs = inputs.collect::<Result<Vec<_>>>()?;
            let inputs: Vec<_> = inputs.iter().map(|input| input.view()).collect();
            let places = Array2::from_shape_fn((birds.len(), 3), |(_, k)| here[k]);
            let input = concatenate(Axis(0), &inputs)?;
            let outputs = model.ask(input, Some(places)).await?;
            let species = facts.ranks[0].1.names.len();
            ensure!(
                outputs[0].shape() == [birds.len(), species],
                "the model lists {species} species, but its output is {:?}",
                outputs[0].shape()
            );
            for chances in outputs[0].outer_iter() {
                let chances: Vec<f32> = chances.iter().copied().collect();
                ensure!(
                    chances.iter().all(|chance| chance.is_finite()),
                    "the model gave no probabilities"
                );
                answers.push(facts.answer(&chances, place.is_some()));
            }
        }
        Ok(answers)
    }
}

/// The words of a bird's name, in small letters, as people type it who have no key for its accents. American
/// English has "gray" where British has "grey", and the model knows some birds by the one and some by the
/// other. Hawaiian names are written with an ʻokina, an apostrophe, or neither.
pub fn words(name: &str) -> Vec<String> {
    let name = name.to_lowercase().replace("gray", "grey");
    let name = name.replace(['ʻ', '’'], "'").replace("'s", " s");
    let name = String::from_iter(name.chars().filter(|&letter| letter != '\'').map(plain));
    let words = name.split(|letter: char| !letter.is_alphanumeric());
    let words = words.filter(|word| !word.is_empty());
    words.map(String::from).collect()
}

/// A small letter without its accent.
fn plain(letter: char) -> char {
    match letter {
        'à'..='å' | 'ā'..='ą' => 'a',
        'ç' | 'ć'..='č' => 'c',
        'è'..='ë' | 'ē'..='ě' => 'e',
        'ì'..='ï' | 'ĩ'..='į' => 'i',
        'ñ' | 'ń'..='ň' => 'n',
        'ò'..='ö' | 'ø' | 'ō'..='ő' => 'o',
        'ù'..='ü' | 'ũ'..='ų' => 'u',
        letter => letter,
    }
}

/// `Eurasian Magpie`, or `genus Pica`. `None` if not even the family is sure.
pub fn short(answer: &Answer) -> Option<String> {
    let name = answer.name.as_ref()?;
    Some(match answer.rank {
        Rank::Genus => format!("genus {}", name.scientific),
        Rank::Family => format!("family {}", name.scientific),
        _ => name.english.as_ref().unwrap_or(&name.scientific).clone(),
    })
}

/// What is known of the birds' species, the surest first, and those without a name last.
fn by_sureness(birds: &[Bird]) -> Vec<&Answer> {
    let mut answers = Vec::from_iter(birds.iter().filter_map(|bird| bird.species.as_ref()));
    let sureness = |answer: &Answer| answer.name.as_ref().map_or(0.0, |name| name.probability);
    answers.sort_by(|a, b| sureness(b).total_cmp(&sureness(a)));
    answers
}

/// The English and scientific names of the species that are sure.
pub fn keywords(birds: &[Bird]) -> Vec<String> {
    let mut keywords = Vec::new();
    for answer in by_sureness(birds) {
        let name = answer.name.iter().filter(|_| answer.rank == Rank::Species);
        for word in name.flat_map(|name| name.english.iter().chain([&name.scientific])) {
            if !keywords.contains(word) {
                keywords.push(word.clone());
            }
        }
    }
    keywords
}

/// `Carrion Crow (Corvus corone) 99%; 2 birds of unsure kind`
pub fn line(birds: &[Bird]) -> String {
    if birds.is_empty() {
        return "no birds".to_string();
    }
    let mut kinds: Vec<(&Answer, usize)> = Vec::new();
    for answer in by_sureness(birds) {
        let name = |answer: &Answer| answer.name.as_ref().map(|name| name.scientific.clone());
        match kinds
            .iter_mut()
            .find(|(kind, _)| name(kind) == name(answer))
        {
            Some((_, number)) => *number += 1,
            None => kinds.push((answer, 1)),
        }
    }
    let kinds = kinds.into_iter().map(|(kind, number)| match &kind.name {
        None => format!("{} of unsure kind", count(number, "bird")),
        Some(name) if number == 1 => describe(kind.rank, name),
        Some(name) => format!("{number} x {}", describe(kind.rank, name)),
    });
    kinds.collect::<Vec<_>>().join("; ")
}

/// `Eurasian Magpie (Pica pica) 97%`, or `genus Pica (Typical Magpies) 97%, species unsure`.
fn describe(rank: Rank, name: &Name) -> String {
    let (scientific, english) = (&name.scientific, name.english.as_deref());
    let both = match (rank, english) {
        (_, None) => scientific.clone(),
        (Rank::Species, Some(english)) => format!("{english} ({scientific})"),
        (_, Some(english)) => format!("{scientific} ({english})"),
    };
    // Nothing is ever quite sure.
    let percent = (name.probability * 100.0).round().min(99.0);
    match rank {
        Rank::Genus => format!("genus {both} {percent}%, species unsure"),
        Rank::Family => format!("family {both} {percent}%, genus unsure"),
        _ => format!("{both} {percent}%"),
    }
}

/// What the model file says about its input and output.
struct Facts {
    side: usize,
    /// Space round the bird on each side, in lengths of its box.
    margin: f64,
    /// What stands for the world outside the photo.
    fill: [u8; 3],
    mean: [f32; 3],
    sd: [f32; 3],
    ranks: [(Rank, Groups); 3],
    /// The least probability for a name of each rank, if the place is unknown and if it is known.
    least: [[f32; 3]; 2],
}

/// The names of one rank.
struct Groups {
    /// Scientific and English.
    names: Vec<(String, Option<String>)>,
    /// Which of them each species belongs to.
    of: Vec<usize>,
}

impl Facts {
    fn new(metadata: impl Fn(&str) -> Option<String>, sure: &str) -> Result<Self> {
        let value = |key: &str| {
            let key = format!("beaker.{key}");
            metadata(&key).with_context(|| format!("it does not say {key}"))
        };
        let list = value("species")?;
        let species: Vec<Vec<&str>> = list.lines().map(|l| l.split('\t').collect()).collect();
        ensure!(
            !species.is_empty() && species.iter().all(|columns| columns.len() == 3),
            "its species are not lines of scientific name, English name and family"
        );
        let genera = species
            .iter()
            .map(|s| s[0].split(' ').next().unwrap_or(s[0]));
        let least = |place| numbers(&value(&format!("thresholds_{sure}{place}"))?);
        let [margin] = numbers(&value("crop_margin")?)?;
        ensure!(
            (0.0..=1.0).contains(&margin),
            "its beaker.crop_margin is {margin}, not a share of the bird's length"
        );
        Ok(Self {
            side: numbers::<_, 1>(&value("input_size")?)?[0],
            margin,
            fill: numbers(&value("pad_rgb")?)?,
            mean: numbers(&value("mean")?)?,
            sd: numbers(&value("std")?)?,
            least: [least("")?, least("_place")?],
            ranks: [
                (
                    Rank::Species,
                    Groups::new(&list, species.iter().map(|s| s[0]))?,
                ),
                (Rank::Genus, Groups::new(&value("genus")?, genera)?),
                (
                    Rank::Family,
                    Groups::new(&value("family")?, species.iter().map(|s| s[2]))?,
                ),
            ],
        })
    }

    /// A square round the middle of the bird, as `crop` in identify/check.py cuts it.
    fn square(&self, pixels: &RgbImage, bird: BBox) -> RgbImage {
        let bird = bird.clipped(pixels.width(), pixels.height());
        let [x1, y1, x2, y2] = [bird.x1, bird.y1, bird.x2, bird.y2].map(f64::from);
        let side = (x2 - x1).max(y2 - y1) * (1.0 + 2.0 * self.margin);
        if side > LARGEST {
            let times = (side / LARGEST).ceil() as u32;
            let [width, height] = [pixels.width(), pixels.height()].map(|n| n.div_ceil(times));
            let across = width as f32 / pixels.width() as f32;
            let down = height as f32 / pixels.height() as f32;
            let bird = BBox::new(
                bird.x1 * across,
                bird.y1 * down,
                bird.x2 * across,
                bird.y2 * down,
            );
            return self.square(&imageops::thumbnail(pixels, width, height), bird);
        }
        let [left, top] = [x1 + x2, y1 + y2].map(|sum| ((sum - side) / 2.0).floor() as i64);
        let side = (side.round_ties_even() as u32).max(1);
        let mut square = RgbImage::from_pixel(side, side, Rgb(self.fill));
        imageops::replace(&mut square, pixels, -left, -top);
        square
    }

    fn only(&self, wanted: &[String]) -> Result<HashSet<String>> {
        let names = self.ranks[0].1.names.iter();
        let names = names.map(|(scientific, english)| {
            [scientific, english.as_deref().unwrap_or_default()].map(words)
        });
        let names = Vec::from_iter(names);
        let mut is_wanted = vec![false; names.len()];
        for wanted in wanted {
            let part = words(wanted);
            let fits = |name: &Vec<String>| name.windows(part.len()).any(|some| some == part);
            let mut fitting = (0..names.len())
                .filter(|&k| names[k].iter().any(fits))
                .peekable();
            ensure!(
                fitting.peek().is_some(),
                "beaker knows no species called \"{wanted}\""
            );
            fitting.for_each(|k| is_wanted[k] = true);
        }
        let groups = self.ranks.iter().flat_map(|(_, groups)| {
            let mut is_all_wanted = vec![true; groups.names.len()];
            for (&group, is_wanted) in groups.of.iter().zip(&is_wanted) {
                is_all_wanted[group] &= is_wanted;
            }
            let names = groups.names.iter().zip(is_all_wanted);
            let names = names.filter(|(_, is_all_wanted)| *is_all_wanted);
            names.map(|(name, _)| name.0.clone())
        });
        Ok(groups.collect())
    }

    /// The finest name that is sure enough, given the probability of each species.
    fn answer(&self, chances: &[f32], is_place_known: bool) -> Answer {
        let least = self.least[usize::from(is_place_known)];
        let mut names = self.ranks.iter().zip(least).map(|((rank, groups), least)| {
            let best = groups.best(chances, 1).remove(0);
            (best.probability >= least).then_some((*rank, best))
        });
        let (rank, name) = names.find_map(|name| name).unzip();
        Answer {
            rank: rank.unwrap_or(Rank::Bird),
            name,
            guesses: self.ranks[0].1.best(chances, GUESSES),
        }
    }
}

impl Groups {
    /// `list` has a line for each name, and `of` the scientific name for each species.
    fn new<'a>(list: &str, of: impl Iterator<Item = &'a str>) -> Result<Self> {
        let names: Vec<(String, Option<String>)> = list
            .lines()
            .map(|line| {
                let mut columns = line.split('\t').map(String::from);
                let scientific = columns.next().unwrap_or_default();
                (scientific, columns.next().filter(|name| !name.is_empty()))
            })
            .collect();
        let numbered = names.iter().enumerate();
        let index: HashMap<&str, usize> = numbered.map(|(k, name)| (&name.0[..], k)).collect();
        let of = of
            .map(|name| {
                index
                    .get(name)
                    .copied()
                    .with_context(|| format!("it does not list {name}"))
            })
            .collect::<Result<_>>()?;
        Ok(Self { names, of })
    }

    /// The most probable names. A name is as probable as its species together.
    fn best(&self, chances: &[f32], count: usize) -> Vec<Name> {
        let mut sums = vec![0.0; self.names.len()];
        for (&group, chance) in self.of.iter().zip(chances) {
            sums[group] += chance;
        }
        let mut order: Vec<usize> = (0..sums.len()).collect();
        order.sort_by(|&a, &b| sums[b].total_cmp(&sums[a]));
        let name = |k: usize| Name {
            scientific: self.names[k].0.clone(),
            english: self.names[k].1.clone(),
            probability: sums[k],
        };
        order.into_iter().take(count).map(name).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ask::now;
    use crate::session::tests::{node, onnx, open, tensor, FLOAT};
    use crate::session::Device;

    /// Three made-up species, two of them of one genus, in one family.
    const METADATA: [(&str, &str); 12] = [
        ("beaker.input_size", "5"),
        ("beaker.crop_margin", "0.125"),
        ("beaker.pad_rgb", "124,116,104"),
        ("beaker.mean", "0,0,0"),
        ("beaker.std", "1,1,1"),
        (
            "beaker.species",
            "Avis ruber\tRed Bird\tAvidae\nAvis viridis\tGreen Bird\tAvidae\nCaela azul\tBlue Bird\tAvidae",
        ),
        ("beaker.genus", "Avis\tBirds\nCaela\t"),
        ("beaker.family", "Avidae\tAll Birds"),
        ("beaker.thresholds_90", "0.9,0.8,0.7"),
        ("beaker.thresholds_90_place", "0.6,0.5,0.4"),
        ("beaker.thresholds_95", "0.95,0.95,0.95"),
        ("beaker.thresholds_95_place", "0.95,0.95,0.95"),
    ];

    /// The same with another value for one key.
    fn facts(key: &str, value: Option<&str>) -> Result<Facts> {
        let find = |wanted: &str| METADATA.iter().find(|(key, _)| *key == wanted);
        let metadata = |wanted: &str| match wanted == key {
            true => value.map(String::from),
            false => find(wanted).map(|(_, value)| value.to_string()),
        };
        Facts::new(metadata, "90")
    }

    /// A network whose steps end in `species`, the probabilities.
    fn namer(steps: &[Vec<u8>]) -> Namer {
        let inputs = [
            tensor("photo", FLOAT, &[None, Some(3), Some(5), Some(5)]),
            tensor("place", FLOAT, &[None, Some(3)]),
        ];
        let output = tensor("species", FLOAT, &[None, Some(3)]);
        let file = onnx(steps, &inputs, &[output], &METADATA);
        Namer::new(open(&file, Device::Cpu).unwrap(), "90").unwrap()
    }

    #[test]
    fn the_network_sees_what_python_shows_it() {
        // Of a bird at the edge of the photo and of a small one, by `crop` in identify/check.py with
        // the numbers above, times 255. A shift by one pixel changes the second by 1.5 on average.
        let python: [([f32; 4], [u8; 75]); 2] = [
            (
                [700.4, 500.2, 1279.6, 950.7],
                [
                    102, 124, 75, 85, 94, 74, 105, 128, 84, 102, 123, 75, 106, 114, 83, 81, 85, 71,
                    120, 119, 103, 141, 150, 105, 139, 144, 96, 126, 128, 95, 117, 122, 85, 112,
                    122, 80, 127, 134, 89, 122, 131, 83, 119, 122, 91, 145, 150, 109, 141, 147,
                    107, 138, 144, 104, 125, 127, 87, 113, 112, 86, 123, 121, 102, 125, 122, 103,
                    122, 120, 100, 122, 118, 99, 120, 115, 99,
                ],
            ),
            (
                [470.5, 395.5, 500.25, 415.75],
                [
                    181, 163, 129, 190, 168, 132, 194, 171, 128, 160, 158, 108, 132, 151, 100, 163,
                    161, 124, 176, 163, 119, 177, 161, 113, 154, 156, 110, 139, 156, 111, 127, 145,
                    97, 139, 145, 94, 146, 151, 102, 142, 158, 116, 133, 156, 117, 113, 139, 92,
                    121, 144, 96, 151, 160, 114, 139, 155, 112, 123, 150, 113, 123, 149, 106, 128,
                    152, 103, 156, 162, 111, 129, 146, 97, 121, 153, 115,
                ],
            ),
        ];
        let photo = concat!(env!("CARGO_MANIFEST_DIR"), "/../example.jpg");
        let photo = image::open(photo).unwrap().to_rgb8();
        let facts = facts("", None).unwrap();
        for ([x1, y1, x2, y2], python) in python {
            let square = facts.square(&photo, BBox::new(x1, y1, x2, y2));
            let input = image_input(&square, None, (5, 5), facts.mean, facts.sd).unwrap();
            let input = input.permuted_axes([0, 2, 3, 1]);
            let gaps = input.iter().zip(python);
            let gaps: Vec<f32> = gaps
                .map(|(r, p)| (r * 255.0 - f32::from(p)).abs())
                .collect();
            assert!(gaps.iter().all(|gap| *gap < 2.5), "{gaps:?}");
            assert!(gaps.iter().sum::<f32>() / 75.0 < 0.5, "{gaps:?}");
        }
    }

    #[test]
    fn a_bird_as_long_as_a_panorama_does_not_take_all_memory() {
        // Red, then blue, in a square that would need 1.9 GB.
        let color = |x| [Rgb([200, 0, 0]), Rgb([0, 0, 200])][usize::from(x >= 10_000)];
        let photo = RgbImage::from_fn(20_000, 100, |x, _| color(x));
        let facts = facts("", None).unwrap();
        let square = facts.square(&photo, BBox::new(0.0, 0.0, 20_000.0, 100.0));
        let side = square.width();
        assert!(side <= 8192, "{side}");
        // The bird takes the middle 80%, and one row in 250.
        let at =
            |x: f32, y: f32| *square.get_pixel((x * side as f32) as u32, (y * side as f32) as u32);
        assert_eq!([at(0.11, 0.5), at(0.49, 0.5)], [color(0); 2]);
        assert_eq!([at(0.51, 0.5), at(0.89, 0.5)], [color(19_999); 2]);
        for (x, y) in [(0.09, 0.5), (0.91, 0.5), (0.5, 0.49), (0.5, 0.51)] {
            assert_eq!(at(x, y), Rgb(facts.fill), "{x} {y}");
        }
        // What a box from elsewhere has outside the photo does not count.
        let endless = BBox::new(-5.0, 0.0, 1e30, 100.0);
        assert!(facts.square(&photo, endless) == square);
    }

    #[test]
    fn a_bird_gets_the_finest_name_that_is_sure() {
        let facts = facts("", None).unwrap();
        let name = |chances: [f32; 3], is_place_known| {
            let answer = facts.answer(&chances, is_place_known);
            (answer.rank, answer.name.map(|name| name.scientific))
        };
        let expect = |rank, name: &str| (rank, Some(name.to_string()));
        assert_eq!(
            name([0.05, 0.92, 0.03], false),
            expect(Rank::Species, "Avis viridis")
        );
        assert_eq!(name([0.4, 0.45, 0.15], false), expect(Rank::Genus, "Avis"));
        assert_eq!(name([0.3, 0.3, 0.4], false), expect(Rank::Family, "Avidae"));
        assert_eq!(name([0.2, 0.2, 0.2], false), (Rank::Bird, None));
        // With a place, less is enough.
        assert_eq!(
            name([0.05, 0.62, 0.33], true),
            expect(Rank::Species, "Avis viridis")
        );
        // The genus of the best species is not always the best genus.
        assert_eq!(name([0.27, 0.27, 0.46], true), expect(Rank::Genus, "Avis"));

        let guesses = facts.answer(&[0.2, 0.7, 0.1], false).guesses;
        let guesses: Vec<_> = guesses
            .iter()
            .map(|g| g.english.as_deref().unwrap())
            .collect();
        assert_eq!(guesses, ["Green Bird", "Red Bird", "Blue Bird"]);
    }

    #[test]
    fn birds_are_wanted_by_words_of_their_names() {
        let facts = facts("", None).unwrap();
        let only = |wanted: &[&str]| {
            let wanted = Vec::from_iter(wanted.iter().map(|name| name.to_string()));
            let mut names = Vec::from_iter(facts.only(&wanted)?);
            names.sort();
            anyhow::Ok(names.join(", "))
        };
        // In a genus of one species, that is what the bird is.
        assert_eq!(only(&["blue bird"]).unwrap(), "Caela, Caela azul");
        assert_eq!(
            only(&["RED", "azul"]).unwrap(),
            "Avis ruber, Caela, Caela azul"
        );
        assert_eq!(only(&["avis"]).unwrap(), "Avis, Avis ruber, Avis viridis");
        assert!(only(&["bird"]).unwrap().contains("Avidae"));
        for unknown in ["birds", "bird red", "red green", "avidae"] {
            let error = only(&["red", unknown]).unwrap_err().to_string();
            assert!(error.ends_with(&format!("called \"{unknown}\"")), "{error}");
        }
        assert_eq!(
            words("Ross's Gray-headed  Gull"),
            ["ross", "s", "grey", "headed", "gull"]
        );
        for (name, typed) in [
            ("Hawaiʻi ʻAmakihi", "hawai'i 'amakihi"),
            ("Hawai'i 'Elepaio", "hawaii elepaio"),
            ("Rüppell's Kōkako-Araçari", "ruppell’s kokako aracari"),
        ] {
            assert_eq!(words(name), words(typed));
        }
    }

    #[test]
    fn each_bird_of_a_flock_gets_its_own_name() {
        // The average colour of a bird decides its species.
        let steps = [
            node("GlobalAveragePool", "photo", "average", &[]),
            node("Flatten", "average", "species", &[]),
        ];
        let color = |x: u32| (x / 20 % 3) as usize;
        let photo = RgbImage::from_fn(400, 20, |x, _| {
            let mut pixel = Rgb([0; 3]);
            pixel[color(x)] = 255;
            pixel
        });
        let birds: Vec<BBox> = (0..20)
            .map(|k| BBox::new(k as f32 * 20.0 + 6.0, 6.0, k as f32 * 20.0 + 14.0, 14.0))
            .collect();
        assert!(birds.len() > 2 * BATCH);
        let namer = namer(&steps);
        let answers = now(namer.answers(&photo, &birds, None, None)).unwrap();
        for (k, answer) in answers.iter().enumerate() {
            let expected = ["Avis ruber", "Avis viridis", "Caela azul"][k % 3];
            assert_eq!(
                answer.name.as_ref().unwrap().scientific,
                expected,
                "bird {k}"
            );
        }
        assert_eq!(answers.len(), birds.len());
        assert!(now(namer.answers(&photo, &[], None, None))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn the_model_is_told_the_place_and_the_day() {
        let namer = namer(&[node("Identity", "place", "species", &[])]);
        let photo = RgbImage::new(20, 20);
        let chances = |place, day| {
            let birds = [BBox::new(5.0, 5.0, 9.0, 9.0)];
            let answer = now(namer.answers(&photo, &birds, place, day))?.remove(0);
            let guesses = answer.guesses.into_iter();
            anyhow::Ok(
                guesses
                    .map(|g| (g.scientific, g.probability))
                    .collect::<Vec<_>>(),
            )
        };
        let here = Place::new(-33.5, 151.25);
        let expected = [
            ("Caela azul", 206.0),
            ("Avis viridis", 151.25),
            ("Avis ruber", -33.5),
        ];
        let expected = expected.map(|(name, value)| (name.to_string(), value));
        assert_eq!(chances(here, Some(206)).unwrap(), expected);
        // What is unknown is "not a number", which this network hands on as a probability.
        for (place, day) in [(here, None), (None, Some(206)), (None, None)] {
            let error = chances(place, day).unwrap_err().to_string();
            assert!(error.contains("no probabilities"), "{error}");
        }
    }

    #[test]
    fn a_model_that_says_too_little_is_refused() {
        for (key, value, hint) in [
            ("beaker.species", None, "does not say beaker.species"),
            ("beaker.species", Some("Avis ruber\tRed Bird"), "and family"),
            ("beaker.genus", Some("Avis\tBirds"), "does not list Caela"),
            (
                "beaker.thresholds_90_place",
                None,
                "beaker.thresholds_90_place",
            ),
            (
                "beaker.mean",
                Some("0,0"),
                "\"0,0\" should be numbers, 3 of them",
            ),
            ("beaker.input_size", Some("big"), "\"big\" should be"),
            ("beaker.crop_margin", Some("inf"), "crop_margin is inf"),
        ] {
            let error = format!("{:#}", facts(key, value).err().unwrap());
            assert!(error.contains(hint), "{error}");
        }
    }

    /// Birds with these ranks, scientific and English names, and probabilities.
    fn named(birds: &[(Rank, &str, &str, f32)]) -> Vec<Bird> {
        let bird = |&(rank, scientific, english, probability): &(Rank, &str, &str, f32)| Bird {
            species: Some(Answer {
                rank,
                name: (rank != Rank::Bird).then(|| Name {
                    scientific: scientific.into(),
                    english: Some(english.to_string()).filter(|name| !name.is_empty()),
                    probability,
                }),
                guesses: vec![],
            }),
            ..Bird::default()
        };
        birds.iter().map(bird).collect()
    }

    const MAGPIE: (Rank, &str, &str, f32) = (Rank::Species, "Pica pica", "Eurasian Magpie", 0.968);
    const UNKNOWN: (Rank, &str, &str, f32) = (Rank::Bird, "", "", 0.0);

    #[test]
    fn birds_sort_as_in_a_field_guide() {
        let birds = named(&[
            (Rank::Species, "Avis ruber", "Red Bird", 1.0),
            MAGPIE,
            (Rank::Species, "Parus major", "Great Tit", 0.99),
            (Rank::Genus, "Pica", "", 0.96),
            (Rank::Family, "Corvidae", "Crows, Jays, and Magpies", 0.96),
            (Rank::Species, "Struthio camelus", "Common Ostrich", 0.99),
        ]);
        let mut names = Vec::from_iter(birds.into_iter().filter_map(|bird| bird.species?.name));
        names.sort_by_key(Name::position);
        let sorted = names.iter().map(|name| {
            let family = name.family().map_or("none", |family| family.scientific);
            (&name.scientific[..], family)
        });
        let expected = [
            ("Struthio camelus", "Struthionidae"),
            ("Corvidae", "Corvidae"),
            ("Pica", "Corvidae"),
            ("Pica pica", "Corvidae"),
            ("Parus major", "Paridae"),
            ("Avis ruber", "none"),
        ];
        assert_eq!(Vec::from_iter(sorted), expected);
    }

    #[test]
    fn json_has_the_family_of_the_name_and_ignores_it_when_read() {
        let json = |birds: &[(Rank, &str, &str, f32)]| {
            let answer = named(birds).remove(0).species.unwrap();
            let json = serde_json::to_value(&answer).unwrap();
            assert_eq!(Answer::deserialize(&json).unwrap(), answer);
            json
        };
        let magpie = json(&[MAGPIE]);
        let family = serde_json::json!({
            "scientific": "Corvidae", "english": "Crows, Jays, and Magpies", "order": "Passeriformes",
        });
        assert_eq!(magpie["family"], family);
        assert_eq!(magpie["scientific"], "Pica pica");
        for unknown in [UNKNOWN, (Rank::Species, "Avis ruber", "Red Bird", 1.0)] {
            assert_eq!(json(&[unknown]).get("family"), None);
        }
    }

    #[test]
    fn birds_are_counted_by_name_with_the_surest_first() {
        assert_eq!(line(&[]), "no birds");
        assert_eq!(line(&named(&[MAGPIE])), "Eurasian Magpie (Pica pica) 97%");
        assert_eq!(line(&named(&[UNKNOWN])), "1 bird of unsure kind");
        let (genus, family) = (Rank::Genus, Rank::Family);
        let many = named(&[
            UNKNOWN,
            (genus, "Larus", "Gulls", 0.96),
            MAGPIE,
            UNKNOWN,
            (Rank::Species, "Corvus corone", "Carrion Crow", 0.9999),
            (Rank::Species, "Pica pica", "Eurasian Magpie", 0.95),
        ]);
        assert_eq!(
            line(&many),
            "Carrion Crow (Corvus corone) 99%; 2 x Eurasian Magpie (Pica pica) 97%; \
             genus Larus (Gulls) 96%, species unsure; 2 birds of unsure kind"
        );
        let coarse = named(&[
            (family, "Laridae", "Gulls", 0.98),
            (genus, "Aceros", "", 0.96),
        ]);
        assert_eq!(
            line(&coarse),
            "family Laridae (Gulls) 98%, genus unsure; genus Aceros 96%, species unsure"
        );
    }

    #[test]
    fn only_sure_species_become_keywords_and_each_once() {
        let birds = named(&[
            (Rank::Genus, "Larus", "Gulls", 0.99),
            (Rank::Species, "Pica nuttalli", "", 0.96),
            MAGPIE,
            MAGPIE,
            UNKNOWN,
        ]);
        let expected = ["Eurasian Magpie", "Pica pica", "Pica nuttalli"];
        assert_eq!(keywords(&birds), expected);
    }
}
