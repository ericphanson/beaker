//! Identifying the species of a bird from its appearance, and from the location and date of the photo. The model is
//! described in `models/species/training/README.md`.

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
use crate::input::{numbers, shrunk, values};
use crate::photo::{Photo, Place};
use crate::session::Model;
use crate::sort::Sort;
use crate::traits::{self, Diet, Flight, Foraging, Gait, Habitat, Life, Migration, Traits};

/// The default target accuracy of the names, in percent.
pub const SURE: &str = "98";

/// Number of birds per batch. Processing a large flock in one batch would need gigabytes of memory.
const BATCH: usize = 8;
/// Tells the model that it doesn't know the place or the day. Not NaN, because shaders cannot test for that.
pub const UNKNOWN_FACT: f32 = -9999.0;
const GUESSES: usize = 5;
/// Maximum side length of the square around a bird. Larger squares, which can occur in panoramas, are cut from a
/// downscaled copy of the photo. This is 24 times the input size of the model, so no detail is lost.
const LARGEST: f64 = 8192.0;

/// Gives the library the texts of `families.txt` and `traits.txt`, in a program without the feature `tables`. Only the
/// first call has an effect.
pub fn set_tables(families: String, traits: String) {
    families::set(families.leak());
    traits::set(traits.leak());
}

/// The taxonomic rank to which a bird was identified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Rank {
    Species,
    Genus,
    Family,
    /// Not even the family is certain enough.
    Bird,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Name {
    pub scientific: String,
    /// Some genera have no English name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub english: Option<String>,
    /// Defaults to 1, for names that were entered by hand.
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
    /// The lowest rank for which the name is certain enough.
    pub rank: Rank,
    /// `None` for `Rank::Bird`. JSON also has its `family` and its `traits`, which are not read back.
    #[serde(
        flatten,
        serialize_with = "with_facts",
        deserialize_with = "name_if_any"
    )]
    pub name: Option<Name>,
    /// The most likely species, regardless of how certain they are.
    #[serde(default, deserialize_with = "or_default")]
    pub guesses: Vec<Name>,
}

/// Adds what beaker's tables say about the bird.
fn with_facts<S: Serializer>(name: &Option<Name>, output: S) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct WithFacts<'a> {
        #[serde(flatten)]
        name: &'a Name,
        #[serde(skip_serializing_if = "Option::is_none")]
        family: Option<&'static Family>,
        #[serde(skip_serializing_if = "Option::is_none")]
        traits: Option<InUnits>,
    }
    let name = name.as_ref().map(|name| WithFacts {
        name,
        family: name.family(),
        traits: traits::of(&name.scientific).map(InUnits::from),
    });
    name.serialize(output)
}

/// [`Traits`] for people and scripts, without the lengths that are only estimated from the mass.
#[derive(Serialize)]
struct InUnits {
    mass_grams: f64,
    wing_mm: f64,
    life: Life,
    gait: Gait,
    flight: Flight,
    social: bool,
    nocturnal: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    diet: Option<Diet>,
    #[serde(skip_serializing_if = "Option::is_none")]
    foraging: Option<Foraging>,
    #[serde(skip_serializing_if = "Option::is_none")]
    habitat: Option<Habitat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    migration: Option<Migration>,
}

impl From<Traits> for InUnits {
    fn from(traits: Traits) -> Self {
        // The table isn't more precise than two digits.
        let two_digits = |value: f32| format!("{value:.1e}").parse().unwrap_or_default();
        Self {
            mass_grams: two_digits(traits.mass),
            wing_mm: two_digits(traits.wing),
            life: traits.life,
            gait: traits.gait,
            flight: traits.flight,
            social: traits.is_social(),
            nocturnal: traits.is_nocturnal,
            diet: traits.diet,
            foraging: traits.foraging,
            habitat: traits.habitat,
            migration: traits.migration,
        }
    }
}

/// Reports an error if a name is invalid. By default, a flattened `Option` would silently become `None`.
fn name_if_any<'de, D: Deserializer<'de>>(input: D) -> Result<Option<Name>, D::Error> {
    let fields = Map::deserialize(input)?;
    let is_said = |key| fields.get(key).is_some_and(|value| !value.is_null());
    if !is_said("scientific") && !is_said("english") {
        return Ok(None);
    }
    let name = Name::deserialize(Value::from(fields));
    name.map(Some).map_err(D::Error::custom)
}

/// The source of the location that was used to identify the birds. The location itself is not part of the output, to
/// protect the photographer's privacy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LocationSource {
    Photo,
    /// The location given by the user.
    #[serde(rename = "option")]
    Given,
    Unknown,
}

pub struct Namer {
    pub model: Model,
    facts: Facts,
}

/// How a species model sees a bird: in a square of `side` pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    side: u32,
    /// Margin on each side of the bird, as a fraction of the longer side of its box.
    margin: f64,
    /// Color for the area outside the photo.
    fill: [u8; 3],
}

/// The frame of the released model, for programs that search photos for birds before this model is open.
pub const FRAME: Frame = Frame {
    side: 280,
    margin: 0.125,
    fill: [124, 116, 104],
};

/// Everything that the species model needs of a photo. A program with little memory can keep this instead of the photo.
pub struct Portraits {
    frame: Frame,
    birds: Vec<RgbImage>,
    place: Option<Place>,
}

impl Portraits {
    pub fn new(photo: &Photo, birds: &[Bird], frame: Frame) -> Result<Self> {
        let birds = birds.iter().map(|bird| bird.body.bbox);
        let birds = birds.map(|bird| frame.portrait(&photo.pixels, bird));
        Ok(Self {
            frame,
            birds: birds.collect::<Result<_>>()?,
            place: photo.place,
        })
    }

    pub fn count(&self) -> usize {
        self.birds.len()
    }
}

impl Namer {
    /// `sure` is the target accuracy in percent. The model has to contain thresholds for this value.
    pub fn new(model: Model, sure: &str) -> Result<Self> {
        ensure!(
            model.input_ranks() == [4, 2] && model.output_ranks() == [2],
            "{} is not a species model",
            model.run.name
        );
        let facts = Facts::new(|key| model.metadata(key), sure)
            .with_context(|| format!("cannot use the species model {}", model.run.name))?;
        Ok(Self { model, facts })
    }

    /// Identifies the birds in a photo and stores the results in `birds`. This takes into account the date from `taken`
    /// and the location of the photo. If the photo has no location, or if `anywhere` is set, `near` is used instead.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn name(
        &self,
        photo: &Photo,
        taken: Option<NaiveDateTime>,
        birds: &mut [Bird],
        near: Option<Place>,
        anywhere: bool,
    ) -> Result<LocationSource> {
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
    ) -> Result<LocationSource> {
        let portraits = Portraits::new(photo, birds, self.facts.frame)?;
        self.name_portraits(portraits, taken, birds, near, anywhere)
            .await
    }

    /// `name_async` with the portraits of the same birds instead of the photo.
    pub async fn name_portraits(
        &self,
        portraits: Portraits,
        taken: Option<NaiveDateTime>,
        birds: &mut [Bird],
        near: Option<Place>,
        anywhere: bool,
    ) -> Result<LocationSource> {
        ensure!(
            portraits.frame == self.facts.frame && portraits.birds.len() == birds.len(),
            "these portraits are not for {}",
            self.model.run.name
        );
        let own = portraits.place.filter(|_| !anywhere);
        let day = taken.map(|time| time.ordinal());
        let answers = self.answers(&portraits.birds, own.or(near), day).await?;
        for (bird, answer) in birds.iter_mut().zip(answers) {
            bird.species = Some(answer);
        }
        Ok(match (own, near) {
            (Some(_), _) => LocationSource::Photo,
            (None, Some(_)) => LocationSource::Given,
            (None, None) => LocationSource::Unknown,
        })
    }

    /// The scientific names of all species, genera and families that match one of `wanted`. The name of a species has to
    /// contain these words. A genus or family has to be called that: `crow` is enough for the genus Corvus, which has the
    /// name Crows and Ravens, but it does not include the ravens. `parrot` includes all species of the Old World Parrots,
    /// whatever their names are. If every species of a genus or family matches, it matches too. Fails if one of `wanted` is
    /// not the name of any bird.
    pub fn only(&self, wanted: &[String]) -> Result<HashSet<String>> {
        self.facts.only(wanted)
    }

    /// The frame in which this model sees the birds.
    pub fn frame(&self) -> Frame {
        self.facts.frame
    }

    /// `day` is the day of the year. It is only used if the location is known.
    async fn answers(
        &self,
        portraits: &[RgbImage],
        place: Option<Place>,
        day: Option<u32>,
    ) -> Result<Vec<Answer>> {
        let Self { model, facts } = self;
        let here = place.map_or([UNKNOWN_FACT; 3], |place| {
            let day = day.map_or(UNKNOWN_FACT, |day| day as f32);
            [place.latitude as f32, place.longitude as f32, day]
        });
        let mut answers = Vec::new();
        for birds in portraits.chunks(BATCH) {
            let inputs = birds.iter().map(|bird| values(bird, facts.mean, facts.sd));
            let inputs: Vec<_> = inputs.collect();
            let inputs: Vec<_> = inputs.iter().map(|input| input.view()).collect();
            let places = Array2::from_shape_fn((birds.len(), 3), |(_, k)| here[k]);
            let input = concatenate(Axis(0), &inputs)?;
            let outputs = model.ask(input, Some(places)).await?;
            let species = facts.ranks[0].1.names.len();
            ensure!(
                outputs[0].shape() == [birds.len(), species],
                "the species model lists {species} species, but its output has the shape {:?}",
                outputs[0].shape()
            );
            for chances in outputs[0].outer_iter() {
                let chances: Vec<f32> = chances.iter().copied().collect();
                ensure!(
                    chances.iter().all(|chance| chance.is_finite()),
                    "the species model did not return probabilities"
                );
                answers.push(facts.answer(&chances, place.is_some()));
            }
        }
        Ok(answers)
    }
}

/// Splits the name of a bird into lowercase words for comparison. Accents are removed, so that names can be typed
/// without them. "gray" and "grey" are treated as the same, since the names in the model use both spellings. The ʻokina
/// in Hawaiian names is removed too, because it is also written as an apostrophe or left out.
pub fn words(name: &str) -> Vec<String> {
    let name = name.to_lowercase().replace("gray", "grey");
    let name = name.replace(['ʻ', '’'], "'").replace("'s", " s");
    let name = String::from_iter(name.chars().filter(|&letter| letter != '\'').map(plain));
    let words = name.split(|letter: char| !letter.is_alphanumeric());
    let words = words.filter(|word| !word.is_empty());
    words.map(String::from).collect()
}

/// The words of a name, all in the singular, so that people can ask for `crows` too. The results are only for comparison:
/// `magpie` becomes `magpy`, as `magpies` does.
fn singulars(name: &str) -> Vec<String> {
    const ENDS: [(&str, &str); 9] = [
        ("geese", "goose"),
        ("mice", "mouse"),
        ("ies", "y"),
        ("ie", "y"),
        ("ches", "ch"),
        ("shes", "sh"),
        ("xes", "x"),
        ("ses", ""),
        ("s", ""),
    ];
    let singular = |word: String| {
        let mut ends = ENDS.iter();
        let found = ends.find_map(|(end, one)| Some(format!("{}{one}", word.strip_suffix(end)?)));
        found.unwrap_or(word)
    };
    words(name).into_iter().map(singular).collect()
}

/// Removes the accent from a lowercase letter.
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

/// The short form of a name, such as `Eurasian Magpie` or `genus Pica`. `None` if not even the family is certain enough.
pub fn short(answer: &Answer) -> Option<String> {
    let name = answer.name.as_ref()?;
    Some(match answer.rank {
        Rank::Genus => format!("genus {}", name.scientific),
        Rank::Family => format!("family {}", name.scientific),
        _ => name.english.as_ref().unwrap_or(&name.scientific).clone(),
    })
}

/// The answers for the birds, sorted by decreasing probability. Birds without a name come last.
fn by_sureness(birds: &[Bird]) -> Vec<&Answer> {
    let mut answers = Vec::from_iter(birds.iter().filter_map(|bird| bird.species.as_ref()));
    let sureness = |answer: &Answer| answer.name.as_ref().map_or(0.0, |name| name.probability);
    answers.order_by(|a, b| sureness(b).total_cmp(&sureness(a)));
    answers
}

/// The English and scientific names of the birds that were identified to species.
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

/// A summary such as `Carrion Crow (Corvus corone) 99%; 2 birds unidentified`.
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
        None => format!("{} unidentified", count(number, "bird")),
        Some(name) if number == 1 => describe(kind.rank, name),
        Some(name) => format!("{number} x {}", describe(kind.rank, name)),
    });
    kinds.collect::<Vec<_>>().join("; ")
}

/// `Eurasian Magpie (Pica pica) 97%`, or `genus Pica (Typical Magpies) 97%, species uncertain`.
fn describe(rank: Rank, name: &Name) -> String {
    let (scientific, english) = (&name.scientific, name.english.as_deref());
    let both = match (rank, english) {
        (_, None) => scientific.clone(),
        (Rank::Species, Some(english)) => format!("{english} ({scientific})"),
        (_, Some(english)) => format!("{scientific} ({english})"),
    };
    // The result is never 100% certain.
    let percent = (name.probability * 100.0).round().min(99.0);
    match rank {
        Rank::Genus => format!("genus {both} {percent}%, species uncertain"),
        Rank::Family => format!("family {both} {percent}%, genus uncertain"),
        _ => format!("{both} {percent}%"),
    }
}

/// The description of the input and output from the metadata of the model file.
struct Facts {
    frame: Frame,
    mean: [f32; 3],
    sd: [f32; 3],
    ranks: [(Rank, Groups); 3],
    /// The minimum probability for each rank, first for an unknown and then for a known location.
    least: [[f32; 3]; 2],
}

/// The names of one rank.
struct Groups {
    /// Scientific and English names.
    names: Vec<(String, Option<String>)>,
    /// For each species, the index of the name it belongs to.
    of: Vec<usize>,
}

/// What a species, genus or family is called, for [`Facts::only`].
struct Called {
    scientific: Vec<String>,
    /// The name of a species, or each kind of bird in the name of a group: Crows, Jays, and Magpies.
    english: Vec<Vec<String>>,
    is_species: bool,
    /// Whether the last kind is the only one. Western and Clark's Grebes are all grebes, but not all Nightjars and Allies
    /// are nightjars.
    is_one_kind: bool,
}

/// How the name of a group fits the name of the birds that somebody wants.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fit {
    /// Some of the birds in it have this name.
    Some,
    /// All of them are called that.
    All,
}

impl Called {
    fn new(rank: Rank, scientific: &str, english: &str) -> Self {
        let scientific = singulars(scientific);
        if rank == Rank::Species {
            return Self {
                scientific,
                english: vec![singulars(english)],
                is_species: true,
                is_one_kind: true,
            };
        }
        let list = english.replace(" and ", ",");
        let kinds = list.split(',').map(str::trim);
        let kinds = Vec::from_iter(kinds.filter(|kind| !matches!(*kind, "" | "Allies")));
        let is_plural = |kind: &&str| words(kind).last() != singulars(kind).last();
        let others = kinds.split_last().map_or(&[][..], |(_, others)| others);
        let has_others = list.ends_with("Allies") || others.iter().any(is_plural);
        Self {
            scientific,
            english: kinds.into_iter().map(singulars).collect(),
            is_species: false,
            is_one_kind: !has_others,
        }
    }

    fn fit(&self, wanted: &[String]) -> Option<Fit> {
        let has = |name: &[String]| name.windows(wanted.len()).any(|some| some == wanted);
        if has(&self.scientific) {
            return Some(Fit::All);
        }
        let mut kinds = self.english.iter();
        if self.is_species {
            return kinds.any(|name| has(name)).then_some(Fit::All);
        }
        let last = self.english.last()?;
        match self.is_one_kind && last.ends_with(wanted) {
            true => Some(Fit::All),
            false => kinds
                .any(|kind| kind.ends_with(wanted))
                .then_some(Fit::Some),
        }
    }
}

impl Frame {
    fn portrait(&self, pixels: &RgbImage, bird: BBox) -> Result<RgbImage> {
        shrunk(&self.square(pixels, bird), self.side, self.side)
    }

    /// Crops a square centered on the bird, in the same way as `crop` in models/species/training/check.py.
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
}

impl Facts {
    fn new(metadata: impl Fn(&str) -> Option<String>, sure: &str) -> Result<Self> {
        let value = |key: &str| {
            let key = format!("beaker.{key}");
            metadata(&key).with_context(|| format!("the metadata has no {key}"))
        };
        // Only the files that finish.py has made know `UNKNOWN_FACT`
        ensure!(
            metadata("beaker.check").is_some(),
            "it has no beaker.check in its metadata, so it probably expects NaN for an unknown location, while beaker \
             passes {UNKNOWN_FACT}. Make a new file from it with tools/finish.py in beaker's repository"
        );
        let list = value("species")?;
        let species: Vec<Vec<&str>> = list.lines().map(|l| l.split('\t').collect()).collect();
        ensure!(
            !species.is_empty() && species.iter().all(|columns| columns.len() == 3),
            "beaker.species has to contain one line per species with the scientific name, English name and family, \
             separated by tabs"
        );
        let genera = species
            .iter()
            .map(|s| s[0].split(' ').next().unwrap_or(s[0]));
        let least = |place| numbers(&value(&format!("thresholds_{sure}{place}"))?);
        let [margin] = numbers(&value("crop_margin")?)?;
        ensure!(
            (0.0..=1.0).contains(&margin),
            "beaker.crop_margin is {margin}, but has to be between 0 and 1"
        );
        Ok(Self {
            frame: Frame {
                side: numbers::<_, 1>(&value("input_size")?)?[0],
                margin,
                fill: numbers(&value("pad_rgb")?)?,
            },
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

    fn only(&self, wanted: &[String]) -> Result<HashSet<String>> {
        let called = self.ranks.each_ref().map(|(rank, groups)| {
            let names = groups.names.iter();
            let called = names.map(|(scientific, english)| {
                Called::new(*rank, scientific, english.as_deref().unwrap_or_default())
            });
            Vec::from_iter(called)
        });
        let mut is_wanted = vec![false; self.ranks[0].1.names.len()];
        let mut all = HashSet::new();
        for wanted in wanted {
            let part = singulars(wanted);
            let mut is_known = false;
            for ((_, groups), called) in self.ranks.iter().zip(&called) {
                let fits = Vec::from_iter(called.iter().map(|called| called.fit(&part)));
                for (is_wanted, &group) in is_wanted.iter_mut().zip(&groups.of) {
                    *is_wanted |= fits[group] == Some(Fit::All);
                }
                for (name, _) in groups
                    .names
                    .iter()
                    .zip(&fits)
                    .filter(|(_, fit)| fit.is_some())
                {
                    all.insert(name.0.clone());
                    is_known = true;
                }
            }
            ensure!(is_known, "no bird is called \"{wanted}\"");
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
        all.extend(groups);
        Ok(all)
    }

    /// The name of the lowest rank that is certain enough, given the probability of each species.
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
    /// `list` has one line per name, and `of` returns the scientific name of the group for each species.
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
                    .with_context(|| format!("the metadata has no entry for {name}"))
            })
            .collect::<Result<_>>()?;
        Ok(Self { names, of })
    }

    /// The most probable names. The probability of a name is the sum over its species.
    fn best(&self, chances: &[f32], count: usize) -> Vec<Name> {
        let mut sums = vec![0.0; self.names.len()];
        for (&group, chance) in self.of.iter().zip(chances) {
            sums[group] += chance;
        }
        let mut order: Vec<usize> = (0..sums.len()).collect();
        order.order_by(|&a, &b| sums[b].total_cmp(&sums[a]));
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
    use crate::input::image_input;
    use crate::session::tests::{node, onnx, open, tensor, FLOAT};
    use crate::session::Device;

    /// Three fictional species in one family. Two of them are in the same genus.
    const METADATA: [(&str, &str); 13] = [
        ("beaker.check", ""),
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

    /// The same metadata with a different value for one key.
    fn facts(key: &str, value: Option<&str>) -> Result<Facts> {
        let find = |wanted: &str| METADATA.iter().find(|(key, _)| *key == wanted);
        let metadata = |wanted: &str| match wanted == key {
            true => value.map(String::from),
            false => find(wanted).map(|(_, value)| value.to_string()),
        };
        Facts::new(metadata, "90")
    }

    /// A network whose last step outputs `species`, the probabilities.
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
        // The output of `crop` in models/species/training/check.py times 255, for a bird at the edge of the photo and for a
        // small bird, with the metadata above. A shift by one pixel changes the second one by 1.5 on average.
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
            let square = facts.frame.square(&photo, BBox::new(x1, y1, x2, y2));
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
        // Red on the left and blue on the right. At full size, the square would need 1.9 GB.
        let color = |x| [Rgb([200, 0, 0]), Rgb([0, 0, 200])][usize::from(x >= 10_000)];
        let photo = RgbImage::from_fn(20_000, 100, |x, _| color(x));
        let facts = facts("", None).unwrap();
        let square = facts
            .frame
            .square(&photo, BBox::new(0.0, 0.0, 20_000.0, 100.0));
        let side = square.width();
        assert!(side <= 8192, "{side}");
        // The bird covers the middle 80% of the width, and one row in 250.
        let at =
            |x: f32, y: f32| *square.get_pixel((x * side as f32) as u32, (y * side as f32) as u32);
        assert_eq!([at(0.11, 0.5), at(0.49, 0.5)], [color(0); 2]);
        assert_eq!([at(0.51, 0.5), at(0.89, 0.5)], [color(19_999); 2]);
        for (x, y) in [(0.09, 0.5), (0.91, 0.5), (0.5, 0.49), (0.5, 0.51)] {
            assert_eq!(at(x, y), Rgb(facts.frame.fill), "{x} {y}");
        }
        // The part of a box that is outside the photo is ignored.
        let endless = BBox::new(-5.0, 0.0, 1e30, 100.0);
        assert!(facts.frame.square(&photo, endless) == square);
    }

    #[test]
    fn a_bird_gets_the_most_specific_name_that_is_certain_enough() {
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
        // If the location is known, the thresholds are lower.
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
        // If a genus has only one species, the genus matches too.
        assert_eq!(only(&["blue bird"]).unwrap(), "Caela, Caela azul");
        assert_eq!(
            only(&["RED", "azul"]).unwrap(),
            "Avis ruber, Caela, Caela azul"
        );
        assert_eq!(only(&["avis"]).unwrap(), "Avis, Avis ruber, Avis viridis");
        assert!(only(&["bird"]).unwrap().contains("Avidae"));
        let all = "Avidae, Avis, Avis ruber, Avis viridis, Caela, Caela azul";
        for name in ["birds", "all birds", "avidae"] {
            assert_eq!(only(&[name]).unwrap(), all, "{name}");
        }
        for unknown in ["bird red", "red green", "ally"] {
            let error = only(&["red", unknown]).unwrap_err().to_string();
            assert!(
                error.ends_with(&format!("is called \"{unknown}\"")),
                "{error}"
            );
        }
        for (one, many) in [
            ("Magpie", "magpies"),
            ("Canada goose", "Canada geese"),
            ("tufted titmouse", "tufted titmice"),
            ("finch", "finches"),
            ("thrush", "thrushes"),
            ("ibis", "ibises"),
            ("albatross", "albatrosses"),
            ("booby", "boobies"),
            ("tinamou", "tinamous"),
        ] {
            assert_eq!(singulars(one), singulars(many));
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

    /// If beaker only knows the genus or family, its name decides.
    #[test]
    fn birds_are_wanted_by_the_names_of_their_groups() {
        for (name, wanted, expected) in [
            ("Crows and Ravens", "crow", Some(Fit::Some)),
            ("Crows and Ravens", "ravens", Some(Fit::Some)),
            ("Crows, Jays, and Magpies", "jay", Some(Fit::Some)),
            ("Crows, Jays, and Magpies", "magpie", Some(Fit::Some)),
            ("New World and African Parrots", "parrot", Some(Fit::All)),
            ("Western and Clark's Grebes", "grebe", Some(Fit::All)),
            ("Typical Owls", "owl", Some(Fit::All)),
            ("Nightjars and Allies", "nightjar", Some(Fit::Some)),
            ("New World and African Parrots", "african", None),
            ("Old World Parrots", "old world", None),
            ("Parrotbills", "parrot", None),
            ("", "parrot", None),
        ] {
            let called = Called::new(Rank::Family, "Familia", name);
            assert_eq!(
                called.fit(&singulars(wanted)),
                expected,
                "{wanted} in {name}"
            );
            assert_eq!(called.fit(&singulars("familia")), Some(Fit::All));
        }
    }

    #[test]
    fn each_bird_of_a_flock_gets_its_own_name() {
        // In this network, the average color of a bird determines its species.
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
        let portraits = birds
            .iter()
            .map(|&bird| namer.frame().portrait(&photo, bird));
        let portraits = portraits.collect::<Result<Vec<_>>>().unwrap();
        let answers = now(namer.answers(&portraits, None, None)).unwrap();
        for (k, answer) in answers.iter().enumerate() {
            let expected = ["Avis ruber", "Avis viridis", "Caela azul"][k % 3];
            assert_eq!(
                answer.name.as_ref().unwrap().scientific,
                expected,
                "bird {k}"
            );
        }
        assert_eq!(answers.len(), birds.len());
        assert!(now(namer.answers(&[], None, None)).unwrap().is_empty());
    }

    #[test]
    fn the_model_is_told_the_place_and_the_day() {
        let namer = namer(&[node("Identity", "place", "species", &[])]);
        let chances = |place, day| {
            let birds = [RgbImage::new(5, 5)];
            let answer = now(namer.answers(&birds, place, day))?.remove(0);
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
        for (place, day, unknown) in [(here, None, 1), (None, Some(206), 3), (None, None, 3)] {
            let chances = chances(place, day).unwrap().into_iter();
            assert_eq!(chances.filter(|&(_, p)| p == UNKNOWN_FACT).count(), unknown);
        }
    }

    #[test]
    fn a_model_has_to_return_probabilities() {
        // The logarithm of a negative number is not a number
        let namer = namer(&[node("Log", "place", "species", &[])]);
        let birds = [RgbImage::new(5, 5)];
        let error = now(namer.answers(&birds, None, None)).unwrap_err();
        assert!(error.to_string().contains("did not return probabilities"));
    }

    #[test]
    fn a_model_that_says_too_little_is_refused() {
        for (key, value, hint) in [
            ("beaker.check", None, "with tools/finish.py"),
            ("beaker.species", None, "the metadata has no beaker.species"),
            ("beaker.species", Some("Avis ruber\tRed Bird"), "and family"),
            ("beaker.genus", Some("Avis\tBirds"), "no entry for Caela"),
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
    fn json_has_facts_about_the_name_and_ignores_them_when_read() {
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
        let (traits, table) = (&magpie["traits"], traits::of("Pica pica").unwrap());
        let mass = traits["mass_grams"].as_f64().unwrap();
        assert!((mass / f64::from(table.mass) - 1.0).abs() < 0.05);
        assert_eq!(traits["gait"], "walks");
        assert_eq!(traits["nocturnal"], false);
        assert_eq!(traits["diet"]["seeds"], table.diet.unwrap().seeds);
        assert_eq!(traits["migration"], "sedentary");
        assert_eq!(magpie["scientific"], "Pica pica");
        for unknown in [UNKNOWN, (Rank::Species, "Avis ruber", "Red Bird", 1.0)] {
            let unknown = json(&[unknown]);
            assert_eq!((unknown.get("family"), unknown.get("traits")), (None, None));
        }
    }

    #[test]
    fn birds_are_counted_by_name_with_the_most_certain_first() {
        assert_eq!(line(&[]), "no birds");
        assert_eq!(line(&named(&[MAGPIE])), "Eurasian Magpie (Pica pica) 97%");
        assert_eq!(line(&named(&[UNKNOWN])), "1 bird unidentified");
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
             genus Larus (Gulls) 96%, species uncertain; 2 birds unidentified"
        );
        let coarse = named(&[
            (family, "Laridae", "Gulls", 0.98),
            (genus, "Aceros", "", 0.96),
        ]);
        assert_eq!(
            line(&coarse),
            "family Laridae (Gulls) 98%, genus uncertain; genus Aceros 96%, species uncertain"
        );
    }

    #[test]
    fn only_identified_species_become_keywords_and_each_once() {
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

    #[test]
    #[ignore = "needs the model"]
    fn the_frame_is_that_of_the_released_model() {
        use crate::models::{locate, Choice, Role};
        use crate::watch::Watch;

        let watch = Watch::default();
        let choice = Choice::from_env(Role::Identify);
        let file = locate(Role::Identify, &choice, &watch).unwrap();
        let model = Model::open(&file, Default::default(), &watch).unwrap();
        assert_eq!(Namer::new(model, SURE).unwrap().frame(), FRAME);
    }
}
