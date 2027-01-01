//! Detecting birds and their heads, eyes and beaks, along with the pose of each bird and the habitat.

use std::cmp::{Ordering, Reverse};
use std::collections::BTreeSet;
use std::{array, fmt, mem};

use anyhow::{bail, ensure, Context, Result};
use beaker_collage::joints::Joints;
use ndarray::ArrayD;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::count;
use crate::geometry::{BBox, PixelRect};
use crate::input::image_input;
use crate::joints;
use crate::photo::Photo;
use crate::scene::{Classes, Habitat, Label, Pose};
use crate::session::Model;
use crate::sharpness::{measure, Sharpness, Verdict};
use crate::sort::Sort;
use crate::species::Answer;

/// Birds with a lower confidence are reported as doubtful. In photos with birds, about half of the detections below this
/// value are wrong, compared to about 5% of those above it.
const SURE: f32 = 0.7;

// Mean and standard deviation of ImageNet, by which the input is normalized.
pub(crate) const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub(crate) const SD: [f32; 3] = [0.229, 0.224, 0.225];

// All rules and constants below were compared with simpler alternatives. See evaluation/detector/RESULTS.md.

/// Two boxes of the same class with a higher overlap (IoU) are considered duplicates. Birds can partly hide each other,
/// but eyes and beaks normally do not overlap, so if their boxes do, one of them is usually inaccurate.
const SAME: [f32; 4] = [0.5, 0.5, 0.1, 0.1];

/// Maximum number of tiles along the longer side of the photo.
const MOST_TILES: u32 = 3;
/// Overlap between neighboring tiles, as a fraction of the tile size.
const TILE_OVERLAP: f32 = 0.2;

/// Margin on each side of the bird in a close-up, as a fraction of the longer side of its box.
pub(crate) const CLOSE_UP_MARGIN: f32 = 0.125;
/// Close-ups that would enlarge the bird by less than this factor are skipped to save time.
const CLOSE_UP_GAIN: f32 = 1.3;

/// The part of a head box that is used to measure sharpness, as a fraction of its width and height. The corners of the
/// box often show the background, which can be sharp behind a blurred head.
const MIDDLE: f32 = 0.6;

/// The object classes of the detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    Bird,
    Head,
    Eye,
    Beak,
}

impl Class {
    pub const ALL: [Class; 4] = [Class::Bird, Class::Head, Class::Eye, Class::Beak];

    pub fn name(self) -> &'static str {
        match self {
            Class::Bird => "bird",
            Class::Head => "head",
            Class::Eye => "eye",
            Class::Beak => "beak",
        }
    }
}

/// A detected bird, head, eye or beak.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Found {
    pub bbox: BBox,
    /// From 0 to 1. Defaults to 1, for boxes from other programs.
    #[serde(default = "certain", deserialize_with = "or_certain")]
    pub confidence: f32,
    /// The direction in the photo after applying the EXIF orientation: 0 is right, 90 is down, 180 is left, 270 is up.
    /// Only birds (from tail to head) and heads (from the eye to the beak) have a direction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle_degrees: Option<f32>,
    /// Only birds have a pose. `None` if it is uncertain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pose: Option<Label<Pose>>,
}

/// Treats `null` like a missing field.
pub(crate) fn or_default<'de, T, D>(input: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::deserialize(input)?.unwrap_or_default())
}

pub(crate) fn certain() -> f32 {
    1.0
}

pub(crate) fn or_certain<'de, D: Deserializer<'de>>(input: D) -> Result<f32, D::Error> {
    Ok(Option::deserialize(input)?.unwrap_or(certain()))
}

/// A bird with its parts, and the results of all commands for it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Bird {
    /// Number of the bird, starting at 1. `None` if it is the only bird in the photo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub number: Option<usize>,
    #[serde(flatten)]
    pub body: Found,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head: Option<Found>,
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub eyes: Vec<Found>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beak: Option<Found>,
    /// `None` if the sharpness could not be measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sharpness: Option<Judged>,
    /// `None` if the bird has not been identified with a `Namer`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub species: Option<Answer>,
    /// Only if the detector was opened by [`joints::open`](crate::joints::open). In pixels of the photo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub joints: Option<Joints>,
    /// File names of the crops of this bird.
    #[serde(
        default,
        deserialize_with = "or_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub crops: Vec<String>,
    /// Fields that beaker does not know. They are passed through unchanged.
    #[serde(flatten)]
    pub others: Map<String, Value>,
}

/// The sharpness of a bird's head, or of the whole bird if no head was found.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "Measured")]
pub struct Judged {
    pub part: Class,
    pub verdict: Verdict,
    #[serde(flatten)]
    pub sharpness: Sharpness,
}

/// What counts in a JSON record. The verdict follows from it, so records of older versions get the words of this one.
#[derive(Deserialize)]
struct Measured {
    part: Class,
    #[serde(flatten)]
    sharpness: Sharpness,
}

impl From<Measured> for Judged {
    fn from(Measured { part, sharpness }: Measured) -> Self {
        Self::new(part, sharpness)
    }
}

impl Judged {
    pub fn new(part: Class, sharpness: Sharpness) -> Self {
        Self {
            part,
            verdict: match part {
                Class::Head => sharpness.verdict(),
                _ => Verdict::NoHead,
            },
            sharpness,
        }
    }

    /// The verdict in words, where silence is enough if nothing is clear.
    pub fn word(&self) -> Option<String> {
        (self.verdict != Verdict::Uncertain).then(|| self.verdict.to_string())
    }
}

/// `head sharp (blur 12, detail 24.3)`, `head (blur 43, detail 8.7)` or `no head to judge (blur 40)`
impl fmt::Display for Judged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.verdict != Verdict::NoHead {
            write!(f, "{} ", self.part.name())?;
        }
        if let Some(word) = self.word() {
            write!(f, "{word} ")?;
        }
        write!(f, "(blur {:.0}", self.sharpness.blur)?;
        if let Some(detail) = self.sharpness.detail {
            // Rounded down, so that a value below a limit also looks that way.
            write!(f, ", detail {:.1}", (detail * 10.0).floor() / 10.0)?;
        }
        f.write_str(")")
    }
}

/// What the shots of a series are ordered by: a visible head first, then how much one can see of it.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Worth {
    has_head: bool,
    /// How many edge widths fit across the head, or across the whole bird if no head was found. Both
    /// blur and a lack of pixels lower it.
    across: f32,
}

/// Sorts the best first, and whatever could not be measured last.
pub fn best_first(a: Option<Worth>, b: Option<Worth>) -> Ordering {
    b.partial_cmp(&a).expect("never NaN")
}

/// The bird that a photo is judged by, if any could be measured.
pub fn best(birds: &[Bird]) -> Option<&Bird> {
    let judged = birds.iter().filter(|bird| bird.sharpness.is_some());
    judged.min_by(|a, b| best_first(a.worth(), b.worth()))
}

/// Measures the sharpness of the head. If no head was found, the whole bird is measured, but gets no verdict.
fn judge(bird: &Bird, photo: &Photo) -> Option<Judged> {
    let (width, height) = photo.pixels.dimensions();
    let measured = |bbox: BBox| measure(&photo.pixels, Some(bbox.pixels(width, height)?));
    Some(match bird.head {
        Some(Found { bbox, .. }) => {
            let sharpness = measured(bbox.scaled(MIDDLE))?.in_head(bbox.area().sqrt());
            Judged::new(Class::Head, sharpness)
        }
        None => Judged::new(Class::Bird, measured(bird.body.bbox)?),
    })
}

/// A part of a bird to crop out of its photo.
#[derive(Debug, Clone, PartialEq)]
pub struct Crop {
    /// The index of the bird in the photo.
    pub bird: usize,
    pub class: Class,
    pub bbox: BBox,
    /// What is added to the name of the photo for the file, such as `_crop-head-02`.
    pub suffix: String,
}

/// The crops of the wanted parts of all birds in a photo. If there are several birds, the file names have their numbers.
pub fn crops(birds: &[Bird], is_wanted: impl Fn(Class) -> bool) -> Vec<Crop> {
    let mut crops = Vec::new();
    for (bird, (number, one)) in numbers(birds).into_iter().zip(birds).enumerate() {
        for class in Class::ALL.into_iter().filter(|class| is_wanted(*class)) {
            let parts = one.parts(class);
            for (k, part) in parts.iter().enumerate() {
                // Both eyes of one bird can be visible.
                let letter = (parts.len() > 1).then(|| char::from(b'a' + k as u8 % 26));
                let letter = letter.map(String::from).unwrap_or_default();
                crops.push(Crop {
                    bird,
                    class,
                    bbox: part.bbox,
                    suffix: format!("_crop-{}{number}{letter}", class.name()),
                });
            }
        }
    }
    crops
}

/// The number that is added to the file name for each bird in a photo, such as `-03`. Empty if only one bird was
/// detected.
fn numbers(birds: &[Bird]) -> Vec<String> {
    let mut numbers = Vec::from_iter(birds.iter().map(|bird| bird.number));
    // Records from other programs may not have numbers.
    let known: BTreeSet<_> = numbers.iter().flatten().collect();
    if birds.len() > 1 && known.len() < birds.len() {
        numbers = (1..=birds.len()).map(Some).collect();
    }
    let text = |number: Option<usize>| match number {
        // Two digits, so that the file names sort correctly.
        Some(number) => format!("-{number:02}"),
        None => String::new(),
    };
    numbers.into_iter().map(text).collect()
}

/// A summary such as `2 birds in vegetation (1 doubtful), best head (blur 48, detail 8.4)`, or
/// `3 birds, 2 flying, 1 in water` if their poses differ.
pub fn line(birds: &[Bird]) -> String {
    if birds.is_empty() {
        return "no birds".to_string();
    }
    let mut line = count(birds.len(), "bird");
    let mut poses: Vec<(Pose, usize)> = Vec::new();
    for pose in birds.iter().filter_map(|bird| bird.body.pose) {
        match poses.iter_mut().find(|(name, _)| *name == pose.name) {
            Some((_, number)) => *number += 1,
            None => poses.push((pose.name, 1)),
        }
    }
    poses.order_by_key(|&(_, number)| Reverse(number));
    if let [(pose, number)] = poses[..] {
        if number == birds.len() {
            line += &format!(" {pose}");
            poses.clear();
        }
    }
    match birds.iter().filter(|bird| bird.is_doubtful()).count() {
        0 => (),
        _ if birds.len() == 1 => line += " (doubtful)",
        doubtful => line += &format!(" ({doubtful} doubtful)"),
    }
    for (pose, number) in poses {
        line += &format!(", {number} {pose}");
    }
    if let Some(judged) = best(birds).and_then(|bird| bird.sharpness) {
        let whose = if birds.len() > 1 && judged.verdict != Verdict::NoHead {
            "best "
        } else {
            ""
        };
        line += &format!(", {whose}{judged}");
    }
    line
}

impl Bird {
    /// `None` if there was nothing to measure.
    pub fn worth(&self) -> Option<Worth> {
        let Judged {
            part, sharpness, ..
        } = self.sharpness?;
        let has_head = part == Class::Head;
        let seen = self.head.filter(|_| has_head).unwrap_or(self.body);
        // `max` turns the NaN of an odd JSON record into 0.
        let across = sharpness.across(seen.bbox.area().sqrt()).max(0.0);
        Some(Worth { has_head, across })
    }

    pub fn is_doubtful(&self) -> bool {
        self.body.confidence < SURE
    }

    /// The boxes of this bird for one class.
    pub fn parts(&self, class: Class) -> Vec<Found> {
        match class {
            Class::Bird => vec![self.body],
            Class::Head => self.head.into_iter().collect(),
            Class::Eye => self.eyes.clone(),
            Class::Beak => self.beak.into_iter().collect(),
        }
    }
}

/// In [`Record::made_by`](crate::record::Record::made_by), they have the names of the options on the command line.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Options {
    /// Minimum confidence for birds. `None` uses the default for the model.
    #[serde(serialize_with = "in_decimals")]
    pub confidence: Option<f32>,
    /// Also run the detector on overlapping tiles of the photo, to find birds that are too small in the full photo.
    #[serde(rename = "small_birds")]
    pub tiles: bool,
    /// Run the detector again on close-ups of this many birds, starting with the largest, to locate their parts more
    /// accurately.
    pub close_ups: usize,
}

/// 0.3 and not 0.30000001192092896, which is the same number with 64 bits.
fn in_decimals<S: Serializer>(value: &Option<f32>, output: S) -> Result<S::Ok, S::Error> {
    let value = value.and_then(|value| value.to_string().parse::<f64>().ok());
    value.serialize(output)
}

/// What the detector found in a photo.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Detections {
    /// Sorted by decreasing confidence.
    pub birds: Vec<Bird>,
    /// `None` if it is uncertain, or if there are no birds.
    pub habitat: Option<Label<Habitat>>,
}

pub struct Detector {
    pub model: Model,
    network: Network,
    /// The model has [`joints::INNER`] after its own outputs then.
    pub(crate) joints: Option<joints::Head>,
}

impl Detector {
    pub fn new(model: Model) -> Result<Self> {
        // Boxes, confidences, directions and poses, each with one row per box, and the habitat
        ensure!(
            model.output_ranks().starts_with(&[3, 3, 3, 3, 2]),
            "{} is not a compatible bird detector",
            model.run.name
        );
        let network = Network::new(model.input_size(), |key| model.metadata(key))?;
        Ok(Self {
            model,
            network,
            joints: None,
        })
    }

    /// Detects the birds in a photo and measures their sharpness.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn find(&self, photo: &Photo, options: Options) -> Result<Detections> {
        crate::ask::now(self.find_async(photo, options))
    }

    /// `find` for a browser, where running a model does not block.
    pub async fn find_async(&self, photo: &Photo, options: Options) -> Result<Detections> {
        let Self {
            model,
            network,
            joints,
        } = self;
        let habitat = std::cell::OnceCell::new();
        let known = std::cell::RefCell::new(Vec::new());
        let look = async |region: PixelRect| {
            let input = image_input(&photo.pixels, Some(region), network.input, MEAN, SD)?;
            let outputs = model.ask(input, None).await?;
            // The first region is the full photo.
            habitat.get_or_init(|| network.habitat(&outputs));
            let (outputs, inner) = outputs.split_at(outputs.len().min(5));
            let boxes = network.read(outputs, region, options.confidence)?;
            if let Some(joints) = joints {
                let areas = Vec::from_iter(boxes[BIRD].iter().map(|bird| bird.bbox));
                let found = joints.read(&outputs[0], inner, region, &areas)?;
                known.borrow_mut().extend(areas.into_iter().zip(found));
            }
            Ok(boxes)
        };
        let mut birds = search(photo.pixels.dimensions(), network.input, options, look).await?;
        let has_several = birds.len() > 1;
        for (k, bird) in birds.iter_mut().enumerate() {
            bird.number = has_several.then_some(k + 1);
            bird.sharpness = judge(bird, photo);
            let known = known.borrow();
            let its = known.iter().find(|(area, _)| *area == bird.body.bbox);
            bird.joints = its.and_then(|(_, joints)| *joints);
        }
        // We only evaluated the habitat for photos with birds.
        let habitat = habitat.into_inner().flatten().filter(|_| !birds.is_empty());
        Ok(Detections { birds, habitat })
    }

    /// Looks at a region of the photo again, for the joints of these birds.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) async fn joints_in(
        &self,
        photo: &Photo,
        region: PixelRect,
        birds: &[BBox],
    ) -> Result<Vec<Option<Joints>>> {
        let joints = self.joints.as_ref().context("it has no head for joints")?;
        let input = image_input(&photo.pixels, Some(region), self.network.input, MEAN, SD)?;
        let outputs = self.model.ask(input, None).await?;
        joints.read(&outputs[0], &outputs[5..], region, birds)
    }
}

/// Boxes by class, each class sorted by confidence.
type Boxes = [Vec<Found>; 4];
const BIRD: usize = 0;
const HEAD: usize = 1;

/// The input and output format of a model.
#[derive(Debug, PartialEq)]
struct Network {
    /// Height and width.
    input: (usize, usize),
    /// Index in `Boxes` and minimum confidence for each class of the model. `None` for classes that beaker does not
    /// use.
    classes: Vec<Option<(usize, f32)>>,
    /// Whether the angles refer to the square input of the network, and not to the photo.
    squashed_angles: bool,
    poses: Classes<Pose>,
    habitats: Classes<Habitat>,
}

impl Network {
    fn new(
        input: Option<(usize, usize)>,
        metadata: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let value = |key: &str| {
            metadata(key).with_context(|| format!("the model has no {key} in its metadata"))
        };
        let side = value("beaker.input_size")?;
        let side: usize = side
            .trim()
            .parse()
            .with_context(|| format!("invalid beaker.input_size in the model: \"{side}\""))?;
        let names = value("beaker.classes")?;
        let thresholds = value("beaker.thresholds")?;
        let thresholds: Vec<f32> = thresholds
            .split(',')
            .map(|text| text.trim().parse())
            .collect::<Result<_, _>>()
            .with_context(|| format!("invalid beaker.thresholds in the model: \"{thresholds}\""))?;
        let names: Vec<&str> = names.split(',').map(str::trim).collect();
        ensure!(
            names.len() == thresholds.len()
                && names.contains(&"bird")
                && thresholds.iter().all(|t| (0.0..=1.0).contains(t)),
            "invalid classes or thresholds in the model: {names:?}, {thresholds:?}"
        );
        let index = |name: &str| Class::ALL.iter().position(|class| class.name() == name);
        let squashed_angles = match value("beaker.angle_space")?.as_str() {
            "squashed" => true,
            "photo" => false,
            other => bail!("invalid beaker.angle_space in the model: \"{other}\""),
        };
        Ok(Self {
            input: input.unwrap_or((side, side)),
            classes: names
                .iter()
                .zip(thresholds)
                .map(|(name, threshold)| Some((index(name)?, threshold)))
                .collect(),
            squashed_angles,
            poses: Classes::new("pose", &metadata)?,
            habitats: Classes::new("habitat", &metadata)?,
        })
    }

    fn habitat(&self, outputs: &[ArrayD<f32>]) -> Option<Label<Habitat>> {
        self.habitats.best(outputs.get(4)?.iter().copied())
    }

    /// Converts the output for `region` to boxes in pixel coordinates of the photo.
    fn read(
        &self,
        outputs: &[ArrayD<f32>],
        region: PixelRect,
        bird_threshold: Option<f32>,
    ) -> Result<Boxes> {
        let [boxes, logits, directions, poses, habitat] = outputs else {
            bail!(
                "a detector has 5 outputs, but this model has {}",
                outputs.len()
            );
        };
        let queries = boxes.shape().get(1).copied().unwrap_or(0);
        ensure!(
            boxes.shape() == [1, queries, 4]
                && logits.shape() == [1, queries, self.classes.len()]
                && directions.shape() == [1, queries, 2]
                && poses.shape() == [1, queries, self.poses.len()]
                && habitat.shape() == [1, self.habitats.len()],
            "unexpected output shapes: {:?}",
            Vec::from_iter(outputs.iter().map(|output| output.shape()))
        );
        let (width, height) = (region.width as f32, region.height as f32);
        let mut found = Boxes::default();
        for query in 0..queries {
            let [cx, cy, w, h] = array::from_fn(|i| boxes[[0, query, i]]);
            let [left, right] = [cx - w / 2.0, cx + w / 2.0].map(|x| x.clamp(0.0, 1.0) * width);
            let [top, bottom] = [cy - h / 2.0, cy + h / 2.0].map(|y| y.clamp(0.0, 1.0) * height);
            let (x, y) = (region.x as f32, region.y as f32);
            let bbox = BBox::new(left + x, top + y, right + x, bottom + y);
            // Also skips boxes with NaN coordinates.
            if !(bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1) {
                continue;
            }
            let stretch = if self.squashed_angles {
                (width, height)
            } else {
                (1.0, 1.0)
            };
            let direction = (
                directions[[0, query, 0]] * stretch.0,
                directions[[0, query, 1]] * stretch.1,
            );
            for (column, class) in self.classes.iter().enumerate() {
                let Some((class, threshold)) = *class else {
                    continue;
                };
                let threshold = bird_threshold
                    .filter(|_| class == BIRD)
                    .unwrap_or(threshold);
                let confidence = 1.0 / (1.0 + (-logits[[0, query, column]]).exp());
                if confidence >= threshold {
                    found[class].push(Found {
                        bbox,
                        confidence,
                        angle_degrees: match class {
                            // The models were trained with the direction from the crown to the tail.
                            BIRD => degrees((-direction.0, -direction.1)),
                            HEAD => degrees(direction),
                            _ => None,
                        },
                        pose: match class {
                            BIRD => (self.poses)
                                .best((0..self.poses.len()).map(|k| poses[[0, query, k]])),
                            _ => None,
                        },
                    });
                }
            }
        }
        Ok(distinct(found))
    }
}

/// The angle of a vector in degrees, from 0 to below 360. `None` if the vector is zero.
fn degrees((x, y): (f32, f32)) -> Option<f32> {
    let some = x.is_finite() && y.is_finite() && (x, y) != (0.0, 0.0);
    // Rounding can turn a tiny negative angle into exactly 360.
    some.then(|| y.atan2(x).to_degrees().rem_euclid(360.0) % 360.0)
}

/// Removes duplicates: keeps the most confident of the boxes around the same object. The result is sorted by decreasing
/// confidence.
fn distinct(mut boxes: Boxes) -> Boxes {
    for (boxes, same) in boxes.iter_mut().zip(SAME) {
        let mut all = mem::take(boxes);
        all.order_by(|a, b| b.confidence.total_cmp(&a.confidence));
        for found in all {
            if !(boxes.iter()).any(|better| better.bbox.iou(&found.bbox) > same) {
                boxes.push(found);
            }
        }
    }
    boxes
}

/// Runs the detector on the photo and, depending on the options, on its tiles and on close-ups of the largest birds.
async fn search(
    (width, height): (u32, u32),
    input: (usize, usize),
    options: Options,
    mut look: impl AsyncFnMut(PixelRect) -> Result<Boxes>,
) -> Result<Vec<Bird>> {
    let mut regions = vec![PixelRect {
        x: 0,
        y: 0,
        width,
        height,
    }];
    if options.tiles {
        regions.extend(tiles((width, height), input));
    }
    let mut looks = Vec::new();
    for &region in &regions {
        looks.push((region, look(region).await?));
    }
    let mut birds = attach(join(looks, (width, height)));

    let size = |i: &usize| birds[*i].body.bbox.area();
    let mut largest: Vec<usize> = (0..birds.len()).collect();
    largest.order_by(|a, b| size(b).total_cmp(&size(a)));
    for i in largest.into_iter().take(options.close_ups) {
        if let Some(region) = close_up(birds[i].body.bbox, &regions, (width, height)) {
            let closer = attach(look(region).await?);
            refine(&mut birds, i, closer);
        }
    }
    birds.order_by(|a, b| b.body.confidence.total_cmp(&a.body.confidence));
    settle(&mut birds);
    Ok(birds)
}

/// Overlapping square tiles that cover the photo. Tiles are never smaller than the input of the network, so small
/// photos have fewer tiles or none.
fn tiles((width, height): (u32, u32), (rows, columns): (usize, usize)) -> Vec<PixelRect> {
    let longest = width.max(height) as f32;
    let side = (2..=MOST_TILES)
        .rev()
        .map(|count| (longest / (count as f32 - (count - 1) as f32 * TILE_OVERLAP)).ceil() as u32)
        .find(|&side| side as usize >= rows.max(columns));
    let Some(side) = side else {
        return Vec::new();
    };
    let starts = |length: u32| {
        // Number of tiles needed for this side of the photo. An overlap that is one pixel smaller does not matter.
        let count = (length as f32 / side as f32 - TILE_OVERLAP) / (1.0 - TILE_OVERLAP);
        let count = (count - 0.01).ceil().max(1.0) as u32;
        let last = length.saturating_sub(side);
        (0..count).map(move |i| last * i / (count - 1).max(1))
    };
    let tile = |x, y| PixelRect {
        x,
        y,
        width: side.min(width),
        height: side.min(height),
    };
    starts(height)
        .flat_map(|y| starts(width).map(move |x| tile(x, y)))
        .collect()
}

/// Merges the detections from the photo and its tiles into one box per object. Boxes that are cut off by the edge of a
/// tile are dropped, because another tile or the full photo shows the bird better.
fn join(looks: Vec<(PixelRect, Boxes)>, photo: (u32, u32)) -> Boxes {
    let mut all = Boxes::default();
    for (region, boxes) in looks {
        for (all, boxes) in all.iter_mut().zip(boxes) {
            all.extend((boxes.into_iter()).filter(|found| !is_cut(&found.bbox, region, photo)));
        }
    }
    distinct(all)
}

/// Whether the box touches an edge of the region that is not also an edge of the photo.
fn is_cut(bbox: &BBox, region: PixelRect, (width, height): (u32, u32)) -> bool {
    let (right, bottom) = (region.x + region.width, region.y + region.height);
    let (dx, dy) = (region.width as f32 * 0.01, region.height as f32 * 0.01);
    (region.x > 0 && bbox.x1 < region.x as f32 + dx)
        || (region.y > 0 && bbox.y1 < region.y as f32 + dy)
        || (right < width && bbox.x2 > right as f32 - dx)
        || (bottom < height && bbox.y2 > bottom as f32 - dy)
}

/// The region for a close-up, which is a square around the bird. `None` if the bird was already almost as large in one
/// of the earlier regions.
fn close_up(bird: BBox, regions: &[PixelRect], (width, height): (u32, u32)) -> Option<PixelRect> {
    let area = |r: &PixelRect| r.width as f32 * r.height as f32;
    let region = bird.padded(CLOSE_UP_MARGIN).square_pixels(width, height)?;
    let seen = regions
        .iter()
        .filter(|r| !is_cut(&bird, **r, (width, height)))
        .map(area)
        .fold(f32::INFINITY, f32::min);
    ((seen / area(&region)).sqrt() >= CLOSE_UP_GAIN).then_some(region)
}

/// Replaces a bird with the same bird from its close-up, if it was found there. If the close-up has no head, the bird
/// keeps its previous parts. It always keeps its pose, because a close-up shows less of the surroundings.
fn refine(birds: &mut [Bird], i: usize, closer: Vec<Bird>) {
    let overlap = |bird: &Bird, j: usize| bird.body.bbox.iou(&birds[j].body.bbox);
    let same = closer
        .into_iter()
        .filter(|bird| overlap(bird, i) > SAME[BIRD])
        // Skip it if it matches one of the neighboring birds better, or that bird would be reported twice.
        .filter(|bird| (0..birds.len()).all(|j| overlap(bird, j) <= overlap(bird, i)))
        .max_by(|a, b| overlap(a, i).total_cmp(&overlap(b, i)));
    if let Some(mut bird) = same {
        let known = &birds[i];
        bird.body.confidence = bird.body.confidence.max(known.body.confidence);
        bird.body.pose = known.body.pose;
        if bird.head.is_none() && known.head.is_some() {
            (bird.head, bird.eyes, bird.beak) = (known.head, known.eyes.clone(), known.beak);
        }
        birds[i] = bird;
    }
}

/// If the close-ups assigned the same head to two neighboring birds, the bird with the higher confidence keeps it. That
/// is the one that comes first.
fn settle(birds: &mut [Bird]) {
    for i in 1..birds.len() {
        let (before, rest) = birds.split_at_mut(i);
        let bird = &mut rest[0];
        let is_taken = |head: Found| {
            let mut heads = before.iter().filter_map(|other| other.head);
            heads.any(|other| other.bbox.iou(&head.bbox) > SAME[HEAD])
        };
        if bird.head.is_some_and(is_taken) {
            (bird.head, bird.eyes, bird.beak) = (None, Vec::new(), None);
        }
    }
}

/// Assigns each part to the bird it belongs to, and drops parts that belong to none.
fn attach([bodies, heads, eyes, beaks]: Boxes) -> Vec<Bird> {
    let mut birds: Vec<Bird> = bodies
        .into_iter()
        .map(|body| Bird {
            body,
            ..Bird::default()
        })
        .collect();
    for (head, i) in assign(&heads, birds.len(), |head, i| {
        head_fits(head, &birds[i].body)
    }) {
        birds[i].head = Some(head);
    }
    for (eye, i) in assign(&eyes, birds.len() * 2, |eye, i| {
        part_fits(eye, &birds[i / 2])
    }) {
        birds[i / 2].eyes.push(eye);
    }
    for (beak, i) in assign(&beaks, birds.len(), |beak, i| part_fits(beak, &birds[i])) {
        birds[i].beak = Some(beak);
    }
    birds
}

/// How well a head fits a bird. The head should be inside the bird's box, at the end that the bird points to.
fn head_fits(head: &Found, bird: &Found) -> f32 {
    let ((x, y), (bird_x, bird_y)) = (head.bbox.center(), bird.bbox.center());
    // From -1 at the tail end of the bird to 1 at the head end.
    let forward = bird.angle_degrees.map_or(0.0, |angle| {
        let (sin, cos) = angle.to_radians().sin_cos();
        let across = (x - bird_x) / (bird.bbox.width() / 2.0);
        let down = (y - bird_y) / (bird.bbox.height() / 2.0);
        (across * cos + down * sin).clamp(-1.0, 1.0)
    });
    // The direction is sometimes wrong, so it only affects the choice between birds, but never rules one out.
    head.bbox.share_inside(&bird.bbox) * (2.0 + forward) * head.confidence
}

/// How well an eye or beak fits a bird. This uses the head of the bird or, with a lower score, its body if no head was
/// found.
fn part_fits(part: &Found, bird: &Bird) -> f32 {
    let (whole, trust) = bird.head.map_or((bird.body, 0.5), |head| (head, 1.0));
    part.bbox.share_inside(&whole.bbox) * trust * part.confidence
}

/// Assigns parts to places one to one, starting with the best fit. Parts that score 0 everywhere are dropped.
fn assign(
    parts: &[Found],
    places: usize,
    score: impl Fn(&Found, usize) -> f32,
) -> Vec<(Found, usize)> {
    let mut fits: Vec<(f32, usize, usize)> = (0..parts.len())
        .flat_map(|i| (0..places).map(move |place| (i, place)))
        .map(|(i, place)| (score(&parts[i], place), i, place))
        .filter(|fit| fit.0 > 0.0)
        .collect();
    fits.order_by(|a, b| b.0.total_cmp(&a.0));
    let (mut given, mut taken) = (vec![false; parts.len()], vec![false; places]);
    let mut pairs = Vec::new();
    for (_, i, place) in fits {
        if !given[i] && !taken[place] {
            (given[i], taken[place]) = (true, true);
            pairs.push((parts[i], place));
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_bird_of_a_photo_gets_a_file_of_its_own() {
        let numbered = |numbers: &[Option<usize>]| {
            let birds = numbers.iter().map(|&number| Bird {
                number,
                ..Bird::default()
            });
            super::numbers(&Vec::from_iter(birds))
        };
        assert_eq!(numbered(&[None]), [""]);
        assert_eq!(numbered(&[Some(3), Some(12)]), ["-03", "-12"]);
        assert_eq!(numbered(&[Some(3)]), ["-03"], "the other was left out");
        assert_eq!(numbered(&[None, None]), ["-01", "-02"]);
        assert_eq!(numbered(&[Some(1), Some(1)]), ["-01", "-02"]);
        let birds = [1, 2].map(|number| Bird {
            number: Some(number),
            eyes: vec![Found::default(); number],
            ..Bird::default()
        });
        let crops = crops(&birds, |class| matches!(class, Class::Bird | Class::Eye));
        let names = crops.iter().map(|crop| (crop.bird, crop.suffix.as_str()));
        let expected = [
            (0, "_crop-bird-01"),
            (0, "_crop-eye-01"),
            (1, "_crop-bird-02"),
            (1, "_crop-eye-02a"),
            (1, "_crop-eye-02b"),
        ];
        assert_eq!(Vec::from_iter(names), expected);
    }
    use crate::ask::now;
    use image::{imageops::blur, Rgb, RgbImage};

    const PHOTO: PixelRect = PixelRect {
        x: 0,
        y: 0,
        width: 3000,
        height: 2000,
    };

    fn found(x1: f32, y1: f32, x2: f32, y2: f32, confidence: f32) -> Found {
        Found {
            bbox: BBox::new(x1, y1, x2, y2),
            confidence,
            ..Found::default()
        }
    }

    fn facing(angle: f32, found: Found) -> Found {
        Found {
            angle_degrees: Some(angle),
            ..found
        }
    }

    /// The metadata of a model with two poses and two habitats.
    fn metadata(key: &str) -> Option<String> {
        let value = match key {
            "beaker.input_size" => "640",
            "beaker.classes" => "bird,head,eye,beak",
            "beaker.thresholds" => "0.4,0.4,0.4,0.4",
            "beaker.angle_space" => "squashed",
            "beaker.pose" => "flying,in_water",
            "beaker.habitat" => "forest,shore",
            "beaker.pose_threshold" | "beaker.habitat_threshold" => "0.6",
            _ => return None,
        };
        Some(value.to_string())
    }

    /// The same with another value.
    fn network_with(key: &str, value: &str) -> Result<Network> {
        let changed = |k: &str| (k == key).then(|| value.to_string());
        Network::new(None, |k| changed(k).or_else(|| metadata(k)))
    }

    fn network() -> Network {
        Network::new(None, metadata).unwrap()
    }

    /// The output of the network for one query: box, probability of each class, direction.
    type Query = ([f32; 4], [f32; 4], [f32; 2]);

    fn outputs(queries: &[Query]) -> Vec<ArrayD<f32>> {
        let logit = |p: f32| (p / (1.0 - p)).ln();
        let table = |width: usize, values: Vec<f32>| {
            ArrayD::from_shape_vec(vec![1, queries.len(), width], values).unwrap()
        };
        vec![
            table(4, queries.iter().flat_map(|q| q.0).collect()),
            table(4, queries.iter().flat_map(|q| q.1.map(logit)).collect()),
            table(2, queries.iter().flat_map(|q| q.2).collect()),
            table(2, vec![0.5; 2 * queries.len()]),
            ArrayD::from_shape_vec(vec![1, 2], vec![0.5; 2]).unwrap(),
        ]
    }

    #[test]
    fn angles_are_those_of_the_photo_not_of_the_square() {
        for (width, height) in [(3000, 2000), (2000, 3000), (4000, 1000), (800, 800)] {
            for truth in [10.0f32, 45.0, 100.0, 170.0, 200.0, 350.0] {
                // A step in this direction in the photo, in the coordinates of the square input of the network.
                let (sin, cos) = truth.to_radians().sin_cos();
                let squashed = [cos / width as f32, sin / height as f32];
                let query = ([0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.9, 0.0], squashed);
                let region = PixelRect {
                    x: 70,
                    y: 30,
                    width,
                    height,
                };
                let [birds, heads, eyes, _] =
                    network().read(&outputs(&[query]), region, None).unwrap();
                let head = heads[0].angle_degrees.unwrap();
                assert!((head - truth).abs() < 0.01, "{head} is not {truth}");
                // The network returns the direction from head to tail.
                let bird = birds[0].angle_degrees.unwrap();
                assert!(
                    (bird - (truth + 180.0) % 360.0).abs() < 0.01,
                    "{bird} from {truth}"
                );
                assert_eq!(eyes[0].angle_degrees, None);
            }
        }
    }

    #[test]
    fn a_model_can_measure_angles_in_the_photo() {
        let network = network_with("beaker.angle_space", "photo").unwrap();
        let query = ([0.5, 0.5, 0.2, 0.2], [0.0, 0.9, 0.0, 0.0], [0.7, 0.7]);
        let boxes = network.read(&outputs(&[query]), PHOTO, None).unwrap();
        assert!((boxes[HEAD][0].angle_degrees.unwrap() - 45.0).abs() < 0.01);
    }

    #[test]
    fn a_model_describes_itself() {
        let describe = |key: &str| match key {
            "beaker.classes" => Some("background, bird,beak".into()),
            "beaker.thresholds" => Some("0.5, 0.42,0.3".into()),
            _ => metadata(key),
        };
        let network = Network::new(None, describe).unwrap();
        assert_eq!(network.input, (640, 640));
        assert_eq!(network.classes, [None, Some((BIRD, 0.42)), Some((3, 0.3))]);
        // The actual input shape of the model takes precedence over the metadata.
        assert_eq!(
            Network::new(Some((384, 512)), describe).unwrap().input,
            (384, 512)
        );
    }

    #[test]
    fn birds_get_the_pose_of_their_query() {
        let sure = |x, p| ([x, 0.5, 0.1, 0.1], [p, 0.9, 0.0, 0.0], [1.0, 0.0]);
        let mut outputs = outputs(&[sure(0.2, 0.7), sure(0.5, 0.9), sure(0.8, 0.8)]);
        let poses = vec![0.1, 0.9, 0.5, 0.5, 0.8, 0.2];
        outputs[3] = ArrayD::from_shape_vec(vec![1, 3, 2], poses).unwrap();
        outputs[4] = ArrayD::from_shape_vec(vec![1, 2], vec![0.3, 0.7]).unwrap();
        let network = network();
        let [birds, heads, ..] = network.read(&outputs, PHOTO, None).unwrap();
        let poses = Vec::from_iter(birds.iter().map(|bird| bird.pose.map(|pose| pose.name)));
        assert_eq!(poses, [None, Some(Pose::Flying), Some(Pose::InWater)]);
        assert!(heads.len() == 3 && heads.iter().all(|head| head.pose.is_none()));
        assert_eq!(network.habitat(&outputs).unwrap().name, Habitat::Shore);

        for (output, shape) in [(3, vec![1, 3, 6]), (4, vec![1, 10])] {
            let mut wrong = outputs.clone();
            wrong[output] = ArrayD::zeros(shape);
            assert!(network.read(&wrong, PHOTO, None).is_err());
        }
    }

    #[test]
    fn a_summary_counts_the_poses() {
        let posed = |poses: &[Option<Pose>]| {
            let bird = |&pose: &Option<Pose>| {
                let mut bird = bird(0.0, 0.0, 100.0, 0.9);
                bird.body.pose = pose.map(|name| Label {
                    name,
                    confidence: 0.9,
                });
                bird
            };
            line(&Vec::from_iter(poses.iter().map(bird)))
        };
        let (flying, water) = (Some(Pose::Flying), Some(Pose::InWater));
        assert_eq!(posed(&[None]), "1 bird");
        assert_eq!(posed(&[flying]), "1 bird flying");
        assert_eq!(posed(&[water, water]), "2 birds in water");
        assert_eq!(posed(&[water, None]), "2 birds, 1 in water");
        let mixed = [water, flying, None, flying];
        assert_eq!(posed(&mixed), "4 birds, 2 flying, 1 in water");
    }

    #[test]
    fn a_model_with_broken_metadata_is_refused() {
        for (key, value) in [
            ("beaker.thresholds", "0.4,0.4"),
            ("beaker.thresholds", "0.4,0.4,high,0.4"),
            ("beaker.thresholds", "0.4,0.4,nan,0.4"),
            ("beaker.input_size", "large"),
            ("beaker.angle_space", "round"),
            ("beaker.classes", "dog,cat,cow,hen"),
            ("beaker.pose", "dancing"),
        ] {
            assert!(network_with(key, value).is_err(), "{key} = {value}");
        }
        for missing in ["beaker.classes", "beaker.thresholds", "beaker.pose"] {
            let network = Network::new(None, |key| metadata(key).filter(|_| key != missing));
            assert!(network.is_err(), "no {missing}");
        }
    }

    #[test]
    fn every_query_counts_and_may_be_several_things() {
        let query = |i: usize| {
            let cx = 0.02 + 0.03 * i as f32;
            ([cx, 0.5, 0.02, 0.1], [0.9, 0.9, 0.2, 0.0], [1.0, 0.0])
        };
        let queries: Vec<Query> = (0..30).map(query).collect();
        let [birds, heads, eyes, beaks] = network().read(&outputs(&queries), PHOTO, None).unwrap();
        assert_eq!(
            [birds.len(), heads.len(), eyes.len(), beaks.len()],
            [30, 30, 0, 0]
        );
    }

    #[test]
    fn the_callers_threshold_is_for_birds_only() {
        let query = ([0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1], [1.0, 0.0]);
        let boxes = network()
            .read(&outputs(&[query]), PHOTO, Some(0.05))
            .unwrap();
        assert_eq!(boxes.map(|b| b.len()), [1, 0, 0, 0]);
    }

    #[test]
    fn boxes_are_clipped_and_nonsense_is_dropped() {
        let sure = [0.9, 0.0, 0.0, 0.0];
        let east = [1.0, 0.0];
        let queries = [
            ([0.0, 0.5, 0.5, 0.5], sure, [f32::NAN, 0.0]),
            ([f32::NAN, 0.5, 0.5, 0.5], sure, east),
            ([0.5, 0.5, f32::INFINITY, f32::NAN], sure, east),
            ([0.5, 0.5, 0.0, 0.5], sure, east),
            ([0.5, 0.5, -0.5, 0.5], sure, east),
            ([1.5, 0.5, 0.5, 0.5], sure, east),
            ([0.5, 0.5, 0.5, 0.5], [f32::NAN; 4], east),
        ];
        let region = PixelRect {
            x: 1000,
            y: 500,
            width: 400,
            height: 200,
        };
        let [birds, heads, ..] = network().read(&outputs(&queries), region, None).unwrap();
        assert_eq!(birds.len(), 1);
        assert_eq!(birds[0].bbox, BBox::new(1000.0, 550.0, 1100.0, 650.0));
        assert_eq!(birds[0].angle_degrees, None);
        assert!(heads.is_empty());
    }

    #[test]
    fn a_bird_found_twice_is_one_bird() {
        let sure = |p| [p, 0.0, 0.0, 0.0];
        let queries = [
            ([0.50, 0.5, 0.2, 0.2], sure(0.6), [1.0, 0.0]),
            ([0.51, 0.5, 0.2, 0.2], sure(0.9), [1.0, 0.0]),
            ([0.60, 0.5, 0.2, 0.2], sure(0.5), [1.0, 0.0]),
        ];
        let [birds, ..] = network().read(&outputs(&queries), PHOTO, None).unwrap();
        let confidences: Vec<f32> = birds.iter().map(|b| b.confidence).collect();
        assert!((confidences[0] - 0.9).abs() < 1e-5 && (confidences[1] - 0.5).abs() < 1e-5);
        assert_eq!(confidences.len(), 2);
    }

    #[test]
    fn an_eye_is_not_boxed_loosely_as_well() {
        let eye = |p| [0.0, 0.0, p, 0.0];
        let queries = [
            ([0.50, 0.5, 0.04, 0.05], eye(0.5), [1.0, 0.0]),
            ([0.51, 0.5, 0.08, 0.05], eye(0.6), [1.0, 0.0]),
            ([0.60, 0.5, 0.04, 0.05], eye(0.7), [1.0, 0.0]),
        ];
        let [_, _, eyes, _] = network().read(&outputs(&queries), PHOTO, None).unwrap();
        assert_eq!(eyes.len(), 2);
    }

    #[test]
    fn other_outputs_are_an_error() {
        let query = ([0.5, 0.5, 0.2, 0.2], [0.9; 4], [1.0, 0.0]);
        let mut wrong = outputs(&[query]);
        wrong.swap(1, 2);
        assert!(network().read(&wrong, PHOTO, None).is_err());
        assert!(network().read(&wrong[..2], PHOTO, None).is_err());
    }

    #[test]
    fn overlapping_birds_get_their_own_heads() {
        // The head of the front bird is inside both boxes, and has the higher confidence.
        let front = facing(0.0, found(0.0, 0.0, 100.0, 100.0, 0.9));
        let back = facing(0.0, found(20.0, 0.0, 200.0, 100.0, 0.8));
        let shared = found(60.0, 10.0, 90.0, 40.0, 0.9);
        let own = found(160.0, 10.0, 190.0, 40.0, 0.5);
        for bodies in [vec![front, back], vec![back, front]] {
            let birds = attach([bodies, vec![shared, own], vec![], vec![]]);
            for bird in birds {
                assert_eq!(
                    bird.head,
                    Some(if bird.body == front { shared } else { own })
                );
            }
        }
    }

    #[test]
    fn a_head_goes_to_the_bird_that_points_at_it() {
        let right = facing(0.0, found(0.0, 0.0, 100.0, 100.0, 0.5));
        let left = facing(180.0, found(50.0, 0.0, 150.0, 100.0, 0.9));
        let head = found(70.0, 30.0, 95.0, 55.0, 0.9);
        let birds = attach([vec![left, right], vec![head], vec![], vec![]]);
        assert_eq!((birds[0].head, birds[1].head), (None, Some(head)));
        // A lone bird keeps its head, even if its direction is wrong.
        assert_eq!(
            attach([vec![left], vec![head], vec![], vec![]])[0].head,
            Some(head)
        );
    }

    #[test]
    fn eyes_and_beaks_follow_the_head() {
        let near = facing(0.0, found(0.0, 0.0, 100.0, 100.0, 0.9));
        let far = facing(0.0, found(50.0, 0.0, 150.0, 100.0, 0.95));
        let near_head = found(60.0, 0.0, 100.0, 40.0, 0.9);
        let [eye, second, third] =
            [70.0, 80.0, 90.0].map(|x| found(x, 10.0, x + 5.0, 15.0, 1.0 - x / 1000.0));
        let beak = found(92.0, 20.0, 104.0, 30.0, 0.6);
        let stray = found(300.0, 300.0, 310.0, 310.0, 0.9);
        let parts = [
            vec![stray, near_head],
            vec![stray, eye, second, third],
            vec![stray, beak],
        ];
        let [heads, eyes, beaks] = parts.clone();
        // "far" has no head here, and its box also contains all parts.
        let birds = attach([vec![far, near], heads, eyes, beaks]);
        assert_eq!(birds[1].head, Some(near_head));
        assert_eq!(birds[1].eyes, [eye, second]);
        assert_eq!(birds[1].beak, Some(beak));
        // Without any heads, the parts are assigned based on the birds.
        let [_, eyes, beaks] = parts;
        let birds = attach([vec![near], vec![], eyes, beaks]);
        assert_eq!((birds[0].eyes.len(), birds[0].beak), (2, Some(beak)));
    }

    #[test]
    fn the_best_fit_is_given_first() {
        let scores = [[5.0, 9.0, 0.0], [4.0, 8.0, 0.0], [0.0, 0.0, 0.0]];
        let parts = [0.0, 1.0, 2.0].map(|n| found(0.0, 0.0, 1.0, 1.0, n));
        let score = |part: &Found, place: usize| scores[part.confidence as usize][place];
        let pairs = assign(&parts, 3, score);
        assert_eq!(pairs, [(parts[0], 1), (parts[1], 0)]);
        assert_eq!(assign(&parts, 1, score), [(parts[0], 0)]);
    }

    #[test]
    fn tiles_cover_the_photo_at_native_size() {
        for (width, height, count) in [
            (6000, 4000, 6),
            (2048, 1536, 9),
            (1400, 1100, 4),
            (1000, 4000, 3),
            (4000, 400, 3),
            (2600, 2600, 9),
            (1000, 700, 0),
        ] {
            let tiles = tiles((width, height), (640, 640));
            assert_eq!(tiles.len(), count, "{width} x {height}");
            for t in &tiles {
                assert!(t.width >= 640 && t.height >= 640.min(height));
                assert!(t.x + t.width <= width && t.y + t.height <= height);
            }
            let holds = |(x, y): (u32, u32)| {
                tiles.iter().any(|t| {
                    (t.x..t.x + t.width).contains(&x) && (t.y..t.y + t.height).contains(&y)
                })
            };
            let steps = |side: u32| (0..side).step_by(50).chain([side - 1]);
            let mut points = steps(height).flat_map(|y| steps(width).map(move |x| (x, y)));
            assert!(tiles.is_empty() || points.all(holds));
        }
    }

    /// A network that detects objects larger than a twentieth of the region.
    fn eyes_on(world: &[Bird]) -> impl FnMut(PixelRect) -> Result<Boxes> + '_ {
        |region| {
            let edge = BBox::new(
                region.x as f32,
                region.y as f32,
                (region.x + region.width) as f32,
                (region.y + region.height) as f32,
            );
            let see = |found: &Found| {
                let b = found.bbox;
                let bbox = BBox::new(
                    b.x1.max(edge.x1),
                    b.y1.max(edge.y1),
                    b.x2.min(edge.x2),
                    b.y2.min(edge.y2),
                );
                (bbox.width() > edge.width() / 20.0 && bbox.height() > edge.height() / 20.0)
                    .then_some(Found { bbox, ..*found })
            };
            Ok([
                world.iter().filter_map(|b| see(&b.body)).collect(),
                world.iter().filter_map(|b| see(b.head.as_ref()?)).collect(),
                world
                    .iter()
                    .flat_map(|b| b.eyes.iter().filter_map(see))
                    .collect(),
                world.iter().filter_map(|b| see(b.beak.as_ref()?)).collect(),
            ])
        }
    }

    /// A bird of this length. The head has a third of the length, and there is one eye.
    fn bird(x: f32, y: f32, length: f32, confidence: f32) -> Bird {
        let head = length / 3.0;
        Bird {
            body: found(x, y, x + length, y + length * 0.8, confidence),
            head: Some(found(x, y, x + head, y + head, 0.9)),
            eyes: vec![found(
                x + head * 0.4,
                y + head * 0.3,
                x + head * 0.7,
                y + head * 0.6,
                0.8,
            )],
            ..Bird::default()
        }
    }

    fn see(world: &[Bird], options: Options) -> (Vec<Bird>, usize) {
        let (mut looks, mut look) = (0, eyes_on(world));
        let counted = async |region| {
            looks += 1;
            look(region)
        };
        let birds = now(search((3000, 2000), (640, 640), options, counted)).unwrap();
        (birds, looks)
    }

    #[test]
    fn tiles_find_small_birds_once() {
        // One small bird, one in the overlap of four tiles, and one that does not fit into any tile.
        let world = [
            bird(200.0, 200.0, 130.0, 0.5),
            bird(960.0, 900.0, 130.0, 0.6),
            bird(900.0, 300.0, 1500.0, 0.7),
        ];
        let bodies = |birds: &[Bird]| birds.iter().map(|b| b.body).collect::<Vec<_>>();
        let (without, looks) = see(&world, Options::default());
        assert_eq!((bodies(&without), looks), (vec![world[2].body], 1));
        let (with, looks) = see(
            &world,
            Options {
                tiles: true,
                ..Options::default()
            },
        );
        assert_eq!(looks, 7);
        assert_eq!(bodies(&with), [world[2].body, world[1].body, world[0].body]);
    }

    #[test]
    fn boxes_cut_by_a_tile_do_not_count() {
        let tile = PixelRect {
            x: 0,
            y: 0,
            width: 1200,
            height: 2000,
        };
        let look = |region, birds: &[Found]| (region, [birds.to_vec(), vec![], vec![], vec![]]);
        let cut = found(900.0, 100.0, 1200.0, 300.0, 0.9);
        let at_the_photos_edge = found(0.0, 100.0, 200.0, 300.0, 0.6);
        let whole = found(900.0, 100.0, 1400.0, 300.0, 0.7);
        let looks = vec![
            look(tile, &[cut, at_the_photos_edge]),
            look(PHOTO, &[whole]),
        ];
        assert_eq!(join(looks, (3000, 2000))[BIRD], [whole, at_the_photos_edge]);
    }

    #[test]
    fn an_eye_seen_twice_is_one_eye() {
        let coarse = found(100.0, 100.0, 130.0, 130.0, 0.5);
        let fine = found(108.0, 106.0, 122.0, 120.0, 0.8);
        let other = found(150.0, 100.0, 165.0, 115.0, 0.7);
        let look = |eyes: Vec<Found>| (PHOTO, [vec![], vec![], eyes, vec![]]);
        let looks = vec![look(vec![coarse]), look(vec![fine, other])];
        assert_eq!(join(looks, (3000, 2000))[2], [fine, other]);
    }

    #[test]
    fn neighbors_that_overlap_stay_two_birds() {
        let birds = [
            found(100.0, 100.0, 500.0, 500.0, 0.9),
            found(240.0, 100.0, 640.0, 500.0, 0.8),
        ];
        let again = found(230.0, 100.0, 640.0, 500.0, 0.7);
        let look = |birds: &[Found]| (PHOTO, [birds.to_vec(), vec![], vec![], vec![]]);
        let looks = vec![look(&birds), look(&[again])];
        assert_eq!(join(looks, (3000, 2000))[BIRD], birds);
    }

    #[test]
    fn close_ups_add_parts_of_small_birds() {
        // The eye of the small bird is too small to be found in the full photo. The big bird fills the photo.
        let world = [
            bird(100.0, 100.0, 400.0, 0.5),
            bird(700.0, 0.0, 2300.0, 0.9),
        ];
        let (plain, _) = see(&world, Options::default());
        assert_eq!(plain[1].eyes.len(), 0);
        let (birds, looks) = see(
            &world,
            Options {
                close_ups: 2,
                ..Options::default()
            },
        );
        assert_eq!(looks, 2, "the big bird needs no close-up");
        assert_eq!(birds, [world[1].clone(), world[0].clone()]);
        let (birds, looks) = see(
            &world,
            Options {
                close_ups: 1,
                ..Options::default()
            },
        );
        assert_eq!(
            (birds, looks),
            (plain, 1),
            "only the largest bird may have one"
        );
    }

    #[test]
    fn a_close_up_without_a_head_takes_none_away() {
        let known = bird(100.0, 100.0, 400.0, 0.5);
        let closer = Bird {
            head: None,
            eyes: Vec::new(),
            beak: None,
            ..bird(110.0, 100.0, 400.0, 0.9)
        };
        let mut birds = [known.clone()];
        refine(&mut birds, 0, vec![closer.clone()]);
        assert_eq!(birds[0].body, closer.body);
        assert_eq!((birds[0].head, &birds[0].eyes), (known.head, &known.eyes));
    }

    #[test]
    fn a_close_up_does_not_change_the_pose() {
        let posed = |name, confidence| {
            let mut bird = bird(100.0, 100.0, 400.0, confidence);
            bird.body.pose = Some(Label { name, confidence });
            bird
        };
        let known = posed(Pose::InWater, 0.6);
        let mut birds = [known.clone()];
        refine(&mut birds, 0, vec![posed(Pose::OnGround, 0.9)]);
        assert_eq!(birds[0].body.confidence, 0.9);
        assert_eq!(birds[0].body.pose, known.body.pose);
    }

    #[test]
    fn close_ups_do_not_give_one_head_to_two_birds() {
        let sure = found(1000.0, 1000.0, 1200.0, 1160.0, 0.9);
        let unsure = found(1100.0, 1000.0, 1300.0, 1160.0, 0.6);
        let head = found(1110.0, 1000.0, 1180.0, 1070.0, 0.9);
        let eye = found(1130.0, 1010.0, 1150.0, 1030.0, 0.9);
        // Heads are only detected in close-ups, and each close-up shows one bird.
        let look = async |region: PixelRect| {
            let bird = match region.x + region.width / 2 {
                _ if region.width == 3000 => {
                    return Ok([vec![unsure, sure], vec![], vec![], vec![]])
                }
                ..1150 => sure,
                _ => unsure,
            };
            Ok([vec![bird], vec![head], vec![eye], vec![]])
        };
        let options = Options {
            close_ups: 2,
            ..Options::default()
        };
        let birds = now(search((3000, 2000), (640, 640), options, look)).unwrap();
        assert_eq!((birds[0].body, birds[1].body), (sure, unsure));
        assert_eq!((birds[0].head, birds[1].head), (Some(head), None));
        assert_eq!((birds[0].eyes.len(), birds[1].eyes.len()), (1, 0));
    }

    #[test]
    fn a_close_up_of_a_neighbor_changes_nothing() {
        let [first, second] = [0.0, 40.0].map(|x| bird(x, 0.0, 200.0, 0.5));
        let mut birds = vec![first.clone(), second.clone()];
        let nearly_second = bird(35.0, 0.0, 200.0, 0.9);
        refine(&mut birds, 0, vec![nearly_second.clone()]);
        assert_eq!(birds, [first, second]);
        refine(&mut birds, 1, vec![nearly_second.clone()]);
        assert_eq!(birds[1], nearly_second);
    }

    #[test]
    fn a_close_up_of_half_a_bird_or_of_another_one_changes_nothing() {
        let known = bird(100.0, 100.0, 400.0, 0.5);
        for (x, length) in [(100.0, 250.0), (400.0, 400.0)] {
            let mut birds = [known.clone()];
            refine(&mut birds, 0, vec![bird(x, 100.0, length, 0.9)]);
            assert_eq!(birds[0], known, "{length} from {x}");
        }
    }

    #[test]
    #[ignore = "needs the model"]
    fn the_magpie_in_the_example_is_found() {
        use crate::models::{locate, Choice, Role};
        use crate::{session, watch::Watch};

        let watch = Watch::default();
        let file = locate(Role::Detect, &Choice::from_env(Role::Detect), &watch).unwrap();
        let model = Model::open(&file, session::Options::default(), &watch).unwrap();
        let photo = concat!(env!("CARGO_MANIFEST_DIR"), "/../example.jpg");
        let photo = crate::photo::read(photo.as_ref()).unwrap();
        let options = Options {
            close_ups: 1,
            ..Options::default()
        };
        let found = Detector::new(model).unwrap().find(&photo, options).unwrap();
        let [bird] = &found.birds[..] else {
            panic!("one bird, not {found:?}");
        };
        // It is standing on a lawn.
        assert_eq!(bird.body.pose.unwrap().name, Pose::OnGround);
        assert_eq!(found.habitat.unwrap().name, Habitat::TownOrGarden);
        let truth = BBox::new(361.0, 382.0, 1010.0, 760.0);
        assert!(bird.body.bbox.iou(&truth) > 0.85, "{bird:?}");
        // The bird is walking to the right, with its tail lower than its head.
        assert!((290.0..350.0).contains(&bird.body.angle_degrees.unwrap()));
        assert!(bird.head.unwrap().bbox.contains((860.0, 425.0)));
        assert!(bird.beak.unwrap().bbox.contains((925.0, 425.0)));
        assert_eq!(bird.eyes.len(), 1);
    }

    /// A bird with a checkered pattern and a head of `head` px. `middle` is the blur in the middle of a head of 200 px,
    /// and `rest` is the blur everywhere else.
    fn judged(rest: f32, middle: f32, head: Option<f32>) -> Judged {
        let checkered = RgbImage::from_fn(400, 400, |x, y| {
            Rgb([if (x / 20 + y / 20) % 2 == 0 { 70 } else { 180 }; 3])
        });
        let mut pixels = blur(&checkered, rest);
        let inside = blur(&checkered, middle);
        for (x, y, pixel) in pixels.enumerate_pixels_mut() {
            // Includes the 10 px around the region that the filters also read.
            if (130..270).contains(&x) && (130..270).contains(&y) {
                *pixel = *inside.get_pixel(x, y);
            }
        }
        let photo = Photo {
            path: "a.jpg".into(),
            pixels,
            alpha: None,
            icc_profile: None,
            exif: None,
            taken: None,
            place: None,
            focal_mm: None,
        };
        let bird = Bird {
            body: found(20.0, 20.0, 380.0, 380.0, 0.9),
            head: head.map(|side| {
                let (start, end) = (200.0 - side / 2.0, 200.0 + side / 2.0);
                found(start, start, end, end, 0.9)
            }),
            ..Bird::default()
        };
        judge(&bird, &photo).unwrap()
    }

    #[test]
    fn a_sharp_background_does_not_make_a_blurred_head_sharp() {
        let head = judged(0.3, 5.0, Some(200.0));
        assert_eq!(head.verdict, Verdict::Blurred, "{head:?}");
        assert_eq!(head.sharpness.pixels, 120);
        let sharp = judged(5.0, 0.3, Some(200.0));
        assert!(sharp.sharpness.blur < 43.0, "{sharp:?}");
    }

    #[test]
    fn a_large_head_may_have_wider_edges() {
        let heads = [150.0, 200.0, 360.0].map(|side| judged(1.1, 1.1, Some(side)));
        let [small, usual, large] = heads.map(|head| head.sharpness);
        for other in [small, large] {
            let ratio = other.edge() / usual.edge();
            assert!((ratio - 1.0).abs() < 0.05, "{usual:?} {other:?}");
        }
        assert!((small.blur - usual.blur).abs() < 3.0);
        assert!(large.blur < small.blur - 3.0);
        let times = large.detail.unwrap() / usual.detail.unwrap();
        assert!((times - 1.8f32.sqrt()).abs() < 0.05, "{usual:?} {large:?}");
    }

    #[test]
    fn records_of_older_versions_get_todays_words() {
        let head = |detail: f32| {
            let numbers = r#""blur":48.3,"resolved":60,"pixels":90"#;
            let old = format!(r#"{{"part":"head","verdict":"soft",{numbers},"detail":{detail}}}"#);
            serde_json::from_str::<Judged>(&old).unwrap()
        };
        let words = [2.0, 8.8, 25.0].map(|detail| head(detail).to_string());
        let expected = [
            "head blurred (blur 48, detail 2.0)",
            "head (blur 48, detail 8.8)",
            "head sharp (blur 48, detail 25.0)",
        ];
        assert_eq!(words, expected);
        let uncertain = serde_json::to_value(head(8.8)).unwrap();
        assert_eq!(uncertain["verdict"], "uncertain");
    }

    #[test]
    fn a_bird_without_a_head_is_measured_but_not_judged() {
        let bird = judged(0.3, 0.3, None);
        assert_eq!((bird.part, bird.verdict), (Class::Bird, Verdict::NoHead));
        assert!(bird.sharpness.blur < 40.0, "{bird:?}");
        assert!(bird.sharpness.detail.is_none());
        let [bird, head] = [bird, judged(0.3, 0.3, Some(400.0))].map(|one| one.to_string());
        assert!(bird.starts_with("no head to judge (blur ") && !bird.contains("detail"));
        assert!(head.starts_with("head sharp (blur ") && head.contains(", detail "));
    }

    /// A confidence, and unless the bird was not measured, the length of its head, if it shows one, and the
    /// width of its edges.
    type About = (f32, Option<(Option<f32>, f32)>);

    fn line_about(birds: &[About]) -> String {
        let judged = |(side, edge): (Option<f32>, f32)| {
            let measured = Sharpness {
                blur: 40.0,
                resolved: 90.0 / edge,
                pixels: 90,
                detail: None,
            };
            let head = side.map(|side| measured.in_head(side));
            let part = side.map_or(Class::Bird, |_| Class::Head);
            Judged::new(part, head.unwrap_or(measured))
        };
        let bird = |&(confidence, about): &About| Bird {
            body: found(0.0, 0.0, 900.0, 900.0, confidence),
            head: about.and_then(|(side, _)| Some(found(0.0, 0.0, side?, side?, 0.9))),
            sharpness: about.map(judged),
            ..Bird::default()
        };
        line(&Vec::from_iter(birds.iter().map(bird)))
    }

    #[test]
    fn doubtful_birds_are_counted() {
        assert_eq!(line_about(&[]), "no birds");
        assert_eq!(line_about(&[(0.9, None)]), "1 bird");
        assert_eq!(line_about(&[(0.6, None)]), "1 bird (doubtful)");
        let two = |confidence| line_about(&[(0.9, None), (confidence, None)]);
        assert_eq!([two(0.7), two(0.6)], ["2 birds", "2 birds (1 doubtful)"]);
    }

    #[test]
    fn the_line_describes_the_head_that_shows_the_most() {
        let [small, large] = [(150.0, 1.0), (400.0, 2.0)]
            .map(|(side, edge): (f32, f32)| (0.9, Some((Some(side), edge))));
        let headless = (0.9, Some((None, 0.7)));
        let line = line_about(&[small, headless, large]);
        assert!(line.starts_with("3 birds, best head (blur "), "{line}");
        assert!(line.ends_with(", detail 10.0)"), "{line}");
        let line = line_about(&[headless, (0.9, Some((Some(150.0), 0.6)))]);
        assert!(line.starts_with("2 birds, best head sharp"), "{line}");
        let line = line_about(&[headless]);
        assert_eq!(line, "1 bird, no head to judge (blur 40)");
    }
}
