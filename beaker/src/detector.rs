//! Boxes round birds and their heads, eyes and beaks.

use std::{array, mem};

use anyhow::{bail, ensure, Context, Result};
use image::RgbImage;
use ndarray::ArrayD;
use serde::Serialize;

use crate::geometry::{BBox, PixelRect};
use crate::session::{image_input, Model};

// What the first released model is, which says nothing about itself.
const CLASSES: &str = "bird,head,eye,beak";
const THRESHOLDS: &str = "0.4,0.4,0.4,0.4";
const SIDE: usize = 576;

// ImageNet's, which every RF-DETR was trained with.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SD: [f32; 3] = [0.229, 0.224, 0.225];

/// Two boxes of a class from one look at the photo are the same thing above this overlap. Birds may
/// hide each other, but eyes and beaks keep apart: where their boxes meet, one is a loose guess.
const SAME_IN_ONE_LOOK: [f32; 4] = [0.7, 0.7, 0.1, 0.1];
/// The same for boxes from two looks, which agree less well.
const SAME_IN_TWO_LOOKS: [f32; 4] = [0.5, 0.5, 0.1, 0.1];
/// A box cut by the edge of a tile is dropped when more than this share of it is in a whole box.
const CUT_AND_COVERED: f32 = 0.5;

/// Tiles along the longer side of the photo.
const MOST_TILES: u32 = 3;
/// The share of a tile that the next one repeats.
const TILE_OVERLAP: f32 = 0.2;

/// Space round the bird on each side of a close-up, in lengths of the bird.
const CLOSE_UP_MARGIN: f32 = 0.25;
/// A close-up that enlarges the bird by less than this is not worth its time.
const CLOSE_UP_GAIN: f32 = 1.3;
/// The bird in a close-up is the same bird above this overlap.
const CLOSE_UP_AGREEMENT: f32 = 0.5;

/// What a box is round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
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

/// One box of any class.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Found {
    pub bbox: BBox,
    pub confidence: f32,
    /// Which way it points in the upright photo: 0 is right, 90 is down, 180 is left, 270 is up.
    /// Only birds (tail to head) and heads (back of the head to beak) have one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle_degrees: Option<f32>,
}

/// A bird and the parts that belong to it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Bird {
    #[serde(flatten)]
    pub body: Found,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head: Option<Found>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub eyes: Vec<Found>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beak: Option<Found>,
}

impl Bird {
    /// This bird's boxes of one class.
    pub fn parts(&self, class: Class) -> Vec<Found> {
        match class {
            Class::Bird => vec![self.body],
            Class::Head => self.head.into_iter().collect(),
            Class::Eye => self.eyes.clone(),
            Class::Beak => self.beak.into_iter().collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// Least confidence for a bird; `None` uses the threshold stored in the model.
    pub confidence: Option<f32>,
    /// Also look at overlapping tiles of the photo, to find birds too small for the whole-photo pass.
    pub tiles: bool,
    /// Look again at each of the (at most this many) largest birds, cropped from the full-size
    /// photo, to place its parts better.
    pub close_ups: usize,
}

pub struct Detector {
    pub model: Model,
    network: Network,
}

impl Detector {
    pub fn new(model: Model) -> Result<Self> {
        ensure!(
            model.output_ranks() == [3, 3, 3],
            "{} is no detector that beaker can use",
            model.run.name
        );
        let network = Network::new(model.input_size(), |key| model.metadata(key))?;
        Ok(Self { model, network })
    }

    /// The birds in a photo, most confident first.
    pub fn find(&mut self, pixels: &RgbImage, options: Options) -> Result<Vec<Bird>> {
        let Self { model, network } = self;
        let look = |region: PixelRect| {
            let input = image_input(pixels, Some(region), network.input, MEAN, SD)?;
            network.read(&model.infer(input, None)?, region, options.confidence)
        };
        search(pixels.dimensions(), network.input, options, look)
    }
}

/// Boxes by class, each class sorted by confidence.
type Boxes = [Vec<Found>; 4];
const BIRD: usize = 0;
const HEAD: usize = 1;

/// How to talk to a model.
#[derive(Debug, PartialEq)]
struct Network {
    /// Height and width.
    input: (usize, usize),
    /// Index in `Boxes` and least confidence for each class of the model; `None` for classes that
    /// beaker does not use.
    classes: Vec<Option<(usize, f32)>>,
    /// Angles are measured in the square the network sees, not in the photo.
    squashed_angles: bool,
}

impl Network {
    fn new(
        input: Option<(usize, usize)>,
        metadata: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let value = |key: &str, default: &str| metadata(key).unwrap_or_else(|| default.to_string());
        let side = value("beaker.input_size", &SIDE.to_string());
        let side: usize = side
            .trim()
            .parse()
            .with_context(|| format!("the model's input size is \"{side}\""))?;
        let names = value("beaker.classes", CLASSES);
        let thresholds = value("beaker.thresholds", THRESHOLDS);
        let thresholds: Vec<f32> = thresholds
            .split(',')
            .map(|text| text.trim().parse())
            .collect::<Result<_, _>>()
            .with_context(|| format!("the model's thresholds are \"{thresholds}\""))?;
        let names: Vec<&str> = names.split(',').map(str::trim).collect();
        ensure!(
            names.len() == thresholds.len()
                && names.contains(&"bird")
                && thresholds.iter().all(|t| (0.0..=1.0).contains(t)),
            "the model has classes {names:?} and thresholds {thresholds:?}"
        );
        let known: Vec<&str> = CLASSES.split(',').collect();
        let index = |name| known.iter().position(|k| k == name);
        let squashed_angles = match value("beaker.angle_space", "squashed").as_str() {
            "squashed" => true,
            "photo" => false,
            other => bail!("the model measures angles in \"{other}\""),
        };
        Ok(Self {
            input: input.unwrap_or((side, side)),
            classes: names
                .iter()
                .zip(thresholds)
                .map(|(name, threshold)| Some((index(name)?, threshold)))
                .collect(),
            squashed_angles,
        })
    }

    /// The boxes from one look at `region`, in pixels of the photo.
    fn read(
        &self,
        outputs: &[ArrayD<f32>],
        region: PixelRect,
        bird_threshold: Option<f32>,
    ) -> Result<Boxes> {
        let [boxes, logits, directions] = outputs else {
            bail!(
                "a detector has 3 outputs, but this model has {}",
                outputs.len()
            );
        };
        let queries = boxes.shape().get(1).copied().unwrap_or(0);
        ensure!(
            boxes.shape() == [1, queries, 4]
                && directions.shape() == [1, queries, 2]
                && matches!(logits.shape(), [1, q, c] if *q == queries && *c >= self.classes.len()),
            "unexpected output shapes {:?}, {:?} and {:?}",
            boxes.shape(),
            logits.shape(),
            directions.shape()
        );
        let (width, height) = (region.width as f32, region.height as f32);
        let mut found = Boxes::default();
        for query in 0..queries {
            let [cx, cy, w, h] = array::from_fn(|i| boxes[[0, query, i]]);
            let [left, right] = [cx - w / 2.0, cx + w / 2.0].map(|x| x.clamp(0.0, 1.0) * width);
            let [top, bottom] = [cy - h / 2.0, cy + h / 2.0].map(|y| y.clamp(0.0, 1.0) * height);
            let (x, y) = (region.x as f32, region.y as f32);
            let bbox = BBox::new(left + x, top + y, right + x, bottom + y);
            // Also false for boxes that are not numbers.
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
                            // The models were taught the way from the crown to the tail.
                            BIRD => degrees((-direction.0, -direction.1)),
                            HEAD => degrees(direction),
                            _ => None,
                        },
                    });
                }
            }
        }
        Ok(array::from_fn(|class| {
            let same = |a: &Found, b: &Found| a.bbox.iou(&b.bbox) > SAME_IN_ONE_LOOK[class];
            distinct(mem::take(&mut found[class]), |f| f.confidence, same)
        }))
    }
}

/// The angle of a vector, from 0 up to 360, or `None` if it has no direction.
fn degrees((x, y): (f32, f32)) -> Option<f32> {
    let some = x.is_finite() && y.is_finite() && (x, y) != (0.0, 0.0);
    // Rounding can turn a tiny negative angle into 360 itself.
    some.then(|| y.atan2(x).to_degrees().rem_euclid(360.0) % 360.0)
}

/// The most confident of each group of boxes that are the `same`, best first.
fn distinct<T>(
    mut boxes: Vec<T>,
    confidence: impl Fn(&T) -> f32,
    same: impl Fn(&T, &T) -> bool,
) -> Vec<T> {
    boxes.sort_by(|a, b| confidence(b).total_cmp(&confidence(a)));
    let mut kept: Vec<T> = Vec::new();
    for found in boxes {
        if !kept.iter().any(|better| same(better, &found)) {
            kept.push(found);
        }
    }
    kept
}

/// Look at the photo, its tiles and its largest birds, as the options say.
fn search(
    (width, height): (u32, u32),
    input: (usize, usize),
    options: Options,
    mut look: impl FnMut(PixelRect) -> Result<Boxes>,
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
        looks.push((region, look(region)?));
    }
    let mut birds = attach(join(looks, (width, height)));

    let size = |i: &usize| birds[*i].body.bbox.area();
    let mut largest: Vec<usize> = (0..birds.len()).collect();
    largest.sort_by(|a, b| size(b).total_cmp(&size(a)));
    for i in largest.into_iter().take(options.close_ups) {
        if let Some(region) = close_up(birds[i].body.bbox, &regions, (width, height)) {
            let closer = attach(look(region)?);
            refine(&mut birds, i, closer);
        }
    }
    birds.sort_by(|a, b| b.body.confidence.total_cmp(&a.body.confidence));
    settle(&mut birds);
    Ok(birds)
}

/// Overlapping squares that cover the photo. The network never sees them enlarged, so a small photo
/// has fewer or none.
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
        // How many tiles reach over this side of the photo; a pixel less overlap does not matter.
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

/// One box per thing, from looks at overlapping parts of the photo.
fn join(looks: Vec<(PixelRect, Boxes)>, photo: (u32, u32)) -> Boxes {
    array::from_fn(|class| {
        // Boxes with the number of their look.
        type Seen = (usize, Found);
        let numbered = looks.iter().enumerate();
        let (mut cut, whole): (Vec<Seen>, Vec<Seen>) = numbered
            .flat_map(|(look, (_, boxes))| boxes[class].iter().map(move |found| (look, *found)))
            .partition(|(look, found)| is_cut(&found.bbox, looks[*look].0, photo));
        let confidence = |seen: &Seen| seen.1.confidence;
        // Boxes from one look were told apart when it was read.
        let same =
            |a: &Seen, b: &Seen| a.0 != b.0 && a.1.bbox.iou(&b.1.bbox) > SAME_IN_TWO_LOOKS[class];
        let covers = |a: &Seen, b: &Seen| b.1.bbox.share_inside(&a.1.bbox) > CUT_AND_COVERED;
        let mut kept = distinct(whole, confidence, same);
        cut.retain(|part| !kept.iter().any(|whole| covers(whole, part)));
        // Two tiles can each show another piece of one bird
        let pieces = |a: &Seen, b: &Seen| a.0 != b.0 && (covers(a, b) || covers(b, a));
        kept.extend(distinct(cut, confidence, |a, b| same(a, b) || pieces(a, b)));
        kept.into_iter().map(|(_, found)| found).collect()
    })
}

/// Whether the box touches an edge of the region that lies inside the photo.
fn is_cut(bbox: &BBox, region: PixelRect, (width, height): (u32, u32)) -> bool {
    let (right, bottom) = (region.x + region.width, region.y + region.height);
    let (dx, dy) = (region.width as f32 * 0.01, region.height as f32 * 0.01);
    (region.x > 0 && bbox.x1 < region.x as f32 + dx)
        || (region.y > 0 && bbox.y1 < region.y as f32 + dy)
        || (right < width && bbox.x2 > right as f32 - dx)
        || (bottom < height && bbox.y2 > bottom as f32 - dy)
}

/// A square round the bird, unless the closest look so far showed it almost as large.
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

/// Replace a bird by the same bird in a close-up, if it is there.
fn refine(birds: &mut [Bird], i: usize, closer: Vec<Bird>) {
    let overlap = |bird: &Bird, j: usize| bird.body.bbox.iou(&birds[j].body.bbox);
    let same = closer
        .into_iter()
        .filter(|bird| overlap(bird, i) > CLOSE_UP_AGREEMENT)
        // Not if it is rather one of its neighbours, or that bird would be reported twice.
        .filter(|bird| (0..birds.len()).all(|j| overlap(bird, j) <= overlap(bird, i)))
        .max_by(|a, b| overlap(a, i).total_cmp(&overlap(b, i)));
    if let Some(mut bird) = same {
        bird.body.confidence = bird.body.confidence.max(birds[i].body.confidence);
        birds[i] = bird;
    }
}

/// Close-ups may give one head to two neighbours. The more certain bird, which comes first, keeps it.
fn settle(birds: &mut [Bird]) {
    for i in 1..birds.len() {
        let (before, rest) = birds.split_at_mut(i);
        let bird = &mut rest[0];
        let is_taken = |head: Found| {
            let mut heads = before.iter().filter_map(|other| other.head);
            heads.any(|other| other.bbox.iou(&head.bbox) > SAME_IN_ONE_LOOK[HEAD])
        };
        if bird.head.is_some_and(is_taken) {
            (bird.head, bird.eyes, bird.beak) = (None, Vec::new(), None);
        }
    }
}

/// Give each part to the bird it belongs to, and drop parts that belong to none.
fn attach([bodies, heads, eyes, beaks]: Boxes) -> Vec<Bird> {
    let mut birds: Vec<Bird> = bodies
        .into_iter()
        .map(|body| Bird {
            body,
            head: None,
            eyes: Vec::new(),
            beak: None,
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

/// How well a head fits a bird: it lies in the bird's box, towards the end the bird points to.
fn head_fits(head: &Found, bird: &Found) -> f32 {
    let inside = head.bbox.share_inside(&bird.bbox);
    if inside < 0.5 {
        return 0.0;
    }
    let ((x, y), (bird_x, bird_y)) = (head.bbox.center(), bird.bbox.center());
    // From -1 at the bird's back end to 1 at its front end.
    let forward = bird.angle_degrees.map_or(0.0, |angle| {
        let (sin, cos) = angle.to_radians().sin_cos();
        let across = (x - bird_x) / (bird.bbox.width() / 2.0);
        let down = (y - bird_y) / (bird.bbox.height() / 2.0);
        (across * cos + down * sin).clamp(-1.0, 1.0)
    });
    // The direction is wrong now and then, so it decides only between birds.
    inside * (2.0 + forward) * head.confidence
}

/// How well an eye or beak fits a bird: by its head, or a bit less well by its body if no head was
/// found.
fn part_fits(part: &Found, bird: &Bird) -> f32 {
    let (whole, trust) = bird.head.map_or((bird.body, 0.5), |head| (head, 1.0));
    let inside = part.bbox.share_inside(&whole.bbox);
    if inside < 0.5 {
        0.0
    } else {
        inside * trust * part.confidence
    }
}

/// Pairs parts with places, at most one of each, so that the scores add up to the most. Parts that
/// score 0 everywhere stay out.
///
/// This is the Hungarian method: parts enter one by one, and each may push earlier ones to their
/// next best place when that is better for all together.
fn assign(
    parts: &[Found],
    places: usize,
    score: impl Fn(&Found, usize) -> f32,
) -> Vec<(Found, usize)> {
    // Every part also has a place of its own, "nowhere", which scores 0.
    let columns = places + parts.len();
    let cost: Vec<Vec<f32>> = parts
        .iter()
        .map(|part| {
            (0..columns)
                .map(|j| if j < places { -score(part, j) } else { 0.0 })
                .collect()
        })
        .collect();
    let mut holder: Vec<Option<usize>> = vec![None; columns];
    let mut row_price = vec![0.0; parts.len()];
    let mut column_price = vec![0.0; columns];
    for start in 0..parts.len() {
        // The cheapest way from the new part to each column, through columns that are taken.
        let mut distance = vec![f32::INFINITY; columns];
        let mut from: Vec<Option<usize>> = vec![None; columns];
        let mut done = vec![false; columns];
        let (mut row, mut via, mut so_far) = (start, None, 0.0);
        let mut path = vec![(start, 0.0)];
        let free = loop {
            for j in (0..columns).filter(|&j| !done[j]) {
                let through = so_far + cost[row][j] - row_price[row] - column_price[j];
                if through < distance[j] {
                    (distance[j], from[j]) = (through, via);
                }
            }
            let next = (0..columns)
                .filter(|&j| !done[j])
                .min_by(|&a, &b| distance[a].total_cmp(&distance[b]))
                .expect("each part has a place of its own");
            (via, so_far) = (Some(next), distance[next]);
            match holder[next] {
                None => break next,
                Some(taken) => {
                    done[next] = true;
                    path.push((taken, so_far));
                    row = taken;
                }
            }
        };
        for (row, distance) in path {
            row_price[row] += so_far - distance;
        }
        for j in (0..columns).filter(|&j| done[j]) {
            column_price[j] -= so_far - distance[j];
        }
        let mut column = free;
        while let Some(previous) = from[column] {
            holder[column] = holder[previous];
            column = previous;
        }
        holder[column] = Some(start);
    }
    let mut pairs: Vec<(usize, usize)> = (0..places)
        .filter_map(|j| Some((holder[j]?, j)))
        .filter(|&(i, j)| cost[i][j] < 0.0)
        .collect();
    pairs.sort_unstable();
    pairs.into_iter().map(|(i, j)| (parts[i], j)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
            angle_degrees: None,
        }
    }

    fn facing(angle: f32, found: Found) -> Found {
        Found {
            angle_degrees: Some(angle),
            ..found
        }
    }

    fn first_model() -> Network {
        Network::new(Some((576, 576)), |_| None).unwrap()
    }

    /// What the network says about one query: box, probability of each class, direction.
    type Query = ([f32; 4], [f32; 5], [f32; 2]);

    fn outputs(queries: &[Query]) -> Vec<ArrayD<f32>> {
        let logit = |p: f32| (p / (1.0 - p)).ln();
        let table = |width: usize, values: Vec<f32>| {
            ArrayD::from_shape_vec(vec![1, queries.len(), width], values).unwrap()
        };
        vec![
            table(4, queries.iter().flat_map(|q| q.0).collect()),
            table(5, queries.iter().flat_map(|q| q.1.map(logit)).collect()),
            table(2, queries.iter().flat_map(|q| q.2).collect()),
        ]
    }

    #[test]
    fn angles_are_those_of_the_photo_not_of_the_square() {
        for (width, height) in [(3000, 2000), (2000, 3000), (4000, 1000), (800, 800)] {
            for truth in [10.0f32, 45.0, 100.0, 170.0, 200.0, 350.0] {
                // A step in this direction in the photo, as the network sees it in its square.
                let (sin, cos) = truth.to_radians().sin_cos();
                let squashed = [cos / width as f32, sin / height as f32];
                let query = ([0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.9, 0.0, 0.0], squashed);
                let region = PixelRect {
                    x: 70,
                    y: 30,
                    width,
                    height,
                };
                let [birds, heads, eyes, _] = first_model()
                    .read(&outputs(&[query]), region, None)
                    .unwrap();
                let head = heads[0].angle_degrees.unwrap();
                assert!((head - truth).abs() < 0.01, "{head} is not {truth}");
                // The network points from head to tail.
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
        let network = Network::new(None, |key| {
            (key == "beaker.angle_space").then(|| "photo".into())
        })
        .unwrap();
        let query = ([0.5, 0.5, 0.2, 0.2], [0.0, 0.9, 0.0, 0.0, 0.0], [0.7, 0.7]);
        let boxes = network.read(&outputs(&[query]), PHOTO, None).unwrap();
        assert!((boxes[HEAD][0].angle_degrees.unwrap() - 45.0).abs() < 0.01);
    }

    #[test]
    fn a_model_without_metadata_is_the_first_one() {
        let network = Network::new(None, |_| None).unwrap();
        assert_eq!(network.input, (576, 576));
        assert_eq!(
            network
                .classes
                .iter()
                .map(|c| c.unwrap().0)
                .collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert!(network.squashed_angles);
    }

    #[test]
    fn a_model_describes_itself() {
        let describe = |key: &str| {
            let value = match key {
                "beaker.classes" => "background, bird,beak",
                "beaker.thresholds" => "0.5, 0.42,0.3",
                "beaker.input_size" => "640",
                _ => return None,
            };
            Some(value.to_string())
        };
        let network = Network::new(None, describe).unwrap();
        assert_eq!(network.input, (640, 640));
        assert_eq!(network.classes, [None, Some((BIRD, 0.42)), Some((3, 0.3))]);
        // The shape of the input is what the model accepts, whatever it says.
        assert_eq!(
            Network::new(Some((384, 512)), describe).unwrap().input,
            (384, 512)
        );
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
        ] {
            let network = Network::new(None, |k| (k == key).then(|| value.to_string()));
            assert!(network.is_err(), "{key} = {value}");
        }
    }

    #[test]
    fn every_query_counts_and_may_be_several_things() {
        let query = |i: usize| {
            let cx = 0.02 + 0.03 * i as f32;
            ([cx, 0.5, 0.02, 0.1], [0.9, 0.9, 0.2, 0.0, 0.0], [1.0, 0.0])
        };
        let queries: Vec<Query> = (0..30).map(query).collect();
        let [birds, heads, eyes, beaks] =
            first_model().read(&outputs(&queries), PHOTO, None).unwrap();
        assert_eq!(
            [birds.len(), heads.len(), eyes.len(), beaks.len()],
            [30, 30, 0, 0]
        );
    }

    #[test]
    fn the_callers_threshold_is_for_birds_only() {
        let query = ([0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1, 0.1], [1.0, 0.0]);
        let boxes = first_model()
            .read(&outputs(&[query]), PHOTO, Some(0.05))
            .unwrap();
        assert_eq!(boxes.map(|b| b.len()), [1, 0, 0, 0]);
    }

    #[test]
    fn boxes_are_clipped_and_nonsense_is_dropped() {
        let sure = [0.9, 0.0, 0.0, 0.0, 0.0];
        let east = [1.0, 0.0];
        let queries = [
            ([0.0, 0.5, 0.5, 0.5], sure, [f32::NAN, 0.0]),
            ([f32::NAN, 0.5, 0.5, 0.5], sure, east),
            ([0.5, 0.5, f32::INFINITY, f32::NAN], sure, east),
            ([0.5, 0.5, 0.0, 0.5], sure, east),
            ([0.5, 0.5, -0.5, 0.5], sure, east),
            ([1.5, 0.5, 0.5, 0.5], sure, east),
            ([0.5, 0.5, 0.5, 0.5], [f32::NAN; 5], east),
        ];
        let region = PixelRect {
            x: 1000,
            y: 500,
            width: 400,
            height: 200,
        };
        let [birds, heads, ..] = first_model()
            .read(&outputs(&queries), region, None)
            .unwrap();
        assert_eq!(birds.len(), 1);
        assert_eq!(birds[0].bbox, BBox::new(1000.0, 550.0, 1100.0, 650.0));
        assert_eq!(birds[0].angle_degrees, None);
        assert!(heads.is_empty());
    }

    #[test]
    fn a_bird_found_twice_is_one_bird() {
        let sure = |p| [p, 0.0, 0.0, 0.0, 0.0];
        let queries = [
            ([0.50, 0.5, 0.2, 0.2], sure(0.6), [1.0, 0.0]),
            ([0.51, 0.5, 0.2, 0.2], sure(0.9), [1.0, 0.0]),
            ([0.60, 0.5, 0.2, 0.2], sure(0.5), [1.0, 0.0]),
        ];
        let [birds, ..] = first_model().read(&outputs(&queries), PHOTO, None).unwrap();
        let confidences: Vec<f32> = birds.iter().map(|b| b.confidence).collect();
        assert!((confidences[0] - 0.9).abs() < 1e-5 && (confidences[1] - 0.5).abs() < 1e-5);
        assert_eq!(confidences.len(), 2);
    }

    #[test]
    fn an_eye_is_not_boxed_loosely_as_well() {
        let eye = |p| [0.0, 0.0, p, 0.0, 0.0];
        let queries = [
            ([0.50, 0.5, 0.04, 0.05], eye(0.5), [1.0, 0.0]),
            ([0.51, 0.5, 0.08, 0.05], eye(0.6), [1.0, 0.0]),
            ([0.60, 0.5, 0.04, 0.05], eye(0.7), [1.0, 0.0]),
        ];
        let [_, _, eyes, _] = first_model().read(&outputs(&queries), PHOTO, None).unwrap();
        assert_eq!(eyes.len(), 2);
    }

    #[test]
    fn other_outputs_are_an_error() {
        let query = ([0.5, 0.5, 0.2, 0.2], [0.9; 5], [1.0, 0.0]);
        let mut wrong = outputs(&[query]);
        wrong.swap(0, 1);
        assert!(first_model().read(&wrong, PHOTO, None).is_err());
        assert!(first_model().read(&wrong[..2], PHOTO, None).is_err());
    }

    #[test]
    fn overlapping_birds_get_their_own_heads() {
        // The front bird's head lies in both boxes, and is the more certain one. Only the back
        // bird can own the other head.
        let front = found(0.0, 0.0, 100.0, 100.0, 0.9);
        let back = found(20.0, 0.0, 200.0, 100.0, 0.8);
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
        let near = found(0.0, 0.0, 100.0, 100.0, 0.9);
        let far = found(50.0, 0.0, 150.0, 100.0, 0.95);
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
        // "far" has no head here, and its box holds every part too.
        let birds = attach([vec![far, near], heads, eyes, beaks]);
        assert_eq!(birds[1].head, Some(near_head));
        assert_eq!(birds[1].eyes, [eye, second]);
        assert_eq!(birds[1].beak, Some(beak));
        // Without any head the parts go by the birds.
        let [_, eyes, beaks] = parts;
        let birds = attach([vec![near], vec![], eyes, beaks]);
        assert_eq!((birds[0].eyes.len(), birds[0].beak), (2, Some(beak)));
    }

    #[test]
    fn assignments_are_the_best_there_are() {
        fn best(scores: &[Vec<f32>], taken: &mut Vec<bool>) -> f32 {
            let Some((first, rest)) = scores.split_first() else {
                return 0.0;
            };
            let mut sum = best(rest, taken);
            for place in 0..taken.len() {
                if !taken[place] && first[place] > 0.0 {
                    taken[place] = true;
                    sum = sum.max(first[place] + best(rest, taken));
                    taken[place] = false;
                }
            }
            sum
        }
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(48271) % 0x7fff_ffff;
            seed % 10
        };
        for _ in 0..500 {
            let (count, places) = (random() as usize % 6, random() as usize % 5);
            // Whole numbers with many zeros and ties.
            let scores: Vec<Vec<f32>> = (0..count)
                .map(|_| {
                    (0..places)
                        .map(|_| random().saturating_sub(4) as f32)
                        .collect()
                })
                .collect();
            let parts: Vec<Found> = (0..count)
                .map(|i| found(0.0, 0.0, 1.0, 1.0, i as f32))
                .collect();
            let score = |part: &Found, place: usize| scores[part.confidence as usize][place];
            let pairs = assign(&parts, places, score);
            let mut used: Vec<usize> = pairs.iter().map(|&(_, place)| place).collect();
            used.sort_unstable();
            used.dedup();
            assert_eq!(used.len(), pairs.len(), "a place was given twice");
            let sum: f32 = pairs.iter().map(|(part, place)| score(part, *place)).sum();
            assert_eq!(sum, best(&scores, &mut vec![false; places]), "{scores:?}");
        }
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
            let tiles = tiles((width, height), (576, 576));
            assert_eq!(tiles.len(), count, "{width} x {height}");
            for t in &tiles {
                assert!(t.width >= 576 && t.height >= 576.min(height));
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

    /// A network that sees what is larger than a twentieth of the region it looks at.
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

    /// A bird of this length with a head of a third of it, and an eye.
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
            beak: None,
        }
    }

    fn see(world: &[Bird], options: Options) -> (Vec<Bird>, usize) {
        let (mut looks, mut look) = (0, eyes_on(world));
        let counted = |region| {
            looks += 1;
            look(region)
        };
        let birds = search((3000, 2000), (576, 576), options, counted).unwrap();
        (birds, looks)
    }

    #[test]
    fn tiles_find_small_birds_once() {
        // One small bird, one in the overlap of four tiles, and one that no tile holds whole.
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
    fn a_bird_cut_by_two_tiles_is_one_bird() {
        let tile = |x| PixelRect {
            x,
            y: 0,
            width: 1200,
            height: 1200,
        };
        let look = |boxes: Vec<Found>| [boxes, vec![], vec![], vec![]];
        // The surer box shows the smaller piece.
        let surer = found(897.0, 300.0, 1200.0, 600.0, 0.87);
        let larger = found(960.0, 300.0, 1503.0, 600.0, 0.86);
        let looks = vec![
            (tile(0), look(vec![surer])),
            (tile(960), look(vec![larger])),
        ];
        let [birds, ..] = join(looks, (3000, 1200));
        assert_eq!(birds, [surer]);
    }

    #[test]
    fn a_cut_box_stays_when_there_is_nothing_better() {
        let left = PixelRect {
            x: 0,
            y: 0,
            width: 1200,
            height: 2000,
        };
        let cut = found(1000.0, 100.0, 1200.0, 300.0, 0.6);
        let look = |boxes: Vec<Found>| [boxes, vec![], vec![], vec![]];
        let [birds, ..] = join(vec![(left, look(vec![cut]))], (3000, 2000));
        assert_eq!(birds, [cut]);
        // A whole box wins, even if it is less certain.
        let whole = found(1000.0, 100.0, 1400.0, 300.0, 0.4);
        let looks = vec![(left, look(vec![cut])), (PHOTO, look(vec![whole]))];
        let [birds, ..] = join(looks, (3000, 2000));
        assert_eq!(birds, [whole]);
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
    fn neighbours_in_one_look_stay_two_birds() {
        // They overlap more than a bird does with itself in another look.
        let birds = [
            found(100.0, 100.0, 500.0, 500.0, 0.9),
            found(200.0, 100.0, 600.0, 500.0, 0.8),
        ];
        let look = |birds: &[Found]| (PHOTO, [birds.to_vec(), vec![], vec![], vec![]]);
        assert_eq!(join(vec![look(&birds)], (3000, 2000))[BIRD], birds);
        let again = found(200.0, 100.0, 500.0, 500.0, 0.7);
        let looks = vec![look(&birds), look(&[again])];
        assert_eq!(join(looks, (3000, 2000))[BIRD], birds);
    }

    #[test]
    fn close_ups_add_parts_of_small_birds() {
        // The small bird's eye is too small for the first look. The big bird fills the photo.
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
    fn close_ups_do_not_give_one_head_to_two_birds() {
        let sure = found(1000.0, 1000.0, 1200.0, 1160.0, 0.9);
        let unsure = found(1100.0, 1000.0, 1300.0, 1160.0, 0.6);
        let head = found(1110.0, 1000.0, 1180.0, 1070.0, 0.9);
        let eye = found(1130.0, 1010.0, 1150.0, 1030.0, 0.9);
        // Heads show only in a close-up, and each close-up shows one bird.
        let look = |region: PixelRect| {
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
        let birds = search((3000, 2000), (576, 576), options, look).unwrap();
        assert_eq!((birds[0].body, birds[1].body), (sure, unsure));
        assert_eq!((birds[0].head, birds[1].head), (Some(head), None));
        assert_eq!((birds[0].eyes.len(), birds[1].eyes.len()), (1, 0));
    }

    #[test]
    fn a_close_up_of_a_neighbour_changes_nothing() {
        let [first, second] = [0.0, 40.0].map(|x| bird(x, 0.0, 200.0, 0.5));
        let mut birds = vec![first.clone(), second.clone()];
        let nearly_second = bird(35.0, 0.0, 200.0, 0.9);
        assert!(nearly_second.body.bbox.iou(&first.body.bbox) > CLOSE_UP_AGREEMENT);
        refine(&mut birds, 0, vec![nearly_second.clone()]);
        assert_eq!(birds, [first, second]);
        refine(&mut birds, 1, vec![nearly_second.clone()]);
        assert_eq!(birds[1], nearly_second);
    }

    #[test]
    #[ignore = "needs the model"]
    fn the_magpie_in_the_example_is_found() {
        use crate::{models, session};
        let file = models::locate(models::Role::Detect, &models::Choice::default()).unwrap();
        let model = Model::open(&file, session::Options::default()).unwrap();
        let photo = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/../example.jpg")).unwrap();
        let options = Options {
            close_ups: 1,
            ..Options::default()
        };
        let birds = Detector::new(model)
            .unwrap()
            .find(&photo.to_rgb8(), options)
            .unwrap();
        let [bird] = &birds[..] else {
            panic!("one bird, not {birds:?}");
        };
        let truth = BBox::new(361.0, 382.0, 1010.0, 760.0);
        assert!(bird.body.bbox.iou(&truth) > 0.85, "{bird:?}");
        // It walks to the right, with its tail lower than its head.
        assert!((290.0..350.0).contains(&bird.body.angle_degrees.unwrap()));
        assert!(bird.head.unwrap().bbox.contains((860.0, 425.0)));
        assert!(bird.beak.unwrap().bbox.contains((925.0, 425.0)));
        assert_eq!(bird.eyes.len(), 1);
    }
}
