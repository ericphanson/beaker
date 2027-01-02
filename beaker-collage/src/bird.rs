//! A bird: its picture, its outline, and what is known about it. All rules about a single bird are
//! here, for example whether it looks into the camera, or whether a branch tore the cutout apart.
//!
//! Layouts work with *units* instead of pixels. The origin is the middle of the bird, and 1 is its
//! [size to the eye](Bird::unit), so birds of the same size in units look equally large, whatever
//! their shape and however many pixels their pictures have.

use std::ops::Add;
use std::sync::Arc;

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::imageops::crop_imm;
use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::contour::{contours, simplified};
use crate::distance::{signed_distances, smoothed};
use crate::flaw::{self, Flaw};
use crate::geometry::{elevation, rounded, Point, Rect};
use crate::joints::Joints;
use crate::place::Place;
use crate::pose::{Habitat, Pose};
use crate::traits::Traits;

/// Opacity that counts as part of a bird. A tenth can hardly be seen.
const VISIBLE: u8 = 25;
/// Cells along the longer side of a bird in its [`Outline`], and around the bird on each side.
pub(crate) const CELLS: f32 = 128.0;
const MARGIN: usize = 24;
/// The same for a square canvas.
const CANVAS_CELLS: f32 = 400.0;
/// A cell belongs to the bird if the bird covers at least this fraction, so that legs and bills,
/// which are thinner than a cell, are not lost.
pub(crate) const COVERED: f32 = 0.4;
/// Points on the outline that stand for all of it when the distance between birds is measured.
const RIM: usize = 56;
/// Directions in which the outermost point of a bird is known exactly.
const DIRECTIONS: usize = 32;

/// The radius of the face around the center of the head, and around that of the bill, in head sizes.
/// A layout must not cover it.
const FACE: f32 = 0.62;
const BILL: f32 = 0.45;
/// Points across a face, on which its visible fraction is measured.
const FACE_POINTS: f32 = 9.0;

/// An eye with less confidence is often a dark spot on the plumage.
const SURE_EYE: f32 = 0.35;
/// A bill closer than this to the middle of the head, in head sizes, points at the camera. In
/// profile, the distance is 0.35 to 0.6.
const CENTRAL_BILL: f32 = 0.25;
/// The line from the eye to the bill of a bird that looks straight ahead points down by about this
/// much more than its gaze, in degrees.
const LEVEL: f32 = 10.0;

/// Smaller specks than the rest of this fraction do not count as pieces.
pub(crate) const IN_ONE_PIECE: f32 = 0.98;
/// A piece is loose if it is smaller than this fraction of the largest one, and this far away from it. Distances are in
/// square roots of the area of the largest piece. `docs/development/animation.md` has measurements.
const LOOSE: f32 = 0.15;
const LOOSE_GAP: f32 = 0.1;
/// The same for the distance to a joint. A twig can separate the bill, the end of the tail or a foot from the rest.
const AT_JOINT: f32 = 0.05;
/// Pixels with less opacity are the soft edge of a piece. It is up to this wide.
const SOLID: u8 = 64;
const SOFT: f32 = 0.02;
/// How far the lines of [`Outline::edges`] may be from the edge, in cells.
const EXACT: f32 = 0.05;

/// What is known about a bird, in pixels of its picture. All of it is optional, but without a head and
/// its angle, the bird is never turned.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct About {
    pub head: Option<Part>,
    pub eyes: Vec<Part>,
    pub bill: Option<Part>,
    /// The direction from the eye to the tip of the bill.
    pub head_angle: Option<f32>,
    /// The direction from the tail to the head.
    pub body_angle: Option<f32>,
    /// The size of the head divided by the width of its edges. It tells how large the bird can be shown
    /// before it looks blurry.
    pub detail: Option<f32>,
    /// The part of the photo that the picture shows, in widths of the photo. `None` if the picture is all there is.
    pub part: Option<Rect>,
    /// The sides (left, top, right, bottom) on which the picture ends where the photo ended, or where the box of the bird did
    /// although the bird goes on.
    pub at_edge: [bool; 4],
    /// `None` if it is uncertain, or if no model has looked.
    #[serde(flatten, with = "saved_pose")]
    pub pose: Option<Pose>,
    /// How sure the model is of `pose`, from 0 to 1. `None` if a person has said it, or if nobody knows.
    pub pose_sure: Option<f32>,
    /// The habitat in the photo. `None` if it is uncertain. It isn't known to `beaker::collage::cut_out`, so set it afterward.
    pub habitat: Option<Habitat>,
    pub habitat_sure: Option<f32>,
    /// `None` if the detector hasn't looked for them. Collages don't need them.
    pub joints: Option<Joints>,
    /// How many other birds are in the picture, because they overlap in the photo.
    pub others: usize,
    /// The typical color of the place where the bird was, for prints.
    pub surroundings: Option<[u8; 3]>,
    /// The species, for captions.
    pub names: Option<Names>,
    /// The position of the species in a field guide, for sorting birds by family.
    pub order: Option<u32>,
}

/// Files from before `pose` only say whether the bird is flying.
mod saved_pose {
    use super::{Deserialize, Pose, Serialize};
    use serde::{Deserializer, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Saved {
        pose: Option<Pose>,
        #[serde(skip_serializing)]
        is_flying: Option<bool>,
    }

    pub fn serialize<S: Serializer>(pose: &Option<Pose>, to: S) -> Result<S::Ok, S::Error> {
        let (pose, is_flying) = (*pose, None);
        Saved { pose, is_flying }.serialize(to)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Pose>, D::Error> {
        let Saved { pose, is_flying } = Saved::deserialize(from)?;
        let was_flying = is_flying == Some(true);
        Ok(pose.or(was_flying.then_some(Pose::Flying)))
    }
}

impl About {
    /// With a few digits, so that files and links which describe a bird are short, and lead to exactly the same picture. This is
    /// more precise than the models. [`Bird::new`] does it once, and nothing changes if it is done again.
    pub fn rounded(mut self) -> Self {
        let parts = [&mut self.head, &mut self.bill].into_iter().flatten();
        for Part { area, confidence } in parts.chain(&mut self.eyes) {
            *area = area.map(Point::rounded);
            *confidence = rounded(*confidence, 2);
        }
        for number in [&mut self.head_angle, &mut self.body_angle, &mut self.detail] {
            *number = number.map(|number| rounded(number, 1));
        }
        for sure in [&mut self.pose_sure, &mut self.habitat_sure] {
            *sure = sure.map(|sure| rounded(sure, 2));
        }
        let in_photo = |p: Point| Point::new(rounded(p.x, 5), rounded(p.y, 5));
        self.part = self.part.map(|part| part.map(in_photo));
        self.joints = self.joints.map(Joints::rounded);
        self
    }

    pub fn is_flying(&self) -> bool {
        self.pose == Some(Pose::Flying)
    }

    /// Two eyes, or a bill in the middle of the head. The angle of such a head is arbitrary.
    pub fn looks_at_us(&self) -> bool {
        let eyes = self.eyes.iter().filter(|eye| eye.confidence >= SURE_EYE);
        let eyes = Vec::from_iter(eyes.map(|eye| eye.area.center()));
        let bill = self.bill.map(|bill| bill.area.center());
        // With both eyes in view, the bill is between them unless the head is turned.
        let has_two_eyes = eyes.len() > 1
            && bill.is_none_or(|bill| {
                let line = eyes[1] - eyes[0];
                let along = (bill - eyes[0]).dot(line) / line.dot(line).max(1e-6);
                (0.15..=0.85).contains(&along)
            });
        let has_central_bill = self.head.zip(bill).is_some_and(|(head, bill)| {
            (bill - head.area.center()).length() < CENTRAL_BILL * head.area.side()
        });
        has_two_eyes || has_central_bill
    }

    /// Neither an eye nor a bill was found, because the head is turned away, hidden, or small in the photo.
    pub fn hides_face(&self) -> bool {
        self.eyes.is_empty() && self.bill.is_none()
    }
}

/// A part of a bird, as found by the detector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Part {
    pub area: Rect,
    pub confidence: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Names {
    pub english: Option<String>,
    pub scientific: String,
    /// The scientific name of its family, such as `Anatidae`.
    pub family: Option<String>,
    /// What is typical of the species. `None` if the picture shows several species.
    pub traits: Option<Traits>,
}

impl Names {
    /// The one that most people use.
    pub fn usual(&self) -> &str {
        self.english.as_ref().unwrap_or(&self.scientific)
    }

    /// Whether this is a species, and not a genus or a family, which have names of one word.
    pub fn is_species(&self) -> bool {
        self.scientific.contains(' ')
    }

    /// The beginning of a sentence about all birds of this kind, with one of two verbs.
    pub fn they(&self, one: &str, many: &str) -> String {
        match self.is_species() {
            true => format!("this species {one}"),
            false => format!("these birds {many}"),
        }
    }
}

/// A bird to arrange. Use [`Bird::new`], which measures everything that layouts need. Clones share the picture,
/// so a program can cheaply clone the birds that somebody has selected and send them to another thread.
#[derive(Debug, Clone)]
pub struct Bird {
    /// In sRGB, with transparent background, and cropped to the bird.
    pub pixels: Arc<RgbaImage>,
    pub about: About,
    /// Pixels per unit. The size to the eye lies between the root of the area and the half length, so
    /// that a long tail counts, but not in full.
    pub unit: f32,
    /// The center of mass, in pixels of the picture. It is the origin of the units.
    pub middle: Point,
    /// Center and size of the head, in units.
    pub head: Option<(Point, f32)>,
    /// Where the bird looks. `None` if it looks into the camera, or if nobody can tell.
    pub gaze: Option<f32>,
    /// The sides (left, top, right, bottom) on which a part of the bird is missing.
    pub is_cut: [bool; 4],
    /// Points spread evenly over the face, in units. Empty without a head.
    pub face: Vec<Point>,
    pub outline: Outline,
    /// The average color.
    pub color: [f32; 3],
    /// It keeps the place of a bird that is still to come, and is as large as the others, however few pixels it has.
    pub is_stand_in: bool,
    /// It is a [`Decoration`](crate::Decoration), which looks painted on the paper and has no border.
    pub is_decoration: bool,
    /// Whether [`Bird::without_loose_pieces`] dropped a part of its tail or a foot.
    pub has_lost_part: bool,
    /// The fraction of the bird that is in its largest piece.
    whole: f32,
}

impl Bird {
    /// Measures a bird. `pixels` must be in sRGB. Returns `None` if nothing in the picture is visible.
    pub fn new(pixels: RgbaImage, about: About) -> Option<Self> {
        let (pixels, about) = trimmed(pixels, about)?;
        let about = about.rounded();
        let (width, height) = pixels.dimensions();
        let longest = width.max(height) as f32;
        let (cover, columns) = coverage(&pixels);
        let each = longest / (cover.len() / columns).max(columns) as f32;
        let area = cover.iter().sum::<f32>() * each * each;
        let unit = libm::powf(area.sqrt(), 0.6) * libm::powf(longest / 2.0, 0.4);

        // A bird that is thinner than a cell everywhere still needs an outline.
        let densest = cover.iter().copied().fold(0.0, f32::max);
        let is_in = Vec::from_iter(cover.iter().map(|c| *c >= COVERED.min(densest)));
        let cells = (0..is_in.len()).filter(|&k| is_in[k]);
        let center = |k: usize| Point::new((k % columns) as f32 + 0.5, (k / columns) as f32 + 0.5);
        let count = cells.clone().count() as f32;
        let middle = cells.map(center).fold(Point::default(), Point::add) * (each / count);

        let mut bird = Self {
            unit,
            middle,
            outline: Outline::new(&is_in, columns, middle / each, unit / each),
            head: None,
            gaze: gaze(&about),
            is_cut: cut_sides(&pixels, about.at_edge),
            face: Vec::new(),
            color: average_color(&pixels),
            is_stand_in: false,
            is_decoration: false,
            has_lost_part: false,
            whole: largest_piece(&is_in, columns) as f32 / count,
            pixels: Arc::new(pixels),
            about,
        };
        bird.outline.extremes = extremes(&bird);
        let head = bird.about.head.map(|head| head.area);
        bird.head = head.map(|area| (bird.to_units(area.center()), area.side() / unit));
        bird.face = face(&bird);
        Some(bird)
    }

    /// Several birds as one, for finding a place for all of them together. It has no picture, and its
    /// unit is a pixel of the canvas on which the birds are.
    pub(crate) fn joined(birds: &[(&Bird, Place)]) -> Self {
        let frames = Vec::from_iter(birds.iter().map(|(bird, place)| (*bird, place.frame())));
        let all = |points: fn(&Bird) -> &[Point]| {
            let on_canvas = |(bird, frame): &(&Bird, crate::place::Frame)| {
                let frame = *frame;
                points(bird)
                    .iter()
                    .map(move |p| frame.to_canvas(*p))
                    .collect::<Vec<_>>()
            };
            Vec::from_iter(frames.iter().flat_map(on_canvas))
        };
        let extremes = all(|bird| &bird.outline.extremes);
        let bounds = Rect::around(extremes.iter().copied());
        let corner = Point::new(bounds.left, bounds.top);
        let size = bounds.size();
        let each = size.x.max(size.y) / CELLS;
        let [columns, rows] = [size.x, size.y].map(|side| (side / each).ceil().max(1.0) as usize);
        let center = |k: usize| Point::new((k % columns) as f32 + 0.5, (k / columns) as f32 + 0.5);
        let is_on = |p: Point| {
            let mut frames = frames.iter();
            frames.any(|(bird, frame)| bird.outline.distance(frame.to_bird(p)) < 0.0)
        };
        let is_in = (0..columns * rows).map(|k| is_on(corner + center(k) * each));
        let is_in = Vec::from_iter(is_in);
        let mut outline = Outline::new(&is_in, columns, -corner / each, 1.0 / each);
        outline.extremes = extremes;
        Self {
            pixels: Arc::new(RgbaImage::new(1, 1)),
            about: About::default(),
            unit: 1.0,
            middle: Point::default(),
            head: None,
            gaze: None,
            is_cut: [false; 4],
            face: all(|bird| &bird.face),
            outline,
            color: [0.0; 3],
            is_stand_in: false,
            is_decoration: false,
            has_lost_part: false,
            whole: 1.0,
        }
    }

    /// The bird without small pieces that hang in the air beside it, such as a part of its perch, or the end of the tail
    /// behind a branch. They stand out as soon as the bird moves. It is as [torn](Self::is_torn) as before.
    /// Pieces near the joints of the tail and the feet are parts of the bird, and others are background.
    pub fn without_loose_pieces(self) -> Self {
        let columns = self.pixels.width() as usize;
        let is_solid = Vec::from_iter(self.pixels.pixels().map(|p| p.0[3] >= SOLID));
        let mut pieces = pieces(&is_solid, columns);
        let largest = (0..pieces.len()).max_by_key(|&k| pieces[k].len());
        let largest = match largest {
            Some(largest) if pieces.len() > 1 && self.about.others == 0 => pieces.remove(largest),
            _ => return self,
        };
        let side = (largest.len() as f32).sqrt();
        let at = |k: &usize| Point::new((k % columns) as f32, (k / columns) as f32);
        let rim = |piece: &[usize]| {
            let is_rim = |k: &usize| {
                let beside = [
                    k.wrapping_sub(1),
                    k + 1,
                    k.wrapping_sub(columns),
                    k + columns,
                ];
                beside.iter().any(|k| is_solid.get(*k) != Some(&true))
            };
            Vec::from_iter(piece.iter().filter(|k| is_rim(k)).map(at))
        };
        let bird = rim(&largest);
        let is_near = |points: &[Point], point: Point, reach: f32| {
            points.iter().any(|p| (*p - point).length() < reach * side)
        };
        let joints = self.about.joints;
        let bill = joints.map(|joints| joints.bill.at);
        let head = self.about.head.map(|head| head.area);
        let is_loose = |piece: &[usize]| {
            let rim = rim(piece);
            (piece.len() as f32) < LOOSE * largest.len() as f32
                && !bill.is_some_and(|bill| is_near(&rim, bill, AT_JOINT))
                && !head.is_some_and(|head| rim.iter().any(|p| head.contains(*p)))
                && !rim.iter().any(|p| is_near(&bird, *p, LOOSE_GAP))
        };
        pieces.retain(|piece| is_loose(piece));
        if pieces.is_empty() {
            return self;
        }
        // Without joints, a piece could be anything.
        let is_part = |piece: &Vec<usize>| {
            joints.is_none_or(|joints| {
                let (rim, tail) = (rim(piece), [joints.tail_base.at, joints.tail.at]);
                let along = |k: u8| tail[0] + (tail[1] - tail[0]) * (f32::from(k) / 20.0);
                let feet = joints.legs.map(|[.., foot]| foot.at);
                let mut ends = (0..=20).map(along).chain(feet);
                ends.any(|end| is_near(&rim, end, AT_JOINT))
            })
        };
        let has_lost_part = self.has_lost_part || pieces.iter().any(is_part);
        let mut pixels = RgbaImage::clone(&self.pixels);
        let soft = (SOFT * side).ceil() as u32;
        for piece in &pieces {
            for k in piece {
                pixels.as_mut()[4 * k + 3] = 0;
            }
            for p in rim(piece) {
                let [x, y] = [p.x, p.y].map(|at| at as u32);
                for y in y.saturating_sub(soft)..(y + soft + 1).min(pixels.height()) {
                    for x in x.saturating_sub(soft)..(x + soft + 1).min(pixels.width()) {
                        let alpha = &mut pixels.get_pixel_mut(x, y).0[3];
                        *alpha = if *alpha < SOLID { 0 } else { *alpha };
                    }
                }
            }
        }
        let tidy = Self::new(pixels, self.about).expect("the largest piece is visible");
        Self {
            whole: self.whole,
            has_lost_part,
            ..tidy
        }
    }

    /// Converts a point in the picture to units.
    pub fn to_units(&self, pixel: Point) -> Point {
        (pixel - self.middle) / self.unit
    }

    /// The part of the photo that the picture shows, in widths of the photo.
    pub fn part(&self) -> Rect {
        let (width, height) = self.pixels.dimensions();
        let whole = Rect::of_size(Point::new(1.0, height as f32 / width as f32));
        self.about.part.unwrap_or(whole)
    }

    /// See [`About::looks_at_us`].
    pub fn looks_at_us(&self) -> bool {
        self.about.looks_at_us()
    }

    /// See [`About::hides_face`].
    pub fn hides_face(&self) -> bool {
        self.about.hides_face()
    }

    /// Whether a part of the bird is apart from the rest, so that a border has to join them.
    pub fn is_in_pieces(&self) -> bool {
        self.whole < IN_ONE_PIECE && self.about.others == 0
    }

    /// Whether something in front of the bird tore the cutout into pieces.
    pub fn is_torn(&self) -> bool {
        self.whole < flaw::WHOLE && self.about.others == 0
    }

    /// What is missing of the bird, whatever the others in the collage are like. `Flaw::Headless` depends on the others.
    pub fn missing_part(&self) -> Option<Flaw> {
        let is_cut = self.is_cut.contains(&true);
        (self.is_torn().then_some(Flaw::Torn)).or(is_cut.then_some(Flaw::CutOff))
    }

    /// Whether a point, in units, is on the face or less than `reach` away from it.
    pub fn is_near_face(&self, point: Point, reach: f32) -> bool {
        let Some((center, size)) = self.head else {
            // Several birds in one have faces, but no head.
            return self.face.iter().any(|p| (point - *p).length() < reach);
        };
        let bill = self
            .about
            .bill
            .map(|bill| self.to_units(bill.area.center()));
        (point - center).length() < FACE * size + reach
            || bill.is_some_and(|bill| (point - bill).length() < BILL * size + reach)
    }

    /// The largest size at which the bird still looks crisp, in pixels per unit.
    pub fn crisp(&self) -> f32 {
        // Edges can be this wide, in pixels, before they look soft next to those of other birds.
        const EDGE: f32 = 1.4;
        let head = self.head.map(|(_, size)| size * self.unit);
        let blur = |(head, detail): (f32, f32)| EDGE * detail / head;
        let sharp = head.zip(self.about.detail).map_or(1.0, blur);
        self.unit * sharp.min(1.0)
    }

    /// Makes the picture smaller, for example to save memory. The bird stays the same in units.
    pub fn shrink(&mut self, times: f32) {
        let (width, height) = self.pixels.dimensions();
        let [new_width, new_height] =
            [width, height].map(|side| ((side as f32 / times).round() as u32).clamp(1, side));
        let (x, y) = (
            new_width as f32 / width as f32,
            new_height as f32 / height as f32,
        );
        let scaled = |p: Point| Point::new(p.x * x, p.y * y);
        self.pixels = Arc::new(resized(&self.pixels, new_width, new_height));
        self.unit *= (x * y).sqrt();
        self.middle = scaled(self.middle);
        let Self { about, .. } = self;
        let parts = [&mut about.head, &mut about.bill].into_iter().flatten();
        for part in parts.chain(&mut about.eyes) {
            part.area = part.area.map(scaled);
        }
        about.joints = about.joints.map(|joints| joints.moved(scaled));
        *about = std::mem::take(about).rounded();
    }
}

/// Resizes a picture with transparent parts, whose hidden colors do not bleed into the others.
pub(crate) fn resized(pixels: &RgbaImage, width: u32, height: u32) -> RgbaImage {
    resized_by(pixels, width, height, FilterType::Lanczos3)
}

/// The same, a little softer. Every color is a mean of those in the photo, while `resized` makes edges brighter and darker
/// than they are, which is most of what one sees of a tiny bird.
pub(crate) fn averaged(pixels: &RgbaImage, width: u32, height: u32) -> RgbaImage {
    resized_by(pixels, width, height, FilterType::Hamming)
}

fn resized_by(pixels: &RgbaImage, width: u32, height: u32, filter: FilterType) -> RgbaImage {
    if pixels.dimensions() == (width, height) {
        return pixels.clone();
    }
    let from = ImageRef::new(pixels.width(), pixels.height(), pixels, PixelType::U8x4);
    let mut to = Image::new(width, height, PixelType::U8x4);
    let from = from.expect("an image has four bytes per pixel");
    let how = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));
    Resizer::new()
        .resize(&from, &mut to, &how)
        .expect("both pictures have the same type of pixels");
    RgbaImage::from_raw(width, height, to.into_vec()).expect("four bytes per pixel")
}

/// Crops the picture to what can be seen, and moves everything that is known along.
fn trimmed(pixels: RgbaImage, mut about: About) -> Option<(RgbaImage, About)> {
    let visible = pixels
        .enumerate_pixels()
        .filter(|(_, _, p)| p.0[3] >= VISIBLE);
    let bounds = visible.fold(None, |bounds: Option<[u32; 4]>, (x, y, _)| {
        let [left, top, right, bottom] = bounds.unwrap_or([x, y, x, y]);
        Some([left.min(x), top, right.max(x), bottom.max(y)])
    });
    let [left, top, right, bottom] = bounds?;
    let (width, height) = (right - left + 1, bottom - top + 1);
    if pixels.dimensions() == (width, height) {
        return Some((pixels, about));
    }
    let corner = Point::new(left as f32, top as f32);
    let parts = [&mut about.head, &mut about.bill].into_iter().flatten();
    for part in parts.chain(&mut about.eyes) {
        part.area = part.area.map(|p| p - corner);
    }
    about.joints = about.joints.map(|joints| joints.moved(|at| at - corner));
    let whole = Point::new(pixels.width() as f32, pixels.height() as f32);
    let part = about.part;
    let part = part.unwrap_or(Rect::of_size(whole / whole.x));
    let scale = part.size().x / whole.x;
    let from = Point::new(part.left, part.top) + corner * scale;
    let size = Point::new(width as f32, height as f32) * scale;
    about.part = Some(Rect::around([from, from + size]));
    Some((
        crop_imm(&pixels, left, top, width, height).to_image(),
        about,
    ))
}

/// How much of each cell the bird covers, row by row, and the number of columns.
pub(crate) fn coverage(pixels: &RgbaImage) -> (Vec<f32>, usize) {
    let (width, height) = pixels.dimensions();
    let share = (CELLS / width.max(height) as f32).min(1.0);
    let [columns, rows] =
        [width, height].map(|side| ((side as f32 * share).round() as usize).max(1));
    let mut sums = vec![(0_u64, 0_u64); columns * rows];
    for (y, row) in pixels.rows().enumerate() {
        let first = y * rows / height as usize * columns;
        for (x, pixel) in row.enumerate() {
            let (sum, count) = &mut sums[first + x * columns / width as usize];
            *sum += u64::from(pixel.0[3]);
            *count += 1;
        }
    }
    let cover = |(sum, count)| sum as f32 / (255 * count) as f32;
    (sums.into_iter().map(cover).collect(), columns)
}

fn average_color(pixels: &RgbaImage) -> [f32; 3] {
    let mut sums = [0_u64; 4];
    for pixel in pixels.pixels() {
        let [r, g, b, alpha] = pixel.0.map(u64::from);
        for (sum, value) in sums
            .iter_mut()
            .zip([r * alpha, g * alpha, b * alpha, alpha])
        {
            *sum += value;
        }
    }
    [0, 1, 2].map(|k| sums[k] as f32 / sums[3].max(1) as f32)
}

/// The sides on which a part of the bird is missing.
fn cut_sides(pixels: &RgbaImage, at_edge: [bool; 4]) -> [bool; 4] {
    let share = cut_share(pixels);
    std::array::from_fn(|side| {
        let least = if at_edge[side] {
            flaw::CUT_AT_EDGE
        } else {
            flaw::CUT_ELSEWHERE
        };
        share[side] > least
    })
}

/// How much of each side of the picture the bird touches, as a fraction of the longer side.
pub(crate) fn cut_share(pixels: &RgbaImage) -> [f32; 4] {
    let (width, height) = pixels.dimensions();
    let longest = width.max(height) as f32;
    // A line along each side, a little inside, because the outermost pixels may be soft.
    let lines = [
        (2.min(width - 1), 0, 1, height),
        (0, 2.min(height - 1), width, 1),
        (width.saturating_sub(3), 0, 1, height),
        (0, height.saturating_sub(3), width, 1),
    ];
    lines.map(|(x, y, width, height)| {
        let line = crop_imm(pixels, x, y, width, height).to_image();
        let solid = line.pixels().filter(|p| p.0[3] >= 128).count();
        solid as f32 / longest
    })
}

/// The number of cells in the largest connected piece.
pub(crate) fn largest_piece(is_in: &[bool], columns: usize) -> usize {
    let sizes = pieces(is_in, columns).into_iter().map(|piece| piece.len());
    sizes.max().unwrap_or(0)
}

/// The cells of each connected piece, diagonals included.
pub(crate) fn pieces(is_in: &[bool], columns: usize) -> Vec<Vec<usize>> {
    let mut is_left = is_in.to_vec();
    let mut pieces = Vec::new();
    for first in 0..is_left.len() {
        if !std::mem::take(&mut is_left[first]) {
            continue;
        }
        let mut piece = vec![first];
        let mut done = 0;
        while let Some(&k) = piece.get(done) {
            done += 1;
            let (x, y) = (k % columns, k / columns);
            for v in y.saturating_sub(1)..=(y + 1).min(is_in.len() / columns - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(columns - 1) {
                    let next = v * columns + u;
                    piece.extend(std::mem::take(&mut is_left[next]).then_some(next));
                }
            }
        }
        pieces.push(piece);
    }
    pieces
}

/// The outermost points of the bird in all directions, in units, to the pixel.
fn extremes(bird: &Bird) -> Vec<Point> {
    let mut corners = Vec::new();
    for (y, row) in bird.pixels.rows().enumerate() {
        let is_visible = |(x, p): (usize, &image::Rgba<u8>)| (p.0[3] >= VISIBLE).then_some(x);
        let mut visible = row.enumerate().filter_map(is_visible);
        let Some(first) = visible.next() else {
            continue;
        };
        let last = visible.next_back().unwrap_or(first) + 1;
        for (x, y) in [(first, y), (last, y), (first, y + 1), (last, y + 1)] {
            corners.push(bird.to_units(Point::new(x as f32, y as f32)));
        }
    }
    let farthest = |k: usize| {
        let direction = Point::toward(k as f32 * 360.0 / DIRECTIONS as f32);
        let by_direction = |a: &&Point, b: &&Point| a.dot(direction).total_cmp(&b.dot(direction));
        corners.iter().max_by(by_direction).copied()
    };
    (0..DIRECTIONS).filter_map(farthest).collect()
}

/// Points spread over the face, as far as they are on the bird.
fn face(bird: &Bird) -> Vec<Point> {
    let Some((center, size)) = bird.head else {
        return Vec::new();
    };
    let is_face = |p: &Point| bird.is_near_face(*p, 0.0) && bird.outline.distance(*p) < 0.0;
    let step = 2.0 * FACE * size / FACE_POINTS;
    // The bill can lie outside the head.
    let reach = FACE_POINTS as i32;
    let grid = (-reach..=reach).flat_map(|y| (-reach..=reach).map(move |x| (x as f32, y as f32)));
    grid.map(|(x, y)| center + Point::new(x, y) * step)
        .filter(is_face)
        .collect()
}

/// Where the bird looks, from the line between its eye and the tip of its bill.
fn gaze(about: &About) -> Option<f32> {
    let angle = about.head_angle.filter(|angle| angle.is_finite())?;
    if about.head.is_none() || about.looks_at_us() {
        return None;
    }
    // Raised by up to `LEVEL`, and less for a bird that looks steeply up or down.
    let up = elevation(angle);
    let raised = (up + LEVEL * Point::toward(up).x).min(90.0);
    Some(if Point::toward(angle).x >= 0.0 {
        -raised
    } else {
        180.0 + raised
    })
}

/// The shape of a bird in units, or another shape in pixels of the canvas.
#[derive(Debug, Clone, PartialEq)]
pub struct Outline {
    /// The distance to the edge from each cell, negative inside, in units.
    distances: Vec<f32>,
    columns: usize,
    rows: usize,
    /// The middle of the bird, in cells.
    middle: Point,
    /// Cells per unit.
    scale: f32,
    /// The outermost points in all directions, which tell exactly how much room the bird needs.
    pub extremes: Vec<Point>,
}

impl Outline {
    pub(crate) fn new(is_in: &[bool], columns: usize, middle: Point, scale: f32) -> Self {
        let rows = is_in.len() / columns;
        let (wide, high) = (columns + 2 * MARGIN, rows + 2 * MARGIN);
        let mut padded = vec![false; wide * high];
        for (y, row) in is_in.chunks_exact(columns).enumerate() {
            let first = (y + MARGIN) * wide + MARGIN;
            padded[first..first + columns].copy_from_slice(row);
        }
        let distances = signed_distances(&padded, wide).into_iter();
        Self {
            distances: distances.map(|distance| distance / scale).collect(),
            columns: wide,
            rows: high,
            middle: middle + Point::new(MARGIN as f32, MARGIN as f32),
            scale,
            extremes: Vec::new(),
        }
    }

    /// A shape on a canvas of this size. `distance` is that from a point to its edge, negative inside. It
    /// only needs to be right near the edge.
    pub(crate) fn on_canvas(size: Point, distance: impl Fn(Point) -> f32) -> Self {
        let cell = (size.x * size.y).sqrt() / CANVAS_CELLS;
        let [columns, rows] = [size.x, size.y].map(|side| (side / cell).ceil().max(1.0) as usize);
        let center = |k: usize| Point::new((k % columns) as f32 + 0.5, (k / columns) as f32 + 0.5);
        let near = Vec::from_iter((0..columns * rows).map(|k| distance(center(k) * cell)));
        let is_in = Vec::from_iter(near.iter().map(|distance| *distance < 0.0));
        let mut shape = Self::new(&is_in, columns, Point::default(), 1.0 / cell);
        // Distances between cells would leave steps in the edge.
        for (k, near) in near.into_iter().enumerate() {
            let at = shape.middle + Point::new((k % columns) as f32, (k / columns) as f32);
            let known = &mut shape.distances[at.y as usize * shape.columns + at.x as usize];
            if near.abs() < cell {
                *known = near;
            }
        }
        shape.distances = smoothed(shape.distances, shape.columns);
        shape
    }

    /// Moves the edge outward, which also makes corners round.
    pub(crate) fn grow(&mut self, by: f32) {
        self.distances
            .iter_mut()
            .for_each(|distance| *distance -= by);
    }

    pub(crate) fn shift(&mut self, by: Point) {
        self.middle = self.middle - by * self.scale;
        self.extremes.iter_mut().for_each(|p| *p += by);
    }

    pub(crate) fn enlarge(&mut self, times: f32) {
        self.distances
            .iter_mut()
            .for_each(|distance| *distance *= times);
        self.scale /= times;
        self.extremes.iter_mut().for_each(|p| *p = *p * times);
    }

    /// The distance from a point to the edge, negative inside, in units.
    pub fn distance(&self, point: Point) -> f32 {
        // The value of a cell is that at its center.
        let at = self.middle + point * self.scale - Point::new(0.5, 0.5);
        let x = at.x.clamp(0.0, (self.columns - 1) as f32);
        let y = at.y.clamp(0.0, (self.rows - 1) as f32);
        let outside = (at - Point::new(x, y)).length() / self.scale;
        let (column, row) = (
            (x as usize).min(self.columns - 2),
            (y as usize).min(self.rows - 2),
        );
        let (right, down) = (x - column as f32, y - row as f32);
        let first = row * self.columns + column;
        let top = &self.distances[first..first + 2];
        let bottom = &self.distances[first + self.columns..first + self.columns + 2];
        let [top, bottom] = [top, bottom].map(|pair| pair[0] + (pair[1] - pair[0]) * right);
        top + (bottom - top) * down + outside
    }

    /// The distance from the deepest point to the edge, in units.
    pub(crate) fn depth(&self) -> f32 {
        -self.distances.iter().copied().fold(0.0, f32::min)
    }

    /// The direction in which the distance grows fastest.
    pub fn slope(&self, point: Point) -> Point {
        let step = 1.0 / self.scale;
        let across = Point::new(step, 0.0);
        let down = Point::new(0.0, step);
        let slope = |step: Point| self.distance(point + step) - self.distance(point - step);
        Point::new(slope(across), slope(down)).unit()
    }

    /// The edge as closed lines, in units. Those around holes run in the other direction.
    pub(crate) fn edges(&self) -> Vec<Vec<Point>> {
        let to_units = |p: Point| (p - self.middle) / self.scale;
        let lines = contours(&self.distances, self.columns).into_iter();
        let lines = lines.map(|line| simplified(&line, EXACT));
        lines
            .map(|line| line.into_iter().map(to_units).collect())
            .collect()
    }

    /// Points spread evenly along the line that lies `inset` units inside the outline. Parts of the bird
    /// that are thinner than twice the inset, such as legs, have none.
    pub fn rim(&self, inset: f32) -> Vec<Point> {
        let to_units = |x: f32, y: f32| (Point::new(x + 0.5, y + 0.5) - self.middle) / self.scale;
        let level = |k: usize| self.distances[k] + inset;
        let mut line = Vec::new();
        for y in 0..self.rows - 1 {
            for x in 0..self.columns - 1 {
                let k = y * self.columns + x;
                for (next, right, down) in [(k + 1, 1.0, 0.0), (k + self.columns, 0.0, 1.0)] {
                    let (here, there) = (level(k), level(next));
                    if (here < 0.0) != (there < 0.0) {
                        let part = here / (here - there);
                        line.push(to_units(x as f32 + right * part, y as f32 + down * part));
                    }
                }
            }
        }
        if line.is_empty() {
            let deepest = |a: &usize, b: &usize| level(*a).total_cmp(&level(*b));
            let cell = (0..self.distances.len()).min_by(deepest).unwrap_or(0);
            return vec![to_units(
                (cell % self.columns) as f32,
                (cell / self.columns) as f32,
            )];
        }
        spread(&line, RIM)
    }
}

/// Up to `count` of the points: first the one farthest from the origin, then always the one farthest
/// from those already chosen.
fn spread(points: &[Point], count: usize) -> Vec<Point> {
    let square = |p: Point| p.dot(p);
    let mut distances = Vec::from_iter(points.iter().map(|p| square(*p)));
    let mut chosen = Vec::with_capacity(count);
    while chosen.len() < count {
        let farthest = |a: &usize, b: &usize| distances[*a].total_cmp(&distances[*b]);
        let Some(next) = (0..points.len()).max_by(farthest) else {
            break;
        };
        if distances[next] <= 0.0 {
            break;
        }
        if chosen.is_empty() {
            distances.fill(f32::INFINITY);
        }
        chosen.push(points[next]);
        for (distance, point) in distances.iter_mut().zip(points) {
            *distance = distance.min(square(*point - points[next]));
        }
    }
    chosen
}

#[cfg(test)]
mod tests {
    use image::Rgba;

    use super::*;

    #[test]
    fn loose_pieces_go_and_bills_and_large_parts_stay() {
        // A body, a foot close to it, a wing behind a twig, the tip of the bill, and a leaf with a soft edge.
        let parts = [
            [100, 60, 200, 160],
            [140, 165, 150, 175],
            [20, 110, 70, 150],
            [225, 90, 235, 95],
            [250, 200, 262, 212],
        ];
        let is_in = |[left, top, right, bottom]: [u32; 4], by: u32, x: u32, y: u32| {
            (left - by..right + by).contains(&x) && (top - by..bottom + by).contains(&y)
        };
        let pixels = RgbaImage::from_fn(300, 220, |x, y| {
            let is_soft = is_in(parts[4], 2, x, y);
            let is_solid = parts.iter().any(|part| is_in(*part, 0, x, y));
            let alpha = if is_solid {
                255
            } else {
                u8::from(is_soft) * 40
            };
            Rgba([90, 130, 170, alpha])
        });
        let mut joints = Joints::default();
        joints.bill.at = Point::new(234.0, 92.0);
        let bird = |joints: Option<Joints>| {
            let about = About {
                joints,
                ..About::default()
            };
            Bird::new(pixels.clone(), about).unwrap()
        };
        let visible = |bird: &Bird| bird.pixels.pixels().filter(|p| p.0[3] > 0).count();
        let (body, foot, wing, bill, leaf) = (10_000, 100, 2_000, 50, 16 * 16);
        let all = bird(Some(joints));
        let whole = all.whole;
        assert_eq!(visible(&all), body + foot + wing + bill + leaf);
        let tidy = all.without_loose_pieces();
        assert_eq!(visible(&tidy), body + foot + wing + bill);
        assert_eq!(tidy.whole, whole);
        // The leaf is no part of the bird, but it would be if its tail were there.
        assert!(!tidy.has_lost_part);
        joints.tail.at = Point::new(256.0, 206.0);
        joints.tail_base.at = Point::new(200.0, 150.0);
        assert!(bird(Some(joints)).without_loose_pieces().has_lost_part);
        // The picture ends where the bird does, and the joints moved along.
        assert_eq!(tidy.pixels.dimensions(), (215, 115));
        assert_eq!(tidy.about.joints.unwrap().bill.at, Point::new(214.0, 32.0));
        // Nobody knows that it is a bill.
        assert_eq!(
            visible(&bird(None).without_loose_pieces()),
            body + foot + wing
        );
    }

    #[test]
    fn joints_stay_where_they_are_on_the_bird() {
        // The bird begins 30 pixels from the left and 20 from the top.
        let pixels = RgbaImage::from_fn(200, 120, |x, y| {
            let is_in = (30..170).contains(&x) && (20..100).contains(&y);
            Rgba([90, 130, 170, if is_in { 255 } else { 0 }])
        });
        let mut joints = Joints::default();
        joints.legs[1][2].at = Point::new(70.0, 90.0);
        let about = About {
            joints: Some(joints),
            ..About::default()
        };
        let bird = Bird::new(pixels, about).unwrap();
        let foot = |bird: &Bird| bird.about.joints.unwrap().legs[1][2].at;
        assert_eq!(foot(&bird), Point::new(40.0, 70.0));
    }

    #[test]
    fn a_bird_from_a_short_file_is_exactly_the_same() {
        let pixels = RgbaImage::from_pixel(333, 217, Rgba([90, 130, 170, 255]));
        let part = |left: f32, top: f32, confidence: f32| {
            let size = Point::new(61.234_56, 47.891_23);
            let corner = Point::new(left, top);
            let area = Rect::around([corner, corner + size]);
            Part { area, confidence }
        };
        let third = |k: usize| k as f32 * 7.0 / 3.0;
        let marks = std::array::from_fn(|k| crate::joints::Mark {
            at: Point::new(third(k), 200.0 - third(k)),
            seen: third(k) - 9.0,
            sure: third(k) / 40.0,
        });
        let about = About {
            head: Some(part(200.123_45, 20.987_65, 0.876_54)),
            eyes: vec![part(231.777_77, 31.333_33, 0.666_66)],
            head_angle: Some(-17.345_67),
            body_angle: Some(341.987_65),
            detail: Some(8.765_43),
            part: Some(part(0.123_456_7, 0.765_432_1, 0.0).area),
            pose_sure: Some(0.987_654),
            joints: Some(Joints::from_marks(marks)),
            ..About::default()
        };
        let bird = Bird::new(pixels.clone(), about).unwrap();
        let text = serde_json::to_string(&bird.about).unwrap();
        // 200.1 and not 200.12345
        let digits = text.split(|c: char| !c.is_ascii_digit());
        assert!(digits.clone().all(|digits| digits.len() <= 5), "{text}");
        let again = Bird::new(pixels, serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(again.about, bird.about);
        assert_eq!((again.head, again.gaze), (bird.head, bird.gaze));
        assert_eq!(again.face, bird.face);
    }

    #[test]
    fn a_pose_is_kept_and_older_files_can_be_read() {
        let about = About {
            pose: Some(Pose::InWater),
            habitat: Some(Habitat::OpenWater),
            detail: Some(9.7),
            ..About::default()
        };
        let text = serde_json::to_string(&about).unwrap();
        assert!(text.contains(r#""pose":"in_water""#) && !text.contains("is_flying"));
        let read = |text: &str| serde_json::from_str::<About>(text).unwrap();
        assert_eq!(read(&text), about);
        for (text, pose) in [
            ("{}", None),
            (r#"{"pose":null,"body_angle":3}"#, None),
            (r#"{"is_flying":false}"#, None),
            (r#"{"is_flying":null}"#, None),
            (r#"{"is_flying":true}"#, Some(Pose::Flying)),
            (
                r#"{"is_flying":false,"pose":"on_ground"}"#,
                Some(Pose::OnGround),
            ),
        ] {
            assert_eq!(read(text).pose, pose, "{text}");
        }
    }
}
