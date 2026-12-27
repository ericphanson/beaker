//! Arranging birds on a canvas by their outlines.
//!
//! The birds are packed round the centre, large ones first. Then each in turn grows a little, if
//! there is room, and moves to where its neighbours press on it least, a few times over. This is
//! done several times with slightly different sizes, and the fullest canvas wins.
//!
//! Pairs are `[across, down]`; the four sides are left, top, right and bottom, so that the sides of
//! `axis` are `axis` and `axis + 2`.

use std::array::from_fn;

use anyhow::Result;
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{PixelType, Resizer};
use image::imageops::{crop_imm, overlay};
use image::{GrayImage, Luma, RgbImage, RgbaImage};
use imageproc::distance_transform::{euclidean_squared_distance_transform, Norm};
use imageproc::morphology::dilate;
use imageproc::region_labelling::{connected_components, Connectivity};
use moxcms::{CmsError, ColorProfile, Layout, TransformOptions};
use rayon::prelude::*;

use crate::cutout::{bounds, cut, Cutter};
use crate::detector;
use crate::geometry::PixelRect;
use crate::photo::Photo;
use crate::watch::{Event, Watch};

/// What spans less than this share of the box of the bird is something else, such as a toy next to
/// it.
const LEAST_SPAN: f32 = 0.25;
/// A bird is kept with at most this many times the pixels that each has on average on the canvas.
const SPARE: f32 = 6.0;

/// The space between birds, as a share of the side of the square that each bird has on average, or
/// of the shorter side of the canvas if that is less.
const GAP: f32 = 0.05;
/// Grid cells along the side of that square, and the fewest along that of the canvas.
const CELLS: [f32; 2] = [60.0, 200.0];
/// How far a bird moves at once, in cells.
const STEP: i32 = 5;
/// Arrangements to choose from, and how much the sizes differ between them.
const TRIES: u64 = 8;
const VARIETY: f32 = 0.1;
/// How much a bird is drawn to the side from which it looks inwards, compared with the centre.
const INWARD: f32 = 0.3;
/// How much both draw a growing bird, which its nearest neighbours push away with about 1.
const PULL: f32 = 0.05;
/// Steps of growth, the size of one, and how much more than the others a bird may grow in all.
const ROUNDS: u32 = 15;
const GROWTH: f32 = 1.03;
const EXTRA: f32 = 1.35;
/// A bird that would have to be enlarged by more than this to match the others is left out.
const TOO_SMALL: f32 = 2.5;

/// Opacity that counts as part of a bird: a tenth can hardly be seen.
const VISIBLE: u8 = 25;
/// Longest side of `Shape::mask`.
const OUTLINE: f32 = 256.0;
/// Below the first opacity there is haze, not bird, and above the second there is only bird.
const LEVELS: [f32; 2] = [0.35, 0.8];
/// A piece that stands apart and has less than this share of the bird is a leaf or a twig. Larger
/// ones are the tail, or a wing, behind a branch.
const SPECK: f32 = 0.03;
/// How far soft edges reach out from solid parts, in pixels of the reduced picture.
const SOFT: u8 = 3;
/// Along the edge of the photo, a bird is cut off over more than this share of its length.
const CUT_AT_EDGE: f32 = 0.05;
/// So is one that ends in a straight line of this share elsewhere: the model saw no more of it.
const CUT_ELSEWHERE: f32 = 0.35;

/// A bird, or some that overlap, without the photo round it.
pub struct Cut {
    pixels: RgbaImage,
    shape: Shape,
    birds: usize,
}

/// Many birds on one canvas, which is clear between them.
pub struct Picture {
    pub pixels: RgbaImage,
    pub birds: usize,
    /// For each photo, where its birds are, and why others are left out.
    pub photos: Vec<(Vec<PixelRect>, Vec<String>)>,
}

/// Cuts the birds out of a photo. `None` for some that do not stand out.
#[cfg(not(target_arch = "wasm32"))]
pub fn cut_out(
    photo: &Photo,
    birds: &[detector::Bird],
    cutter: &Cutter,
) -> Result<Vec<Option<Cut>>> {
    crate::ask::now(cut_out_async(photo, birds, cutter))
}

/// `cut_out` for a browser, where running a model does not block.
pub async fn cut_out_async(
    photo: &Photo,
    birds: &[detector::Bird],
    cutter: &Cutter,
) -> Result<Vec<Option<Cut>>> {
    let mut cuts = Vec::new();
    for group in groups(birds, photo.alpha.is_some()) {
        cuts.push(cut_group(photo, &group, cutter).await?);
    }
    Ok(cuts)
}

/// Arranges what was cut out of each photo on a canvas of this size, or on a smaller one if the birds
/// have too few pixels. Another `seed` gives another arrangement.
pub fn compose(
    photos: &[Vec<Option<Cut>>],
    size: [u32; 2],
    seed: u64,
    watch: &Watch,
) -> Result<Picture> {
    let cuts = photos.iter().flatten().flatten();
    let collage = arrange(
        &Vec::from_iter(cuts.map(|cut| cut.shape.clone())),
        size,
        seed,
        watch,
    )?;
    let [width, height] = collage.size;
    let mut pixels = RgbaImage::new(width, height);
    let mut birds = 0;
    let mut all_places = collage.places.into_iter();
    let mut show = |cuts: &Vec<Option<Cut>>| {
        let (mut places, mut left_out) = (Vec::new(), Vec::new());
        for cut in cuts {
            let Some(cut) = cut else {
                left_out.push("does not stand out from the background".to_string());
                continue;
            };
            match all_places.next().expect("each shape has a place") {
                Ok(place) => {
                    let bird = resized(&cut.pixels, [place.width, place.height])?;
                    overlay(&mut pixels, &bird, place.x.into(), place.y.into());
                    places.push(place);
                    birds += cut.birds;
                }
                Err(LeftOut::Small) => {
                    let [width, height] = cut.shape.size;
                    left_out.push(format!(
                        "too small beside the others ({width} x {height} pixels)"
                    ));
                }
                Err(LeftOut::Cut) => left_out.push(
                    "cut off by the edge of the photo, and no room at the edge of the collage"
                        .to_string(),
                ),
            }
        }
        Ok((places, left_out))
    };
    let photos = photos.iter().map(&mut show).collect::<Result<_>>()?;
    Ok(Picture {
        pixels,
        birds,
        photos,
    })
}

/// The birds, together where their boxes overlap, or all together. Those less than half as long as
/// the largest are in the background and stay there.
fn groups(birds: &[detector::Bird], all_together: bool) -> Vec<Vec<&detector::Bird>> {
    let area = |bird: &detector::Bird| bird.body.bbox.area();
    let largest = birds.iter().map(area).fold(0.0, f32::max);
    let birds = birds.iter().filter(|bird| area(bird) >= largest / 4.0);
    if all_together {
        return vec![birds.collect()];
    }
    let mut groups: Vec<Vec<&detector::Bird>> = Vec::new();
    for bird in birds {
        let overlaps =
            |other: &&detector::Bird| other.body.bbox.intersection(&bird.body.bbox) > 0.0;
        let (near, apart): (Vec<_>, Vec<_>) =
            (groups.into_iter()).partition(|group| group.iter().any(overlaps));
        groups = apart;
        groups.push(near.into_iter().flatten().chain([bird]).collect());
    }
    groups
}

/// Cuts out some birds, or takes all that a ready cutout shows. `None` if they are not clear.
async fn cut_group(
    photo: &Photo,
    birds: &[&detector::Bird],
    cutter: &Cutter,
) -> Result<Option<Cut>> {
    let (width, height) = photo.pixels.dimensions();
    let mut least = 0.0;
    let ready = photo.with_alpha().zip(photo.alpha.clone());
    let (pixels, mask) = if let Some((pixels, alpha)) = ready {
        (pixels, alpha)
    } else {
        let boxes = Vec::from_iter(birds.iter().map(|bird| bird.body.bbox));
        least = LEAST_SPAN * boxes.iter().map(|b| b.area()).sum::<f32>();
        let mut mask = cutter.mask_async(photo, Some(&boxes)).await?;
        (cut_tidily(&photo.pixels, &mut mask), mask)
    };
    let is_clear = |span: &PixelRect| span.width as f32 * span.height as f32 >= least;
    let Some(bounds) = bounds(&mask, VISIBLE).filter(is_clear) else {
        return Ok(None);
    };
    let PixelRect { x, y, .. } = bounds;
    let at_edge = [
        x <= 2,
        y <= 2,
        x + bounds.width + 2 >= width,
        y + bounds.height + 2 >= height,
    ];
    // The edges of a trimmed cutout say nothing about the photo.
    let is_trimmed = photo.alpha.is_some() && at_edge == [true; 4];
    let angles = birds.iter().filter_map(|bird| {
        let head = bird.head.and_then(|head| head.angle_degrees);
        head.or(bird.body.angle_degrees)
    });
    let right: f32 = angles.map(|angle| angle.to_radians().cos()).sum();
    // The detector may see no bird in a ready cutout.
    let together = birds.len().max(1);

    let mut pixels = crop_imm(&pixels, x, y, bounds.width, bounds.height).to_image();
    let shape = Shape::new(
        &pixels,
        at_edge.map(|at_edge| at_edge && !is_trimmed),
        right / together as f32,
    );
    if let Some(profile) = &photo.icc_profile {
        to_srgb(&mut pixels, profile).unwrap_or_else(|error| {
            let photo = photo.path.display();
            log::warn!("{photo}: colours may be off, as its colour profile does not work: {error}")
        });
    }
    Ok(Some(Cut {
        pixels,
        shape,
        birds: together,
    }))
}

/// Photos of different cameras meet in one picture, which can have only one profile.
fn to_srgb(pixels: &mut RgbaImage, profile: &[u8]) -> Result<(), CmsError> {
    let profile = ColorProfile::new_from_slice(profile)?;
    let (rgba, srgb) = (Layout::Rgba, ColorProfile::new_srgb());
    let transform =
        profile.create_transform_8bit(rgba, &srgb, rgba, TransformOptions::default())?;
    transform.transform(&pixels.clone(), pixels)
}

/// Shrinks the birds that have many more pixels than the canvas has for each.
pub fn save_memory(photos: &mut [Vec<Option<Cut>>], [width, height]: [u32; 2]) -> Result<()> {
    let count = photos.iter().flatten().flatten().count();
    let most = SPARE * width as f32 * height as f32 / count as f32;
    for Cut { pixels, shape, .. } in photos.iter_mut().flatten().flatten() {
        let [width, height] = shape.size;
        let times = (width as f32 * height as f32 / most).sqrt();
        // Not a little after each photo.
        if times > 1.5 {
            shape.size = [width, height].map(|side| ((side as f32 / times) as u32).max(1));
            *pixels = resized(pixels, shape.size)?;
        }
    }
    Ok(())
}

fn resized(pixels: &RgbaImage, [width, height]: [u32; 2]) -> Result<RgbaImage> {
    let from = ImageRef::new(pixels.width(), pixels.height(), pixels, PixelType::U8x4)?;
    let mut to = Image::new(width, height, PixelType::U8x4);
    // By default this weighs colours by opacity.
    Resizer::new().resize(&from, &mut to, None)?;
    Ok(RgbaImage::from_raw(width, height, to.into_vec()).expect("four bytes per pixel"))
}

/// A bird to place.
#[derive(Debug, Clone)]
struct Shape {
    /// Not 0 where the bird is. A reduced picture.
    mask: GrayImage,
    /// The share of its box that the bird fills.
    fill: f32,
    /// Width and height of the bird in pixels. It never gets larger than this.
    size: [u32; 2],
    /// From -1, looking left, to 1, looking right.
    facing: f32,
    /// The sides on which it is cut off.
    cut: [bool; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeftOut {
    /// It has too few pixels.
    Small,
    /// It is cut off, and there is no room at that edge of the canvas.
    Cut,
}

#[derive(Debug, Clone, Default, PartialEq)]
struct Collage {
    /// As asked for, or smaller if the birds have too few pixels.
    size: [u32; 2],
    /// Where each shape goes.
    places: Vec<Result<PixelRect, LeftOut>>,
}

/// Cuts out the bird that a mask shows, and tidies the mask.
fn cut_tidily(photo: &RgbImage, alpha: &mut GrayImage) -> RgbaImage {
    // First, as a harder edge hides which colours are partly those of the background.
    let mut cutout = cut(photo, alpha);
    tidy(alpha);
    for (pixel, alpha) in cutout.pixels_mut().zip(alpha.iter()) {
        pixel.0[3] = *alpha;
    }
    cutout
}

/// Clears haze, and specks that stand apart.
fn tidy(alpha: &mut GrayImage) {
    let [dark, light] = LEVELS;
    for a in alpha.iter_mut() {
        *a = ((f32::from(*a) / 255.0 - dark) / (light - dark) * 255.0) as u8;
    }
    let (width, height) = alpha.dimensions();
    let solid = reduced([width, height], |x, y| alpha.get_pixel(x, y).0[0] >= 128);
    let pieces = connected_components(&solid, Connectivity::Eight, Luma([0]));
    let mut sizes = vec![0; pieces.iter().max().map_or(0, |last| *last as usize) + 1];
    pieces.iter().for_each(|&piece| sizes[piece as usize] += 1);
    sizes[0] = 0;
    let least = SPECK * sizes.iter().sum::<i32>() as f32;
    let bird = GrayImage::from_fn(solid.width(), solid.height(), |x, y| {
        let size = sizes[pieces.get_pixel(x, y).0[0] as usize];
        Luma([if size as f32 > least { 255 } else { 0 }])
    });
    let near = dilate(&bird, Norm::LInf, SOFT);
    for (x, y, a) in alpha.enumerate_pixels_mut() {
        let (x, y) = (x * near.width() / width, y * near.height() / height);
        a.0[0] = a.0[0].min(near.get_pixel(x, y).0[0]);
    }
}

/// A small picture of where the bird is, with its thin parts.
fn reduced([width, height]: [u32; 2], is_bird: impl Fn(u32, u32) -> bool) -> GrayImage {
    let share = (OUTLINE / width.max(height) as f32).min(1.0);
    let [columns, rows] = [width, height].map(|side| (side as f32 * share).ceil() as u32);
    let mut small = GrayImage::new(columns, rows);
    for y in 0..height {
        for x in (0..width).filter(|&x| is_bird(x, y)) {
            small.put_pixel(x * columns / width, y * rows / height, Luma([255]));
        }
    }
    small
}

impl Shape {
    /// `cutout` is trimmed to the bird, and `at_edge` says on which sides that is the edge of the
    /// photo.
    fn new(cutout: &RgbaImage, at_edge: [bool; 4], facing: f32) -> Self {
        let (width, height) = cutout.dimensions();
        let longest = width.max(height) as f32;
        let is_bird = |x, y| cutout.get_pixel(x, y).0[3] >= VISIBLE;
        let visible = cutout.pixels().filter(|p| p.0[3] >= VISIBLE).count();
        // A line along each side, a little inside, as the outermost pixels may be soft.
        let lines = [
            (2.min(width - 1), 0, 1, height),
            (0, 2.min(height - 1), width, 1),
            (width.saturating_sub(3), 0, 1, height),
            (0, height.saturating_sub(3), width, 1),
        ];
        let is_cut = |side: usize| {
            let (x, y, width, height) = lines[side];
            let line = crop_imm(cutout, x, y, width, height).to_image();
            let solid = line.pixels().filter(|p| p.0[3] >= 128).count() as f32;
            let least = if at_edge[side] {
                CUT_AT_EDGE
            } else {
                CUT_ELSEWHERE
            };
            solid > longest * least
        };
        Self {
            mask: reduced([width, height], is_bird),
            fill: visible as f32 / (width as f32 * height as f32),
            size: [width, height],
            facing,
            cut: from_fn(is_cut),
        }
    }

    fn area(&self) -> f32 {
        self.fill * self.size[0] as f32 * self.size[1] as f32
    }

    /// How large it looks, as a length in its pixels. Long tails and wings count, but not in full.
    fn look(&self) -> f32 {
        let longest = self.size[0].max(self.size[1]) as f32;
        self.area().sqrt().powf(0.6) * (longest / 2.0).powf(0.4)
    }
}

/// Finds a place for each shape. The same arguments give the same places; another `seed` gives
/// others.
fn arrange(shapes: &[Shape], canvas: [u32; 2], seed: u64, watch: &Watch) -> Result<Collage> {
    if shapes.is_empty() {
        return Ok(Collage::default());
    }
    watch.tell(Event::Arranging);
    let usual = median(shapes.iter().map(Shape::look));
    let birds = shapes.iter().enumerate().map(|(index, shape)| Bird {
        index,
        shape,
        even: (shape.look() / usual).sqrt().clamp(0.7, 1.5) / shape.look(),
        scale: 0.0,
        stamp: Stamp::default(),
        at: [0; 2],
    });
    let mut birds: Vec<Bird> = birds.collect();
    let area = |bird: &Bird| bird.shape.area() * bird.even * bird.even;
    // A guess at how much of the canvas birds will cover, by their number.
    let cover = (0.52 - 0.35 / (birds.len() as f32).sqrt()).max(0.3);
    let canvas = canvas.map(|side| side as f32);
    let common = (cover * canvas[0] * canvas[1] / birds.iter().map(area).sum::<f32>()).sqrt();
    // At least half of the birds must have enough pixels.
    let usual = median(birds.iter().map(|bird| bird.even));
    let shrink = (1.0 / (common * usual)).min(1.0);
    let (common, size) = (common * shrink, canvas.map(|side| side * shrink));

    let mut places = vec![Err(LeftOut::Cut); shapes.len()];
    birds.retain(|bird| {
        let is_small = bird.even * common > TOO_SMALL;
        if is_small {
            places[bird.index] = Err(LeftOut::Small);
        }
        let [left, top, right, bottom] = bird.shape.cut;
        !(is_small || left && right || top && bottom)
    });
    // Those with the least choice come first, and then the largest.
    birds.sort_by(|a, b| area(b).total_cmp(&area(a)));
    birds.sort_by_key(|bird| !bird.is_cut());
    // Cut birds that find no room at their edge stay out.
    let table = Table::new(size, birds.len());
    while let Some(stuck) = table.pack(&mut birds, common) {
        if !birds[stuck].is_cut() {
            break;
        }
        birds.remove(stuck);
    }
    let table = Table::new(size, birds.len());

    let tries: Vec<_> = (0..TRIES)
        .into_par_iter()
        .map(|k| {
            watch.check()?;
            let seed = seed.wrapping_mul(TRIES).wrapping_add(k);
            Ok(attempt(table.clone(), birds.clone(), common, seed))
        })
        .collect::<Result<_>>()?;
    let fullest = tries.into_iter().max_by_key(|(covered, _)| *covered);
    let (_, birds) = fullest.expect("there are some tries");

    // The cover was a guess: the canvas may be larger if no bird is as large as it could be.
    let largest = birds.iter().map(|bird| bird.scale).fold(1e-3, f32::max);
    let zoom = (1.0 / largest).min(1.0 / shrink).max(1.0);
    let size = size.map(|side| ((side * zoom).round() as u32).max(1));
    for bird in birds {
        let [(x, width), (y, height)] = from_fn(|axis| {
            let side = bird.shape.size[axis] as f32 * bird.scale * zoom;
            let side = (side as u32).clamp(1, size[axis]);
            let last = size[axis] - side;
            let at = (bird.at[axis] as f32 * table.cell * zoom).round() as u32;
            // Exactly, where the edge of the canvas is that of the photo.
            let is_last = bird.shape.cut[axis + 2];
            (if is_last { last } else { at.min(last) }, side)
        });
        places[bird.index] = Ok(PixelRect {
            x,
            y,
            width,
            height,
        });
    }
    Ok(Collage { size, places })
}

fn median(values: impl Iterator<Item = f32>) -> f32 {
    let mut values: Vec<f32> = values.collect();
    values.sort_by(f32::total_cmp);
    values[values.len() / 2]
}

/// One arrangement, and how many cells it covers.
fn attempt<'a>(
    mut table: Table,
    mut birds: Vec<Bird<'a>>,
    guess: f32,
    seed: u64,
) -> (usize, Vec<Bird<'a>>) {
    for (k, bird) in birds.iter_mut().enumerate() {
        bird.even *= 1.0 + VARIETY * dice(seed.wrapping_add((k as u64) << 40));
    }
    // The largest common scale at which there is room for all. The last ones tried make each a dot.
    let (mut common, mut step, mut packed) = (0.0, 0.8 * guess, Vec::new());
    for _ in 0..8 {
        if table.pack(&mut birds, common + step).is_none() {
            (common, packed) = (common + step, birds.clone());
        }
        step /= 2.0;
    }
    birds = packed;
    birds.iter().for_each(|bird| table.mark(bird, 1));
    for _ in 0..ROUNDS {
        for bird in &mut birds {
            let now = bird.scale / bird.even;
            if !table.fit(bird, (now * GROWTH).min(common * EXTRA)) {
                table.fit(bird, now);
            }
        }
    }
    let covered = table.birds.iter().filter(|&&cell| cell > 0).count();
    (covered, birds)
}

/// From -1 to 1, in a way that looks random and is the same in each run (SplitMix64).
fn dice(n: u64) -> f32 {
    let z = n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1_u32 << 23) as f32 - 1.0
}

/// The cells that a bird touches at some size.
#[derive(Clone, Default)]
struct Stamp {
    size: [i32; 2],
    cells: Vec<[i32; 2]>,
    /// Cells of the outline, and some inside, that stand for all when distances are measured.
    probes: Vec<[i32; 2]>,
}

impl Stamp {
    fn new(mask: &GrayImage, size: [f32; 2]) -> Self {
        let [columns, rows] = size.map(|side| side.ceil().max(1.0) as u32);
        // The part of the mask under a cell.
        let under = |cell: u32, side: f32, all: u32| {
            let each = all as f32 / side;
            let first = ((cell as f32 * each) as u32).min(all - 1);
            first..(((cell + 1) as f32 * each).ceil() as u32).clamp(first + 1, all)
        };
        let grid = GrayImage::from_fn(columns, rows, |x, y| {
            let is_on = |v| under(x, size[0], mask.width()).any(|u| mask.get_pixel(u, v).0[0] > 0);
            Luma([under(y, size[1], mask.height()).any(is_on).into()])
        });
        let is_on = |x: i32, y: i32| is_set(&grid, x, y);
        let is_probe = |&[x, y]: &[i32; 2]| {
            let around = [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]];
            x % 4 == 0 && y % 4 == 0 || !around.iter().all(|&[x, y]| is_on(x, y))
        };
        let cells = grid.enumerate_pixels().filter(|(_, _, p)| p.0[0] > 0);
        let cells: Vec<[i32; 2]> = cells.map(|(x, y, _)| [x as i32, y as i32]).collect();
        Self {
            size: [columns as i32, rows as i32],
            probes: cells.iter().copied().filter(is_probe).collect(),
            cells,
        }
    }
}

/// Whether a cell is in the grid and not 0.
fn is_set(grid: &GrayImage, x: i32, y: i32) -> bool {
    grid.get_pixel_checked(x as u32, y as u32)
        .is_some_and(|cell| cell.0[0] > 0)
}

/// A bird on the table.
#[derive(Clone)]
struct Bird<'a> {
    /// Its number among all shapes.
    index: usize,
    shape: &'a Shape,
    /// The scale at which it looks as large as the others, up to a common factor.
    even: f32,
    scale: f32,
    stamp: Stamp,
    /// The cell of its top left corner.
    at: [i32; 2],
}

impl Bird<'_> {
    fn is_cut(&self) -> bool {
        self.shape.cut != [false; 4]
    }

    /// Gives it a new size, but none larger than in the photo or than the table, with its centre
    /// where it was, if there is room.
    fn resize(&mut self, common: f32, table: &Table) {
        let [across, down] = from_fn(|axis| {
            let room = (table.size[axis] as f32 - 4.0 * table.gap).max(1.0);
            room * table.cell / self.shape.size[axis] as f32
        });
        self.scale = (common * self.even).min(1.0).min(across).min(down);
        let old = self.stamp.size;
        let size = self.shape.size.map(|side| side as f32 * self.scale);
        self.stamp = Stamp::new(&self.shape.mask, size.map(|side| side / table.cell));
        let room = table.room(self);
        self.at = from_fn(|axis| {
            let at = self.at[axis] + (old[axis] - self.stamp.size[axis]) / 2;
            at.clamp(room[axis][0], room[axis][1])
        });
    }

    /// How far it is from the centre if it is at `at`, 1 being the middle of an edge, and more so
    /// where it looks to the outside.
    fn distance(&self, at: [i32; 2], table: &Table) -> f32 {
        let [x, y]: [f32; 2] = from_fn(|axis| {
            (2 * at[axis] + self.stamp.size[axis]) as f32 / table.size[axis] as f32 - 1.0
        });
        (x * x + y * y).sqrt() + INWARD * x * self.shape.facing
    }
}

/// The canvas as a grid of cells.
#[derive(Clone)]
struct Table {
    size: [i32; 2],
    /// Side of a cell in pixels.
    cell: f32,
    /// Free cells between birds. There are at least twice as many at the edges.
    gap: f32,
    /// Not 0 where a bird is.
    birds: GrayImage,
}

/// First and last.
type Span = [i32; 2];

impl Table {
    fn new(size: [f32; 2], birds: usize) -> Self {
        let area = size[0] * size[1];
        let share = (area / birds.max(1) as f32).sqrt();
        let share = share.min(size[0]).min(size[1]);
        let cell = (share / CELLS[0]).min(area.sqrt() / CELLS[1]);
        let size = size.map(|side| (side / cell).round() as u32);
        Self {
            size: size.map(|side| side as i32),
            cell,
            gap: GAP * share / cell,
            birds: GrayImage::new(size[0], size[1]),
        }
    }

    /// Where the left and the top of a bird may be.
    fn room(&self, bird: &Bird) -> [Span; 2] {
        from_fn(|axis| {
            let last = (self.size[axis] - bird.stamp.size[axis]).max(0);
            let margin = (self.gap as i32 * 2).min(last / 2);
            match (bird.shape.cut[axis], bird.shape.cut[axis + 2]) {
                (true, _) => [0, 0],
                (_, true) => [last, last],
                _ => [margin, last - margin],
            }
        })
    }

    /// Puts a bird on the table (1) or takes it off (0).
    fn mark(&mut self, bird: &Bird, value: u8) {
        for [x, y] in &bird.stamp.cells {
            let (x, y) = (x + bird.at[0], y + bird.at[1]);
            self.birds.put_pixel(x as u32, y as u32, Luma([value]));
        }
    }

    /// Places the birds, each as near to the centre as it can be, as if the table were empty, until
    /// there is no room for one. Returns its position among them.
    fn pack(&self, birds: &mut [Bird], common: f32) -> Option<usize> {
        // Cells on birds or too near to them.
        let mut taken = GrayImage::new(self.birds.width(), self.birds.height());
        let reach = self.gap.ceil() as i32;
        let near: Vec<[i32; 2]> = (-reach..=reach)
            .flat_map(|y| (-reach..=reach).map(move |x| [x, y]))
            .filter(|[x, y]| ((x * x + y * y) as f32) < self.gap * self.gap)
            .collect();
        birds.iter_mut().position(|bird| {
            bird.resize(common, self);
            let best = cheapest(self.room(bird), 2, |at, least| {
                let cost = bird.distance(at, self);
                let is_taken = |[x, y]: &[i32; 2]| is_set(&taken, at[0] + x, at[1] + y);
                if cost < least && !bird.stamp.probes.iter().any(is_taken) {
                    cost
                } else {
                    f32::INFINITY
                }
            });
            bird.at = best.1;
            for [x, y] in &bird.stamp.probes {
                for [dx, dy] in &near {
                    let (x, y) = (x + dx + bird.at[0], y + dy + bird.at[1]);
                    if let Some(cell) = taken.get_pixel_mut_checked(x as u32, y as u32) {
                        cell.0[0] = 1;
                    }
                }
            }
            best.0 == f32::INFINITY
        })
    }

    /// Resizes a bird and moves it a little, to where its neighbours press on it least. If they are
    /// too near there, all stays as it was.
    fn fit(&mut self, bird: &mut Bird, common: f32) -> bool {
        self.mark(bird, 0);
        let mut new = bird.clone();
        new.resize(common, self);
        let room = self.room(&new);
        let spans: [Span; 2] = from_fn(|axis| {
            let ([first, last], at) = (room[axis], new.at[axis]);
            [(at - STEP).max(first), (at + STEP).min(last)]
        });
        let reach = (self.gap * 3.0) as i32;
        let [xs, ys] = from_fn(|axis| {
            let [first, last] = spans[axis];
            [first - reach, last + new.stamp.size[axis] + reach]
        });
        let distances = self.distances([xs, ys], new.shape.cut);
        let probes = |[x, y]: [i32; 2]| {
            let (x, y) = (x - xs[0], y - ys[0]);
            let probes = new.stamp.probes.iter();
            probes.map(move |[dx, dy]| ((y + dy) * (xs[1] - xs[0]) + x + dx) as usize)
        };
        let push = |distance: &f32| {
            let near = self.gap / (distance + self.gap / 2.0);
            near * near + if *distance < 1.0 { 20.0 } else { 0.0 }
        };
        let push: Vec<f32> = distances.iter().map(push).collect();
        let best = cheapest(spans, 1, |at, _| {
            let sum: f32 = probes(at).map(|k| push[k]).sum();
            sum / new.stamp.probes.len() as f32 + PULL * new.distance(at, self)
        });
        let nearest = probes(best.1).map(|k| distances[k]);
        let fits = nearest.fold(f32::INFINITY, f32::min) >= self.gap;
        if fits {
            new.at = best.1;
            *bird = new;
        }
        self.mark(bird, 1);
        fits
    }

    /// The distance from each cell in a part of the table, row by row, to the nearest bird, or to
    /// the margin on the sides where this bird is not `cut`.
    fn distances(&self, [xs, ys]: [Span; 2], cut: [bool; 4]) -> Vec<f32> {
        let margin = self.gap as i32;
        let is_free = |at: i32, axis: usize| {
            (cut[axis] || at >= margin) && (cut[axis + 2] || at < self.size[axis] - margin)
        };
        let [columns, rows] = [xs, ys].map(|[first, last]| (last - first) as u32);
        let part = GrayImage::from_fn(columns, rows, |x, y| {
            let (x, y) = (xs[0] + x as i32, ys[0] + y as i32);
            Luma([u8::from(
                is_set(&self.birds, x, y) || !is_free(x, 0) || !is_free(y, 1),
            )])
        });
        let squares = euclidean_squared_distance_transform(&part);
        squares.iter().map(|square| square.sqrt() as f32).collect()
    }
}

/// The place with the least cost, and that cost. `cost` also gets the least so far.
fn cheapest(
    [xs, ys]: [Span; 2],
    step: usize,
    cost: impl Fn([i32; 2], f32) -> f32,
) -> (f32, [i32; 2]) {
    let mut best = (f32::INFINITY, [xs[0], ys[0]]);
    for y in (ys[0]..=ys[1]).step_by(step) {
        for x in (xs[0]..=xs[1]).step_by(step) {
            let cost = cost([x, y], best.0);
            if cost < best.0 {
                best = (cost, [x, y]);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, Rgba};

    const CANVAS: [u32; 2] = [900, 600];

    fn arrange(shapes: &[Shape], canvas: [u32; 2], seed: u64) -> Collage {
        super::arrange(shapes, canvas, seed, &Watch::default()).unwrap()
    }

    /// A leaning bird with a round body and a thin tail to the left.
    fn bird(length: u32, facing: f32) -> Shape {
        let size = length as f32;
        let cutout = RgbaImage::from_fn(length, length * 2 / 3, |x, y| {
            let (x, y) = (x as f32 / size, y as f32 / size);
            let body = (x - 0.7).hypot((y - 0.3) * 1.2) < 0.3;
            let tail = x < 0.7 && (y - (0.6 - x * 0.4)).abs() < 0.04;
            Rgba([0, 0, 0, if body || tail { 255 } else { 0 }])
        });
        Shape::new(&cutout, [false; 4], facing)
    }

    /// Checks what holds for every collage and returns the places.
    fn places(shapes: &[Shape], canvas: [u32; 2]) -> Vec<PixelRect> {
        let collage = arrange(shapes, canvas, 0);
        assert_eq!(collage, arrange(shapes, canvas, 0));
        let mut covered = GrayImage::new(collage.size[0], collage.size[1]);
        let mut places = Vec::new();
        for (shape, place) in shapes.iter().zip(&collage.places) {
            let place = place.unwrap();
            assert!(place.width <= shape.size[0], "enlarged");
            for y in 0..place.height {
                for x in 0..place.width {
                    let (width, height) = shape.mask.dimensions();
                    let (u, v) = (x * width / place.width, y * height / place.height);
                    if shape.mask.get_pixel(u, v).0[0] > 0 {
                        let pixel = covered.get_pixel_mut(place.x + x, place.y + y);
                        assert_eq!(pixel.0[0], 0, "birds overlap at {x}, {y} of {place:?}");
                        pixel.0[0] = 255;
                    }
                }
            }
            places.push(place);
        }
        places
    }

    #[test]
    fn birds_fill_the_canvas_and_never_overlap() {
        for (count, least) in [(1, 0.2), (2, 0.2), (5, 0.25), (40, 0.4)] {
            let shapes: Vec<Shape> = (0..count).map(|k| bird(900 + k * 20, 0.0)).collect();
            let places = places(&shapes, CANVAS);
            let area = |(place, shape): (&PixelRect, &Shape)| {
                shape.area() * (place.width as f32 / shape.size[0] as f32).powi(2)
            };
            let covered: f32 = places.iter().zip(&shapes).map(area).sum();
            let share = covered / (CANVAS[0] * CANVAS[1]) as f32;
            assert!(share > least, "{count} birds cover {share}");
            for place in places {
                assert!(place.x > 5 && place.x + place.width < CANVAS[0] - 5);
                assert!(place.y > 5 && place.y + place.height < CANVAS[1] - 5);
            }
        }
    }

    #[test]
    fn another_seed_gives_another_collage() {
        let shapes = vec![bird(800, 0.0); 6];
        assert_ne!(arrange(&shapes, CANVAS, 0), arrange(&shapes, CANVAS, 1));
    }

    #[test]
    fn the_canvas_shrinks_rather_than_birds_grow() {
        let shapes = vec![bird(60, 0.0); 6];
        assert!(places(&shapes, CANVAS).iter().any(|place| place.width > 50));
        let [width, height] = arrange(&shapes, CANVAS, 0).size;
        assert!(width < 300);
        assert!((width as f32 / height as f32 - 1.5).abs() < 0.02);
    }

    #[test]
    fn a_tiny_bird_is_left_out_and_the_others_are_not() {
        let mut shapes = vec![bird(800, 0.0); 6];
        shapes.push(bird(20, 0.0));
        let places = arrange(&shapes, CANVAS, 0).places;
        assert_eq!(places[6], Err(LeftOut::Small));
        assert!(places[..6].iter().all(|place| place.is_ok()));
    }

    #[test]
    fn birds_look_inwards() {
        let shapes = [bird(800, -1.0), bird(800, 1.0)];
        let places = places(&shapes, CANVAS);
        assert!(places[0].x > places[1].x);
    }

    #[test]
    fn cut_birds_sit_at_the_edge_that_cut_them() {
        let mut shapes = vec![bird(800, 0.0); 9];
        shapes[1].cut = [false, false, false, true];
        shapes[2].cut = [true, false, false, false];
        shapes[3].cut = [false, false, true, false];
        shapes[4].cut = [true, true, false, false];
        let placed = places(&shapes, CANVAS);
        assert_eq!(placed[1].y + placed[1].height, CANVAS[1]);
        assert_eq!(placed[2].x, 0);
        assert_eq!(placed[3].x + placed[3].width, CANVAS[0]);
        assert_eq!((placed[4].x, placed[4].y), (0, 0));
        // One bird to a corner, and none that is cut on opposite sides.
        shapes[5].cut = [true, true, false, false];
        shapes[6].cut = [true, false, true, false];
        let places = arrange(&shapes, CANVAS, 0).places;
        let left_out = places.iter().filter(|place| **place == Err(LeftOut::Cut));
        assert_eq!(left_out.count(), 2);
        assert_eq!(places[6], Err(LeftOut::Cut));
        // Nor does it matter if no bird is left.
        let places = arrange(&shapes[6..7], CANVAS, 0).places;
        assert_eq!(places, [Err(LeftOut::Cut)]);
    }

    #[test]
    fn a_long_cut_bird_gets_smaller_to_fit_its_edge() {
        let mut long = bird(1200, 0.0);
        long.size[1] = 300;
        long.cut = [false, false, false, true];
        let canvas = [400, 1200];
        let place = places(&[long], canvas)[0];
        assert!(place.width > 250, "{place:?}");
        assert_eq!(place.y + place.height, canvas[1]);
    }

    #[test]
    fn it_ends_when_birds_do_not_fit_even_as_dots() {
        let post = RgbaImage::from_pixel(5, 3540, Rgba([255; 4]));
        let mut post = Shape::new(&post, [false; 4], 0.0);
        post.cut = [false, false, false, true];
        assert_eq!(arrange(&vec![post; 18], [100, 6000], 0).places.len(), 18);
    }

    #[test]
    fn birds_fit_on_a_narrow_canvas() {
        for count in [1, 3] {
            for place in places(&vec![bird(800, 0.0); count], [6000, 100]) {
                assert!(place.height > 50, "{place:?}");
            }
        }
    }

    #[test]
    fn a_dark_bird_brings_no_bright_edge_from_the_sky() {
        // The edge gets softer from 100 on, over 20 pixels.
        let opacity = |x: u32| 255 - (x.clamp(100, 120) - 100) * 255 / 20;
        let photo = RgbImage::from_fn(200, 200, |x, _| Rgb([(255 - opacity(x)) as u8; 3]));
        let mut alpha = GrayImage::from_fn(200, 200, |x, _| Luma([opacity(x) as u8]));
        let cutout = cut_tidily(&photo, &mut alpha);
        let seen = cutout.pixels().filter(|p| p.0[3] > 0);
        let brightest = seen.map(|p| p.0[0]).max();
        assert!(brightest < Some(20), "{brightest:?}");
    }

    #[test]
    fn haze_and_specks_go_and_the_tail_behind_a_branch_stays() {
        // A bird, its tail, a speck, thick haze round it, and thin haze.
        let mut alpha = GrayImage::from_fn(600, 400, |x, y| {
            let in_box = |left, top, side| {
                (left..left + side).contains(&x) && (top..top + side).contains(&y)
            };
            Luma([match () {
                () if in_box(100, 100, 200) => 250,
                () if in_box(450, 100, 50) => 250,
                () if in_box(580, 380, 15) => 250,
                () if in_box(450, 250, 150) => 140,
                () if x < 100 => 70,
                () => 0,
            }])
        });
        tidy(&mut alpha);
        let at = |x, y| alpha.get_pixel(x, y).0[0];
        assert_eq!((at(150, 150), at(475, 125)), (255, 255));
        assert_eq!((at(50, 150), at(585, 385), at(500, 320)), (0, 0, 0));
    }

    #[test]
    fn straight_lines_are_cuts() {
        let half = RgbaImage::from_fn(200, 100, |x, y| {
            let distance = (x as f32 - 100.0).hypot(y as f32 - 100.0);
            Rgba([0, 0, 0, if distance < 100.0 { 255 } else { 0 }])
        });
        let shape = Shape::new(&half, [false; 4], 0.0);
        assert_eq!(shape.cut, [false, false, false, true]);
        let full = RgbaImage::from_pixel(9, 9, Rgba([255; 4]));
        assert_eq!(Shape::new(&full, [false; 4], 0.0).cut, [true; 4]);
        // The end of a tail is a cut only where the photo ends.
        assert_eq!(bird(200, 0.0).cut, [false; 4]);
    }
}
