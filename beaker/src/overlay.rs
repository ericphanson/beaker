//! Drawing boxes on a photo.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{PixelType, ResizeOptions, Resizer};
use image::{Rgb, RgbImage};
use imageproc::drawing::draw_text_mut;

use crate::detector::{Bird, Found};
use crate::geometry::{BBox, PixelRect};

const FONT: &[u8] = include_bytes!("../fonts/NotoSans-Regular.ttf");

// Four colours that differ for colour-blind eyes too, each drawn on a dark halo.
pub const BIRD: Rgb<u8> = Rgb([255, 214, 51]);
pub const HEAD: Rgb<u8> = Rgb([92, 200, 255]);
const EYE: Rgb<u8> = Rgb([255, 255, 255]);
const BEAK: Rgb<u8> = Rgb([255, 106, 77]);
const DARK: Rgb<u8> = Rgb([16, 16, 16]);

/// Line width and text height as shares of the picture's longer side.
const LINE: f32 = 0.0028;
const TEXT: f32 = 0.024;
/// Text next to a small bird shrinks to this share of the bird, but not below `SMALL_TEXT` of the
/// picture's longer side or `LEAST_TEXT` pixels.
const TEXT_OF_BIRD: f32 = 0.3;
const SMALL_TEXT: f32 = 0.014;
const LEAST_TEXT: f32 = 14.0;
/// A label may hide this share of one thing, or half as much of two.
const MOST_HIDDEN: f32 = 0.1;

type Point = (f32, f32);

/// A copy of the photo, at most `longest_side` pixels, with each bird's boxes, direction and label.
/// The first bird always has its label. Later ones, in a dense flock, go without if there is no room.
pub fn draw(pixels: &RgbImage, birds: &[Bird], labels: &[String], longest_side: u32) -> RgbImage {
    let mut picture = shrunk(pixels, longest_side);
    let longest = picture.width().max(picture.height()) as f32;
    let scale = longest / pixels.width().max(pixels.height()) as f32;
    let line = (longest * LINE).max(1.5);
    let on_picture = |b: BBox| BBox::new(b.x1 * scale, b.y1 * scale, b.x2 * scale, b.y2 * scale);

    let mut mark = |found: &Found, colour| {
        let bbox = on_picture(found.bbox);
        // Small boxes get thin lines, so that something of the bird can still be seen.
        let width = line.min(bbox.width().max(bbox.height()) / 25.0).max(1.5);
        stroke(&mut picture, &outline(&bbox), width, colour);
        if let Some(angle) = found.angle_degrees {
            stroke(&mut picture, &arrow(&bbox, angle, width), width, colour);
        }
    };
    for bird in birds {
        mark(&bird.body, BIRD);
    }
    for bird in birds {
        bird.head.iter().for_each(|head| mark(head, HEAD));
        bird.eyes.iter().for_each(|eye| mark(eye, EYE));
        bird.beak.iter().for_each(|beak| mark(beak, BEAK));
    }

    let font = FontRef::try_from_slice(FONT).expect("the font is part of the program");
    // Labels keep off the birds, their heads and each other.
    let mut taken: Vec<BBox> = birds
        .iter()
        .flat_map(|bird| [Some(bird.body), bird.head])
        .flatten()
        .map(|found| on_picture(found.bbox))
        .collect();
    let labelled = birds.iter().zip(labels);
    let labelled = labelled.filter(|(_, text)| !text.is_empty());
    for (i, (bird, text)) in labelled.enumerate() {
        let bbox = on_picture(bird.body.bbox);
        let height = (bbox.width().max(bbox.height()) * TEXT_OF_BIRD)
            .clamp(longest * SMALL_TEXT, longest * TEXT)
            .max(LEAST_TEXT);
        let size = (text_width(&font, height, text) + height * 0.5, height * 1.1);
        let (plate, hidden) = place(&bbox, size, line * 1.5, picture.dimensions(), &taken);
        if i > 0 && hidden > MOST_HIDDEN {
            continue;
        }
        fill(&mut picture, &plate, DARK);
        let (x, y) = (plate.x1 + height * 0.25, plate.y1 + height * 0.05);
        draw_text_mut(&mut picture, BIRD, x as i32, y as i32, height, &font, text);
        taken.push(plate);
    }
    picture
}

/// The photo, made smaller if its longer side is above `longest_side`.
pub fn shrunk(pixels: &RgbImage, longest_side: u32) -> RgbImage {
    let (width, height) = pixels.dimensions();
    let longest = width.max(height);
    if longest <= longest_side {
        return pixels.clone();
    }
    let side = |s: u32| {
        ((f64::from(s) * f64::from(longest_side) / f64::from(longest)).round() as u32).max(1)
    };
    let all = PixelRect {
        x: 0,
        y: 0,
        width,
        height,
    };
    resized(pixels, all, side(width), side(height))
}

/// A part of the photo, scaled to `width` x `height` pixels.
pub fn resized(pixels: &RgbImage, part: PixelRect, width: u32, height: u32) -> RgbImage {
    let source = ImageRef::new(
        pixels.width(),
        pixels.height(),
        pixels.as_raw(),
        PixelType::U8x3,
    )
    .expect("the buffer of an image fits its size");
    let [x, y, part_width, part_height] = [part.x, part.y, part.width, part.height].map(f64::from);
    let options = ResizeOptions::new().crop(x, y, part_width, part_height);
    let mut target = Image::new(width, height, PixelType::U8x3);
    Resizer::new()
        .resize(&source, &mut target, &options)
        .expect("the part is inside the photo, and both images have three channels");
    RgbImage::from_raw(target.width(), target.height(), target.into_vec())
        .expect("the buffer of an image fits its size")
}

fn outline(b: &BBox) -> [(Point, Point); 4] {
    let corners = [(b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2)];
    std::array::from_fn(|i| (corners[i], corners[(i + 1) % 4]))
}

/// From the middle of the box towards its edge.
fn arrow(bbox: &BBox, angle: f32, line: f32) -> [(Point, Point); 3] {
    let (x, y) = bbox.center();
    let length = bbox.width().min(bbox.height()) * 0.4;
    let step = |(x, y): Point, degrees: f32, length: f32| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        (x + cos * length, y + sin * length)
    };
    let tip = step((x, y), angle, length);
    let barb = (line * 4.0).min(length * 0.6);
    [
        ((x, y), tip),
        (tip, step(tip, angle + 145.0, barb)),
        (tip, step(tip, angle - 145.0, barb)),
    ]
}

/// Lines with round ends and a dark halo.
fn stroke(picture: &mut RgbImage, lines: &[(Point, Point)], width: f32, colour: Rgb<u8>) {
    let halo = (width * 0.5).max(1.0);
    for (width, colour) in [(width + 2.0 * halo, DARK), (width, colour)] {
        for &(from, to) in lines {
            segment(picture, from, to, width / 2.0, colour);
        }
    }
}

/// Paints every pixel as far as it lies within `radius` of the line from `a` to `b`.
fn segment(picture: &mut RgbImage, a: Point, b: Point, radius: f32, colour: Rgb<u8>) {
    let reach = radius + 1.0;
    let area = BBox::new(
        a.0.min(b.0) - reach,
        a.1.min(b.1) - reach,
        a.0.max(b.0) + reach,
        a.1.max(b.1) + reach,
    );
    let Some(area) = area.pixels(picture.width(), picture.height()) else {
        return;
    };
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length_squared = (dx * dx + dy * dy).max(f32::MIN_POSITIVE);
    for y in area.y..area.y + area.height {
        for x in area.x..area.x + area.width {
            let (px, py) = (x as f32 + 0.5 - a.0, y as f32 + 0.5 - a.1);
            let along = ((px * dx + py * dy) / length_squared).clamp(0.0, 1.0);
            let distance = (px - along * dx).hypot(py - along * dy);
            blend(picture.get_pixel_mut(x, y), colour, radius + 0.5 - distance);
        }
    }
}

fn blend(pixel: &mut Rgb<u8>, colour: Rgb<u8>, opacity: f32) {
    let opacity = opacity.clamp(0.0, 1.0);
    for (value, new) in pixel.0.iter_mut().zip(colour.0) {
        *value = (f32::from(*value) * (1.0 - opacity) + f32::from(new) * opacity).round() as u8;
    }
}

fn fill(picture: &mut RgbImage, area: &BBox, colour: Rgb<u8>) {
    if let Some(area) = area.pixels(picture.width(), picture.height()) {
        for y in area.y..area.y + area.height {
            for x in area.x..area.x + area.width {
                blend(picture.get_pixel_mut(x, y), colour, 0.8);
            }
        }
    }
}

fn text_width(font: &FontRef, height: f32, text: &str) -> f32 {
    let font = font.as_scaled(PxScale::from(height));
    text.chars().map(|c| font.h_advance(font.glyph_id(c))).sum()
}

/// Where a label goes: outside a corner of the box, or inside if the box fills the picture. The
/// first place that is free wins, or else the one that hides the smallest share of what is there.
/// Also gives that share.
fn place(
    bbox: &BBox,
    (width, height): Point,
    gap: f32,
    picture: (u32, u32),
    taken: &[BBox],
) -> (BBox, f32) {
    let (above, below) = (bbox.y1 - gap - height, bbox.y2 + gap);
    let right = bbox.x2 - width;
    let candidates = [
        (bbox.x1, above),
        (right, above),
        (bbox.x1, below),
        (right, below),
        (bbox.x2 + gap, bbox.y1),
        (bbox.x1 - gap - width, bbox.y1),
        (bbox.x1 + gap, bbox.y1 + gap),
        (bbox.x1 + gap, bbox.y2 - gap - height),
    ];
    let limit = (picture.0 as f32 - width, picture.1 as f32 - height);
    let hidden = |plate: &BBox| {
        taken
            .iter()
            .map(|other| other.share_inside(plate))
            .sum::<f32>()
    };
    candidates
        .into_iter()
        // Sideways a label may shift to stay in the picture. Up or down it would cover the bird.
        .filter(|&(_, y)| y >= 0.0 && y <= limit.1)
        .chain([(bbox.x1 + gap, bbox.y1 + gap)])
        .map(|(x, y)| (x.min(limit.0).max(0.0), y.min(limit.1).max(0.0)))
        .map(|(x, y)| BBox::new(x, y, x + width, y + height))
        .map(|plate| (plate, hidden(&plate)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("the list is never empty")
}

#[cfg(test)]
mod tests {
    use super::*;

    const GREY: Rgb<u8> = Rgb([128, 128, 128]);

    fn bird(x1: f32, y1: f32, x2: f32, y2: f32) -> Bird {
        let body = Found {
            bbox: BBox::new(x1, y1, x2, y2),
            confidence: 0.9,
            angle_degrees: Some(90.0),
        };
        Bird {
            body,
            ..Bird::default()
        }
    }

    #[test]
    fn a_part_of_a_photo_can_be_scaled() {
        let photo = RgbImage::from_fn(100, 50, |x, _| Rgb([if x < 50 { 0 } else { 200 }; 3]));
        let part = PixelRect {
            x: 50,
            y: 10,
            width: 50,
            height: 40,
        };
        let part = resized(&photo, part, 25, 20);
        assert_eq!(part.dimensions(), (25, 20));
        // The filter also reaches a little beyond the edge of the part.
        assert!(part
            .enumerate_pixels()
            .all(|(x, _, pixel)| x < 3 || pixel.0 == [200; 3]));
    }

    fn drawn(birds: &[Bird], label: &str, size: (u32, u32), longest: u32) -> RgbImage {
        let photo = RgbImage::from_pixel(size.0, size.1, GREY);
        draw(
            &photo,
            birds,
            &vec![label.to_string(); birds.len()],
            longest,
        )
    }

    #[test]
    fn boxes_follow_the_photo_when_it_shrinks() {
        let picture = drawn(
            &[bird(1000.0, 1000.0, 3000.0, 2000.0)],
            "",
            (4000, 3000),
            1000,
        );
        assert_eq!(picture.dimensions(), (1000, 750));
        for (x, y, colour) in [
            (250, 300, BIRD),
            (750, 400, BIRD),
            (400, 250, BIRD),
            (400, 500, BIRD),
            // The arrow goes down from the middle.
            (500, 420, BIRD),
            (500, 340, GREY),
            (100, 100, GREY),
        ] {
            assert_eq!(*picture.get_pixel(x, y), colour, "at {x}, {y}");
        }
    }

    #[test]
    fn a_small_photo_keeps_its_size() {
        assert_eq!(drawn(&[], "", (300, 200), 1600).dimensions(), (300, 200));
    }

    #[test]
    fn odd_sizes_and_boxes_are_drawn_without_panic() {
        let birds = [
            bird(0.0, 0.0, 1.0, 1.0),
            bird(-50.0, -50.0, 90.0, 900.0),
            bird(2.0, 2.0, 2.1, 2.1),
        ];
        for size in [(1, 1), (30, 5), (5000, 3), (64, 64)] {
            for longest in [0, 1, 100] {
                drawn(
                    &birds,
                    "a label wider than all of these pictures",
                    size,
                    longest,
                );
            }
        }
    }

    #[test]
    fn labels_do_not_bury_a_flock() {
        let flock: Vec<Bird> = (0..100)
            .map(|i| ((i % 10 * 30) as f32, (i / 10 * 30) as f32))
            .map(|(x, y)| bird(400.0 + x, 400.0 + y, 425.0 + x, 425.0 + y))
            .collect();
        let bare = drawn(&flock, "", (1000, 1000), 1000);
        let labelled = drawn(&flock, "0.90 sharp", (1000, 1000), 1000);
        assert_ne!(bare, labelled, "there is room round the flock");
        let inside = |p: &RgbImage| image::imageops::crop_imm(p, 460, 460, 180, 180).to_image();
        assert_eq!(inside(&bare), inside(&labelled));
        // A lone bird has its label even where it covers half the photo.
        let lone = [bird(0.0, 0.0, 60.0, 40.0)];
        assert_ne!(
            drawn(&lone, "", (60, 40), 60),
            drawn(&lone, "sharp", (60, 40), 60)
        );
    }

    #[test]
    fn labels_stay_in_the_picture_and_off_each_other() {
        let picture = (1000, 800);
        let size = (150.0, 30.0);
        // Two birds that nearly coincide in every corner, one in the middle, one that fills it all.
        let mut boxes = vec![
            BBox::new(400.0, 400.0, 500.0, 500.0),
            BBox::new(0.0, 0.0, 1000.0, 800.0),
        ];
        for (x, y) in [(0.0, 0.0), (900.0, 0.0), (0.0, 700.0), (900.0, 700.0)] {
            boxes.push(BBox::new(x, y, x + 100.0, y + 100.0));
            boxes.push(BBox::new(x, y, x + 95.0, y + 95.0));
        }
        let mut taken: Vec<BBox> = Vec::new();
        for bbox in &boxes {
            let (plate, _) = place(bbox, size, 5.0, picture, &taken);
            assert!(plate.x1 >= 0.0 && plate.x2 <= 1000.0 && plate.y1 >= 0.0 && plate.y2 <= 800.0);
            assert!(
                taken.iter().all(|other| plate.intersection(other) == 0.0),
                "{plate:?}"
            );
            taken.push(plate);
        }
    }
}
