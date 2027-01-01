//! What a print shows.

use image::{DynamicImage, Rgba, RgbaImage};

use super::color::Palette;
use super::field::{gray, strengthen};
use super::{written, Printed};
use crate::bird::{resized, Bird};
use crate::draw::{draw_apart, over, Finish};
use crate::geometry::{median, Point, Rect};
use crate::place::Place;
use crate::setting::Setting;
use crate::Arrangement;

/// The gap that each bird cuts into those below it, as a fraction of the breadth of the picture. In a few
/// inks, birds that touch each other would melt into one.
const GAP: f32 = 0.003;
/// An eye with less confidence is often a dark spot on the plumage.
const SURE_EYE: f32 = 0.35;
/// Without a detected eye, the size of one in sizes of the head.
const EYE: f32 = 0.3;
/// How far around a pixel the feathers are compared with, as a fraction of the size of the birds and the
/// whole picture.
const AROUND: f32 = 0.03;

/// A picture to print.
#[derive(Debug, Clone)]
pub struct Scene {
    /// In sRGB, transparent where only paper should be.
    pub pixels: RgbaImage,
    /// The point from which the print unrolls.
    pub center: Point,
    /// The eyes that no other bird covers.
    pub eyes: Vec<Eye>,
    /// Where a bird that is alone looks: the center of its head and the direction. Lines start there.
    pub gaze: Option<(Point, f32)>,
    /// The direction from the tail to the head, for a bird that is alone. The lines of an engraving go around
    /// it.
    pub axis: Option<f32>,
    /// The length of a typical bird, in pixels.
    pub length: f32,
    /// The typical color of the places where the birds were photographed.
    pub surroundings: Option<[u8; 3]>,
    /// Wires and captions, which are drawn and not printed.
    setting: Setting,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eye {
    pub at: Point,
    /// The side of the detected box in pixels, several times as large as the pupil.
    pub size: f32,
    pub confidence: f32,
}

/// A dark disc in an eye: the pupil, or all of an eye that is dark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Pupil {
    pub at: Point,
    pub radius: f32,
    /// The largest radius that a pupil in this eye could have.
    pub most: f32,
}

impl Scene {
    /// Any picture with transparent background, such as one from [`pattern`](crate::pattern).
    pub fn new(pixels: RgbaImage, center: Point) -> Self {
        let length = visible(&pixels).map_or(1.0, |rect| rect.size().x.max(rect.size().y));
        Self {
            pixels,
            center,
            eyes: Vec::new(),
            gaze: None,
            axis: None,
            length: 0.5 * length,
            surroundings: None,
            setting: Setting::default(),
        }
    }

    /// An arrangement of birds.
    pub fn of(arrangement: &Arrangement, birds: &[Bird]) -> Self {
        let [width, height] = arrangement.size;
        let places = &arrangement.places;
        let mut pixels = RgbaImage::new(width, height);
        draw_apart(&mut pixels, birds, places, GAP * breadth([width, height]));
        let of_birds = places.iter();
        let of_birds = of_birds.filter(|place| !birds[place.bird].is_decoration);
        let of_birds = Vec::from_iter(of_birds.copied());
        let long = |place: &Place| {
            let size = place.bounds(&birds[place.bird]).size();
            size.x.max(size.y)
        };
        let surroundings = of_birds
            .iter()
            .filter_map(|p| birds[p.bird].about.surroundings);
        let surroundings = Palette::from_colors(surroundings).typical();
        let mut scene = Self {
            length: median(of_birds.iter().map(long)).unwrap_or(1.0),
            eyes: eyes(birds, places),
            surroundings: surroundings.map(super::color::rgb),
            setting: Setting {
                wires: arrangement.setting.wires.clone(),
                captions: arrangement.setting.captions.clone(),
                ..Setting::default()
            },
            ..Self::new(pixels, arrangement.center)
        };
        if let [place] = &of_birds[..] {
            let bird = &birds[place.bird];
            let head = bird.head.map(|(head, _)| place.frame().to_canvas(head));
            let eye = scene.eyes.first().map(|eye| eye.at);
            scene.center = eye.or(head).unwrap_or(place.at);
            let angle = bird.about.head_angle.map(|angle| place.direction(angle));
            scene.gaze = head.zip(angle);
            scene.axis = bird.about.body_angle.map(|angle| place.direction(angle));
        }
        scene
    }

    pub(super) fn breadth(&self) -> f32 {
        breadth(self.pixels.dimensions().into())
    }

    /// The length of which dots and distances between lines are a fraction: the breadth, or less if the birds
    /// are small, because their eyes and bills need more dots.
    pub(super) fn fineness(&self) -> f32 {
        /// A bird of this length, as a fraction of the breadth, is large enough.
        const LARGE: f32 = 0.6;
        let small = (self.length / (LARGE * self.breadth())).min(1.0);
        self.breadth() * libm::powf(small, 0.4).max(0.4)
    }

    /// The same scene in another size.
    pub(super) fn scaled(&self, times: f32) -> Self {
        let (width, height) = self.pixels.dimensions();
        let [width, height] =
            [width, height].map(|side| ((side as f32 * times).round() as u32).max(1));
        let mut setting = self.setting.clone();
        setting.scale(times);
        Self {
            pixels: resized(&self.pixels, width, height),
            center: self.center * times,
            eyes: Vec::from_iter(self.eyes.iter().map(|eye| Eye {
                at: eye.at * times,
                size: eye.size * times,
                ..*eye
            })),
            gaze: self.gaze.map(|(head, angle)| (head * times, angle)),
            length: self.length * times,
            setting,
            ..*self
        }
    }

    /// The pupils that can be seen in the photo. Lines and engravings draw them again, because they would get lost.
    /// Where the photo hardly shows an eye, one would look added.
    pub(super) fn pupils(&self) -> impl Iterator<Item = Pupil> + '_ {
        self.eyes.iter().filter_map(|eye| pupil(&self.pixels, eye))
    }

    /// The picture with wires in this color and stronger feathers.
    pub(super) fn prepared(&self, wires: [u8; 3], strength: f32) -> RgbaImage {
        let mut pixels = self.pixels.clone();
        let size = visible(&pixels).map_or(self.length, |rect| {
            (rect.size().x.max(rect.size().y) * self.length).sqrt()
        });
        strengthen(&mut pixels, strength, AROUND * size);
        if !self.setting.wires.is_empty() {
            let mut below = RgbaImage::new(pixels.width(), pixels.height());
            // Wires are light on a dark background and dark on others.
            let on = if wires[0] > 127 { [0; 3] } else { [255; 3] };
            let wires = Setting {
                captions: Vec::new(),
                ..self.setting.clone()
            };
            let finish = Finish {
                ground: Some(on),
                ..Finish::PLAIN
            };
            wires.draw_below(&mut below, &finish);
            for (pixel, wire) in pixels.pixels_mut().zip(below.pixels()) {
                *pixel = over(*pixel, *wire);
            }
        }
        pixels
    }

    /// The fraction of the outline that is nearly white. Such birds would melt into bare paper.
    pub(super) fn pale_rim(&self) -> f32 {
        /// The lightness of a nearly white pixel, from 0 to 255.
        const PALE: f32 = 172.0;
        let step = (self.breadth() / 450.0).max(1.0) as u32;
        let (mut pale, mut all) = (0.0, 0.0);
        for (pixel, _) in self.rim(step) {
            all += 1.0;
            let [r, g, b, _] = pixel.0;
            pale += f32::from(gray([r, g, b]) > PALE);
        }
        pale / f32::max(all, 1.0)
    }

    /// Pixels of the birds that are at most two steps away from the paper, and where they are.
    pub(super) fn rim(&self, step: u32) -> impl Iterator<Item = (Rgba<u8>, Point)> + '_ {
        let (width, height) = self.pixels.dimensions();
        let is_paper = |x: u32, y: u32| self.pixels.get_pixel(x, y).0[3] < 60;
        let far = 2 * step;
        let rows = (far..height.saturating_sub(far)).step_by(step as usize);
        rows.flat_map(move |y| {
            let columns = (far..width.saturating_sub(far)).step_by(step as usize);
            columns.map(move |x| (x, y))
        })
        .filter_map(move |(x, y)| {
            let pixel = *self.pixels.get_pixel(x, y);
            let near = [(x - far, y), (x + far, y), (x, y - far), (x, y + far)];
            let is_rim = pixel.0[3] >= 200 && near.iter().any(|&(x, y)| is_paper(x, y));
            is_rim.then_some((pixel, Point::new(x as f32, y as f32)))
        })
    }

    /// Writes the captions on a finished print.
    pub(super) fn write_captions(&self, printed: &mut Printed) {
        if self.setting.captions.is_empty() {
            return;
        }
        let picture = std::mem::take(&mut printed.picture);
        let mut picture = DynamicImage::from(picture).into_rgba8();
        self.setting
            .draw_above(&mut picture, &written(printed.paper));
        printed.picture = DynamicImage::from(picture).into_rgb8();
    }
}

fn breadth([width, height]: [u32; 2]) -> f32 {
    (1.5 * width as f32 * height as f32).sqrt()
}

/// The box around everything that can be seen.
pub(super) fn visible(pixels: &RgbaImage) -> Option<Rect> {
    let seen = pixels.enumerate_pixels().filter(|(.., p)| p.0[3] > 128);
    let mut corners = seen.map(|(x, y, _)| (x as f32, y as f32)).peekable();
    corners.peek()?;
    Some(Rect::around(corners.flat_map(|(x, y)| {
        [Point::new(x, y), Point::new(x + 1.0, y + 1.0)]
    })))
}

/// The disc near the middle of an eye that is darkest compared to what is around it, if somebody would see it.
fn pupil(pixels: &RgbaImage, eye: &Eye) -> Option<Pupil> {
    /// By how much what surrounds a pupil is lighter, from 0 to 255, if it can be seen in any case.
    const CLEAR: f32 = 25.0;
    /// Eyes in dark heads or with a colored iris have less contrast. The detector sees them as well as people do.
    const SURE: f32 = 0.75;
    /// The size of such a disc says little, and with less contrast than this, neither does its place.
    const FAINT: f32 = 8.0;
    const USUAL: f32 = 0.15;
    /// The width of a ring in sizes of the eye. The disc has 4 to 10 rings, and its center is at most 5 rings away.
    const RING: f32 = 0.025;
    const LEAST: usize = 4;
    const MOST: usize = 10;
    const AWAY: i32 = 5;
    const POINTS: usize = 24;
    let width = RING * eye.size;
    let most = MOST as f32 * width;
    let light = |at: Point| {
        let [x, y] = [at.x, at.y].map(|value| value.max(0.0) as u32);
        match pixels.get_pixel_checked(x, y) {
            Some(&Rgba([r, g, b, alpha])) if alpha >= 128 => gray([r, g, b]),
            _ => 255.0,
        }
    };
    let mut best = (f32::MIN, 0.0, None);
    for (dx, dy) in (-AWAY..=AWAY).flat_map(|x| (-AWAY..=AWAY).map(move |y| (x, y))) {
        let at = eye.at + Point::new(dx as f32, dy as f32) * width;
        let rings = Vec::from_iter((0..MOST + 6).map(|ring| {
            let angles = (0..POINTS).map(|k| k as f32 * 360.0 / POINTS as f32);
            let radius = (ring as f32 + 0.5) * width;
            let mut ring =
                Vec::from_iter(angles.map(|angle| light(at + Point::toward(angle) * radius)));
            ring.sort_by(f32::total_cmp);
            ring
        }));
        let (mut sum, mut area) = (0.0, 0.0);
        for (k, ring) in rings[..MOST].iter().enumerate() {
            let share = k as f32 + 0.5;
            sum += share * ring.iter().sum::<f32>() / POINTS as f32;
            area += share;
            let count = k + 1;
            if count < LEAST {
                continue;
            }
            // The edge is soft. Beyond it, a ring has to be lighter on three of four sides.
            let around = rings[count..count + 3 + k / 3].iter();
            let around = around.map(|ring| ring[POINTS / 4]).fold(0.0, f32::max);
            let apart = around - sum / area;
            // Many discs fit into a sharp one. The largest in the middle is meant.
            let value = apart + count as f32 - 0.24 * (dx * dx + dy * dy) as f32;
            if value > best.0 {
                let radius = count as f32 * width;
                best = (value, apart, Some(Pupil { at, radius, most }));
            }
        }
    }
    let (_, apart, found) = best;
    if apart > CLEAR {
        return found;
    }
    let found = found.filter(|_| apart > FAINT);
    (eye.confidence >= SURE).then_some(Pupil {
        at: found.map_or(eye.at, |pupil| pupil.at),
        radius: USUAL * eye.size,
        most,
    })
}

/// The eyes that no other bird covers.
fn eyes(birds: &[Bird], places: &[Place]) -> Vec<Eye> {
    let mut eyes = Vec::new();
    for (k, place) in places.iter().enumerate() {
        let bird = &birds[place.bird];
        let frame = place.frame();
        let Some((_, head)) = bird.head else {
            continue;
        };
        let sure = bird
            .about
            .eyes
            .iter()
            .filter(|eye| eye.confidence >= SURE_EYE);
        for eye in sure {
            let at = frame.to_canvas(bird.to_units(eye.area.center()));
            let is_covered = |other: &Place| {
                let at = other.frame().to_bird(at);
                birds[other.bird].outline.distance(at) < 0.05
            };
            if !places[k + 1..].iter().any(is_covered) {
                let head = head * place.size;
                let size = eye.area.side() * place.size / bird.unit;
                eyes.push(Eye {
                    at,
                    size: size.min(EYE * 1.5 * head),
                    confidence: eye.confidence,
                });
            }
        }
    }
    eyes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arrange, made_up, Layout, Style};

    #[test]
    fn a_bird_alone_is_printed_around_its_eye() {
        let birds = made_up::birds(1);
        let alone = arrange(&birds, [600, 400], &Style::of(Layout::Packed), &|_| true).unwrap();
        let scene = Scene::of(&alone, &birds);
        assert_eq!(Some(scene.center), scene.eyes.first().map(|eye| eye.at));
        assert!(scene.gaze.is_some() && scene.axis.is_some());
        let half = scene.scaled(0.5);
        assert!((half.center * 2.0 - scene.center).length() < 1e-3);
        assert_eq!(half.pixels.width(), scene.pixels.width().div_ceil(2));
    }

    #[test]
    fn pupils_are_found_if_they_stand_out_or_the_detector_is_sure() {
        let eye = Eye {
            at: Point::new(52.0, 49.0),
            size: 40.0,
            confidence: 0.0,
        };
        let sure = Eye {
            confidence: 0.9,
            ..eye
        };
        let found = |eye: &Eye, face: u8, pupil: u8| {
            let picture = RgbaImage::from_fn(100, 100, |x, y| {
                let far =
                    (Point::new(x as f32 + 0.5, y as f32 + 0.5) - Point::new(50.0, 50.0)).length();
                let gray = if far < 6.0 { pupil } else { face };
                Rgba([gray, gray, gray, 255])
            });
            super::pupil(&picture, eye)
        };
        let is_right = |found: Option<Pupil>| {
            let Pupil { at, radius, .. } = found.unwrap();
            (at - Point::new(50.0, 50.0)).length() < 1.5 && (radius - 6.0).abs() < 1.5
        };
        assert!(is_right(found(&eye, 180, 20)));
        assert_eq!(found(&eye, 40, 20), None);
        assert!(is_right(found(&sure, 40, 20)));
        assert_eq!(found(&eye, 20, 180), None);
        assert_eq!(found(&sure, 20, 180).map(|pupil| pupil.at), Some(sure.at));
    }

    #[test]
    fn covered_eyes_do_not_count() {
        let birds = made_up::birds(1);
        let place = Place::new(0, Point::new(100.0, 100.0), 100.0);
        assert_eq!(eyes(&birds, &[place]).len(), birds[0].about.eyes.len());
        assert_eq!(
            eyes(&birds, &[place, place]).len(),
            birds[0].about.eyes.len()
        );
        let (head, _) = birds[0].head.unwrap();
        let on_head = Place::new(0, place.frame().to_canvas(head), 100.0);
        assert_eq!(
            eyes(&birds, &[place, on_head]).len(),
            birds[0].about.eyes.len()
        );
    }
}
