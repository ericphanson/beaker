//! What a layout needs besides the birds: a sheet of paper in the shape of a heart, wires, names.

use ab_glyph_rasterizer::{point, Rasterizer};
use image::imageops::fast_blur;
use image::{Rgba, RgbaImage};
use rayon::prelude::*;

use crate::bird::Outline;
use crate::draw::{over, SHADOW};
use crate::geometry::{on_curve, Point, Rect};
use crate::ground::{ink, HEART, MAT};
use crate::text::{Line, Weight};
use crate::Finish;

/// The shadow of a sheet of paper, as fractions of the shorter side of the canvas: how far down it is,
/// and how wide. And its opacity.
const LOWER: f32 = 0.005;
const SOFT: f32 = 0.02;
const DARK: f32 = 0.3;
/// How much of the ink there is in a scientific name.
const FAINT: f32 = 0.65;
/// What is around letters on a picture: its width as a fraction of their size, and its strength.
const HALO: f32 = 0.12;
const CLEAR: f32 = 2.2;
/// Lines into which a wire is divided.
const PIECES: usize = 64;

/// What is drawn besides the birds. Most layouts need nothing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Setting {
    /// Paper below the birds: the distance of each point of the canvas from its edge, negative on the
    /// paper.
    pub paper: Option<Outline>,
    pub wires: Vec<Wire>,
    /// The opening of a mat (the cardboard around a picture in a frame), which covers all else, also
    /// birds.
    pub mat: Option<Rect>,
    /// On top of everything.
    pub captions: Vec<Caption>,
    /// The top and the bottom of each row of birds that has names above or below it. See [`Place::in_row`](crate::Place::in_row).
    pub rows: Vec<[f32; 2]>,
}

/// A wire that sags: a quadratic curve with these control points. The last number is its width.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wire(pub [Point; 3], pub f32);

impl Wire {
    /// The point after a fraction of the width of the canvas.
    pub(crate) fn at(&self, part: f32) -> Point {
        on_curve(&self.0, part)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Caption {
    pub text: String,
    /// The middle of the baseline.
    pub at: Point,
    /// The height of a line of text in pixels.
    pub size: f32,
    /// Scientific names are slanted and fainter than others.
    pub is_scientific: bool,
    /// The bird that has this name.
    pub bird: Option<usize>,
}

impl Caption {
    /// Where its letters can be.
    pub(crate) fn bounds(&self) -> Rect {
        let half = Line::new(&self.text, Weight::Caption).width * self.size / 2.0;
        Rect {
            left: self.at.x - half,
            top: self.at.y - self.size,
            right: self.at.x + half,
            bottom: self.at.y + 0.3 * self.size,
        }
    }
}

impl Setting {
    pub(crate) fn scale(&mut self, times: f32) {
        if let Some(paper) = &mut self.paper {
            paper.enlarge(times);
        }
        for Wire(points, width) in &mut self.wires {
            points.iter_mut().for_each(|p| *p = *p * times);
            *width *= times;
        }
        self.mat = self.mat.map(|mat| mat.map(|p| p * times));
        for caption in &mut self.captions {
            caption.at = caption.at * times;
            caption.size *= times;
        }
        for side in self.rows.iter_mut().flatten() {
            *side *= times;
        }
    }

    pub(crate) fn shift(&mut self, by: Point) {
        if let Some(paper) = &mut self.paper {
            paper.shift(by);
        }
        for Wire(points, _) in &mut self.wires {
            points.iter_mut().for_each(|p| *p += by);
        }
        self.mat = self.mat.map(|mat| mat.map(|p| p + by));
        for caption in &mut self.captions {
            caption.at += by;
        }
        for side in self.rows.iter_mut().flatten() {
            *side += by.y;
        }
    }

    /// A title in the uppermost `room` pixels, smaller if it is too long for the canvas.
    pub(crate) fn add_title(&mut self, title: &str, width: f32, room: f32) {
        let length = Line::new(title, Weight::Caption).width.max(0.1);
        self.captions.push(Caption {
            text: title.into(),
            at: Point::new(width / 2.0, 0.68 * room),
            size: (0.52 * room).min(0.9 * width / length),
            is_scientific: false,
            bird: None,
        });
    }

    /// Draws what is below the birds: paper and wires.
    pub fn draw_below(&self, canvas: &mut RgbaImage, finish: &Finish) {
        let short = canvas.width().min(canvas.height()) as f32;
        if let Some(paper) = &self.paper {
            let shadow = DARK * finish.shadow.clamp(0.0, 1.0);
            let color_of_paper = finish.paper.unwrap_or(HEART);
            each_pixel(canvas, |p, color| {
                let below = paper.distance(p - Point::new(0.0, LOWER * short));
                let near = (0.5 - below / (SOFT * short)).clamp(0.0, 1.0);
                let color = over(faded(SHADOW, shadow * near * near), color);
                over(faded(color_of_paper, 0.5 - paper.distance(p)), color)
            });
        }
        let ink = ink(finish.on());
        for wire in &self.wires {
            let half = Point::new(0.0, wire.1 / 2.0);
            let along = (0..=PIECES).map(|k| wire.at(k as f32 / PIECES as f32));
            let back = along.clone().rev().map(|p| p + half);
            let ring = Vec::from_iter(along.map(|p| p - half).chain(back));
            let next = ring.iter().cycle().skip(1);
            let edges = Vec::from_iter(ring.iter().zip(next).map(|(a, b)| [*a, *b]));
            fill(canvas, &edges, ink, 1.0);
        }
    }

    /// Draws what is above the birds: a mat, and captions.
    pub fn draw_above(&self, canvas: &mut RgbaImage, finish: &Finish) {
        let mat_color = finish.paper.unwrap_or(MAT);
        if let Some(mat) = self.mat {
            each_pixel(canvas, |p, color| {
                let outside = [
                    mat.left - p.x,
                    mat.top - p.y,
                    p.x - mat.right,
                    p.y - mat.bottom,
                ];
                let outside = outside.into_iter().fold(f32::NEG_INFINITY, f32::max);
                over(faded(mat_color, outside + 0.5), color)
            });
        }
        let on = if self.mat.is_some() {
            mat_color
        } else {
            finish.on()
        };
        let is_on_picture = finish.is_on_picture && self.mat.is_none();
        for caption in &self.captions {
            let mut line = Line::new(&caption.text, Weight::Caption);
            if caption.is_scientific {
                line = line.slanted();
            }
            let left = caption.at - Point::new(line.width * caption.size / 2.0, 0.0);
            let moved = |p: Point| left + p * caption.size;
            let edges = Vec::from_iter(line.edges.iter().map(|edge| edge.map(moved)));
            if is_on_picture {
                halo(canvas, &edges, ink(ink(on)), HALO * caption.size);
            }
            let is_faint = caption.is_scientific && !is_on_picture;
            let opacity = if is_faint { FAINT } else { 1.0 };
            fill(canvas, &edges, ink(on), opacity);
        }
    }
}

fn faded([r, g, b]: [u8; 3], opacity: f32) -> Rgba<u8> {
    Rgba([r, g, b, (opacity.clamp(0.0, 1.0) * 255.0).round() as u8])
}

fn each_pixel(canvas: &mut RgbaImage, color: impl Fn(Point, Rgba<u8>) -> Rgba<u8> + Sync) {
    let rows = canvas.width() as usize * 4;
    let rows = canvas.par_chunks_exact_mut(rows.max(1)).enumerate();
    rows.for_each(|(y, row)| {
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *pixel = color(Point::new(x as f32 + 0.5, y as f32 + 0.5), Rgba(*pixel)).0;
        }
    });
}

/// Makes a picture lighter or darker around letters, so that they can be read everywhere on it.
fn halo(canvas: &mut RgbaImage, edges: &[[Point; 2]], color: [u8; 3], width: f32) {
    let bounds = Rect::around(edges.iter().flatten().copied());
    let margin = 3.0 * width;
    let corner = Point::new(
        (bounds.left - margin).floor(),
        (bounds.top - margin).floor(),
    );
    let sides = [bounds.right - corner.x, bounds.bottom - corner.y].map(|side| side + margin);
    if !sides.iter().all(|side| (1.0..=65536.0).contains(side)) {
        return;
    }
    let mut letters = RgbaImage::new(sides[0] as u32, sides[1] as u32);
    let moved = Vec::from_iter(edges.iter().map(|edge| edge.map(|p| p - corner)));
    fill(&mut letters, &moved, color, 1.0);
    for (x, y, soft) in fast_blur(&letters, width.max(0.5)).enumerate_pixels() {
        // What is left of the canvas or above it becomes a large number.
        let at = [(x, corner.x), (y, corner.y)].map(|(k, by)| (k as i32 + by as i32) as u32);
        if let Some(pixel) = canvas.get_pixel_mut_checked(at[0], at[1]) {
            let strength = CLEAR * f32::from(soft.0[3]) / 255.0;
            *pixel = over(faded(color, strength), *pixel);
        }
    }
}

/// Fills what these edges enclose.
fn fill(canvas: &mut RgbaImage, edges: &[[Point; 2]], color: [u8; 3], opacity: f32) {
    let bounds = Rect::around(edges.iter().flatten().copied());
    let (left, top) = (bounds.left.floor() - 1.0, bounds.top.floor() - 1.0);
    let sides = [bounds.right - left, bounds.bottom - top].map(|side| side.ceil() + 2.0);
    if !sides.iter().all(|side| (1.0..=65536.0).contains(side)) {
        return;
    }
    let mut inside = Rasterizer::new(sides[0] as usize, sides[1] as usize);
    for [a, b] in edges {
        let [a, b] = [a, b].map(|p| point(p.x - left, p.y - top));
        inside.draw_line(a, b);
    }
    inside.for_each_pixel_2d(|x, y, cover| {
        let (x, y) = (x as i64 + left as i64, y as i64 + top as i64);
        let is_on = x >= 0 && y >= 0;
        let pixel = is_on.then(|| canvas.get_pixel_mut_checked(x as u32, y as u32));
        if let Some(pixel) = pixel.flatten().filter(|_| cover > 0.0) {
            *pixel = over(faded(color, cover.min(1.0) * opacity), *pixel);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_can_be_read_on_a_dark_part_of_a_light_picture() {
        let mut setting = Setting::default();
        setting.add_title("Heron", 200.0, 60.0);
        let brightest = |is_on_picture: bool| {
            let mut canvas = RgbaImage::from_pixel(200, 60, Rgba([60, 60, 60, 255]));
            let finish = Finish {
                ground: Some([200; 3]),
                is_on_picture,
                ..Finish::default()
            };
            setting.draw_above(&mut canvas, &finish);
            assert_eq!(canvas.get_pixel(0, 0).0, [60, 60, 60, 255]);
            canvas.pixels().map(|pixel| pixel.0[1]).max().unwrap()
        };
        assert_eq!(brightest(false), 60);
        assert!(brightest(true) > 160);
    }
}
