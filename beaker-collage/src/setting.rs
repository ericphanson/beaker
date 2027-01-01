//! What a layout needs besides the birds: a sheet of paper in the shape of a heart, wires, names.

use ab_glyph_rasterizer::{point, Rasterizer};
use image::imageops::fast_blur;
use image::{Rgba, RgbaImage};
use rayon::prelude::*;

use crate::bird::Outline;
use crate::bough::Planted;
use crate::dial::{Dial, Dials};
use crate::draw::{over, SHADOW};
use crate::geometry::{on_curve, Point, Rect};
use crate::ground::{ink, HEART, MAT};
use crate::text::Line;
use crate::title::{self, Edge, Set, Title};
use crate::typeface::Typeface;
use crate::Finish;

/// The shadow of a sheet of paper, as fractions of the shorter side of the canvas: how far down it is,
/// and how wide. And its opacity.
const LOWER: f32 = 0.005;
pub(crate) const SOFT: f32 = 0.02;
const DARK: f32 = 0.3;
/// How much of the ink there is in a scientific name.
const FAINT: f32 = 0.65;
/// What is around letters on a picture: its width as a fraction of their size, and its strength.
const HALO: f32 = 0.12;
const CLEAR: f32 = 2.2;
/// The width of an outline, how far a shadow is moved and blurred, as fractions of the size of the letters, and its strength.
const OUTLINE: f32 = 0.06;
const CAST: f32 = 0.045;
const BLURRED: f32 = 0.035;
const CAST_DARK: f32 = 0.75;
/// Dark letters are hard to read on a shadow of this strength. They have a weaker one.
const CAST_FAINT: f32 = 0.35;
/// Lines into which a wire is divided.
const PIECES: usize = 64;

/// What is drawn besides the birds. Most layouts need nothing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Setting {
    /// Paper below the birds: the distance of each point of the canvas from its edge, negative on the
    /// paper.
    pub paper: Option<Outline>,
    pub wires: Vec<Wire>,
    /// Plants behind the birds. A program that has their pictures adds them with [`Arrangement::plant`](crate::Arrangement::plant).
    pub boughs: Vec<Planted>,
    /// The opening of a mat (the cardboard around a picture in a frame), which covers all else, also
    /// birds.
    pub mat: Option<Rect>,
    /// On top of everything.
    pub captions: Vec<Caption>,
    /// The top and the bottom of each row of birds that has names above or below it. See [`Place::in_row`](crate::Place::in_row).
    pub rows: Vec<[f32; 2]>,
    /// What the layout has decided about its dials, as far as it depends on the birds.
    pub dials: Dials,
    /// The least and the greatest value of a dial with which these birds still look good. Other values count as the nearest
    /// of them.
    pub limits: Vec<(Dial, [f32; 2])>,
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
    /// How a title looks. Names are in the usual font.
    pub look: Lettering,
}

/// How letters look.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Lettering {
    pub font: Typeface,
    /// `None` for one that can be read on the background.
    pub color: Option<[u8; 3]>,
    pub edge: Edge,
}

impl Caption {
    /// Where its letters can be.
    pub(crate) fn bounds(&self) -> Rect {
        let half = Line::new(&self.text, self.look.font).width * self.size / 2.0;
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
        for bough in &mut self.boughs {
            bough.at = bough.at * times;
            bough.width *= times;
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
        self.boughs.iter_mut().for_each(|bough| bough.at += by);
        self.mat = self.mat.map(|mat| mat.map(|p| p + by));
        for caption in &mut self.captions {
            caption.at += by;
        }
        for side in self.rows.iter_mut().flatten() {
            *side += by.y;
        }
    }

    /// A title on a canvas of this width. `top` is its upper end.
    pub(crate) fn add_title(&mut self, title: &Title, set: Set, width: f32, top: f32) {
        let size = set.letters * title.font.fit();
        let margin = (1.0 - title::WIDE) / 2.0 * width;
        for (at, text) in set.baselines().zip(set.lines) {
            let wide = Line::new(&text, title.font).width * size;
            let first = margin + wide / 2.0;
            let middle = first + title.spot.along() * (width - 2.0 * first);
            self.captions.push(Caption {
                text,
                at: Point::new(middle, top + at),
                size,
                is_scientific: false,
                bird: None,
                look: Lettering {
                    font: title.font,
                    color: title.color,
                    edge: title.edge,
                },
            });
        }
    }

    /// Draws what is below the birds: paper and wires.
    pub fn draw_below(&self, canvas: &mut RgbaImage, finish: &Finish) {
        let short = canvas.width().min(canvas.height()) as f32;
        if let Some(paper) = &self.paper {
            let color_of_paper = finish.paper.unwrap_or(HEART);
            each_pixel(canvas, |p, color| {
                let color = over(below_paper(paper, p, short, finish), color);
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
        for caption in &self.captions {
            let written = self.written(caption, finish);
            let edges = &written.line.edges;
            match written.below {
                Below::Nothing => {}
                Below::Line { color, width } => {
                    fill(canvas, &around(edges, width), color, 1.0);
                }
                Below::Soft(soft) => halo(canvas, edges, &soft),
            }
            fill(canvas, edges, written.color, written.opacity);
        }
    }

    /// How a caption looks on the canvas.
    pub(crate) fn written(&self, caption: &Caption, finish: &Finish) -> Written {
        let on = match self.mat {
            Some(_) => finish.paper.unwrap_or(MAT),
            None => finish.on(),
        };
        let is_on_picture = finish.is_on_picture && self.mat.is_none();
        let look = caption.look;
        let mut line = Line::new(&caption.text, look.font);
        if caption.is_scientific {
            line = line.slanted();
        }
        let left = caption.at - Point::new(line.width * caption.size / 2.0, 0.0);
        let color = look.color.unwrap_or(ink(on));
        let is_faint = caption.is_scientific && !is_on_picture;
        Written {
            line: line.map(|p| left + p * caption.size),
            color,
            opacity: if is_faint { FAINT } else { 1.0 },
            below: match look.edge {
                Edge::Auto if is_on_picture => Below::Soft(Soft {
                    color: ink(color),
                    width: HALO * caption.size,
                    strength: CLEAR,
                    by: Point::default(),
                }),
                Edge::Auto => Below::Nothing,
                Edge::Outline => Below::Line {
                    color: ink(color),
                    width: OUTLINE * caption.size,
                },
                Edge::Shadow => {
                    let is_dark = ink(color) != ink([255; 3]);
                    Below::Soft(Soft {
                        color: SHADOW,
                        width: BLURRED * caption.size,
                        strength: if is_dark { CAST_FAINT } else { CAST_DARK },
                        by: Point::new(1.0, 1.0) * (CAST * caption.size),
                    })
                }
            },
        }
    }
}

/// A caption on the canvas.
pub(crate) struct Written {
    pub line: Line,
    pub color: [u8; 3],
    pub opacity: f32,
    pub below: Below,
}

/// What is below letters, so that they can be read.
pub(crate) enum Below {
    Nothing,
    /// An outline that is so wide outside of the letters.
    Line {
        color: [u8; 3],
        width: f32,
    },
    Soft(Soft),
}

/// A soft light or a shadow, which can be moved from the letters.
pub(crate) struct Soft {
    pub color: [u8; 3],
    pub width: f32,
    pub strength: f32,
    pub by: Point,
}

/// The shadow of a sheet of paper at a point of a canvas with this shorter side.
pub(crate) fn below_paper(paper: &Outline, p: Point, short: f32, finish: &Finish) -> Rgba<u8> {
    let below = paper.distance(p - Point::new(0.0, LOWER * short));
    let near = (0.5 - below / (SOFT * short)).clamp(0.0, 1.0);
    faded(SHADOW, DARK * finish.shadow.clamp(0.0, 1.0) * near * near)
}

fn faded([r, g, b]: [u8; 3], opacity: f32) -> Rgba<u8> {
    Rgba([r, g, b, (opacity.clamp(0.0, 1.0) * 255.0).round() as u8])
}

pub(crate) fn each_pixel(
    canvas: &mut RgbaImage,
    color: impl Fn(Point, Rgba<u8>) -> Rgba<u8> + Sync,
) {
    let rows = canvas.width() as usize * 4;
    let rows = canvas.par_chunks_exact_mut(rows.max(1)).enumerate();
    rows.for_each(|(y, row)| {
        for (x, pixel) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *pixel = color(Point::new(x as f32 + 0.5, y as f32 + 0.5), Rgba(*pixel)).0;
        }
    });
}

/// The edges of everything that is so near to these edges.
fn around(edges: &[[Point; 2]], width: f32) -> Vec<[Point; 2]> {
    let corners = edges.iter().map(|[a, b]| {
        let angle = (*b - *a).angle();
        let turned = move |degrees: f32| Point::toward(angle + degrees) * width;
        let end = (-2..=2).map(move |k| *b + turned(45.0 * k as f32));
        end.chain((2..=6).map(move |k| *a + turned(45.0 * k as f32)))
    });
    let sides = corners.flat_map(|corners| {
        let corners = Vec::from_iter(corners);
        let next = corners.clone().into_iter().cycle().skip(1);
        Vec::from_iter(corners.into_iter().zip(next).map(|(a, b)| [a, b]))
    });
    sides.collect()
}

/// Draws a soft light or a shadow around letters.
pub(crate) fn halo(canvas: &mut RgbaImage, edges: &[[Point; 2]], soft: &Soft) {
    let Soft {
        color,
        width,
        strength,
        by,
    } = *soft;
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
    let moved = Vec::from_iter(edges.iter().map(|edge| edge.map(|p| p + by - corner)));
    fill(&mut letters, &moved, color, 1.0);
    for (x, y, soft) in fast_blur(&letters, width.max(0.5)).enumerate_pixels() {
        // What is left of the canvas or above it becomes a large number.
        let at = [(x, corner.x), (y, corner.y)].map(|(k, by)| (k as i32 + by as i32) as u32);
        if let Some(pixel) = canvas.get_pixel_mut_checked(at[0], at[1]) {
            let strength = strength * f32::from(soft.0[3]) / 255.0;
            *pixel = over(faded(color, strength), *pixel);
        }
    }
}

/// Fills what these edges enclose.
pub(crate) fn fill(canvas: &mut RgbaImage, edges: &[[Point; 2]], color: [u8; 3], opacity: f32) {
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
        let title = Title {
            text: "Heron".into(),
            ..Title::default()
        };
        setting.add_title(&title, title.set([545, 600]), 545.0, 0.0);
        let brightest = |is_on_picture: bool| {
            let mut canvas = RgbaImage::from_pixel(545, 60, Rgba([60, 60, 60, 255]));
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
