//! What has to be drawn in a frame, as meshes: birds with their pictures, and soft shapes in plain colors for shadows, ripples
//! and reflections. A GUI can paint them with a GPU. [`Stickers`] paints them for files.

use beaker_collage::draw::{Finish, Sticker};
use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::setting::Wire;
use beaker_collage::{Bird, Place};
use rayon::prelude::*;

use super::{Role, Scene, Shown};
use crate::rig::Rig;
use crate::skin::Skin;

const TAU: f32 = std::f32::consts::TAU;

/// Triangles with the picture of a bird or with plain colors.
#[derive(Debug, Clone)]
pub struct Layer {
    /// The bird whose picture is on the triangles, which are those of its [`Skin`]. `None` for plain colors.
    pub bird: Option<usize>,
    /// Where the vertices are on the canvas.
    pub points: Vec<Point>,
    /// The opacity of each vertex. Empty if the whole bird is opaque.
    pub opacity: Vec<f32>,
    /// The color of a plain layer.
    pub color: [u8; 3],
    /// The triangles of a plain layer.
    pub triangles: Vec<[u32; 3]>,
}

const WHITE: [u8; 3] = [255; 3];
const DARK: [u8; 3] = [24, 30, 40];

impl Layer {
    fn plain(color: [u8; 3]) -> Self {
        Self {
            bird: None,
            points: Vec::new(),
            opacity: Vec::new(),
            color,
            triangles: Vec::new(),
        }
    }

    /// An ellipse that is most opaque in its middle.
    fn soft(center: Point, half: Point, opacity: f32) -> Self {
        const AROUND: u32 = 28;
        const RINGS: [(f32, f32); 3] = [(0.45, 0.80), (0.75, 0.32), (1.0, 0.0)];
        let mut layer = Self::plain(DARK);
        layer.points.push(center);
        layer.opacity.push(opacity);
        for (ring, (reach, share)) in (0..).zip(RINGS) {
            for k in 0..AROUND {
                let (sin, cos) = libm::sincosf(k as f32 / AROUND as f32 * TAU);
                let off = Point::new(cos * half.x, sin * half.y) * reach;
                layer.points.push(center + off);
                layer.opacity.push(opacity * share);
                let at = |ring: u32, k: u32| 1 + ring * AROUND + k % AROUND;
                if ring == 0 {
                    layer.triangles.push([0, at(0, k), at(0, k + 1)]);
                } else {
                    let [a, b] = [at(ring - 1, k), at(ring - 1, k + 1)];
                    let [c, d] = [at(ring, k), at(ring, k + 1)];
                    layer.triangles.extend([[a, b, c], [b, d, c]]);
                }
            }
        }
        layer
    }

    /// A thin line with soft edges through these points, each with its opacity.
    fn line(&mut self, along: &[(Point, f32)], width: f32) {
        let first = self.points.len() as u32;
        for (at, opacity) in along {
            for (off, share) in [(-width, 0.0), (0.0, 1.0), (width, 0.0)] {
                self.points.push(*at + Point::new(0.0, off));
                self.opacity.push(opacity * share);
            }
        }
        for k in 0..along.len().saturating_sub(1) as u32 {
            for side in 0..2 {
                let a = first + 3 * k + side;
                self.triangles
                    .extend([[a, a + 1, a + 3], [a + 1, a + 4, a + 3]]);
            }
        }
    }
}

impl Scene {
    /// The wires, which are between the stage and everything else, and never move.
    pub fn wires(&self) -> Layer {
        let mut layer = Layer::plain([58, 60, 66]);
        for Wire([a, b, c], width) in &self.wires {
            let on = |k: u32| {
                let t = k as f32 / 48.0;
                (
                    *a * ((1.0 - t) * (1.0 - t)) + *b * (2.0 * t * (1.0 - t)) + *c * (t * t),
                    1.0,
                )
            };
            layer.line(&Vec::from_iter((0..=48).map(on)), *width);
        }
        layer
    }

    /// Everything that is in front of the stage and its wires at a moment, from back to front.
    pub fn layers(&self, time: f32, skins: &[Skin]) -> Vec<Layer> {
        let mut layers = Vec::new();
        for shown in self.at(time, skins) {
            let actor = &self.actors[shown.actor];
            let skin = &skins[shown.bird];
            let bent = skin.bent(&shown.pose);
            let points = Vec::from_iter(bent.iter().map(|p| shown.to_canvas(*p)));
            let half = actor.body.half;
            if let Some((below, air)) = shown.ground {
                let wide = (shown.right.length() * half.x * 0.85).max(0.3 * shown.size);
                let light = 1.0 / (1.0 + 3.0 * air);
                let half =
                    Point::new(wide, 0.17 * half.x * shown.size) * (1.0 - 0.6 * air).max(0.4);
                layers.push(Layer::soft(below, half, 0.40 * light));
            }
            let mut opacity = Vec::new();
            if let Some(line) = shown.water {
                let wades = actor.role == Role::Wade;
                layers.push(self.reflection(shown.bird, &points, line, &shown, time));
                opacity = under_water(&points, line, shown.size, wades);
                layers.push(self.ripples(&shown, line, half.x, wades, time, false));
            }
            layers.push(Layer {
                bird: Some(shown.bird),
                points,
                opacity,
                ..Layer::plain(WHITE)
            });
            if let Some(line) = shown.water {
                let wades = actor.role == Role::Wade;
                layers.push(self.ripples(&shown, line, half.x, wades, time, true));
            }
        }
        layers
    }

    /// The bird upside down below the water line, fainter farther down.
    fn reflection(
        &self,
        bird: usize,
        points: &[Point],
        line: f32,
        shown: &Shown,
        time: f32,
    ) -> Layer {
        let size = shown.size;
        let waves = (0.5 * self.seconds).round() / self.seconds;
        let mirrored = |p: &Point| {
            let down = (line - p.y) * 0.82;
            let sway = libm::sinf(5.2 * down / size + TAU * waves * time);
            let calm = (down / (0.7 * size)).clamp(0.0, 1.0);
            Point::new(p.x + 0.035 * size * sway * calm, line + down)
        };
        let faint = |p: &Point| {
            let down = (line - p.y) / size;
            if down < -0.02 {
                0.0
            } else {
                0.34 * (1.0 - down / 2.1).clamp(0.0, 1.0)
            }
        };
        Layer {
            bird: Some(bird),
            points: points.iter().map(mirrored).collect(),
            opacity: points.iter().map(faint).collect(),
            ..Layer::plain(WHITE)
        }
    }

    /// Rings around the bird that get wider and fade. If it swims, they stay behind it. The half that is nearer to the
    /// viewer is in front of the bird.
    fn ripples(
        &self,
        shown: &Shown,
        line: f32,
        half: f32,
        wades: bool,
        time: f32,
        is_front: bool,
    ) -> Layer {
        const RINGS: usize = 3;
        const POINTS: usize = 20;
        let mut layer = Layer::plain(WHITE);
        let size = shown.size;
        let mut dice = Dice::new(shown.actor as u64);
        let begins = dice.roll();
        // Rings of a bird that stands still are smaller and slower.
        let per_second = if wades { 0.35 } else { 0.6 };
        let rate = (per_second * self.seconds).round().max(1.0) / self.seconds;
        let own = if wades { 0.22 } else { 0.62 * half };
        let center = shown.at.x + if wades { shown.right.x * 0.0 } else { 0.0 };
        let center = Point::new(center, line);
        for ring in 0..RINGS {
            let age = (time * rate + begins + ring as f32 / RINGS as f32).fract();
            let fade = (4.0 * age).min(1.0) * (1.0 - age);
            let wide = own + if wades { 0.6 } else { 0.75 } * age;
            let behind = -shown.speed * age / rate * 0.55;
            let middle = center + Point::new(behind * size, 0.0);
            let along = (0..=POINTS).map(|k| {
                let part = k as f32 / POINTS as f32;
                let (sin, cos) = libm::sincosf(part * TAU / 2.0);
                let down = if is_front { sin } else { -sin };
                let off = Point::new(cos * wide, 0.17 * down * wide) * size;
                // The ends of each half are faint.
                (middle + off, 0.50 * fade * (0.35 + 0.65 * sin))
            });
            layer.line(&Vec::from_iter(along), (0.022 * size).max(0.8));
        }
        layer
    }
}

/// The opacity of each vertex of a bird that is partly under water.
fn under_water(points: &[Point], line: f32, size: f32, wades: bool) -> Vec<f32> {
    let soft = 0.06 * size;
    // Legs can be seen a little in shallow water.
    let left = if wades { 0.25 } else { 0.0 };
    let above = |p: &Point| ((line - p.y) / soft + 0.5).clamp(left, 1.0);
    points.iter().map(above).collect()
}

/// The picture of a bird without a border, and where it is on the bird.
pub struct Picture {
    /// Colors are multiplied by the opacity.
    pixels: Vec<[f32; 4]>,
    size: [usize; 2],
    /// Where each vertex of the skin is in the picture, as fractions of its size.
    uv: Vec<Point>,
}

/// The pictures of all birds of a scene.
pub struct Stickers {
    pictures: Vec<Picture>,
}

/// The mesh of a bird for a scene, in which birds have no border and no shadow around them.
pub fn skin(bird: &Bird) -> Skin {
    Skin::new(bird, Rig::of(bird), &area(bird))
}

fn area(bird: &Bird) -> Rect {
    Place::new(0, Point::default(), 1.0)
        .bounds(bird)
        .grown(0.04)
}

impl Picture {
    /// `size` is the largest size at which the bird is shown, in pixels per unit.
    fn new(bird: &Bird, skin: &Skin, size: f32) -> Self {
        let upright = Place::new(0, Point::default(), size.min(1.5 * bird.unit));
        let sticker = Sticker::new(bird, &upright, upright.size, &Finish::PLAIN);
        let picture = sticker.picture();
        let (width, height) = picture.dimensions();
        let corner = Point::new(sticker.corner[0] as f32, sticker.corner[1] as f32);
        let uv = skin.rest.iter().map(|p| {
            let at = *p * upright.size - corner;
            Point::new(at.x / width as f32, at.y / height as f32)
        });
        let premultiplied = |pixel: &Rgba<u8>| {
            let [r, g, b, alpha] = pixel.0.map(f32::from);
            [
                r * alpha / 255.0,
                g * alpha / 255.0,
                b * alpha / 255.0,
                alpha,
            ]
        };
        Self {
            uv: uv.collect(),
            pixels: picture.pixels().map(premultiplied).collect(),
            size: [width as usize, height as usize],
        }
    }

    /// Transparent outside of the picture.
    fn sample(&self, uv: Point) -> [f32; 4] {
        let [columns, rows] = self.size;
        let (x, y) = (uv.x * columns as f32 - 0.5, uv.y * rows as f32 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (right, down) = (x - left, y - top);
        let at = |x: f32, y: f32| {
            let is_in = x >= 0.0 && y >= 0.0 && x < columns as f32 && y < rows as f32;
            is_in.then(|| self.pixels[y as usize * columns + x as usize])
        };
        let mut sum = [0.0; 4];
        for (x, y, share) in [
            (left, top, (1.0 - right) * (1.0 - down)),
            (left + 1.0, top, right * (1.0 - down)),
            (left, top + 1.0, (1.0 - right) * down),
            (left + 1.0, top + 1.0, right * down),
        ] {
            for (sum, value) in sum.iter_mut().zip(at(x, y).unwrap_or_default()) {
                *sum += share * value;
            }
        }
        sum
    }
}

impl Stickers {
    pub fn new(scene: &Scene, birds: &[Bird], skins: &[Skin]) -> Self {
        let pictures = birds
            .par_iter()
            .zip(skins)
            .enumerate()
            .map(|(k, (bird, skin))| {
                let actor = scene.actors.iter().find(|actor| actor.bird == k);
                let size = actor.map_or(1.0, |actor| 1.25 * actor.body.size);
                Picture::new(bird, skin, size)
            });
        Self {
            pictures: pictures.collect(),
        }
    }

    /// Paints a frame onto the stage.
    pub fn paint(&self, canvas: &mut RgbaImage, layers: &[Layer], skins: &[Skin]) {
        for layer in layers {
            let Some(bird) = layer.bird else {
                let [r, g, b] = layer.color.map(f32::from);
                let color = |k: [usize; 3], [a, b_, c]: [f32; 3]| {
                    let at = |k: usize| layer.opacity[k];
                    let alpha = at(k[0]) * a + at(k[1]) * b_ + at(k[2]) * c;
                    [r * alpha, g * alpha, b * alpha, 255.0 * alpha]
                };
                fill(canvas, &layer.points, &layer.triangles, color);
                continue;
            };
            let (picture, skin) = (&self.pictures[bird], &skins[bird]);
            let color = |k: [usize; 3], [a, b, c]: [f32; 3]| {
                let uv = picture.uv[k[0]] * a + picture.uv[k[1]] * b + picture.uv[k[2]] * c;
                let color = picture.sample(uv);
                let Some(opacity) = layer.opacity.get(k[0]) else {
                    return color;
                };
                let opacity = opacity * a + layer.opacity[k[1]] * b + layer.opacity[k[2]] * c;
                color.map(|value| value * opacity)
            };
            let mut rest = &skin.triangles[..];
            for count in skin.parts {
                let (part, others) = rest.split_at(count.min(rest.len()));
                fill(canvas, &layer.points, part, color);
                rest = others;
            }
        }
    }
}

/// Fills triangles. They are drawn on a layer of their own first, because their edges would show otherwise.
fn fill(
    canvas: &mut RgbaImage,
    points: &[Point],
    triangles: &[[u32; 3]],
    color: impl Fn([usize; 3], [f32; 3]) -> [f32; 4],
) {
    let bounds = Rect::around(triangles.iter().flatten().map(|&k| points[k as usize]));
    let (width, height) = (canvas.width() as f32, canvas.height() as f32);
    let [left, right] =
        [bounds.left.floor(), bounds.right.ceil()].map(|x| x.clamp(0.0, width) as usize);
    let [top, bottom] =
        [bounds.top.floor(), bounds.bottom.ceil()].map(|y| y.clamp(0.0, height) as usize);
    if right <= left || bottom <= top {
        return;
    }
    let columns = right - left;
    let mut layer = vec![[0.0_f32; 4]; columns * (bottom - top)];
    let corner = Point::new(left as f32, top as f32);
    let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
    for triangle in triangles {
        let k = triangle.map(|k| k as usize);
        let at = k.map(|k| points[k] - corner);
        let whole = cross(at[1] - at[0], at[2] - at[0]);
        if whole.abs() < 1e-6 {
            continue;
        }
        let bounds = Rect::around(at);
        let first = |least: f32| (least - 0.5).ceil().max(0.0) as usize;
        let last = |most: f32, count: usize| {
            ((most - 0.5).floor() + 1.0).clamp(0.0, count as f32) as usize
        };
        for y in first(bounds.top)..last(bounds.bottom, bottom - top) {
            for x in first(bounds.left)..last(bounds.right, columns) {
                let p = Point::new(x as f32 + 0.5, y as f32 + 0.5);
                let b = cross(p - at[0], at[2] - at[0]) / whole;
                let c = cross(at[1] - at[0], p - at[0]) / whole;
                let a = 1.0 - b - c;
                const EDGE: f32 = -1e-4;
                if a >= EDGE && b >= EDGE && c >= EDGE {
                    layer[y * columns + x] = color(k, [a, b, c]);
                }
            }
        }
    }
    for (k, above) in layer.iter().enumerate().filter(|(_, above)| above[3] > 0.0) {
        let (x, y) = (left + k % columns, top + k / columns);
        let below = canvas.get_pixel_mut(x as u32, y as u32);
        let rest = 1.0 - above[3] / 255.0;
        for (below, above) in below.0.iter_mut().zip(above) {
            *below = (above + f32::from(*below) * rest).round().min(255.0) as u8;
        }
    }
}
