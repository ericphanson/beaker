//! What has to be drawn in a frame, as meshes: birds with their pictures, and soft shapes in plain colors for shadows, ripples
//! and reflections. A GUI can paint them with a GPU. [`Stickers`] paints them for files.

use std::collections::BTreeMap;

use beaker_collage::bough::Planted;
use beaker_collage::draw::{Finish, Sticker};
use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::imageops::{overlay, resize, FilterType};
use beaker_collage::image::{RgbImage, Rgba, RgbaImage};
use beaker_collage::{Backdrop, Bird, Place};
use rayon::prelude::*;

use super::air::Air;
use super::{Light, Role, Scene, Shown, IN_FRONT};
use crate::draw::unmultiplied;
use crate::live::Mesh;
use crate::rig::{Fix, Rig};
use crate::skin::{smooth, Skin};
use crate::sway::Swaying;

const TAU: f32 = std::f32::consts::TAU;

/// What is on the triangles of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Look {
    /// The picture of a bird. The triangles are those of its [`Skin`].
    Bird(usize),
    Plain([u8; 3]),
    /// The picture of a plant, by its position in [`Scene::plants`]. The triangles are those of its [`plant`].
    Plant(usize),
    /// One of the birds in the picture of the stage, by its position in [`Stage::birds`](super::Stage::birds). The four vertices are
    /// the corners of its box. It is drawn again, because another bird is behind it.
    Own(usize),
    /// The part of the stage that hides what is behind it. It covers the canvas and has no triangles. See [`front`].
    Front,
    /// The bones of a bird, each from one point to the next, in the order of [`Rig::bones`].
    Bones(usize),
    /// A text of [`Tags::texts`](super::explain::Tags::texts). The two points are corners of the box around it.
    Tag(usize),
    /// The picture of the stage where the wind moves it. The triangles are those of its [`Air`](super::air::Air).
    Stage,
}

/// A picture or a color on triangles.
#[derive(Debug, Clone)]
pub struct Layer {
    pub look: Look,
    /// Where the vertices are on the canvas.
    pub points: Vec<Point>,
    /// The opacity of each vertex. Empty if the whole bird is opaque.
    pub opacity: Vec<f32>,
    /// The triangles of a plain layer.
    pub triangles: Vec<[u32; 3]>,
}

/// The triangles of four corners.
const CORNERS: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
/// The picture of a plant is so many times finer than what is shown, or it would get blurred when it bends.
pub const BENDS: f32 = 1.25;
const WHITE: [u8; 3] = [255; 3];
const DARK: [u8; 3] = [24, 30, 40];

impl Layer {
    pub(crate) fn new(look: Look) -> Self {
        Self {
            look,
            points: Vec::new(),
            opacity: Vec::new(),
            triangles: Vec::new(),
        }
    }

    pub(super) fn plain(color: [u8; 3]) -> Self {
        Self::new(Look::Plain(color))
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

    /// A small dot with a soft edge.
    pub(super) fn dot(&mut self, center: Point, radius: f32, opacity: f32) {
        const AROUND: u32 = 8;
        let first = self.points.len() as u32;
        self.points.push(center);
        self.opacity.push(opacity);
        for (reach, share) in [(0.5, 1.0), (1.0, 0.0)] {
            for k in 0..AROUND {
                let (sin, cos) = libm::sincosf(k as f32 / AROUND as f32 * TAU);
                self.points
                    .push(center + Point::new(cos, sin) * (reach * radius));
                self.opacity.push(opacity * share);
            }
        }
        for k in 0..AROUND {
            let [a, b] = [k, (k + 1) % AROUND].map(|k| first + 1 + k);
            let [c, d] = [a, b].map(|k| k + AROUND);
            self.triangles.extend([[first, a, b], [a, b, c], [b, d, c]]);
        }
    }

    /// A thin line with soft edges through these points, each with its opacity.
    pub(super) fn line(&mut self, along: &[(Point, f32)], width: f32) {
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
    /// The wires that beaker draws. They never move.
    fn wires(&self) -> Layer {
        let mut layer = Layer::plain([58, 60, 66]);
        let width = (0.0026 * self.size[0].min(self.size[1]) as f32).max(1.2);
        for perch in self.perches.iter().filter(|perch| perch.is_drawn) {
            layer.line(
                &Vec::from_iter(perch.line.iter().map(|at| (*at, 1.0))),
                width,
            );
        }
        layer
    }

    /// Everything that is in front of the stage at a moment, from back to front.
    pub fn layers(&self, time: f32, skins: &[Skin], air: Option<&Air>) -> Vec<Layer> {
        let named = self.named(time, skins, air).into_iter();
        named.map(|(_, layer)| layer).collect()
    }

    /// The same with a name for each layer: the actor, or a greater number if it has none, and its position in what
    /// belongs to that.
    pub(crate) fn named(
        &self,
        time: f32,
        skins: &[Skin],
        air: Option<&Air>,
    ) -> Vec<([usize; 2], Layer)> {
        let shown = self.seen(time, skins, air);
        let moment = time;
        // For the birds.
        let time = time * self.speed;
        // Birds in the air are behind the cover, too. `Scene::at` has sorted them.
        let is_behind = |shown: &Shown| self.cover.is_some_and(|line| shown.depth < 1.5 + line);
        let behind = shown.iter().filter(|shown| is_behind(shown)).count();
        let mut own = Vec::from_iter(self.own.iter().enumerate());
        // Those in the air are behind everything else, as they are in the picture.
        own.retain(|(_, own)| self.is_in_place(own));
        own.sort_by(|(_, a), (_, b)| a.bottom.total_cmp(&b.bottom));
        let mut own = own.into_iter().peekable();
        let [is_front, is_own, is_wires, is_plant] = [0, 1, 2, 3].map(|k| self.actors.len() + k);
        let mut layers: Vec<([usize; 2], Layer)> = Vec::new();
        let mut before_wires = 0;
        let before_plants =
            (shown.iter().position(|shown| shown.depth >= IN_FRONT)).unwrap_or(shown.len());
        for k in 0..=shown.len() {
            if k == behind {
                let front = ([is_front, 0], Layer::new(Look::Front));
                layers.extend(self.cover.is_some().then_some(front));
                before_wires = layers.len();
            }
            let next = shown.get(k);
            let is_before = |own: &Rect| next.is_none_or(|next| 1.0 + own.bottom < next.depth);
            while let Some((number, own)) = own.next_if(|(_, own)| is_before(own)) {
                let is_near = |p: &Point| own.contains(*p);
                // Only birds have to be covered, and the front has no vertices.
                if (layers.iter()).any(|(_, layer)| layer.points.iter().any(is_near)) {
                    let layer = Layer {
                        points: vec![
                            Point::new(own.left, own.top),
                            Point::new(own.right, own.top),
                            Point::new(own.right, own.bottom),
                            Point::new(own.left, own.bottom),
                        ],
                        triangles: CORNERS.into(),
                        ..Layer::new(Look::Own(number))
                    };
                    layers.push(([is_own, number], layer));
                }
            }
            if k == before_plants {
                let plants = self.standing(moment).enumerate();
                layers.extend(plants.map(|(k, layer)| ([is_plant, k], layer)));
            }
            if let Some(next) = next {
                let its = self.show(next, skins, time).into_iter().enumerate();
                layers.extend(its.map(|(k, layer)| ([next.actor, k], layer)));
            }
        }
        let wires = self.wires();
        if !wires.points.is_empty() {
            layers.insert(before_wires, ([is_wires, 0], wires));
        }
        layers
    }

    /// The plants at a moment. All of them are behind all birds on them, so that no leaf hides a head.
    fn standing(&self, time: f32) -> impl Iterator<Item = Layer> + '_ {
        (0..self.plants.len()).map(move |plant| Layer {
            points: self.swaying[plant].points(&self.bent(plant, time)),
            ..Layer::new(Look::Plant(plant))
        })
    }

    /// Whether a bird in the picture stands or swims, so that others can be behind it.
    fn is_in_place(&self, own: &Rect) -> bool {
        let y = self.part.top + own.bottom / self.size[1] as f32 * self.part.size().y;
        let zones = [self.stage.water, self.stage.ground];
        (zones.into_iter().flatten()).any(|[far, near]| (far - 0.02..=near + 0.05).contains(&y))
    }

    /// A bird with its shadow, or with its reflection and the ripples around it.
    fn show(&self, shown: &Shown, skins: &[Skin], time: f32) -> Vec<Layer> {
        let actor = &self.actors[shown.actor];
        let bent = skins[shown.bird].bent(&shown.pose);
        let points = Vec::from_iter(bent.iter().map(|p| shown.to_canvas(*p)));
        let bird = Layer::new(Look::Bird(shown.bird));
        let mut layers = Vec::new();
        if let Some(ground) = shown.ground {
            layers.push(shadow(shown, ground, actor.body.half));
        }
        let Some(line) = shown.water else {
            layers.push(Layer { points, ..bird });
            return layers;
        };
        let wades = actor.role == Role::Wade;
        let hull = if wades { 0.18 } else { actor.body.hull };
        layers.push(self.reflection(&points, line, shown, time));
        layers.push(self.ripples(shown, line, hull, wades, time, false));
        layers.push(Layer {
            opacity: under_water(&points, line, shown.size, wades),
            points,
            ..bird
        });
        layers.push(self.ripples(shown, line, hull, wades, time, true));
        layers
    }

    /// The bird upside down below the water line, fainter farther down.
    fn reflection(&self, points: &[Point], line: f32, shown: &Shown, time: f32) -> Layer {
        let size = shown.size;
        let waves = (0.3 * self.long()).round() / self.long();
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
            points: points.iter().map(mirrored).collect(),
            opacity: points.iter().map(faint).collect(),
            ..Layer::new(Look::Bird(shown.bird))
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
        let per_second = if wades { 0.2 } else { 0.35 };
        let rate = (per_second * self.long()).round().max(1.0) / self.long();
        let own = half * shown.right.length() / size;
        // The middle of the water line, from which the bird was placed.
        let center = Point::new(shown.base.x, line);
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

/// The picture of the stage in this size.
pub fn backdrop(scene: &Scene, picture: RgbImage, size: [u32; 2]) -> RgbaImage {
    // The middle isn't used for a part.
    Backdrop::new(picture, Point::default()).part(scene.part, size)
}

/// The part of a stage that hides the feet of birds behind it, for example the grass on a dune: everything below the sky. `stage`
/// is the result of [`backdrop`]. `None` if nobody is behind anything.
pub fn front(scene: &Scene, stage: &RgbaImage) -> Option<RgbaImage> {
    /// Grass has more color than the sky, by this much. Whether something is light or dark doesn't matter, or clouds would hide
    /// the birds as well.
    const OTHER: [f32; 2] = [0.12, 0.26];
    let line = scene.cover? * stage.height() as f32 / scene.size[1] as f32;
    let width = stage.width() as usize;
    let hue = |pixel: &Rgba<u8>| {
        let [r, g, b, _] = pixel.0.map(f32::from);
        [r, g, b].map(|value| 3.0 * value / (r + g + b).max(1.0))
    };
    // The lower part of the sky.
    let [first, last] = [0.55, 0.75].map(|part| (part * line) as usize);
    let sky = stage
        .pixels()
        .skip(first * width)
        .take((last - first).max(1) * width);
    let count = sky.len() as f32;
    let sum = sky.map(hue).fold([0.0; 3], |sum: [f32; 3], hue| {
        std::array::from_fn(|k| sum[k] + hue[k])
    });
    let sky = sum.map(|sum| sum / count);
    let mut front = stage.clone();
    for (_, y, pixel) in front.enumerate_pixels_mut() {
        let own = hue(pixel);
        let other = (0..3).map(|k| (own[k] - sky[k]).abs()).sum::<f32>();
        let y = y as f32 / line;
        let is_low = smooth((y - 0.75) / 0.05);
        let is_grass = smooth((other - OTHER[0]) / (OTHER[1] - OTHER[0]));
        let is_ground = smooth((y - 0.98) / 0.02);
        pixel.0[3] = (255.0 * (is_low * is_grass).max(is_ground)).round() as u8;
    }
    Some(front)
}

/// A faint spot on the ground below a bird. `air` is how far the bird is above it.
fn shadow(shown: &Shown, (below, air): (Point, f32), half: Point) -> Layer {
    let wide = (shown.right.length() * half.x * 0.85).max(0.3 * shown.size);
    let spot = Point::new(wide, 0.17 * half.x * shown.size) * (1.0 - 0.6 * air).max(0.4);
    Layer::soft(below, spot, 0.40 / (1.0 + 3.0 * air))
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
    /// `None` for those that the scene leaves out.
    pictures: Vec<Option<Picture>>,
    /// Those that are in the picture of the stage, as large as on the canvas, and where they are.
    own: Vec<Option<(RgbaImage, [i64; 2])>>,
    plants: Vec<Waving>,
}

/// The mesh of a bird for a scene, in which birds have no border and no shadow around them.
pub fn skin(bird: &Bird) -> Skin {
    corrected(bird, &Fix::default())
}

/// The same with what somebody has corrected.
pub fn corrected(bird: &Bird, fix: &Fix) -> Skin {
    Skin::new(bird, Rig::corrected(bird, fix), &area(bird))
}

/// The box around a bird, in units.
pub(super) fn area(bird: &Bird) -> Rect {
    Place::new(0, Point::default(), 1.0)
        .bounds(bird)
        .grown(0.04)
}

/// The picture of a bird for a scene, and where each vertex of its skin is in it, as fractions of its size. `size` is the largest
/// size at which the bird is shown, in pixels per unit. [`Scene::light`] still has to shine on it.
pub fn picture(bird: &Bird, skin: &Skin, size: f32) -> (RgbaImage, Vec<Point>) {
    let upright = Place::new(0, Point::default(), size.min(1.5 * bird.unit));
    let sticker = Sticker::new(bird, &upright, upright.size, &Finish::PLAIN);
    let picture = sticker.picture();
    let (width, height) = picture.dimensions();
    let corner = Point::new(sticker.corner[0] as f32, sticker.corner[1] as f32);
    let uv = skin.rest.iter().map(|p| {
        let at = *p * upright.size - corner;
        Point::new(at.x / width as f32, at.y / height as f32)
    });
    let uv = uv.collect();
    (picture, uv)
}

/// The picture of a plant in a scene, by its position in [`Scene::plants`], and its mesh, whose points are fractions of the picture.
/// `scale` is how many pixels one of the canvas becomes. It should be a [little more](BENDS) than what is shown.
/// [`Scene::light`] still has to shine on it.
pub fn plant(scene: &Scene, plant: usize, cutout: &Bird, scale: f32) -> (RgbaImage, Layer) {
    let planted = &scene.plants[plant].planted;
    let (picture, mesh) = bending(&scene.swaying[plant], planted, cutout, scale);
    let layer = Layer {
        points: mesh.places,
        triangles: mesh.triangles,
        ..Layer::new(Look::Plant(plant))
    };
    (picture, layer)
}

/// The same for a plant that isn't in a scene.
fn bending(swaying: &Swaying, planted: &Planted, cutout: &Bird, scale: f32) -> (RgbaImage, Mesh) {
    let place = planted.place(0, cutout);
    let size = (place.size * scale).min(1.5 * cutout.unit);
    let sticker = Sticker::new(
        cutout,
        &Place::new(0, Point::default(), size),
        size,
        &Finish::PLAIN,
    );
    let picture = sticker.picture();
    let corner = Point::new(sticker.corner[0] as f32, sticker.corner[1] as f32);
    let [wide, high] = [cutout.pixels.width(), cutout.pixels.height()].map(|side| side as f32);
    let [across, down] = [picture.width(), picture.height()].map(|side| side as f32);
    let uv = swaying.uv.iter().map(|uv| {
        let at = cutout.to_units(Point::new(uv.x * wide, uv.y * high)) * size - corner;
        Point::new(at.x / across, at.y / down)
    });
    let uv = Vec::from_iter(uv);
    // Most of the mesh has nothing on it.
    let is_covered = |triangle: &&[u32; 3]| {
        let area = Rect::around(triangle.iter().map(|k| uv[*k as usize]));
        let range = |from: f32, to: f32, count: u32| {
            let side = count as f32;
            let first = (from * side).floor().clamp(0.0, side) as u32;
            first..(to * side).ceil().clamp(0.0, side) as u32
        };
        let mut rows = range(area.top, area.bottom, picture.height());
        rows.any(|y| {
            let mut columns = range(area.left, area.right, picture.width());
            columns.any(|x| picture.get_pixel(x, y).0[3] > 0)
        })
    };
    let triangles = swaying.triangles.iter().filter(is_covered);
    let mesh = Mesh {
        triangles: triangles.copied().collect(),
        places: uv,
    };
    (picture, mesh)
}

/// A plant that is painted for a file.
pub(crate) struct Waving {
    picture: Picture,
    triangles: Vec<[u32; 3]>,
}

impl Waving {
    /// `scale` is as for [`plant`].
    pub fn new(
        swaying: &Swaying,
        planted: &Planted,
        cutout: &Bird,
        scale: f32,
        light: Light,
    ) -> Self {
        let (picture, mesh) = bending(swaying, planted, cutout, scale);
        Self {
            picture: Picture::of(picture, mesh.places, light),
            triangles: mesh.triangles,
        }
    }

    /// `points` are those of the mesh on the canvas.
    pub fn paint(&self, canvas: &mut RgbaImage, points: &[Point]) {
        let uv = &self.picture.uv;
        let paint = |k: [usize; 3], [a, b, c]: [f32; 3]| {
            let uv = uv[k[0]] * a + uv[k[1]] * b + uv[k[2]] * c;
            (self.picture.sample(uv), 1.0)
        };
        fill(canvas, points, &self.triangles, paint);
    }

    pub fn mesh(&self) -> Mesh {
        Mesh {
            places: self.picture.uv.clone(),
            triangles: self.triangles.clone(),
        }
    }

    pub fn picture(&self) -> RgbaImage {
        unmultiplied(&self.picture.pixels, self.picture.size)
    }
}

impl Picture {
    fn new(bird: &Bird, skin: &Skin, size: f32, light: Light) -> Self {
        let (picture, uv) = picture(bird, skin, size);
        Self::of(picture, uv, light)
    }

    fn of(mut picture: RgbaImage, uv: Vec<Point>, light: Light) -> Self {
        light.shine(&mut picture);
        let (width, height) = picture.dimensions();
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
            uv,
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
                Some(Picture::new(bird, skin, scene.largest(k)?, scene.light))
            });
        Self {
            pictures: pictures.collect(),
            own: Vec::new(),
            plants: Vec::new(),
        }
    }

    /// The colors of the birds, for a palette with few colors such as that of a GIF. The birds are small, and without this, most
    /// colors would go to the background. Each bird has the same number of pixels, and rare colors, such as a green head, have
    /// more than their share of them.
    pub fn colors(&self, pixels: usize) -> RgbaImage {
        const WIDTH: usize = 256;
        let pictures = self.pictures.iter().flatten().map(|picture| {
            let opaque = picture.pixels.iter().filter(|pixel| pixel[3] > 250.0);
            Vec::from_iter(opaque.map(|&[r, g, b, _]| [r, g, b].map(|value| value as u8)))
        });
        let own = self.own.iter().flatten().map(|(cutout, _)| {
            let opaque = cutout.pixels().filter(|pixel| pixel.0[3] > 250);
            Vec::from_iter(opaque.map(|&Rgba([r, g, b, _])| [r, g, b]))
        });
        let pictures = Vec::from_iter(pictures.chain(own));
        let each = pixels / pictures.len().max(1);
        let some = pictures.into_iter().map(|picture| {
            let mut kinds: BTreeMap<[u8; 3], Vec<[u8; 3]>> = BTreeMap::new();
            for color in picture {
                kinds
                    .entry(color.map(|value| value >> 4))
                    .or_default()
                    .push(color);
            }
            let share = |colors: &Vec<_>| (colors.len() as f32).sqrt();
            let whole = kinds.values().map(share).sum::<f32>().max(1.0);
            let some = kinds.values().flat_map(|colors| {
                let count = (each as f32 * share(colors) / whole).round() as usize;
                (0..count).map(move |k| colors[k * colors.len() / count])
            });
            Vec::from_iter(some)
        });
        let mut some = Vec::from_iter(some);
        // The palette also depends on the order of the pixels, and the order of the birds in the list shouldn't matter.
        some.sort_unstable();
        let all = some.concat();
        let rows = (all.len() / WIDTH) as u32;
        RgbaImage::from_fn(WIDTH as u32, rows, |x, y| {
            let [r, g, b] = all[y as usize * WIDTH + x as usize];
            Rgba([r, g, b, 255])
        })
    }

    /// Adds the cutouts of the birds that are in the picture of the stage, in the order of [`Scene::own`]. Each is as wide and as
    /// high as its box there. Other birds go in front of those that are `None`.
    pub fn with_own(mut self, scene: &Scene, cutouts: &[Option<RgbaImage>]) -> Self {
        let placed = |(cutout, area): (&Option<RgbaImage>, &Rect)| {
            let [left, top, right, bottom] =
                [area.left, area.top, area.right, area.bottom].map(|side| side.round() as i64);
            let size = [right - left, bottom - top].map(|side| side.max(1) as u32);
            let cutout = resize(cutout.as_ref()?, size[0], size[1], FilterType::CatmullRom);
            Some((cutout, [left, top]))
        };
        self.own = cutouts.iter().zip(&scene.own).map(placed).collect();
        self
    }

    /// Adds the cutouts of [`Scene::plants`], in the same order.
    pub fn with_plants(mut self, scene: &Scene, cutouts: &[Bird]) -> Self {
        let plants = scene.plants.iter().zip(&scene.swaying).zip(cutouts);
        let plants = plants.map(|((plant, swaying), cutout)| {
            Waving::new(swaying, &plant.planted, cutout, BENDS, scene.light)
        });
        self.plants = plants.collect();
        self
    }

    /// Paints a frame onto the stage. `front` is the part of the stage that hides what is behind it.
    pub fn paint(
        &self,
        canvas: &mut RgbaImage,
        layers: &[Layer],
        skins: &[Skin],
        front: Option<&RgbaImage>,
    ) {
        for layer in layers {
            let bird = match layer.look {
                Look::Bird(bird) => bird,
                Look::Front => {
                    if let Some(front) = front {
                        overlay(canvas, front, 0, 0);
                    }
                    continue;
                }
                Look::Own(number) => {
                    if let Some(Some((cutout, [x, y]))) = self.own.get(number) {
                        overlay(canvas, cutout, *x, *y);
                    }
                    continue;
                }
                Look::Plant(number) => {
                    if let Some(plant) = self.plants.get(number) {
                        plant.paint(canvas, &layer.points);
                    }
                    continue;
                }
                Look::Plain(color) => {
                    fill_plain(canvas, layer, color);
                    continue;
                }
                // `Reel` draws these.
                Look::Bones(_) | Look::Tag(_) | Look::Stage => continue,
            };
            let (Some(picture), skin) = (&self.pictures[bird], &skins[bird]) else {
                continue;
            };
            let paint = |k: [usize; 3], [a, b, c]: [f32; 3]| {
                let uv = picture.uv[k[0]] * a + picture.uv[k[1]] * b + picture.uv[k[2]] * c;
                let opacity = layer.opacity.get(k[0]).map_or(1.0, |first| {
                    first * a + layer.opacity[k[1]] * b + layer.opacity[k[2]] * c
                });
                (picture.sample(uv), opacity)
            };
            let mut rest = &skin.triangles[..];
            for count in skin.parts {
                let (part, others) = rest.split_at(count.min(rest.len()));
                fill(canvas, &layer.points, part, paint);
                rest = others;
            }
        }
    }
}

/// Paints a layer in a plain color.
fn fill_plain(canvas: &mut RgbaImage, layer: &Layer, [r, g, b]: [u8; 3]) {
    let color = [r, g, b, 255].map(f32::from);
    let paint = |k: [usize; 3], shares: [f32; 3]| {
        let all = k.into_iter().zip(shares);
        let opacity = all.map(|(k, share)| layer.opacity[k] * share).sum();
        (color, opacity)
    };
    fill(canvas, &layer.points, &layer.triangles, paint);
}

/// Fills triangles. They are drawn on a layer of their own first, because their edges would show otherwise. `paint` gives the
/// color, multiplied by its own opacity, and the opacity of the layer there.
fn fill(
    canvas: &mut RgbaImage,
    points: &[Point],
    triangles: &[[u32; 3]],
    paint: impl Fn([usize; 3], [f32; 3]) -> ([f32; 4], f32),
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
    let mut layer = vec![([0.0_f32; 4], 0.0_f32); columns * (bottom - top)];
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
                    // A wing can lie on the body, which can be seen beside its feathers.
                    let (above, opacity) = paint(k, [a, b, c]);
                    let (below, shared) = &mut layer[y * columns + x];
                    let rest = 1.0 - above[3] / 255.0;
                    *below = std::array::from_fn(|k| above[k] + below[k] * rest);
                    *shared = opacity;
                }
            }
        }
    }
    let layer = layer.iter().enumerate();
    let layer = layer.map(|(k, (color, opacity))| (k, color.map(|value| value * opacity)));
    for (k, above) in layer.filter(|(_, above)| above[3] > 0.0) {
        let (x, y) = (left + k % columns, top + k / columns);
        let below = canvas.get_pixel_mut(x as u32, y as u32);
        let rest = 1.0 - above[3] / 255.0;
        for (below, above) in below.0.iter_mut().zip(above) {
            *below = (above + f32::from(*below) * rest).round().min(255.0) as u8;
        }
    }
}
