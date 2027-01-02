//! What has to be drawn in a frame, as meshes: birds with their pictures, and soft shapes in plain colors for shadows, ripples
//! and reflections. A GUI can paint them with a GPU. [`Stickers`] paints them for files.

use beaker_collage::draw::{Finish, Sticker};
use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::imageops::{overlay, resize, FilterType};
use beaker_collage::image::{RgbImage, Rgba, RgbaImage};
use beaker_collage::{Backdrop, Bird, Place};
use rayon::prelude::*;

use super::air::Air;
use super::{Role, Scene, Shown, IN_FRONT};
use crate::draw::FINER;
use crate::rig::{Fix, Rig};
use crate::skin::{smooth, Skin};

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
    /// The point where a bird is, once for each of its layers, which follow. It can't be seen, and is for who wants to move them.
    Foot(usize),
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
    pub fn new(look: Look) -> Self {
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
    /// The wires that beaker draws, and the light on their upper edge, without which nobody would see them in front of trees or other
    /// dark things in somebody's photo. They never move.
    fn wires(&self) -> [Layer; 2] {
        let [mut wires, mut light] = [[58, 60, 66], [196, 200, 205]].map(Layer::plain);
        let [width, height] = self.size.map(|side| side as f32);
        let thick = (0.0026 * width.min(height)).max(1.2);
        let sky = (self.stage.sky - self.part.top) / self.part.size().y * height;
        for perch in self.perches.iter().filter(|perch| perch.is_drawn) {
            let line = |up: f32| {
                let along = perch.line.iter();
                Vec::from_iter(along.map(|at| (*at - Point::new(0.0, up), 1.0)))
            };
            wires.line(&line(0.0), thick);
            let is_in_sky = perch.line.iter().all(|at| at.y < sky);
            if self.stage.scenery.is_none() && !is_in_sky {
                light.line(&line(thick), 0.8 * thick);
            }
        }
        [wires, light]
    }

    /// Whether a bird is behind the [cover](Self::cover). Birds in the air are, too.
    pub(super) fn covers(&self, shown: &Shown) -> bool {
        self.cover.is_some_and(|line| shown.depth < 1.5 + line)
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
        self.named_for(time, skins, &shown, None)
    }

    /// The picture and the bones of each bird use the same vertices. The bones go above all the other layers.
    pub(super) fn named_for(
        &self,
        time: f32,
        skins: &[Skin],
        shown: &[Shown],
        mut bones: Option<&mut Vec<Layer>>,
    ) -> Vec<([usize; 2], Layer)> {
        let moment = time;
        // For the birds.
        let time = time * self.speed;
        // `Scene::at` has sorted them.
        let behind = shown.iter().filter(|shown| self.covers(shown)).count();
        let mut own = Vec::from_iter(self.own.iter().enumerate());
        // Those in the air are behind everything else, as they are in the picture.
        own.retain(|(_, own)| self.is_in_place(own));
        own.sort_by(|(_, a), (_, b)| a.bottom.total_cmp(&b.bottom));
        let mut own = own.into_iter().peekable();
        let [is_front, is_own, is_wires, is_plant, is_food] =
            [0, 1, 2, 3, 4].map(|k| self.actors.len() + k);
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
                let skin = &skins[next.bird];
                let bent = skin.bent(&next.pose);
                if let Some(bones) = &mut bones {
                    let moved = skin.bones_in(&bent);
                    let ends = moved.iter().flat_map(|bone| &bone.ends);
                    bones.push(Layer {
                        points: ends.map(|end| next.to_canvas(end.at)).collect(),
                        ..Layer::new(Look::Bones(next.bird))
                    });
                }
                let its = self.layers_of(next, &bent, time).into_iter().enumerate();
                layers.extend(its.map(|(k, layer)| ([next.actor, k], layer)));
            }
        }
        let wires = self.wires().into_iter().enumerate();
        for (k, wires) in wires.filter(|(_, wires)| !wires.points.is_empty()) {
            layers.insert(before_wires + k, ([is_wires, k], wires));
        }
        for (bird, food) in self.food(moment, shown) {
            let at = layers
                .iter()
                .position(|([actor, _], _)| Some(*actor) == bird);
            let at = at.unwrap_or(layers.len());
            layers.splice(
                at..at,
                (0..).zip(food).map(|(k, layer)| ([is_food, k], layer)),
            );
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
    fn layers_of(&self, shown: &Shown, bent: &[Point], time: f32) -> Vec<Layer> {
        let actor = &self.actors[shown.actor];
        let points = Vec::from_iter(bent.iter().map(|p| shown.to_canvas(*p)));
        let bird = Layer::new(Look::Bird(shown.bird));
        let mut layers = Vec::new();
        if let Some(ground) = shown.ground {
            layers.push(shadow(shown, ground, actor.body.half));
        }
        let Some(line) = shown.water else {
            layers.extend(blurred(Layer { points, ..bird }, shown.blur));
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
        // They stay the same if the list of the birds changes.
        let own = self.actors[shown.actor].script.route.start();
        let begins = Dice::new(own.x.to_bits().into()).roll();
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
/// is the result of [`backdrop`]. `None` if nobody is behind anything. On paper, it is what the design draws above the birds.
pub fn front(scene: &Scene, stage: &RgbaImage) -> Option<RgbaImage> {
    /// Grass has more color than the sky, by this much. Whether something is light or dark doesn't matter, or clouds would hide
    /// the birds as well.
    const OTHER: [f32; 2] = [0.12, 0.26];
    if let Some(paper) = &scene.paper {
        return paper.above.clone();
    }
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

/// A bird that is blurred along its way: many copies of it on top of each other, each of them nearly transparent.
fn blurred(bird: Layer, way: Point) -> Vec<Layer> {
    /// The distance between two copies in pixels. With a larger one, edges become lines.
    const EVERY: f32 = 2.5;
    const MOST: f32 = 24.0;
    /// What remains of the background where all copies are on top of each other.
    const LEFT: f32 = 0.03;
    let count = (way.length() / EVERY).ceil().min(MOST);
    if count < 2.0 {
        return vec![bird];
    }
    let opacity = 1.0 - libm::powf(LEFT, 1.0 / count);
    let copies = (0..count as u32).map(|k| {
        let off = way * (k as f32 / (count - 1.0) - 0.5);
        Layer {
            points: bird.points.iter().map(|point| *point + off).collect(),
            opacity: vec![opacity; bird.points.len()],
            ..bird.clone()
        }
    });
    copies.collect()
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
    /// How large the pictures of the scene are in which they are.
    size: [u32; 2],
    /// `None` for those that the scene leaves out.
    pictures: Vec<Option<Picture>>,
    /// Those that are in the picture of the stage, as large as on the canvas, and where they are.
    own: Vec<Option<(RgbaImage, [i64; 2])>>,
    /// With the triangles on which they are.
    plants: Vec<(Picture, Vec<[u32; 3]>)>,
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
    finished(bird, skin, size, size, &Finish::PLAIN)
}

/// The same with a border and a shadow, as for [`upright`].
fn finished(
    bird: &Bird,
    skin: &Skin,
    size: f32,
    typical: f32,
    finish: &Finish,
) -> (RgbaImage, Vec<Point>) {
    let sharp = size.min(1.5 * bird.unit);
    let (picture, corner) = upright(bird, sharp, typical * sharp / size, finish);
    let (width, height) = picture.dimensions();
    let uv = skin.rest.iter().map(|p| {
        let at = *p * sharp - corner;
        Point::new(at.x / width as f32, at.y / height as f32)
    });
    let uv = uv.collect();
    (picture, uv)
}

/// A cutout as it was photographed, with so many pixels per unit, and where the upper left corner of this picture is, in its pixels
/// from the middle of the bird. `typical` is as in [`Sticker::new`].
pub(super) fn upright(
    cutout: &Bird,
    size: f32,
    typical: f32,
    finish: &Finish,
) -> (RgbaImage, Point) {
    let place = Place::new(0, Point::default(), size);
    let sticker = Sticker::new(cutout, &place, typical, finish);
    let [left, top] = sticker.corner.map(|at| at as f32);
    (sticker.picture(), Point::new(left, top))
}

impl Scene {
    /// The picture of a bird in the light of the scene, and where each vertex of its skin is in it, as fractions of its size. It is as
    /// sharp as a canvas with `times` as many pixels from side to side needs it. `None` if the scene leaves the bird out.
    pub(crate) fn picture(
        &self,
        number: usize,
        bird: &Bird,
        skin: &Skin,
        times: f32,
    ) -> Option<(RgbaImage, Vec<Point>)> {
        let size = self.largest(number)? * times;
        let (mut picture, uv) = match &self.paper {
            Some(paper) => {
                let typical = paper.typical * FINER * times;
                finished(bird, skin, size, typical, &paper.finish)
            }
            None => picture(bird, skin, size),
        };
        self.light.shine(&mut picture);
        Some((picture, uv))
    }
}

/// The picture of a plant in a scene, by its position in [`Scene::plants`], and its mesh, whose points are fractions of the picture.
/// `scale` is how many pixels one of the canvas becomes. It should be a [little more](BENDS) than what is shown.
/// [`Scene::light`] still has to shine on it.
pub fn plant(scene: &Scene, plant: usize, cutout: &Bird, scale: f32) -> (RgbaImage, Layer) {
    let (planted, swaying) = (&scene.plants[plant].planted, &scene.swaying[plant]);
    let size = (planted.place(0, cutout).size * scale).min(1.5 * cutout.unit);
    let (picture, corner) = upright(cutout, size, size, &Finish::PLAIN);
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
    let layer = Layer {
        triangles: triangles.copied().collect(),
        points: uv,
        ..Layer::new(Look::Plant(plant))
    };
    (picture, layer)
}

impl Picture {
    pub fn new((picture, uv): (RgbaImage, Vec<Point>)) -> Self {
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

    /// Paints a bird whose vertices are at these points of the canvas. `opacity` is as in [`Layer::opacity`].
    pub fn paint(&self, canvas: &mut RgbaImage, skin: &Skin, points: &[Point], opacity: &[f32]) {
        let paint = |k: [usize; 3], [a, b, c]: [f32; 3]| {
            let first = opacity.get(k[0]);
            let opacity = first.map(|first| first * a + opacity[k[1]] * b + opacity[k[2]] * c);
            (self.at(k, [a, b, c]), opacity.unwrap_or(1.0))
        };
        let mut rest = &skin.triangles[..];
        for count in skin.parts {
            let (part, others) = rest.split_at(count.min(rest.len()));
            fill(canvas, points, part, paint);
            rest = others;
        }
    }

    /// The color between three vertices, with the share of each.
    fn at(&self, k: [usize; 3], [a, b, c]: [f32; 3]) -> [f32; 4] {
        self.sample(self.uv[k[0]] * a + self.uv[k[1]] * b + self.uv[k[2]] * c)
    }

    /// Transparent outside of the picture.
    fn sample(&self, uv: Point) -> [f32; 4] {
        let [columns, rows] = self.size;
        let (x, y) = (uv.x * columns as f32 - 0.5, uv.y * rows as f32 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (right, down) = (x - left, y - top);
        let (left, top) = (left as isize, top as isize);
        let mut sum = [0.0; 4];
        for (y, share) in [(top, 1.0 - down), (top + 1, down)] {
            if !(0..rows as isize).contains(&y) {
                continue;
            }
            let row = &self.pixels[y as usize * columns..][..columns];
            // A negative `x` is very large as `usize`, so it is outside, too.
            for (x, share) in [(left, share * (1.0 - right)), (left + 1, share * right)] {
                for (sum, value) in sum.iter_mut().zip(row.get(x as usize).unwrap_or(&[0.0; 4])) {
                    *sum += share * value;
                }
            }
        }
        sum
    }
}

impl Stickers {
    /// For pictures of the scene in this size.
    pub fn new(scene: &Scene, birds: &[Bird], skins: &[Skin], size: [u32; 2]) -> Self {
        let times = scene.times(size);
        let pictures = birds
            .par_iter()
            .zip(skins)
            .enumerate()
            .map(|(k, (bird, skin))| Some(Picture::new(scene.picture(k, bird, skin, times.x)?)));
        Self {
            size,
            pictures: pictures.collect(),
            own: Vec::new(),
            plants: Vec::new(),
        }
    }

    /// The opaque pixels of each bird, for the [palette](crate::gif::Colors::with_birds) of a GIF.
    pub(super) fn colors(&self) -> Vec<Vec<[u8; 3]>> {
        let pictures = self.pictures.iter().flatten();
        let pictures = pictures.map(|picture| opaque(&picture.pixels));
        let own = self.own.iter().flatten().map(|(cutout, _)| {
            let opaque = cutout.pixels().filter(|pixel| pixel.0[3] > 250);
            Vec::from_iter(opaque.map(|&Rgba([r, g, b, _])| [r, g, b]))
        });
        pictures.chain(own).collect()
    }

    /// Adds the cutouts of the birds that are in the picture of the stage, in the order of [`Scene::own`]. Each is as wide and as
    /// high as its box there. Other birds go in front of those that are `None`.
    pub fn with_own(mut self, scene: &Scene, cutouts: &[Option<RgbaImage>]) -> Self {
        let times = scene.times(self.size);
        let placed = |(cutout, area): (&Option<RgbaImage>, &Rect)| {
            let [left, right] = [area.left, area.right].map(|x| (x * times.x).round() as i64);
            let [top, bottom] = [area.top, area.bottom].map(|y| (y * times.y).round() as i64);
            let size = [right - left, bottom - top].map(|side| side.max(1) as u32);
            let cutout = resize(cutout.as_ref()?, size[0], size[1], FilterType::CatmullRom);
            Some((cutout, [left, top]))
        };
        self.own = cutouts.iter().zip(&scene.own).map(placed).collect();
        self
    }

    /// Adds the cutouts of [`Scene::plants`], in the same order.
    pub fn with_plants(mut self, scene: &Scene, cutouts: &[Bird]) -> Self {
        let scale = BENDS * scene.times(self.size).x;
        let plants = cutouts.iter().enumerate().map(|(k, cutout)| {
            let (mut picture, mesh) = plant(scene, k, cutout, scale);
            scene.light.shine(&mut picture);
            (Picture::new((picture, mesh.points)), mesh.triangles)
        });
        self.plants = plants.collect();
        self
    }

    /// Paints layers of the scene onto the stage. `front` is the part of the stage that hides what is behind it.
    pub fn paint(
        &self,
        canvas: &mut RgbaImage,
        scene: &Scene,
        layers: &[Layer],
        skins: &[Skin],
        front: Option<&RgbaImage>,
    ) {
        for layer in layers {
            let points = scene.larger(&layer.points, self.size);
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
                    if let Some((picture, triangles)) = self.plants.get(number) {
                        fill(canvas, &points, triangles, |k, shares| {
                            (picture.at(k, shares), 1.0)
                        });
                    }
                    continue;
                }
                Look::Plain(color) => {
                    fill_plain(canvas, layer, &points, color);
                    continue;
                }
                // `Reel` draws these.
                Look::Bones(_) | Look::Tag(_) | Look::Stage | Look::Foot(_) => continue,
            };
            let (Some(picture), skin) = (&self.pictures[bird], &skins[bird]) else {
                continue;
            };
            picture.paint(canvas, skin, &points, &layer.opacity);
        }
    }
}

/// The colors of the opaque pixels, which are the same if they were multiplied by the opacity.
fn opaque(pixels: &[[f32; 4]]) -> Vec<[u8; 3]> {
    let opaque = pixels.iter().filter(|pixel| pixel[3] > 250.0);
    let colors = opaque.map(|&[r, g, b, _]| [r, g, b].map(|value| value as u8));
    colors.collect()
}

/// Paints a layer in a plain color. `points` is where its vertices are on this canvas.
fn fill_plain(canvas: &mut RgbaImage, layer: &Layer, points: &[Point], [r, g, b]: [u8; 3]) {
    let color = [r, g, b, 255].map(f32::from);
    let paint = |k: [usize; 3], shares: [f32; 3]| {
        let all = k.into_iter().zip(shares);
        let opacity = all.map(|(k, share)| layer.opacity[k] * share).sum();
        (color, opacity)
    };
    fill(canvas, points, &layer.triangles, paint);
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
    let layer = layer.into_iter().enumerate();
    for (k, (color, opacity)) in layer.filter(|(_, (color, _))| color[3] > 0.0) {
        let above = color.map(|value| value * opacity);
        let (x, y) = (left + k % columns, top + k / columns);
        let below = canvas.get_pixel_mut(x as u32, y as u32);
        let rest = 1.0 - above[3] / 255.0;
        for (below, above) in below.0.iter_mut().zip(above) {
            *below = (above + f32::from(*below) * rest).round().min(255.0) as u8;
        }
    }
}
