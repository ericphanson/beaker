//! Draws bent birds on a canvas, without a GPU, for files. A GUI draws the same triangles as a textured mesh.

use beaker_collage::draw::{Finish, Sticker};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::{Bird, Place};

use crate::bones::Bone;
use crate::reason::Source;
use crate::rig::Rig;
use crate::skin::{Pose, Skin};

/// The picture has this many times the pixels of the canvas from side to side, so that bending does not blur it.
const FINER: f32 = 1.5;

/// A bird that is ready to be drawn in any pose.
pub struct Puppet {
    pub skin: Skin,
    pub place: Place,
    /// Where each vertex is in the picture, as fractions of its size.
    uv: Vec<Point>,
    /// The bird, with its border and its shadow if it has them. Colors are multiplied by the opacity.
    picture: Vec<[f32; 4]>,
    size: [usize; 2],
    /// How wide the lines of its bones are, in pixels, if they are shown.
    pub bones: Option<f32>,
}

impl Puppet {
    /// `typical` is the size of a typical bird on the canvas, as in [`Sticker::new`].
    pub fn new(bird: &Bird, rig: Rig, place: Place, typical: f32, finish: &Finish) -> Self {
        let scale = (FINER * place.size).min(1.5 * bird.unit.max(place.size));
        let upright = Place::new(place.bird, Point::default(), scale);
        let sticker = Sticker::new(bird, &upright, typical * scale / place.size, finish);
        let picture = sticker.picture();
        let (width, height) = picture.dimensions();
        let corner = Point::new(sticker.corner[0] as f32, sticker.corner[1] as f32);
        let area = Rect::around([corner, corner + Point::new(width as f32, height as f32)]);
        let area = Rect::around(area.corners().map(|corner| corner / scale));
        let premultiplied = |pixel: &Rgba<u8>| {
            let [r, g, b, alpha] = pixel.0.map(f32::from);
            [
                r * alpha / 255.0,
                g * alpha / 255.0,
                b * alpha / 255.0,
                alpha,
            ]
        };
        let skin = Skin::new(bird, rig, &area);
        let whole = area.size();
        let uv = skin.rest.iter().map(|p| {
            let off = *p - Point::new(area.left, area.top);
            Point::new(off.x / whole.x, off.y / whole.y)
        });
        Self {
            uv: uv.collect(),
            skin,
            place,
            picture: picture.pixels().map(premultiplied).collect(),
            size: [width as usize, height as usize],
            bones: None,
        }
    }

    pub fn draw(&self, canvas: &mut RgbaImage, pose: &Pose) {
        let frame = self.place.frame();
        let bent = self.skin.bent(pose);
        let points = Vec::from_iter(bent.iter().map(|p| frame.to_canvas(*p)));
        let mut rest = &self.skin.triangles[..];
        for count in self.skin.parts {
            let (part, others) = rest.split_at(count.min(rest.len()));
            self.draw_part(canvas, &points, part);
            rest = others;
        }
        if let Some(width) = self.bones {
            draw_bones(
                canvas,
                &self.skin.bones_in(&bent),
                |p| frame.to_canvas(p),
                width,
            );
        }
    }

    fn draw_part(&self, canvas: &mut RgbaImage, points: &[Point], triangles: &[[u32; 3]]) {
        let used = triangles.iter().flatten().map(|&k| points[k as usize]);
        let bounds = Rect::around(used);
        let (width, height) = (canvas.width() as f32, canvas.height() as f32);
        let left = bounds.left.floor().clamp(0.0, width) as usize;
        let top = bounds.top.floor().clamp(0.0, height) as usize;
        let right = bounds.right.ceil().clamp(0.0, width) as usize;
        let bottom = bounds.bottom.ceil().clamp(0.0, height) as usize;
        if right <= left || bottom <= top {
            return;
        }
        // The triangles are drawn on a layer of their own first, because their edges would show otherwise.
        let columns = right - left;
        let mut layer = vec![[0.0_f32; 4]; columns * (bottom - top)];
        let corner = Point::new(left as f32, top as f32);
        for triangle in triangles {
            let at = triangle.map(|k| points[k as usize] - corner);
            let uv = triangle.map(|k| self.uv[k as usize]);
            self.fill(&mut layer, columns, at, uv);
        }
        for (k, above) in layer.iter().enumerate().filter(|(_, above)| above[3] > 0.0) {
            let (x, y) = (left + k % columns, top + k / columns);
            let below = canvas.get_pixel_mut(x as u32, y as u32);
            let rest = 1.0 - above[3] / 255.0;
            let under = f32::from(below.0[3]) * rest;
            let alpha = above[3] + under;
            for (below, above) in below.0.iter_mut().zip(&above[..3]) {
                *below = ((above * 255.0 + f32::from(*below) * under) / alpha).round() as u8;
            }
            below.0[3] = alpha.round() as u8;
        }
    }

    fn fill(&self, layer: &mut [[f32; 4]], columns: usize, at: [Point; 3], uv: [Point; 3]) {
        let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
        let whole = cross(at[1] - at[0], at[2] - at[0]);
        if whole.abs() < 1e-6 {
            return;
        }
        let bounds = Rect::around(at);
        let rows = layer.len() / columns;
        let first = |least: f32| (least - 0.5).ceil().max(0.0) as usize;
        let last = |most: f32, count: usize| {
            ((most - 0.5).floor() + 1.0).clamp(0.0, count as f32) as usize
        };
        for y in first(bounds.top)..last(bounds.bottom, rows) {
            for x in first(bounds.left)..last(bounds.right, columns) {
                let p = Point::new(x as f32 + 0.5, y as f32 + 0.5);
                let b = cross(p - at[0], at[2] - at[0]) / whole;
                let c = cross(at[1] - at[0], p - at[0]) / whole;
                let a = 1.0 - b - c;
                const EDGE: f32 = -1e-4;
                if a >= EDGE && b >= EDGE && c >= EDGE {
                    // A wing or a leg can lie on another part of the bird, which can be seen beside its feathers.
                    let above = self.sample(uv[0] * a + uv[1] * b + uv[2] * c);
                    let below = &mut layer[y * columns + x];
                    let rest = 1.0 - above[3] / 255.0;
                    *below = std::array::from_fn(|k| above[k] + below[k] * rest);
                }
            }
        }
    }

    fn sample(&self, uv: Point) -> [f32; 4] {
        let [columns, rows] = self.size;
        let x = (uv.x * columns as f32 - 0.5).clamp(0.0, columns as f32 - 1.001);
        let y = (uv.y * rows as f32 - 0.5).clamp(0.0, rows as f32 - 1.001);
        let (column, row) = (x as usize, y as usize);
        let (right, down) = (x - column as f32, y - row as f32);
        let first = row * columns + column;
        let next = (first + columns).min(self.picture.len() - 2);
        std::array::from_fn(|k| {
            let between =
                |at: usize| self.picture[at][k] * (1.0 - right) + self.picture[at + 1][k] * right;
            between(first) * (1.0 - down) + between(next) * down
        })
    }
}

/// The dark edge of a bone, which makes the white line visible on every bird, and how opaque it is.
const DARK: f32 = 1.0;
const OPACITY: f32 = 110.0 / 255.0;
/// The radius of a joint, in widths of a line.
const JOINT: f32 = 1.7;

/// Draws bones as white lines with a dark edge. A joint that the detector has found, or that a person has put there, is a
/// disc, and one that was only guessed from the outline is a ring. `width` is that of the lines, in pixels.
pub fn draw_bones(
    canvas: &mut RgbaImage,
    bones: &[Bone],
    to_canvas: impl Fn(Point) -> Point,
    width: f32,
) {
    let radius = JOINT * width;
    let ends = Vec::from_iter(
        bones
            .iter()
            .map(|bone| bone.ends.map(|end| to_canvas(end.at))),
    );
    // How far outside a pixel is, in pixels: of a line between two joints, and of a joint.
    let off_line = |p: Point, [from, to]: [Point; 2]| {
        let whole = to - from;
        let length = whole.length().max(1e-3);
        let along = whole / length;
        let (first, last) = (
            radius.min(length / 2.0),
            (length - radius).max(length / 2.0),
        );
        let at = (p - from).dot(along).clamp(first, last);
        (p - from - along * at).length() - width / 2.0
    };
    let off_joint = |p: Point, at: Point, from: Source| {
        let away = (p - at).length() - radius;
        match from {
            Source::Outline => away.abs() - width / 3.0,
            _ => away,
        }
    };
    let off = |p: Point| {
        let off = bones.iter().zip(&ends).map(|(bone, ends)| {
            let joints = bone.ends.iter().zip(ends);
            let joints = joints.map(|(end, at)| off_joint(p, *at, end.from));
            joints.fold(off_line(p, *ends), f32::min)
        });
        off.fold(f32::INFINITY, f32::min)
    };
    let area = Rect::around(ends.iter().flatten().copied()).grown(radius + width + DARK);
    for y in area.top.max(0.0) as u32..area.bottom.max(0.0) as u32 {
        for x in area.left.max(0.0) as u32..area.right.max(0.0) as u32 {
            let Some(pixel) = canvas.get_pixel_mut_checked(x, y) else {
                break;
            };
            let off = off(Point::new(x as f32 + 0.5, y as f32 + 0.5));
            let covers = |off: f32| (0.5 - off).clamp(0.0, 1.0);
            let (dark, white) = (OPACITY * covers(off - DARK), covers(off));
            for value in &mut pixel.0[..3] {
                let below = f32::from(*value) * (1.0 - dark);
                *value = (below + (255.0 - below) * white).round() as u8;
            }
            let above = 255.0 * (1.0 - (1.0 - dark) * (1.0 - white));
            pixel.0[3] = pixel.0[3].max(above as u8);
        }
    }
}
