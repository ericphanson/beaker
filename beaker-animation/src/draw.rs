//! Draws bent birds on a canvas, without a GPU, for files. A GUI draws the same triangles as a textured mesh.

use beaker_collage::draw::{Finish, Sticker};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::{Bird, Place};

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
        }
    }

    pub fn draw(&self, canvas: &mut RgbaImage, pose: &Pose) {
        let frame = self.place.frame();
        let points = self.skin.bent(pose);
        let points = Vec::from_iter(points.into_iter().map(|p| frame.to_canvas(p)));
        let mut rest = &self.skin.triangles[..];
        for count in self.skin.parts {
            let (part, others) = rest.split_at(count.min(rest.len()));
            self.draw_part(canvas, &points, part);
            rest = others;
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
