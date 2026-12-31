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
    /// TRIAL: a picture for each layer.
    layers: Option<[Vec<[f32; 4]>; 3]>,
}

impl Puppet {
    /// `typical` is the size of a typical bird on the canvas, as in [`Sticker::new`].
    pub fn new(bird: &Bird, rig: Rig, place: Place, typical: f32, finish: &Finish) -> Self {
        let scale = (FINER * place.size).min(1.5 * bird.unit.max(place.size));
        let upright = Place::new(place.bird, Point::default(), scale);
        let sticker = Sticker::new(bird, &upright, typical * scale / place.size, finish);
        // TRIAL: PAD=1 leaves as much room around the bird as a border takes, so that the mesh is the same as with one.
        let pad = if std::env::var("PAD").as_deref() == Ok("1") { (0.06 * scale) as u32 } else { 0 };
        let inner = sticker.picture();
        let mut picture = RgbaImage::new(inner.width() + 2 * pad, inner.height() + 2 * pad);
        for (x, y, pixel) in inner.enumerate_pixels() {
            picture.put_pixel(x + pad, y + pad, *pixel);
        }
        let (width, height) = picture.dimensions();
        let corner = Point::new(sticker.corner[0] as f32 - pad as f32, sticker.corner[1] as f32 - pad as f32);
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
        let layers = (crate::skin::mode(bird) == 2 && !skin.rig.wings.is_empty()).then(|| {
            let all = Vec::from_iter(picture.pixels().map(premultiplied));
            layers(bird, &all, width as usize, |x, y| {
                (corner + Point::new(x as f32 + 0.5, y as f32 + 0.5)) / scale
            }, scale, &Vec::from_iter(skin.rig.wings.iter().filter(|wing| crate::skin::near_share(bird, wing) < 0).map(|wing| [wing.shoulder, wing.wrist])), &crate::wings::on_trunk(&skin.rig))
        });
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
            layers,
        }
    }

    pub fn draw(&self, canvas: &mut RgbaImage, pose: &Pose) {
        let frame = self.place.frame();
        let points = self.skin.bent(pose);
        let points = Vec::from_iter(points.into_iter().map(|p| frame.to_canvas(p)));
        let mut rest = &self.skin.triangles[..];
        for (number, count) in self.skin.parts.into_iter().enumerate() {
            let (part, others) = rest.split_at(count.min(rest.len()));
            let picture = self.layers.as_ref().map_or(&self.picture, |all| &all[number]);
            self.draw_part(canvas, &points, part, picture);
            rest = others;
        }
    }

    fn draw_part(
        &self,
        canvas: &mut RgbaImage,
        points: &[Point],
        triangles: &[[u32; 3]],
        picture: &[[f32; 4]],
    ) {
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
            self.fill(&mut layer, columns, at, uv, picture);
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

    fn fill(
        &self,
        layer: &mut [[f32; 4]],
        columns: usize,
        at: [Point; 3],
        uv: [Point; 3],
        picture: &[[f32; 4]],
    ) {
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
                    // TRIAL: a mesh that folds over itself is drawn over what is below, instead of erasing it.
                    let above = self.sample(uv[0] * a + uv[1] * b + uv[2] * c, picture);
                    let below = &mut layer[y * columns + x];
                    let through = 1.0 - above[3] / 255.0;
                    *below = std::array::from_fn(|n| above[n] + below[n] * through);
                }
            }
        }
    }

    fn sample(&self, uv: Point, picture: &[[f32; 4]]) -> [f32; 4] {
        let [columns, rows] = self.size;
        let x = (uv.x * columns as f32 - 0.5).clamp(0.0, columns as f32 - 1.001);
        let y = (uv.y * rows as f32 - 0.5).clamp(0.0, rows as f32 - 1.001);
        let (column, row) = (x as usize, y as usize);
        let (right, down) = (x - column as f32, y - row as f32);
        let first = row * columns + column;
        let next = (first + columns).min(picture.len() - 2);
        std::array::from_fn(|k| {
            let between =
                |at: usize| picture[at][k] * (1.0 - right) + picture[at + 1][k] * right;
            between(first) * (1.0 - down) + between(next) * down
        })
    }
}

/// TRIAL: the far wing, the trunk and the near wing, each with what is probably behind the others, in the colors of its edge.
fn layers(
    bird: &Bird,
    all: &[[f32; 4]],
    width: usize,
    at: impl Fn(usize, usize) -> Point,
    scale: f32,
    roots: &[[Point; 2]],
    on_trunk: &dyn Fn(Point) -> bool,
) -> [Vec<[f32; 4]>; 3] {
    let height = all.len() / width;
    let part = Vec::from_iter((0..all.len()).map(|k| {
        let p = at(k % width, k / width);
        let part = bird.part_at(p);
        if part > 0 || all[k][3] < 1.0 {
            return part;
        }
        let near = (0..8).map(|k| bird.part_at(p + Point::toward(45.0 * k as f32) * (2.0 / scale)));
        near.max().unwrap_or(0)
    }));
    let cut = |is_own: &dyn Fn(u8) -> bool, reach: f32, may_be: &dyn Fn(usize) -> bool| {
        let away = distances(&Vec::from_iter(part.iter().map(|&part| is_own(part))), width);
        let into = distances(&Vec::from_iter((0..all.len()).map(|k| !is_own(part[k]) && all[k][3] > 0.0)), width);
        let inner = |k: usize| if is_own(part[k]) && into[k] > 0.012 * scale { all[k] } else { [0.0; 4] };
        let filled = spread(&Vec::from_iter((0..all.len()).map(inner)), width);
        let pick = |k: usize| {
            if is_own(part[k]) {
                all[k]
            } else if all[k][3] > 0.0 && away[k] < reach * scale && may_be(k) {
                filled[k].map(|value| value * all[k][3] / 255.0)
            } else {
                [0.0; 4]
            }
        };
        Vec::from_iter((0..all.len()).map(pick))
    };
    let corners = |is_own: &dyn Fn(u8) -> bool| {
        let own = (0..all.len()).filter(|&k| is_own(part[k]) && (k % width + k / width) % 3 == 0);
        hull(own.map(|k| Point::new((k % width) as f32, (k / width) as f32)).collect())
    };
    let trunk = corners(&|part| [1, 2, 5].contains(&part));
    let inside = |hull: &[Point], k: usize, room: f32| {
        let p = Point::new((k % width) as f32, (k / width) as f32);
        (0..hull.len()).all(|n| {
            let (a, b) = (hull[n], hull[(n + 1) % hull.len()]);
            let (line, off) = (b - a, p - a);
            (line.x * off.y - line.y * off.x) / line.length().max(1e-3) > -room
        })
    };
    let _ = height;
    // The far wing goes on behind the body to its shoulder.
    let root = |k: usize| {
        let p = at(k % width, k / width);
        roots.iter().any(|&line| crate::wings::from_line(p, line) < 0.09)
    };
    let short = cut(&|part| part == 4, 0.07, &|_| true);
    let long = cut(&|part| part == 4, 0.6, &root);
    let far = Vec::from_iter(short.iter().zip(&long).map(|(a, b)| if a[3] > 0.0 { *a } else { *b }));
    [
        far,
        cut(&|part| ![3, 4].contains(&part), 0.35, &|k| part[k] == 3 && inside(&trunk, k, 0.0) && on_trunk(at(k % width, k / width))),
        cut(&|part| part == 3, 0.0, &|_| false),
    ]
}

fn hull(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let turn = |a: Point, b: Point, c: Point| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let half = |points: &mut dyn Iterator<Item = Point>| {
        let mut chain: Vec<Point> = Vec::new();
        for p in points {
            while chain.len() > 1 && turn(chain[chain.len() - 2], chain[chain.len() - 1], p) <= 0.0 {
                chain.pop();
            }
            chain.push(p);
        }
        chain.pop();
        chain
    };
    let mut all = half(&mut points.iter().copied());
    all.extend(half(&mut points.iter().rev().copied()));
    all
}

/// Colors where there are none, from the nearest ones: each level of a pyramid fills the gaps of the finer one.
fn spread(own: &[[f32; 4]], width: usize) -> Vec<[f32; 4]> {
    let height = own.len() / width;
    if width < 2 || height < 2 {
        return own.iter().map(|p| if p[3] > 0.0 { p.map(|v| v * 255.0 / p[3]) } else { [0.0; 4] }).collect();
    }
    let (columns, rows) = (width.div_ceil(2), height.div_ceil(2));
    let mut small = vec![[0.0_f32; 4]; columns * rows];
    for (k, p) in own.iter().enumerate() {
        let to = &mut small[k / width / 2 * columns + k % width / 2];
        for (sum, value) in to.iter_mut().zip(p) {
            *sum += value / 4.0;
        }
    }
    for p in &mut small {
        // A cell with few pixels counts as much as a full one.
        if p[3] > 0.0 {
            let full = 255.0 / p[3].max(1.0);
            let full = full.min(4.0);
            *p = p.map(|v| v * full);
        }
    }
    let coarse = spread(&small, columns);
    let at = |x: f32, y: f32| {
        let x = x.clamp(0.0, (columns - 1) as f32);
        let y = y.clamp(0.0, (rows - 1) as f32);
        let (c, r) = ((x as usize).min(columns.saturating_sub(2)), (y as usize).min(rows.saturating_sub(2)));
        let (u, v) = (x - c as f32, y - r as f32);
        let get = |c: usize, r: usize| coarse[(r.min(rows - 1)) * columns + c.min(columns - 1)];
        let (a, b, d, e) = (get(c, r), get(c + 1, r), get(c, r + 1), get(c + 1, r + 1));
        std::array::from_fn::<f32, 4, _>(|n| {
            (a[n] * (1.0 - u) + b[n] * u) * (1.0 - v) + (d[n] * (1.0 - u) + e[n] * u) * v
        })
    };
    Vec::from_iter(own.iter().enumerate().map(|(k, p)| {
        let far = at((k % width) as f32 / 2.0 - 0.25, (k / width) as f32 / 2.0 - 0.25);
        let rest = 1.0 - p[3] / 255.0;
        std::array::from_fn(|n| p[n] + far[n] * rest)
    }))
}

/// How far each pixel is from the nearest one of these, about.
fn distances(from: &[bool], width: usize) -> Vec<f32> {
    let mut all = Vec::from_iter(from.iter().map(|is| if *is { 0.0 } else { 1e9 }));
    let height = all.len() / width;
    for _ in 0..2 {
        for k in 0..all.len() {
            let (x, y) = (k % width, k / width);
            if x > 0 { all[k] = f32::min(all[k], all[k - 1] + 1.0); }
            if y > 0 { all[k] = f32::min(all[k], all[k - width] + 1.0); }
            if x > 0 && y > 0 { all[k] = f32::min(all[k], all[k - width - 1] + 1.414); }
            if x + 1 < width && y > 0 { all[k] = f32::min(all[k], all[k - width + 1] + 1.414); }
        }
        for k in (0..all.len()).rev() {
            let (x, y) = (k % width, k / width);
            if x + 1 < width { all[k] = f32::min(all[k], all[k + 1] + 1.0); }
            if y + 1 < height { all[k] = f32::min(all[k], all[k + width] + 1.0); }
            if x + 1 < width && y + 1 < height { all[k] = f32::min(all[k], all[k + width + 1] + 1.414); }
            if x > 0 && y + 1 < height { all[k] = f32::min(all[k], all[k + width - 1] + 1.414); }
        }
    }
    all
}
