//! Draws bent birds on a canvas, without a GPU, for files. A GUI draws the same triangles as a textured mesh.

use beaker_collage::draw::{Finish, Sticker};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::{foot, Bird, Place};

use crate::bones::Bone;
use crate::live::Mesh;
use crate::reason::Source;
use crate::rig::Rig;
use crate::skin::{Pose, Skin};

/// The picture has this many times the pixels of the canvas from side to side, so that bending does not blur it.
pub(crate) const FINER: f32 = 1.5;

/// A bird that is ready to be drawn in any pose.
pub struct Puppet {
    pub skin: Skin,
    pub place: Place,
    /// Where it holds on to a wire or a bough, in units. `None` for decorations.
    pub(crate) foot: Option<Point>,
    /// Where each vertex is in the picture, as fractions of its size.
    uv: Vec<Point>,
    /// The bird, with its border and its shadow if it has them. Colors are multiplied by the opacity.
    picture: Vec<[f32; 4]>,
    size: [usize; 2],
    /// How wide the lines of its bones are, in pixels, if they are shown.
    pub bones: Option<f32>,
}

/// The colors of the opaque pixels, which are the same if they were multiplied by the opacity.
pub(crate) fn opaque(pixels: &[[f32; 4]]) -> Vec<[u8; 3]> {
    let opaque = pixels.iter().filter(|pixel| pixel[3] > 250.0);
    let colors = opaque.map(|&[r, g, b, _]| [r, g, b].map(|value| value as u8));
    colors.collect()
}

/// A picture whose colors were multiplied by the opacity, as others have it.
pub(crate) fn unmultiplied(pixels: &[[f32; 4]], size: [usize; 2]) -> RgbaImage {
    let [width, height] = size.map(|side| side as u32);
    RgbaImage::from_fn(width, height, |x, y| {
        let [r, g, b, alpha] = pixels[y as usize * size[0] + x as usize];
        let [r, g, b] = [r, g, b].map(|value| (value * 255.0 / alpha.max(1.0)).round() as u8);
        Rgba([r, g, b, alpha.round() as u8])
    })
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
            foot: (!bird.is_decoration).then(|| foot(bird)),
            picture: picture.pixels().map(premultiplied).collect(),
            size: [width as usize, height as usize],
            bones: None,
        }
    }

    /// Where its vertices are on the canvas if it is at this point.
    pub(crate) fn points(&self, at: Point, pose: &Pose) -> Vec<Point> {
        let frame = Place { at, ..self.place }.frame();
        let bent = self.skin.bent(pose);
        bent.iter().map(|p| frame.to_canvas(*p)).collect()
    }

    pub(crate) fn mesh(&self) -> Mesh {
        Mesh {
            places: self.uv.clone(),
            triangles: self.skin.triangles.clone(),
        }
    }

    /// The opaque pixels of a bird, and nothing for a decoration.
    pub(crate) fn colors(&self) -> Option<Vec<[u8; 3]>> {
        self.foot.map(|_| opaque(&self.picture))
    }

    pub(crate) fn picture(&self) -> RgbaImage {
        unmultiplied(&self.picture, self.size)
    }

    pub fn draw(&self, canvas: &mut RgbaImage, pose: &Pose) {
        self.draw_at(self.place.at, canvas, pose);
    }

    /// The same if it is at this point of the canvas.
    pub(crate) fn draw_at(&self, at: Point, canvas: &mut RgbaImage, pose: &Pose) {
        let frame = Place { at, ..self.place }.frame();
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

/// The edge of a bone, which makes the white line visible on every bird, and how opaque it is.
const DARK: [f32; 3] = [16.0, 24.0, 32.0];
const OPACITY: f32 = 0.6;
/// How wide that edge is, the radius of a joint, and that of the hole in a ring, in widths of a line.
const EDGE: f32 = 0.65;
const JOINT: f32 = 1.5;
const HOLE: f32 = 0.85;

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
    // How far outside of a line or of the nearest joint a pixel is, in pixels.
    let off_line = |p: Point, [from, to]: [Point; 2]| {
        let whole = to - from;
        let length = whole.length().max(1e-3);
        let along = whole / length;
        let at = (p - from).dot(along).clamp(0.0, length);
        (p - from - along * at).length() - width / 2.0
    };
    let least = |offs: &mut dyn Iterator<Item = f32>| offs.fold(f32::INFINITY, f32::min);
    let joints = bones.iter().zip(&ends).flat_map(|(bone, at)| {
        let is_hollow = bone.ends.map(|end| end.from == Source::Outline);
        at.iter().copied().zip(is_hollow)
    });
    let joints = Vec::from_iter(joints);
    let covers = |off: f32| (0.5 - off).clamp(0.0, 1.0);
    let edge = EDGE * width;
    let area = Rect::around(joints.iter().map(|(at, _)| *at)).grown(radius + edge + 1.0);
    for y in area.top.max(0.0) as u32..area.bottom.max(0.0) as u32 {
        for x in area.left.max(0.0) as u32..area.right.max(0.0) as u32 {
            let Some(pixel) = canvas.get_pixel_mut_checked(x, y) else {
                break;
            };
            let p = Point::new(x as f32 + 0.5, y as f32 + 0.5);
            let line = least(&mut ends.iter().map(|ends| off_line(p, *ends)));
            let joint = least(&mut joints.iter().map(|(at, _)| (p - *at).length()));
            let hollow = joints.iter().filter(|(_, is_hollow)| *is_hollow);
            let hole = least(&mut hollow.map(|(at, _)| (p - *at).length())) - HOLE * width;
            let off = line.min(joint - radius);
            let dark = OPACITY * covers(off - edge);
            let white = covers(off);
            let hole = covers(hole);
            for (value, dark_value) in pixel.0.iter_mut().zip(DARK) {
                let mix = |below: f32, above: f32, share: f32| below + (above - below) * share;
                let edged = mix(f32::from(*value), dark_value, dark);
                *value = mix(mix(edged, 255.0, white), dark_value, hole).round() as u8;
            }
            let above = 255.0 * (1.0 - (1.0 - dark) * (1.0 - white) * (1.0 - hole));
            pixel.0[3] = pixel.0[3].max(above as u8);
        }
    }
}
