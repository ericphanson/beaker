//! Draws the bones of birds without a GPU, for files.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::RgbaImage;
use beaker_collage::reason::Source;

use crate::bones::Bone;

/// The picture has this many times the pixels of the canvas from side to side, so that bending does not blur it.
pub(crate) const FINER: f32 = 1.5;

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
