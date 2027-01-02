//! The bones of a bird, drawn over it. They are white with a dark edge, like the marks of `parts` on photos.

use beaker::collage::joints::{Joints, Mark};
use beaker::collage::Point;
use beaker::collage::Source;
use beaker_animation::{Limb, Rig};
use egui::{Color32, Painter, Pos2, Shape, Stroke};
use serde::{Deserialize, Serialize};

use crate::collage::cutouts::Cutout;

/// The edge of white marks.
const EDGE: Color32 = Color32::from_rgba_premultiplied(10, 14, 19, 153);
const DARK: Color32 = Color32::from_rgb(16, 24, 32);

/// The bones of a bird on its photo, and what the page says about them.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Bones {
    pub all: Vec<Bone>,
    /// Names the limbs that the bird has and beaker has not found.
    pub missing: Option<String>,
}

/// A limb from joint to joint: a leg, for example, or the neck.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bone {
    /// In widths of the photo.
    pub joints: Vec<[f32; 2]>,
    /// What it is, and how sure the detector is of it.
    pub label: String,
}

impl Bones {
    /// The bones between joints that the detector has found. `Rig` can also guess some from the outline of a bird, but that is
    /// not good enough to be shown as a fact (docs/development/gui.md).
    pub fn of(cutout: Cutout) -> Self {
        let Some((part, bird)) = cutout.about.part.zip(cutout.bird()) else {
            return Self::default();
        };
        let Some(joints) = &bird.about.joints else {
            return Self::default();
        };
        let marks = marks(joints);
        let marks = marks.map(|mark| (bird.to_units(mark.at), mark.sure));
        let marks = Vec::from_iter(marks);
        let scale = part.size().x / bird.pixels.width() as f32;
        let in_photo = |at: Point| {
            let at = (at * bird.unit + bird.middle) * scale;
            [part.left + at.x, part.top + at.y]
        };
        let (rig, mut limbs) = (Rig::of(&bird), Vec::new());
        // A leg and a wing have two bones.
        for bones in rig.bones().chunk_by(|a, b| a.limb == b.limb) {
            let ends = bones.iter().flat_map(|bone| bone.ends);
            let has_guess = ends.clone().any(|end| end.from != Source::Photo);
            let sure = ends.clone().filter_map(|end| {
                let found = marks.iter().find(|(at, _)| (*at - end.at).length() < 1e-4);
                found.map(|(_, sure)| *sure)
            });
            let Some(sure) = sure.reduce(f32::min).filter(|_| !has_guess) else {
                continue;
            };
            let (limb, name) = (bones[0].limb, name(bones[0].limb));
            let others = bones.iter().map(|bone| bone.ends[1].at);
            let joints = [bones[0].ends[0].at].into_iter().chain(others);
            let joints = joints.map(in_photo).collect();
            let label = format!("{name}, {} sure", percent(sure));
            limbs.push((limb, Bone { joints, label }));
        }
        let missing = missing(&Vec::from_iter(limbs.iter().map(|one| one.0)), &rig);
        Self {
            all: limbs.into_iter().map(|one| one.1).collect(),
            missing,
        }
    }
}

/// Folded wings have no bones, and the feet of a bird in the air are in its feathers.
fn missing(limbs: &[Limb], rig: &Rig) -> Option<String> {
    let count = |is_own: fn(&Limb) -> bool| limbs.iter().filter(|limb| is_own(limb)).count();
    let (pair, one) = match rig.is_flying {
        true => (count(|limb| matches!(limb, Limb::Wing(_))), "wing"),
        false => (count(|limb| matches!(limb, Limb::Leg(_))), "leg"),
    };
    let tail = (!limbs.contains(&Limb::Tail)).then(|| "the tail".to_owned());
    let pair = match pair {
        0 => Some(format!("the {one}s")),
        1 => Some(format!("one {one}")),
        _ => None,
    };
    let missing = Vec::from_iter(tail.into_iter().chain(pair));
    (!missing.is_empty()).then(|| format!("Not found: {}.", missing.join(" and ")))
}

fn marks(joints: &Joints) -> impl Iterator<Item = Mark> + '_ {
    let limbs = joints.legs.iter().chain(&joints.wings).flatten();
    let others = [joints.bill, joints.neck, joints.tail_base, joints.tail];
    limbs.copied().chain(others)
}

fn name(limb: Limb) -> &'static str {
    match limb {
        Limb::Bill => "Beak",
        Limb::Neck => "Neck",
        Limb::Back => "Back",
        Limb::Tail => "Tail",
        Limb::Leg(_) => "Leg",
        Limb::Wing(_) => "Wing",
    }
}

/// Nothing is certain.
pub fn percent(sure: f32) -> String {
    format!("{:.0}%", (100.0 * sure).clamp(1.0, 99.0))
}

/// Draws the bones of a bird. `size` is the length of the bird on the screen: lines are thin on small birds.
pub fn draw(painter: &Painter, bones: &[Bone], size: f32, on_screen: impl Fn([f32; 2]) -> Pos2) {
    let on_screen = |bone: &Bone| Vec::from_iter(bone.joints.iter().map(|at| on_screen(*at)));
    draw_lines(painter, &Vec::from_iter(bones.iter().map(on_screen)), size);
}

/// The same for a bird that moves. Joints that were only guessed from the outline are open.
pub fn draw_rig(
    painter: &Painter,
    bones: &[beaker_animation::Bone],
    size: f32,
    on_screen: impl Fn(Point) -> Pos2,
) {
    let line = |bone: &beaker_animation::Bone| bone.ends.map(|end| on_screen(end.at)).to_vec();
    let width = draw_lines(painter, &Vec::from_iter(bones.iter().map(line)), size);
    let ends = bones.iter().flat_map(|bone| bone.ends);
    for end in ends.filter(|end| end.from == Source::Outline) {
        painter.circle_filled(on_screen(end.at), width, DARK);
    }
}

/// Returns how wide the lines are.
fn draw_lines(painter: &Painter, bones: &[Vec<Pos2>], size: f32) -> f32 {
    let width = (size / 110.0).clamp(1.0, 2.0);
    for (more, color) in [(1.3, EDGE), (0.0, Color32::WHITE)] {
        let more = more * width.sqrt();
        for bone in bones {
            let stroke = Stroke::new(width + 2.0 * more, color);
            painter.add(Shape::line(bone.clone(), stroke));
        }
        for at in bones.iter().flatten() {
            painter.circle_filled(*at, 1.7 * width + more, color);
        }
    }
    width
}

#[cfg(test)]
mod tests {
    use egui::{pos2, Rect};

    use super::*;
    use crate::examples;

    #[test]
    fn bones_are_on_the_bird_and_say_how_sure_they_are() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cutouts");
        let mut count = 0;
        for (file, part, mut bird) in examples::birds() {
            let bytes = std::fs::read(folder.join(file)).unwrap();
            let mut of = |joints| {
                bird.joints = joints;
                let cutout = Cutout::stored(&bytes, part, 1400, &bird).unwrap();
                Bones::of(cutout.at_most(480))
            };
            // Nothing is guessed.
            let without = of(None);
            assert!(
                without.all.is_empty() && without.missing.is_none(),
                "{file}"
            );
            let bones = of(examples::joints(file.as_ref(), 0));
            let is_neck = |bone: &Bone| bone.label.starts_with("Neck, ");
            count += usize::from(bones.all.iter().any(is_neck));
            let bbox = bird.body.bbox;
            let area = Rect::from_min_max(pos2(bbox.x1, bbox.y1), pos2(bbox.x2, bbox.y2));
            for bone in &bones.all {
                assert!(bone.label.ends_with("% sure") && bone.joints.len() > 1);
                for joint in &bone.joints {
                    let at = Pos2::from(*joint) * 1400.0;
                    let room = area.expand(0.12 * area.size().max_elem());
                    assert!(room.contains(at), "{file}: {bone:?}");
                }
            }
        }
        assert!(count > 20, "{count}");
    }
}
