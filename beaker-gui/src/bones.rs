//! How beaker moves a bird, drawn over it: its bones, a small tag with what is known about it, and the reasons for its
//! motions. The marks are white with a dark edge, like those of `parts` on photos.

use std::sync::Arc;

use beaker::collage::joints::{Joints, Mark};
use beaker::collage::Point;
use beaker_animation::{Bone, Limb, Reason, Rig, Source};
use egui::text::LayoutJob;
use egui::{
    pos2, vec2, Color32, Galley, LayerId, Order, Painter, Pos2, Rect, Role, Sense, Shape, Stroke,
    TextFormat, Ui, Vec2, WidgetInfo,
};

use crate::collage::cutouts::Cutout;
use crate::style::{ink, medium, pencil, sans, serif, CORNER, NAME, SMALL};
use crate::widgets;

/// The edge of white marks.
const EDGE: Color32 = Color32::from_rgba_premultiplied(10, 14, 19, 153);
const DARK: Color32 = Color32::from_rgb(16, 24, 32);
/// Behind tags and reasons.
const PLATE: Color32 = Color32::from_rgba_premultiplied(11, 16, 21, 168);
const SHEET: Color32 = Color32::from_rgb(28, 35, 42);
const QUIET: Color32 = Color32::from_gray(0xb4);
/// The space between a bird and the list of reasons.
const BESIDE: f32 = 8.0;
/// Around the text of a tag, and of the reasons.
const WITHIN: Vec2 = vec2(7.0, 2.0);
const AROUND: f32 = 12.0;
/// The widest list of reasons.
const WIDEST: f32 = 330.0;

/// The bones of a bird on its photo.
#[derive(Debug, Clone, Default)]
pub struct Bones {
    /// Their places are in widths of the photo.
    pub all: Vec<Bone>,
    /// How sure the detector is of each one. `None` if it was guessed from the outline.
    sure: Vec<Option<f32>>,
    is_flying: bool,
}

impl Bones {
    /// The same bones as in an animation, without what somebody has corrected there.
    pub fn of(cutout: Cutout) -> Self {
        let Some((part, bird)) = cutout.about.part.zip(cutout.bird()) else {
            return Self::default();
        };
        let rig = Rig::of(&bird);
        let marks = bird.about.joints.as_ref().map_or(Vec::new(), marks);
        let marks = Vec::from_iter(marks.iter().map(|mark| (bird.to_units(mark.at), mark.sure)));
        let mut all = rig.bones();
        let sure = all.iter().map(|bone| {
            if bone.ends.iter().any(|end| end.from == Source::Outline) {
                return None;
            }
            let mut ends = bone.ends.iter().filter_map(|end| {
                let found = marks.iter().find(|(at, _)| (*at - end.at).length() < 1e-4);
                found.map(|(_, sure)| *sure)
            });
            let first = ends.next()?;
            Some(ends.fold(first, f32::min))
        });
        let sure = sure.collect();
        let scale = part.size().x / bird.pixels.width() as f32;
        for end in all.iter_mut().flat_map(|bone| &mut bone.ends) {
            end.at = Point::new(part.left, part.top) + (end.at * bird.unit + bird.middle) * scale;
        }
        Self {
            all,
            sure,
            is_flying: rig.is_flying,
        }
    }

    /// How sure beaker is of a limb, for its label.
    pub fn how_sure(&self, limb: Limb) -> String {
        // A leg and a wing have two bones.
        let own = self
            .all
            .iter()
            .zip(&self.sure)
            .filter(|(bone, _)| bone.limb == limb);
        let sure: Option<Vec<f32>> = own.map(|(_, sure)| *sure).collect();
        let sure = sure.and_then(|sure| sure.into_iter().reduce(f32::min));
        match sure {
            Some(sure) => format!("{} sure", percent(sure)),
            None => "guessed from the outline".into(),
        }
    }

    /// Which limbs beaker has not found although the bird has them. Folded wings have no bones, and the feet of a bird in the
    /// air are in its feathers.
    pub fn missing(&self) -> Option<String> {
        let count = |is_own: fn(&Limb) -> bool| {
            let mut own = Vec::from_iter(self.all.iter().map(|bone| bone.limb).filter(is_own));
            own.dedup();
            own.len()
        };
        let pair = match self.is_flying {
            true => (count(|limb| matches!(limb, Limb::Wing(_))), "wing"),
            false => (count(|limb| matches!(limb, Limb::Leg(_))), "leg"),
        };
        let tail = (count(|limb| *limb == Limb::Tail) == 0).then(|| "the tail".to_owned());
        let pair = match pair {
            (0, one) => Some(format!("the {one}s")),
            (1, one) => Some(format!("one {one}")),
            _ => None,
        };
        let missing = Vec::from_iter(tail.into_iter().chain(pair));
        (!missing.is_empty()).then(|| format!("Not found: {}.", missing.join(" and ")))
    }
}

fn marks(joints: &Joints) -> Vec<Mark> {
    let limbs = joints.legs.iter().chain(&joints.wings).flatten();
    let others = [joints.bill, joints.neck, joints.tail_base, joints.tail];
    limbs.copied().chain(others).collect()
}

pub fn name(limb: Limb) -> &'static str {
    match limb {
        Limb::Bill => "Beak",
        Limb::Neck => "Neck",
        Limb::Back => "Back",
        Limb::Tail => "Tail",
        Limb::Leg(_) => "Leg",
        Limb::Wing(_) => "Wing",
    }
}

/// Draws the bones of a bird. Joints that the detector has found, or that somebody has put there, are filled, and those that
/// were only guessed from the outline are open. `size` is the length of the bird on the screen: lines are thin on small
/// birds.
pub fn draw(painter: &Painter, bones: &[Bone], size: f32, on_screen: impl Fn(Point) -> Pos2) {
    let width = (size / 110.0).clamp(1.0, 2.0);
    let ends = Vec::from_iter(
        bones
            .iter()
            .map(|bone| bone.ends.map(|end| on_screen(end.at))),
    );
    let joints = bones.iter().zip(&ends).flat_map(|(bone, at)| {
        let is_open = bone.ends.map(|end| end.from == Source::Outline);
        at.iter().copied().zip(is_open)
    });
    let joints = Vec::from_iter(joints);
    for (more, color) in [(1.3, EDGE), (0.0, Color32::WHITE)] {
        let more = more * width.sqrt();
        for ends in &ends {
            let stroke = Stroke::new(width + 2.0 * more, color);
            painter.add(Shape::line(ends.to_vec(), stroke));
        }
        for (at, _) in &joints {
            painter.circle_filled(*at, 1.7 * width + more, color);
        }
    }
    for (at, _) in joints.iter().filter(|(_, is_open)| *is_open) {
        painter.circle_filled(*at, width, DARK);
    }
}

/// Nothing is certain.
fn percent(sure: f32) -> String {
    format!("{:.0}%", (100.0 * sure).clamp(1.0, 99.0))
}

fn written(painter: &Painter, text: &str) -> Arc<Galley> {
    widgets::elided(
        painter,
        text,
        medium(SMALL - 1.0),
        Color32::WHITE,
        f32::INFINITY,
    )
}

/// The size of a tag.
pub fn size(painter: &Painter, text: &str) -> Vec2 {
    written(painter, text).size() + 2.0 * WITHIN
}

/// White on a dark plate with round ends.
pub fn tag(painter: &Painter, place: Rect, text: &str) {
    let text = written(painter, text);
    painter.rect_filled(place, place.height() / 2.0, PLATE);
    painter.galley(place.center() - text.size() / 2.0, text, Color32::WHITE);
}

/// How beaker knows it.
fn origin(reason: &Reason) -> String {
    let from = match reason.from {
        Source::Photo => "from the photo",
        Source::Outline => "from its outline",
        Source::Species => "from its species",
        Source::Stage => "from the background",
        Source::Person => "your choice",
        Source::Chance => "by chance",
    };
    let sure = |sure: f32| format!("{from}, {} sure", percent(sure));
    reason.sure.map_or(from.into(), sure)
}

/// The reasons below each other, `[text, quiet]` are their colors.
fn listed(job: &mut LayoutJob, reasons: &[Reason], [text, quiet]: [Color32; 2]) {
    let mut add = |text: &str, font, color| {
        let format = TextFormat::simple(font, color);
        job.append(text, 0.0, format);
    };
    for (k, reason) in reasons.iter().enumerate() {
        if k > 0 {
            add("\n\n", sans(6.0), text);
        }
        add(&reason.known, medium(SMALL), text);
        let origin = format!("  {}", origin(reason));
        add(&origin, sans(SMALL - 1.0), quiet);
        add("\n", sans(6.0), text);
        add(&reason.so, sans(SMALL), text);
    }
}

/// The reasons in the panel beside or below the picture.
pub fn list(ui: &mut Ui, reasons: &[Reason]) {
    let mut job = LayoutJob::default();
    listed(&mut job, reasons, [ink(), pencil()]);
    ui.add(egui::Label::new(job).wrap());
}

/// Lists beside a bird why it moves as it does. It can be larger than the picture, but it stays in `room`, and covers as little
/// of the bird as possible.
pub fn beside(ui: &Ui, bird: Rect, room: Rect, title: &str, reasons: &[Reason]) -> Rect {
    let text = |count: usize| {
        let title = format!("{title}\n");
        let mut job =
            LayoutJob::single_section(title, TextFormat::simple(serif(NAME), Color32::WHITE));
        job.append("\n", 0.0, TextFormat::simple(sans(6.0), Color32::WHITE));
        listed(&mut job, &reasons[..count], [Color32::WHITE, QUIET]);
        job.wrap.max_width = WIDEST.min(room.width() - 2.0 * AROUND);
        ui.painter().layout_job(job)
    };
    // If there is not enough room for all of them, the last ones are the least important.
    let counts = (0..=reasons.len()).rev();
    let mut texts = counts.map(text);
    let fits = |text: &Arc<Galley>| text.size().y + 2.0 * AROUND <= room.height();
    let Some(text) = texts.find(fits) else {
        return Rect::NOTHING;
    };
    let size = text.size() + Vec2::splat(2.0 * AROUND);
    let (middle, half) = (bird.center(), size / 2.0);
    let places = [
        pos2(bird.right() + BESIDE + half.x, middle.y),
        pos2(bird.left() - BESIDE - half.x, middle.y),
        pos2(middle.x, bird.bottom() + BESIDE + half.y),
        pos2(middle.x, bird.top() - BESIDE - half.y),
    ];
    let places = places.map(|at| {
        let place = Rect::from_center_size(at, size);
        let [least, most] = [room.min, (room.max - size).max(room.min)];
        Rect::from_min_size(place.min.clamp(least, most), size)
    });
    let covered = |place: &Rect| {
        let both = place.intersect(bird);
        if both.is_positive() {
            both.area()
        } else {
            0.0
        }
    };
    let best = places
        .into_iter()
        .min_by(|a, b| covered(a).total_cmp(&covered(b)));
    let place = best.unwrap_or(Rect::NOTHING);
    let id = ui.scope_id().with("reasons");
    // It can be read, and not touched.
    let response = ui.interact(
        Rect::from_min_size(place.min, Vec2::ZERO),
        id,
        Sense::hover(),
    );
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, text.text()));
    let painter = ui.ctx().layer_painter(LayerId::new(Order::Tooltip, id));
    painter.rect_filled(place, CORNER, SHEET);
    painter.galley(place.min + Vec2::splat(AROUND), text, Color32::WHITE);
    place
}

#[cfg(test)]
mod tests {
    use beaker::collage::joints::Joints;

    use super::*;
    use crate::examples;

    #[test]
    fn bones_are_on_the_bird_and_say_how_sure_they_are() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cutouts");
        for (file, part, bird) in examples::birds() {
            let bytes = std::fs::read(folder.join(file)).unwrap();
            let mut cutout = Cutout::stored(&bytes, part, 1400, &bird).unwrap();
            cutout.about.joints = None;
            let guessed = Bones::of(cutout.clone());
            assert!(
                guessed.how_sure(Limb::Neck).starts_with("guessed"),
                "{file}"
            );
            let bbox = bird.body.bbox;
            let area = Rect::from_min_max(pos2(bbox.x1, bbox.y1), pos2(bbox.x2, bbox.y2));
            for end in guessed.all.iter().flat_map(|bone| bone.ends) {
                let at = pos2(end.at.x, end.at.y) * 1400.0;
                let room = area.expand(0.12 * area.size().max_elem());
                assert!(room.contains(at), "{file}: {end:?}");
            }

            // A neck that the detector has found
            let neck = guessed.all.iter().find(|bone| bone.limb == Limb::Neck);
            let Some([neck, _]) = neck.map(|bone| bone.ends) else {
                continue;
            };
            let part = cutout.about.part.unwrap();
            let times = cutout.pixels.width() as f32 / part.size().x;
            let neck = Mark {
                at: (neck.at - Point::new(part.left, part.top)) * times,
                seen: 1.0,
                sure: 0.9,
            };
            cutout.about.joints = Some(Joints {
                neck,
                ..Joints::default()
            });
            let found = Bones::of(cutout);
            assert_eq!(found.how_sure(Limb::Neck), "90% sure", "{file}");
        }
    }
}
