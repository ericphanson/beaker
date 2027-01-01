//! What beaker found, drawn on a photo: the box of a bird with stronger corners, the boxes of its head and beak, its
//! eyes, and arrows for where head and body point. Whoever points at one of these marks reads what it is.

use beaker::detector::Bird;
use beaker::geometry::BBox;
use beaker_animation::Limb;
use egui::{pos2, vec2, Color32, Event, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Ui, Vec2};

use crate::collection::Item;
use crate::settings::{Layer, Layers};
use crate::style::{medium, serif, BODY, NAME};
use crate::widgets::{self, Finger};

/// What to draw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Parts {
    pub body: bool,
    pub head: bool,
    pub looks: bool,
}

impl Parts {
    pub fn of(layers: Layers) -> Self {
        Self {
            body: layers.has(Layer::Boxes),
            head: layers.has(Layer::Boxes),
            looks: layers.has(Layer::Facing),
        }
    }

    /// Where outlines are not drawn, there are boxes instead.
    pub fn without_outlines(layers: Layers) -> Self {
        match Self::of(layers) {
            parts if parts == Self::default() => Self {
                body: true,
                head: true,
                looks: false,
            },
            parts => parts,
        }
    }
}

/// White on every photo, because of a dark edge on both sides.
const EDGE: Color32 = Color32::from_black_alpha(110);

fn line(painter: &Painter, points: Vec<Pos2>, width: f32) {
    let shape = |width: f32, color| Shape::line(points.clone(), Stroke::new(width, color));
    painter.extend([shape(width + 2.0, EDGE), shape(width, Color32::WHITE)]);
}

/// A closed line, such as the outline of a bird.
pub fn closed(painter: &Painter, points: Vec<Pos2>) {
    for (width, color) in [(3.5, EDGE), (1.5, Color32::WHITE)] {
        let stroke = Stroke::new(width, color);
        painter.add(Shape::closed_line(points.clone(), stroke));
    }
}

fn arrow(painter: &Painter, [from, to]: [Pos2; 2]) {
    let length = from.distance(to);
    let along = (to - from) / length;
    let side = along.rot90();
    let tip = (0.16 * length).clamp(6.0, 12.0);
    line(painter, vec![from, to], 2.0);
    let wing = |side: Vec2| to - along * tip + side * 0.62 * tip;
    line(painter, vec![wing(side), to, wing(-side)], 2.0);
}

/// A unit vector for an angle that grows clockwise from the right.
pub fn along(degrees: f32) -> Vec2 {
    Vec2::angled(degrees.to_radians())
}

/// Where a line from the middle of a box leaves it.
fn exit(from: Rect, along: Vec2) -> Pos2 {
    let half = from.size() / 2.0;
    let far = |half: f32, along: f32| half / along.abs().max(1e-3);
    from.center() + along * far(half.x, along.x).min(far(half.y, along.y))
}

/// What a mark is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Bird,
    Head,
    Beak,
    Eye,
    /// The arrow for where the head points.
    Looks,
    /// The arrow for where the body points.
    Points,
    /// One of the lines between joints, which `bones` draws.
    Bone(Limb),
}

/// A box, a ring or an arrow, in its place on the screen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mark {
    pub part: Part,
    /// Two corners, or the two ends of an arrow or a bone.
    pub ends: [Pos2; 2],
}

/// Where a box is on the screen, see [`marks`].
pub fn framed(place: Rect, scale: f32, bbox: BBox) -> Rect {
    let at = |x: f32, y: f32| place.min + vec2(x, y) * scale;
    Rect::from_min_max(at(bbox.x1, bbox.y1), at(bbox.x2, bbox.y2))
}

/// The marks on a bird. `place` is where the whole photo is on the screen, and `scale` the points for each of its pixels.
pub fn marks(place: Rect, scale: f32, bird: &Bird, what: Parts) -> Vec<Mark> {
    let rect = |bbox: BBox| framed(place, scale, bbox);
    let framed = |part, rect: Rect| Mark {
        part,
        ends: [rect.min, rect.max],
    };
    let body = rect(bird.body.bbox);
    let head = bird.head.map(|head| rect(head.bbox));
    let mut marks = Vec::new();
    if what.body {
        marks.push(framed(Part::Bird, body));
    }
    if let Some(head) = head.filter(|_| what.head) {
        marks.push(framed(Part::Head, head));
        marks.extend(bird.beak.map(|beak| framed(Part::Beak, rect(beak.bbox))));
        for eye in &bird.eyes {
            let eye = rect(eye.bbox);
            let radius = (0.62 * eye.size().max_elem()).max(3.0);
            let ring = Rect::from_center_size(eye.center(), Vec2::splat(2.0 * radius));
            marks.push(framed(Part::Eye, ring));
        }
    }
    let looks = bird.head.and_then(|head| head.angle_degrees);
    if let Some((head, angle)) = head.zip(looks).filter(|_| what.looks) {
        let along = along(angle);
        // It begins at the box, so that it covers neither eye nor beak.
        let from = exit(head, along);
        let long = (0.6 * head.size().min_elem()).clamp(20.0, 80.0);
        marks.push(Mark {
            part: Part::Looks,
            ends: [from, from + along * long],
        });
    }
    if let Some(angle) = bird.body.angle_degrees.filter(|_| what.looks) {
        let long = (0.42 * body.size().max_elem()).clamp(24.0, 180.0);
        let half = along(angle) * long / 2.0;
        marks.push(Mark {
            part: Part::Points,
            ends: [body.center() - half, body.center() + half],
        });
    }
    marks
}

/// How near the pointer has to be to a mark, and how near a finger has to be to its line.
const POINTER: f32 = 5.0;
const FINGER: f32 = 22.0;
/// The same for a bone. They are everywhere in a bird, where a touch also goes closer.
const BONE: f32 = 12.0;

impl Mark {
    pub fn rect(&self) -> Rect {
        Rect::from_two_pos(self.ends[0], self.ends[1])
    }

    fn is_line(&self) -> bool {
        matches!(self.part, Part::Looks | Part::Points | Part::Bone(_))
    }

    /// The room that it takes, to find the smallest of several marks. That of a line is what is near to it.
    fn area(&self) -> f32 {
        match self.is_line() {
            true => self.ends[0].distance(self.ends[1]) * 2.0 * POINTER,
            false => self.rect().area(),
        }
    }

    /// How far a point is from it. In a box, the distance is negative.
    fn distance(&self, at: Pos2) -> f32 {
        let [from, to] = self.ends;
        if !self.is_line() {
            return self.rect().signed_distance_to_pos(at);
        }
        let line = to - from;
        let share = (at - from).dot(line) / line.length_sq().max(1e-6);
        at.distance(from + line * share.clamp(0.0, 1.0))
    }

    /// How far a finger is from it, unless it is too far. A box is touched at its line, because a touch in a bird goes
    /// closer. Only a part without room for a finger inside is touched as a whole.
    fn reach(&self, at: Pos2) -> Option<f32> {
        let sides = self.rect().size();
        let is_inside_of_head = matches!(self.part, Part::Beak | Part::Eye);
        if is_inside_of_head && sides.max_elem() < 2.0 * FINGER {
            return None;
        }
        let is_whole = self.part != Part::Bird && sides.min_elem() < 4.0 * FINGER;
        let distance = match self.distance(at) {
            distance if distance < 0.0 && is_whole => 0.0,
            distance => distance.abs(),
        };
        let most = match self.part {
            Part::Bone(_) => BONE,
            _ => FINGER,
        };
        (distance <= most).then_some(distance)
    }

    pub fn draw(&self, painter: &Painter) {
        let rect = self.rect();
        let faint = || {
            let stroke = Stroke::new(1.0, Color32::from_white_alpha(110));
            painter.rect_stroke(rect, 0.0, stroke, StrokeKind::Middle);
        };
        match self.part {
            Part::Bird => {
                // Close to a bird, one or two corners alone would say nothing.
                faint();
                let long = (0.12 * rect.size().min_elem()).clamp(5.0, 18.0);
                let corners = [
                    (rect.left_top(), vec2(1.0, 1.0)),
                    (rect.right_top(), vec2(-1.0, 1.0)),
                    (rect.right_bottom(), vec2(-1.0, -1.0)),
                    (rect.left_bottom(), vec2(1.0, -1.0)),
                ];
                for (corner, inward) in corners {
                    let [x, y] = [
                        corner + vec2(inward.x * long, 0.0),
                        corner + vec2(0.0, inward.y * long),
                    ];
                    line(painter, vec![x, corner, y], 2.0);
                }
            }
            Part::Head => {
                for (width, color) in [(3.5, EDGE), (1.5, Color32::WHITE)] {
                    let stroke = Stroke::new(width, color);
                    painter.rect_stroke(rect, 0.0, stroke, StrokeKind::Middle);
                }
            }
            Part::Beak => faint(),
            Part::Eye => {
                for (width, color) in [(3.0, EDGE), (1.0, Color32::WHITE)] {
                    let stroke = Stroke::new(width, color);
                    painter.circle_stroke(rect.center(), rect.width() / 2.0, stroke);
                }
            }
            Part::Looks | Part::Points => arrow(painter, self.ends),
            // All bones of a bird are drawn at once.
            Part::Bone(_) => {}
        }
    }
}

/// Draws the marks on a bird, see [`marks`].
pub fn draw(painter: &Painter, place: Rect, scale: f32, bird: &Bird, what: Parts) {
    for mark in marks(place, scale, bird, what) {
        mark.draw(painter);
    }
}

/// A mark, and the bird that it is on.
pub type Found = (Item, Mark);

/// The mark under the pointer: the smallest one, because the head is in the box of the bird.
fn pointed(marks: &[Found], at: Pos2) -> Option<Found> {
    let near = marks
        .iter()
        .filter(|(_, mark)| mark.distance(at) <= POINTER);
    let found = near.min_by(|a, b| a.1.area().total_cmp(&b.1.area()));
    found.copied()
}

/// The mark of a bird under a finger: the nearest one, or the smallest one of those that it hits.
fn touched(marks: &[Found], bird: Item, at: Pos2) -> Option<Found> {
    let own = marks.iter().filter(|(other, _)| *other == bird);
    let near = own.filter_map(|found| {
        let reach = found.1.reach(at)?;
        Some((if reach <= POINTER { 0.0 } else { reach }, found))
    });
    let found = near.min_by(|(a, one), (b, other)| {
        let by_area = || one.1.area().total_cmp(&other.1.area());
        a.total_cmp(b).then_with(by_area)
    });
    found.map(|(_, found)| *found)
}

/// How long the pointer has to stay on another mark, in seconds. On its way across the photo, nothing appears.
const STAY: f64 = 0.12;

/// Which of the marks on a photo is asked about: the one under the pointer, or the one that a finger has touched.
#[derive(Default)]
pub struct Asked {
    finger: Finger,
    now: Option<Found>,
    /// What the pointer is on, and since when.
    next: (Option<Found>, f64),
}

impl Asked {
    /// Follows the pointer. A label that a finger has asked for stays until the next touch on the photo, or until its mark
    /// is somewhere else or another bird is chosen.
    pub fn follow(&mut self, ui: &Ui, marks: &[Found], chosen: Item, pointer: Option<Pos2>) {
        self.now = self.now.filter(|now| marks.contains(now));
        if self.finger.follow(ui) {
            self.now = self.now.filter(|(bird, _)| *bird == chosen);
            self.next = (self.now, 0.0);
            return;
        }
        let is_moved = |event: &Event| matches!(event, Event::PointerMoved(_));
        let (time, has_moved) = ui.input(|input| (input.time, input.events.iter().any(is_moved)));
        let next = match pointer {
            Some(at) if has_moved => pointed(marks, at),
            // The next photo comes under a pointer that rests. That is no question.
            Some(_) => self.next.0.filter(|next| marks.contains(next)),
            None => None,
        };
        if next != self.next.0 {
            self.next = (next, time);
        }
        let left = self.next.1 + STAY - time;
        if left <= 0.0 {
            self.now = next;
        } else if self.now != next {
            let left = std::time::Duration::from_secs_f64(left);
            ui.ctx().request_repaint_after(left);
        }
    }

    /// Whether a touch asks about a mark of the chosen bird. A second touch on the same mark does not, so it goes closer.
    pub fn touch(&mut self, marks: &[Found], chosen: Item, at: Pos2) -> bool {
        if !self.finger.is_last() {
            return false;
        }
        let found = touched(marks, chosen, at);
        self.now = found.filter(|found| self.now != Some(*found));
        self.now.is_some()
    }

    pub fn now(&self) -> Option<Found> {
        self.now
    }
}

/// The space between a line and its label, and between a label and the edge of a box that is around it.
const BESIDE: f32 = 8.0;

/// Where a label of this size goes: at the edge of a box or beside a line, in `room`. It covers as little as possible of
/// the heads.
fn beside(mark: &Mark, size: Vec2, room: Rect, heads: &[Rect]) -> Rect {
    let gap = if mark.is_line() { BESIDE } else { 0.0 };
    let seen = mark.rect().intersect(room);
    let mut places = vec![
        pos2(seen.left(), seen.top() - gap - size.y),
        pos2(seen.left(), seen.bottom() + gap),
        // The mark goes beyond the view.
        seen.min + Vec2::splat(BESIDE),
    ];
    if mark.is_line() {
        // Where it points to.
        let along = (mark.ends[1] - mark.ends[0]).normalized();
        let label = Rect::from_center_size(Pos2::ZERO, size);
        let half = exit(label, along).to_vec2();
        places.insert(0, mark.ends[1] + along * gap + half - size / 2.0);
    }
    let most = (room.max - size).max(room.min);
    let places = places.into_iter().map(|at| {
        let x = at.x.clamp(room.left(), most.x);
        Rect::from_min_size(pos2(x, at.y), size)
    });
    let free = places.filter(|place| room.contains_rect(*place));
    let covered = |place: &Rect| -> f32 {
        let both = heads.iter().map(|head| head.intersect(*place));
        both.filter(Rect::is_positive).map(|both| both.area()).sum()
    };
    let best = free.min_by(|a, b| covered(a).total_cmp(&covered(b)));
    best.unwrap_or(Rect::from_min_size(seen.min.clamp(room.min, most), size))
}

/// Says at a mark what it is. The label is white with square corners, as the marks are, so nobody takes it for a button.
pub fn label(painter: &Painter, mark: &Mark, text: &str, room: Rect, heads: &[Rect]) {
    let font = match mark.part {
        Part::Bird => serif(NAME),
        _ => medium(BODY),
    };
    let ink = Color32::from_gray(0x12);
    let text = widgets::elided(painter, text, font, ink, room.width() - 16.0);
    let place = beside(mark, text.size() + vec2(16.0, 6.0), room, heads);
    painter.rect_filled(place.expand(1.0), 0.0, EDGE);
    painter.rect_filled(place, 0.0, Color32::WHITE);
    painter.galley(place.center() - text.size() / 2.0, text, ink);
}

#[cfg(test)]
mod tests {
    use super::*;
    use beaker::detector::Found;

    fn found(x: f32, y: f32, [width, height]: [f32; 2], angle_degrees: Option<f32>) -> Found {
        Found {
            bbox: BBox::new(x, y, x + width, y + height),
            confidence: 0.9,
            angle_degrees,
            pose: None,
        }
    }

    /// A bird of 200 pixels that looks to the left, on a photo that begins at (100, 100).
    fn all(scale: f32) -> Vec<super::Found> {
        let bird = Bird {
            body: found(100.0, 100.0, [200.0, 200.0], Some(90.0)),
            head: Some(found(140.0, 110.0, [50.0, 40.0], Some(180.0))),
            eyes: vec![found(160.0, 125.0, [8.0, 8.0], None)],
            beak: Some(found(141.0, 126.0, [12.0, 8.0], None)),
            ..Bird::default()
        };
        let photo = Rect::from_min_size(pos2(100.0, 100.0), Vec2::splat(400.0 * scale));
        let marks = marks(photo, scale, &bird, Parts::of(Layers::default())).into_iter();
        marks.map(|mark| (Item::bird(0, 0), mark)).collect()
    }

    fn part(found: Option<super::Found>) -> Option<Part> {
        found.map(|(_, mark)| mark.part)
    }

    #[test]
    fn the_smallest_mark_under_the_pointer_counts() {
        let marks = all(1.0);
        for (at, expected) in [
            ([264.0, 229.0], Some(Part::Eye)),
            ([245.0, 230.0], Some(Part::Beak)),
            ([280.0, 220.0], Some(Part::Head)),
            ([225.0, 232.0], Some(Part::Looks)),
            ([302.0, 320.0], Some(Part::Points)),
            ([350.0, 350.0], Some(Part::Bird)),
            ([403.0, 350.0], Some(Part::Bird)),
            ([420.0, 350.0], None),
        ] {
            assert_eq!(part(pointed(&marks, at.into())), expected, "{at:?}");
        }
    }

    #[test]
    fn a_finger_hits_small_parts_and_lines_but_not_the_inside_of_a_bird() {
        let marks = all(1.0);
        for (at, expected) in [
            // Nobody can hit the eye here.
            ([264.0, 229.0], Some(Part::Head)),
            ([222.0, 245.0], Some(Part::Looks)),
            ([315.0, 320.0], Some(Part::Points)),
            ([385.0, 350.0], Some(Part::Bird)),
            ([418.0, 350.0], Some(Part::Bird)),
            ([350.0, 350.0], None),
            ([430.0, 350.0], None),
        ] {
            assert_eq!(
                part(touched(&marks, Item::bird(0, 0), at.into())),
                expected,
                "{at:?}"
            );
        }
        // Closer, the eye is large enough, and the head has room for a finger.
        let marks = all(5.0);
        for (at, expected) in [
            ([920.0, 745.0], Some(Part::Eye)),
            ([1035.0, 750.0], Some(Part::Head)),
            ([990.0, 740.0], None),
        ] {
            assert_eq!(
                part(touched(&marks, Item::bird(0, 0), at.into())),
                expected,
                "{at:?}"
            );
        }
    }

    #[test]
    fn a_label_is_in_the_view_and_does_not_cover_the_head() {
        let view = Rect::from_min_size(pos2(0.0, 0.0), vec2(390.0, 500.0));
        let (room, size) = (view.shrink(8.0), vec2(180.0, 30.0));
        for step in 0..400 {
            let corner = vec2((step % 20) as f32 * 20.0, (step / 20) as f32 * 25.0);
            let by = corner - vec2(200.0, 200.0);
            for scale in [0.2, 1.0, 5.0] {
                let marks = Vec::from_iter(all(scale).into_iter().map(|(_, mark)| Mark {
                    ends: mark.ends.map(|end| end + by),
                    ..mark
                }));
                let head = marks.iter().find(|mark| mark.part == Part::Head);
                let head = head.unwrap().rect();
                for mark in &marks {
                    if !room.intersects(mark.rect().expand(1.0)) {
                        continue;
                    }
                    let place = beside(mark, size, room, &[head]);
                    assert!(room.contains_rect(place), "{mark:?} {place}");
                    if scale < 1.0 {
                        assert!(!place.intersects(head.shrink(1.0)), "{mark:?} {place}");
                    }
                }
            }
        }
    }
}
