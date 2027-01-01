//! What is tapped answers a little, as if it had noticed: a bird hops or tilts, a plant sways, a picture gives way.
//!
//! The tap does what it does and waits for nothing. [`tap`] begins the answer, [`now`] says in every frame how to draw the
//! thing, and after about half a second it is exactly where it was. Only then are there additional frames.

use std::f32::consts::PI;

use beaker::collage::decor::{Motion, Origin};
use beaker::scene::Pose;
use egui::emath::{Rot2, TSTransform};
use egui::epaint::{Mesh, Vertex};
use egui::layers::ShapeIdx;
use egui::{vec2, Color32, Context, Id, Painter, Pos2, Rect, TextureId, Ui};

use crate::style::ground;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Hop,
    /// To one side and back.
    Bow,
    /// To both sides, like something that is held at one point.
    Sway,
    /// The same, but less, for a bird.
    Wiggle,
    /// Up and down, like something that floats.
    Bob,
    /// Down and back, for a bird in the air, which then goes on.
    Dip,
    /// Smaller and back.
    Press,
    /// Larger and back.
    Swell,
}

/// How a thing answers, and the point that stays where it is, in parts of its picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Way {
    kind: Kind,
    pivot: [f32; 2],
}

impl Way {
    /// A picture gives way.
    const PRESS: Self = Self {
        kind: Kind::Press,
        pivot: [0.5; 2],
    };
    /// For a bird in its photo, which must not leave the place where it is at rest.
    pub const SWELL: Self = Self {
        kind: Kind::Swell,
        pivot: [0.5; 2],
    };

    /// Each bird always does it in the same way, around its feet unless it flies.
    pub fn of_bird(number: u32, pose: Option<Pose>) -> Self {
        if pose == Some(Pose::Flying) {
            return Self {
                kind: Kind::Dip,
                pivot: [0.5; 2],
            };
        }
        Self {
            kind: [Kind::Hop, Kind::Bow, Kind::Wiggle][number as usize % 3],
            pivot: [0.5, 0.95],
        }
    }

    pub fn of(decoration: &Origin) -> Self {
        Self {
            kind: match decoration.motion {
                Motion::Drifts => Kind::Bob,
                Motion::Still | Motion::Sways | Motion::Swings => Kind::Sway,
            },
            pivot: decoration.pivot,
        }
    }

    /// In seconds.
    fn long(self) -> f32 {
        match self.kind {
            Kind::Sway | Kind::Bob => 0.8,
            Kind::Dip => 0.7,
            _ => 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Taps {
    way: Way,
    /// The seconds since two taps. One that follows soon adds its answer to that of the first, so that nothing jumps.
    since: [f32; 2],
    /// The time of the last frame in which it was drawn, and its number.
    seen: (f64, u64),
}

/// A frame that takes longer does not shorten the answer.
const LONGEST: f32 = 0.05;

/// Call it when a thing was tapped, or chosen with the keyboard.
pub fn tap(ctx: &Context, id: Id, way: Way) {
    let seen = (ctx.input(|input| input.time), ctx.cumulative_pass_nr());
    ctx.data_mut(|data| {
        let new = Taps {
            way,
            since: [f32::INFINITY; 2],
            seen,
        };
        let taps = data.get_temp_mut_or(id.with("taps"), new);
        if let Some(over) = taps.since.iter_mut().find(|since| **since >= way.long()) {
            *over = 0.0;
        }
        taps.way = way;
    });
    ctx.request_repaint();
}

/// How many things answer at the moment.
#[cfg(test)]
pub fn count(ctx: &Context) -> usize {
    ctx.data(|data| data.count::<Taps>())
}

/// How to draw a thing in this frame. Nothing if it is as usual.
pub fn now(ctx: &Context, id: Id) -> Option<Stir> {
    let id = id.with("taps");
    let mut taps = ctx.data(|data| data.get_temp::<Taps>(id))?;
    let seen = (ctx.input(|input| input.time), ctx.cumulative_pass_nr());
    let (long, passed) = (taps.way.long(), (seen.0 - taps.seen.0) as f32);
    // However long the last frame took, the answer goes on. But nothing answers that was out of sight in the meantime.
    let was_away = seen.1 > taps.seen.1 + 1;
    taps.since = taps.since.map(|since| since + passed.min(LONGEST));
    taps.seen = seen;
    if was_away || taps.since.iter().all(|since| *since >= long) {
        ctx.data_mut(|data| data.remove::<Taps>(id));
        return None;
    }
    ctx.data_mut(|data| data.insert_temp(id, taps));
    ctx.request_repaint();
    Some(taps.stir(crate::is_calm()))
}

impl Taps {
    fn stir(&self, is_calm: bool) -> Stir {
        let sum = |course: fn(f32) -> f32| -> f32 {
            let under_way = self.since.iter().map(|since| since / self.way.long());
            under_way.filter(|part| *part < 1.0).map(course).sum()
        };
        let usual = Stir {
            pivot: self.way.pivot,
            ..Stir::default()
        };
        if is_calm {
            let shade = sum(once).min(1.0);
            return Stir { shade, ..usual };
        }
        let (up, turn, grown) = match self.way.kind {
            Kind::Hop => (0.035 * sum(once), 0.0, 0.0),
            Kind::Bow => (0.0, 0.06 * sum(once), 0.0),
            Kind::Wiggle => (0.0, 0.04 * sum(to_and_fro), 0.0),
            Kind::Sway => (0.0, 0.045 * sum(to_and_fro), 0.0),
            Kind::Bob => (0.035 * sum(to_and_fro), 0.0, 0.0),
            Kind::Dip => (-0.05 * sum(once), 0.0, 0.0),
            Kind::Press => (0.0, 0.0, -0.04 * sum(once)),
            Kind::Swell => (0.0, 0.0, 0.05 * sum(once)),
        };
        Stir {
            up,
            turn,
            grown: 1.0 + grown,
            ..usual
        }
    }
}

/// From 0 to 1 and back. It begins at once, and ends gently.
fn once(part: f32) -> f32 {
    6.75 * part * (1.0 - part).powi(2)
}

/// To one side, to the other, and a little to the first again.
fn to_and_fro(part: f32) -> f32 {
    1.4 * (3.0 * PI * part).sin() * (1.0 - part).powi(2)
}

/// How a thing differs from what it is at rest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stir {
    /// The point around which it turns and grows, in parts of its picture.
    pub pivot: [f32; 2],
    /// In heights of the thing.
    up: f32,
    /// Clockwise, in radians.
    turn: f32,
    grown: f32,
    /// Instead of movement for whoever wants less of that, from 0 to 1.
    shade: f32,
}

impl Default for Stir {
    fn default() -> Self {
        Self {
            pivot: [0.5; 2],
            up: 0.0,
            turn: 0.0,
            grown: 1.0,
            shade: 0.0,
        }
    }
}

impl Stir {
    /// Where a point of the thing is. It is so high, and `pivot` is the place of its own on the screen.
    pub fn at(&self, at: Pos2, pivot: Pos2, height: f32) -> Pos2 {
        let away = Rot2::from_angle(self.turn) * (at - pivot);
        pivot + self.grown * away - vec2(0.0, self.up * height)
    }

    /// The same for its reflection in the water.
    pub fn mirrored(self) -> Self {
        Self {
            up: -self.up,
            turn: -self.turn,
            ..self
        }
    }

    /// For its picture.
    pub fn tint(&self) -> Color32 {
        Color32::from_gray(255 - (70.0 * self.shade) as u8)
    }
}

/// Paints a tile whose picture at this place gives way when it is tapped.
pub fn press(ui: &mut Ui, id: Id, place: Rect, is_tapped: bool, paint: impl FnOnce(&mut Ui)) {
    let (ctx, layer) = (ui.ctx().clone(), ui.layer_id());
    if is_tapped {
        tap(&ctx, id, Way::PRESS);
    }
    let Some(stir) = now(&ctx, id) else {
        return paint(ui);
    };
    let count = || ctx.graphics(|all| all.get(layer).map_or(0, |list| list.next_idx().0));
    let first = count();
    paint(ui);
    let last = count();
    let middle = place.center().to_vec2();
    let to = TSTransform::new(middle * (1.0 - stir.grown), stir.grown);
    ctx.graphics_mut(|all| {
        let list = all.entry(layer);
        for k in first..last {
            list.mutate_shape(ShapeIdx(k), |shape| shape.shape.transform(to));
        }
    });
    if stir.shade > 0.0 {
        let pale = ground().gamma_multiply(0.3 * stir.shade);
        ui.painter().rect_filled(place, 0.0, pale);
    }
}

/// A thing in a flat picture that answers, such as a bird in its photo. What is around it gives way like cloth, so nothing of
/// the thing at rest is left behind, and at the end the picture is what it was.
#[derive(Debug, Clone, Copy)]
pub struct Bulge {
    /// The box around the thing on the screen.
    pub area: Rect,
    pub stir: Stir,
}

impl Bulge {
    /// How far the picture gives way, in half widths of the box.
    const REACH: f32 = 1.7;

    /// How much a point moves with the thing, from 0 to 1.
    fn share(&self, at: Pos2) -> f32 {
        let away = ((at - self.area.center()) / (0.5 * self.area.size())).length();
        let part = ((Self::REACH - away) / (Self::REACH - 1.0)).clamp(0.0, 1.0);
        part * part * (3.0 - 2.0 * part)
    }

    /// Where a point of the picture is.
    pub fn at(&self, at: Pos2) -> Pos2 {
        let pivot = self.area.lerp_inside(self.stir.pivot);
        let moved = self.stir.at(at, pivot, self.area.height());
        at + self.share(at) * (moved - at)
    }

    /// Paints the part of a picture that moves, above the same picture at rest.
    pub fn paint(&self, painter: &Painter, texture: TextureId, uv: Rect, place: Rect) {
        const STEPS: u32 = 32;
        let area = Rect::from_center_size(self.area.center(), Self::REACH * self.area.size());
        let area = area.intersect(place);
        if !area.is_positive() {
            return;
        }
        let mut mesh = Mesh::with_texture(texture);
        for row in 0..=STEPS {
            for column in 0..=STEPS {
                let at = area.lerp_inside(vec2(column as f32, row as f32) / STEPS as f32);
                let own = (at - place.min) / place.size();
                let shade = self.stir.shade * self.share(at);
                mesh.vertices.push(Vertex {
                    pos: self.at(at),
                    uv: uv.lerp_inside(own),
                    color: Stir { shade, ..self.stir }.tint(),
                });
                if row < STEPS && column < STEPS {
                    let first = row * (STEPS + 1) + column;
                    let below = first + STEPS + 1;
                    let corners = [first, first + 1, below, below, first + 1, below + 1];
                    mesh.indices.extend(corners);
                }
            }
        }
        // What is at the edge of the picture does not leave it.
        let inside = painter.clip_rect().intersect(place);
        painter.with_clip_rect(inside).add(mesh);
    }
}

#[cfg(test)]
mod tests {
    use egui::pos2;

    use super::*;

    const KINDS: [Kind; 7] = [
        Kind::Hop,
        Kind::Bow,
        Kind::Sway,
        Kind::Wiggle,
        Kind::Bob,
        Kind::Press,
        Kind::Swell,
    ];

    fn taps(kind: Kind, since: [f32; 2]) -> Taps {
        let pivot = [0.5; 2];
        let way = Way { kind, pivot };
        let seen = (0.0, 0);
        Taps { way, since, seen }
    }

    /// Where the corner of a thing of 100 points is.
    fn corner(kind: Kind, since: [f32; 2]) -> Pos2 {
        let stir = taps(kind, since).stir(false);
        stir.at(pos2(0.0, 0.0), pos2(50.0, 50.0), 100.0)
    }

    /// Runs a frame at this time.
    fn frame(ctx: &Context, time: f64, run: impl FnMut(&mut Ui)) {
        let input = egui::RawInput {
            time: Some(time),
            ..Default::default()
        };
        ctx.run_ui(input, run).textures_delta.clear();
    }

    #[test]
    fn a_tap_is_answered_however_slow_the_next_frame_is() {
        let (ctx, id) = (Context::default(), Id::unique("bird"));
        frame(&ctx, 0.0, |ui| tap(ui.ctx(), id, Way::PRESS));
        frame(&ctx, 3.0, |ui| {
            let stir = now(ui.ctx(), id).expect("an answer");
            assert!(stir.grown < 1.0, "{stir:?}");
        });
        // What is out of sight for a while does nothing when it comes back.
        frame(&ctx, 3.1, |_| ());
        frame(&ctx, 3.2, |ui| assert_eq!(now(ui.ctx(), id), None));
    }

    #[test]
    fn a_thing_moves_a_little_and_is_back_where_it_was() {
        for kind in KINDS {
            let long = Way {
                kind,
                pivot: [0.5; 2],
            }
            .long();
            let never = f32::INFINITY;
            assert_eq!(corner(kind, [0.0, never]), Pos2::ZERO, "{kind:?}");
            assert_eq!(corner(kind, [never, never]), Pos2::ZERO, "{kind:?}");
            let way = (0..=100).map(|k| corner(kind, [0.01 * k as f32 * long, never]));
            let way = Vec::from_iter(way);
            let far = way.iter().map(|at| at.distance(Pos2::ZERO));
            let far = far.fold(0.0, f32::max);
            assert!((1.5..6.0).contains(&far), "{kind:?}: {far}");
            for both in way.windows(2) {
                assert!(both[0].distance(both[1]) < 0.6, "{kind:?}: {both:?}");
            }
            // It is almost still at the end.
            assert!(way[95].distance(Pos2::ZERO) < 0.1, "{kind:?}");
        }
    }

    #[test]
    fn a_second_tap_goes_on_from_there() {
        for kind in KINDS {
            let first = corner(kind, [0.1, f32::INFINITY]);
            assert_eq!(corner(kind, [0.1, 0.0]), first, "{kind:?}");
        }
    }

    #[test]
    fn without_motion_only_the_brightness_changes() {
        let stir = taps(Kind::Hop, [0.15, f32::INFINITY]).stir(true);
        assert_eq!(stir.at(Pos2::ZERO, pos2(9.0, 9.0), 100.0), Pos2::ZERO);
        assert_ne!(stir.tint(), Color32::WHITE);
        assert_eq!(Stir::default().tint(), Color32::WHITE);
    }

    /// The bird at rest must not look out below the one that moves.
    #[test]
    fn a_photo_gives_way_without_a_gap_or_a_fold() {
        let area = Rect::from_min_size(pos2(100.0, 100.0), vec2(200.0, 100.0));
        for kind in KINDS {
            let bulge = Bulge {
                area,
                stir: taps(kind, [0.15, f32::INFINITY]).stir(false),
            };
            let line = (0..=400).map(|x| bulge.at(pos2(x as f32, 150.0)).x);
            assert!(Vec::from_iter(line).is_sorted(), "{kind:?}");
            for outside in [pos2(20.0, 150.0), pos2(200.0, 250.0), pos2(0.0, 0.0)] {
                assert_eq!(bulge.at(outside), outside, "{kind:?}");
            }
        }
    }
}
