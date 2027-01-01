//! What is tapped answers a little, as if it had noticed: a bird hops or tilts, a plant sways, a picture gives way.
//!
//! The tap does what it does and waits for nothing. [`tap`] begins the answer, [`now`] says in every frame how to draw the
//! thing, and after about half a second it is exactly where it was. Only then are there additional frames.

use beaker::collage::decor::{Motion, Origin};
use egui::emath::Rot2;
use egui::epaint::{Mesh, Vertex};
use egui::{pos2, vec2, Color32, Context, Id, Painter, Pos2, Rect, Response, TextureId, Ui, Vec2};

use crate::style::ground;

/// How a thing answers. Each bird always does it in the same way.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Way {
    Hop,
    /// To one side and back.
    Bow,
    /// To both sides, like something that is held at one point.
    Sway,
    /// The same, but less, for a bird.
    Wiggle,
    /// Up and down, like something that floats.
    Bob,
    /// Smaller and back.
    Press,
    /// Larger and back.
    Swell,
}

impl Way {
    pub fn of_bird(number: u32) -> Self {
        [Self::Hop, Self::Bow, Self::Wiggle][number as usize % 3]
    }

    pub fn of(decoration: &Origin) -> Self {
        match decoration.motion {
            Motion::Drifts => Self::Bob,
            Motion::Still | Motion::Sways | Motion::Swings => Self::Sway,
        }
    }

    /// In seconds.
    fn long(self) -> f32 {
        match self {
            Self::Sway | Self::Bob => 0.8,
            _ => 0.5,
        }
    }
}

/// A plant at a place of its own sways around it, and so does a bird around its feet: in parts of the picture.
pub const FEET: [f32; 2] = [0.5, 0.95];

#[derive(Debug, Clone, Copy)]
struct Taps {
    way: Way,
    /// The seconds since two taps. One that follows soon adds its answer to that of the first, so that nothing jumps.
    since: [f32; 2],
    /// The time of the last frame.
    seen: f64,
}

/// A frame that takes longer does not shorten the answer.
const LONGEST: f32 = 0.05;

/// Call it when a thing was tapped, or chosen with the keyboard.
pub fn tap(ctx: &Context, id: Id, way: Way) {
    let time = ctx.input(|input| input.time);
    ctx.data_mut(|data| {
        let new = Taps {
            way,
            since: [f32::INFINITY; 2],
            seen: time,
        };
        let taps = data.get_temp_mut_or(id.with("taps"), new);
        if let Some(over) = taps.since.iter_mut().find(|since| **since >= way.long()) {
            *over = 0.0;
        }
        taps.way = way;
    });
    ctx.request_repaint();
}

/// How to draw a thing in this frame. Nothing if it is as usual.
pub fn now(ctx: &Context, id: Id) -> Option<Stir> {
    let id = id.with("taps");
    let mut taps = ctx.data(|data| data.get_temp::<Taps>(id))?;
    let time = ctx.input(|input| input.time);
    let (long, passed) = (taps.way.long(), (time - taps.seen) as f32);
    taps.since = taps.since.map(|since| since + passed.min(LONGEST));
    taps.seen = time;
    // It can also have been out of sight.
    if passed > 1.0 || taps.since.iter().all(|since| *since >= long) {
        ctx.data_mut(|data| data.remove::<Taps>(id));
        return None;
    }
    ctx.data_mut(|data| data.insert_temp(id, taps));
    ctx.request_repaint();
    let sum = |course: fn(f32) -> f32| -> f32 {
        let under_way = taps.since.iter().map(|since| since / long);
        under_way.filter(|part| *part < 1.0).map(course).sum()
    };
    if crate::is_calm() {
        return Some(Stir {
            shade: sum(once).min(1.0),
            ..Stir::default()
        });
    }
    let usual = Stir::default();
    Some(match taps.way {
        Way::Hop => Stir {
            up: 0.035 * sum(once),
            ..usual
        },
        Way::Bow => Stir {
            turn: 0.06 * sum(once),
            ..usual
        },
        Way::Wiggle => Stir {
            turn: 0.04 * sum(to_and_fro),
            ..usual
        },
        Way::Sway => Stir {
            turn: 0.045 * sum(to_and_fro),
            ..usual
        },
        Way::Bob => Stir {
            up: 0.035 * sum(to_and_fro),
            ..usual
        },
        Way::Press => Stir {
            grown: 1.0 - 0.04 * sum(once),
            ..usual
        },
        Way::Swell => Stir {
            grown: 1.0 + 0.05 * sum(once),
            ..usual
        },
    })
}

/// From 0 to 1 and back. It begins at once, and ends gently.
fn once(part: f32) -> f32 {
    6.75 * part * (1.0 - part).powi(2)
}

/// To one side, to the other, and a little to the first again.
fn to_and_fro(part: f32) -> f32 {
    1.4 * (3.0 * std::f32::consts::PI * part).sin() * (1.0 - part).powi(2)
}

/// How a thing differs from what it is at rest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stir {
    /// In sizes of the thing.
    up: f32,
    /// Clockwise around its point, in radians.
    turn: f32,
    grown: f32,
    /// Instead of movement for whoever wants less of that, from 0 to 1.
    shade: f32,
}

impl Default for Stir {
    fn default() -> Self {
        Self {
            up: 0.0,
            turn: 0.0,
            grown: 1.0,
            shade: 0.0,
        }
    }
}

impl Stir {
    /// Where a point of the thing is, which is so large and turns around `pivot`.
    pub fn at(&self, at: Pos2, pivot: Pos2, size: f32) -> Pos2 {
        let away = Rot2::from_angle(self.turn) * (at - pivot);
        pivot + self.grown * away - vec2(0.0, self.up * size)
    }

    /// For its picture.
    pub fn tint(&self) -> Color32 {
        Color32::from_gray(255 - (70.0 * self.shade) as u8)
    }
}

/// Paints a picture that can stir, around `pivot` in parts of it.
pub fn image(
    painter: &Painter,
    id: Id,
    pivot: [f32; 2],
    (texture, uv): (TextureId, Rect),
    place: Rect,
    color: Color32,
) {
    let stir = now(painter.ctx(), id).unwrap_or_default();
    let pivot = place.min + Vec2::from(pivot) * place.size();
    let mut mesh = Mesh::with_texture(texture);
    mesh.add_rect_with_uv(place, uv, color * stir.tint());
    for vertex in &mut mesh.vertices {
        vertex.pos = stir.at(vertex.pos, pivot, place.height());
    }
    painter.add(mesh);
}

/// Paints a picture that gives way when it is tapped. `paint` gets the place for it.
pub fn press(ui: &mut Ui, response: &Response, place: Rect, paint: impl FnOnce(&mut Ui, Rect)) {
    if response.clicked() {
        tap(ui.ctx(), response.id, Way::Press);
    }
    let stir = now(ui.ctx(), response.id).unwrap_or_default();
    let shown = stir.smaller(place);
    paint(ui, shown);
    stir.pale(ui.painter(), shown);
}

impl Stir {
    /// The place of a picture that gives way.
    pub fn smaller(&self, place: Rect) -> Rect {
        Rect::from_center_size(place.center(), place.size() * self.grown)
    }

    /// Lays something pale over a picture, if there is to be less motion.
    pub fn pale(&self, painter: &Painter, place: Rect) {
        if self.shade > 0.0 {
            painter.rect_filled(place, 0.0, ground().gamma_multiply(0.3 * self.shade));
        }
    }
}

/// A bird in a photo that swells. The photo around it gives way like cloth, so nothing of the bird at rest is left behind,
/// and at the end the photo is what it was.
#[derive(Debug, Clone, Copy)]
pub struct Bulge {
    /// The box around the bird on the screen.
    pub area: Rect,
    pub stir: Stir,
}

impl Bulge {
    /// How far the photo gives way, in half widths of the box.
    const REACH: f32 = 1.7;

    /// How much a point moves with the bird, from 0 to 1.
    fn share(&self, at: Pos2) -> f32 {
        let away = ((at - self.area.center()) / (0.5 * self.area.size())).length();
        let part = ((Self::REACH - away) / (Self::REACH - 1.0)).clamp(0.0, 1.0);
        part * part * (3.0 - 2.0 * part)
    }

    /// Where a point of the photo is.
    pub fn at(&self, at: Pos2) -> Pos2 {
        let middle = self.area.center();
        middle + (at - middle) * (1.0 + (self.stir.grown - 1.0) * self.share(at))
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
                let part = vec2(column as f32, row as f32) / STEPS as f32;
                let at = area.min + part * area.size();
                let own = (at - place.min) / place.size();
                let tint = Stir {
                    shade: self.stir.shade * self.share(at),
                    ..self.stir
                };
                mesh.vertices.push(Vertex {
                    pos: self.at(at),
                    uv: pos2(
                        uv.left() + own.x * uv.width(),
                        uv.top() + own.y * uv.height(),
                    ),
                    color: tint.tint(),
                });
                if row < STEPS && column < STEPS {
                    let first = row * (STEPS + 1) + column;
                    let below = first + STEPS + 1;
                    mesh.indices
                        .extend([first, first + 1, below, below, first + 1, below + 1]);
                }
            }
        }
        // What is at the edge of the photo does not leave it.
        painter.with_clip_rect(painter.clip_rect().intersect(place)).add(mesh);
    }
}
