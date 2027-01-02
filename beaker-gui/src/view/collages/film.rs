//! Small pictures of the person's own birds, by which designs and prints are chosen.

use std::collections::{BTreeSet, HashMap};

use egui::{
    pos2, vec2, Color32, ColorImage, Context, Rect, Role, Sense, TextureHandle, Ui, WidgetInfo,
};

use super::piece::Original;
use crate::collage::studio::{Answer, Desk, Order, Told, PREVIEW};
use crate::collage::Plan;
use crate::style::{blue, field, ink, pencil, sans, SMALL};
use crate::widgets;

/// How many are made at once.
const MOST: usize = 6;

struct Picture {
    plan: Plan,
    /// How many of its birds were cut out.
    cut: usize,
    /// `None` if there can be none.
    texture: Option<TextureHandle>,
}

#[derive(Default)]
pub struct Film {
    pictures: HashMap<u32, Picture>,
    /// What the studio works on.
    ordered: Vec<(u32, Plan, usize)>,
    /// What was on the screen in this frame.
    seen: BTreeSet<u32>,
}

impl Film {
    pub fn take(&mut self, ctx: &Context, original: &mut Original, (answer, bytes): Told) {
        let Answer::Preview(id, size, piece) = answer else {
            return;
        };
        let Some(k) = self.ordered.iter().position(|(ordered, ..)| *ordered == id) else {
            return;
        };
        let (_, mut plan, cut) = self.ordered.remove(k);
        if let Some(piece) = piece {
            original.find(&mut plan, piece);
        }
        let texture = size.zip(bytes).map(|([width, height], bytes)| {
            let size = [width as usize, height as usize];
            let image = ColorImage::from_rgba_premultiplied(size, &bytes);
            ctx.load_texture("preview", image, egui::TextureOptions::LINEAR)
        });
        let picture = Picture { plan, cut, texture };
        self.pictures.insert(id, picture);
    }

    /// The studio was opened again.
    pub fn forget(&mut self) {
        self.ordered.clear();
    }

    /// Whether a design turned out to be impossible with these birds.
    pub fn is_impossible(&self, id: u32) -> bool {
        self.pictures
            .get(&id)
            .is_some_and(|picture| picture.texture.is_none())
    }

    /// What the pictures show that are there.
    #[cfg(test)]
    pub fn plans(&self) -> impl Iterator<Item = (u32, &Plan)> {
        let all = self.pictures.iter();
        let all = all.filter(|(_, picture)| picture.texture.is_some());
        all.map(|(id, picture)| (*id, &picture.plan))
    }

    /// The pictures that the studio works on.
    #[cfg(test)]
    pub fn ordered(&self) -> impl Iterator<Item = u32> + '_ {
        self.ordered.iter().map(|(id, ..)| *id)
    }

    /// Whether a picture is on the screen.
    pub fn shows(&self, id: u32) -> bool {
        self.seen.contains(&id)
    }

    /// Orders the pictures that are on the screen and out of date. There can be no plan yet.
    pub fn order(&mut self, desk: &Desk, cut: usize, plan: impl Fn(u32) -> Option<Plan>) {
        let seen = std::mem::take(&mut self.seen);
        if !self.ordered.is_empty() {
            return;
        }
        for id in seen {
            let Some(plan) = plan(id) else {
                continue;
            };
            let is_fine = self
                .pictures
                .get(&id)
                .is_some_and(|picture| picture.cut == cut && picture.plan == plan);
            if !is_fine && self.ordered.len() < MOST {
                self.ordered.push((id, plan, cut));
            }
        }
        if !self.ordered.is_empty() {
            let plans = self.ordered.iter();
            let plans = plans.map(|(id, plan, _)| (*id, plan.clone())).collect();
            desk.order(Order::Previews(plans));
        }
    }

    /// A small picture with its name below. Returns whether it was touched.
    pub fn tile(&mut self, ui: &mut Ui, id: u32, name: &str, side: f32, is_chosen: bool) -> bool {
        self.picture(ui, id, name, vec2(side, side + NAME), is_chosen)
    }

    /// The same without the name if it has no room.
    pub fn picture(
        &mut self,
        ui: &mut Ui,
        id: u32,
        name: &str,
        room: egui::Vec2,
        is_chosen: bool,
    ) -> bool {
        let side = room.x;
        let paint = |ui: &Ui, rect: Rect| {
            self.seen.insert(id);
            let picture = self.pictures.get(&id);
            if let Some(texture) = picture.and_then(|picture| picture.texture.as_ref()) {
                debug_assert_eq!(PREVIEW, 256);
                let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
                ui.painter().image(texture.id(), rect, uv, Color32::WHITE);
            }
        };
        tile(ui, name, vec2(side, side), room, is_chosen, paint)
    }
}

/// The height of a name below a picture.
pub const NAME: f32 = 24.0;

/// A picture of this size with its name below, if there is room for it. Returns whether it was touched.
pub fn tile(
    ui: &mut Ui,
    name: &str,
    size: egui::Vec2,
    room: egui::Vec2,
    is_chosen: bool,
    paint: impl FnOnce(&Ui, Rect),
) -> bool {
    let width = room.x;
    let (rect, response) = ui.allocate_exact_size(room, Sense::click());
    let picture = Rect::from_min_size(rect.min, vec2(width, width));
    let picture = Rect::from_center_size(picture.center(), size);
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect_filled(picture, 6.0, field());
        paint(ui, picture);
        // The corners of the pictures are square, so the frame covers them.
        let ring = egui::StrokeKind::Outside;
        if is_chosen {
            let line = egui::Stroke::new(3.0_f32, blue());
            painter.rect_stroke(picture.shrink(0.5), 3.0, line, ring);
        }
        if room.y >= width + NAME {
            let color = if is_chosen { ink() } else { pencil() };
            let text = widgets::elided(painter, name, sans(SMALL), color, width + 6.0);
            let at = pos2(
                rect.center().x - text.size().x / 2.0,
                rect.top() + width + 6.0,
            );
            painter.galley(at, text, color);
        }
    }
    widgets::focus_ring(ui, &response, picture.expand(3.0));
    response.widget_info(|| WidgetInfo::selected(Role::Button, true, is_chosen, name));
    response.clicked()
}
