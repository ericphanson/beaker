//! The first screen, while nothing is open.

use beaker::models::Role;
use beaker::watch::megabytes;
use egui::{
    pos2, vec2, Color32, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Ui, UiBuilder,
};

use super::{Action, Cx, Pick};
use crate::style::{medium, sans, serif, CORNER, INK, LABEL, PAGE, PENCIL};
use crate::widgets::{self, Button, Look};
use crate::{recent, work};

/// Photo 458573194 on iNaturalist, a Pale Yellow Robin, in the public domain (CC0).
const ROBIN: &[u8] = include_bytes!("../../assets/robin.jpg");
/// Its size and the places of its parts, as beaker finds them in the original.
const SIZE: egui::Vec2 = vec2(2048.0, 1536.0);
const HEAD: Pos2 = pos2(1135.0, 214.0);
const EYE: Pos2 = pos2(1082.0, 306.0);
const BEAK: Pos2 = pos2(1311.0, 308.0);

const FILL: Color32 = Color32::from_gray(0xcf);

#[derive(Default)]
pub struct Start {
    robin: Option<TextureHandle>,
}

impl Start {
    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let area = ui.max_rect();
        ui.painter().rect_filled(area, 0.0, PAGE);
        let is_wide = area.width() >= 900.0;
        let split = if is_wide {
            area.left() + 0.38 * area.width()
        } else {
            area.right()
        };
        let split = split.max(area.left() + 480.0).min(area.right());
        if is_wide {
            self.robin(ui, Rect::from_min_max(pos2(split, area.top()), area.max));
        }
        let margin = if is_wide { 56.0 } else { 24.0 };
        let left = Rect::from_min_max(
            area.min + vec2(margin, 0.0),
            pos2(split - margin.min(52.0), area.bottom()),
        );
        ui.scope_builder(UiBuilder::new().max_rect(left), |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| {
                    ui.add_space(
                        (0.21 * area.height())
                            .min(area.height() / 2.0 - 260.0)
                            .max(24.0),
                    );
                    ways(ui, cx);
                });
        });
    }

    /// The photo at the right, with what beaker says about it.
    fn robin(&mut self, ui: &mut Ui, area: Rect) {
        let robin = self.robin.get_or_insert_with(|| {
            let pixels = image::load_from_memory(ROBIN)
                .expect("the photo is part of beaker")
                .into_rgb8();
            let size = [pixels.width() as usize, pixels.height() as usize];
            let image = egui::ColorImage::from_rgb(size, pixels.as_raw());
            ui.ctx()
                .load_texture("robin", image, TextureOptions::LINEAR)
        });
        // The bird is a little left of the middle, so that there is room for the labels.
        let scale = (area.height() / SIZE.y).max(area.width() / SIZE.x);
        let hidden =
            (975.0 * scale - 0.31 * area.width()).clamp(0.0, SIZE.x * scale - area.width());
        let photo = Rect::from_min_size(area.min - vec2(hidden, 0.0), SIZE * scale);
        let painter = ui.painter().with_clip_rect(area);
        let all = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        painter.image(robin.id(), photo, all, Color32::WHITE);
        let at = |place: Pos2| photo.min + place.to_vec2() * scale;
        let labels = [
            (HEAD, 28.0, "Pale Yellow Robin", ", 97% sure"),
            (BEAK, 128.0, "", "It looks to the right"),
            (EYE, 220.0, "", "Its head is a little soft"),
        ];
        for (place, down, name, text) in labels {
            let name = painter.layout_no_wrap(name.into(), serif(16.0), INK);
            let text = painter.layout_no_wrap(text.into(), sans(15.0), INK);
            let from = pos2(at(BEAK).x + 86.0, at(HEAD).y - 30.0 + down);
            let size = vec2(name.size().x + text.size().x + 24.0, 34.0);
            let label = Rect::from_min_size(from - vec2(0.0, 17.0), size);
            if !area.contains_rect(label) {
                continue;
            }
            let end = at(place);
            painter.line_segment(
                [from, end],
                Stroke::new(4.0_f32, Color32::from_white_alpha(190)),
            );
            painter.line_segment([from, end], Stroke::new(1.6_f32, INK));
            painter.circle(end, 4.0, INK, Stroke::new(1.5_f32, Color32::WHITE));
            painter.rect_filled(label, CORNER, LABEL);
            let middle = label.center().y;
            let x = label.left() + 12.0;
            let width = name.size().x;
            painter.galley(pos2(x, middle - name.size().y / 2.0), name, INK);
            painter.galley(pos2(x + width, middle - text.size().y / 2.0), text, INK);
        }
    }
}

/// The ways to open photos.
fn ways(ui: &mut Ui, cx: &mut Cx) {
    ui.spacing_mut().item_spacing.y = 0.0;
    ui.label(RichText::new("Start your life list").font(serif(40.0)));
    ui.add_space(10.0);
    let text = if cfg!(target_arch = "wasm32") {
        "Open a folder of bird photos. Beaker finds the birds and checks whether they are sharp. It cannot name them in \
         a browser yet."
    } else {
        "Open a folder of bird photos. Beaker finds the birds, names them, checks whether they are sharp, and lists \
         your best photo of each species."
    };
    ui.label(RichText::new(text).font(sans(17.0)).line_height(Some(25.0)));
    ui.add_space(24.0);
    let card = egui::Frame::NONE
        .fill(LABEL)
        .corner_radius(4.0)
        .inner_margin(18.0);
    card.show(ui, |ui| {
        ui.set_width(ui.available_width());
        let folder = Button::new("Open a folder…")
            .key(super::command("O"))
            .look(Look::Main);
        if folder.font(medium(17.0)).tall().show(ui).clicked() {
            cx.act(Action::Ask(Pick::Folder));
        }
        ui.add_space(10.0);
        if Button::new("Open photos…").fill(FILL).show(ui).clicked() {
            cx.act(Action::Ask(Pick::Files));
        }
        ui.add_space(12.0);
        if crate::app::can_drop() {
            ui.label(RichText::new("Or drop them anywhere here.").color(PENCIL));
        }
    });
    if !cx.recent.items().is_empty() {
        ui.add_space(24.0);
        widgets::heading(ui, "Opened before");
        ui.add_space(4.0);
        for paths in cx.recent.items().iter().take(5) {
            if widgets::link(ui, &recent::title(paths)).clicked() {
                cx.act(Action::Open(paths.clone()));
            }
            ui.add_space(4.0);
        }
    }
    ui.add_space(22.0);
    let roles = [Role::Detect, Role::Identify];
    let roles = &roles[..if cx.settings.options.names { 2 } else { 1 }];
    let missing: u64 = roles.iter().filter_map(|&role| work::missing(role)).sum();
    let mut text = String::new();
    if missing > 0 {
        let size = megabytes(missing);
        text = format!("The first time, beaker downloads its models ({size} MB). After that it works offline. ");
    }
    text += "Your photos stay on this computer and are never changed.";
    ui.label(RichText::new(text).color(PENCIL).line_height(Some(21.0)));
}
