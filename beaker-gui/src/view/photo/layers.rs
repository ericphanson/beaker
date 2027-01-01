//! What is drawn on a photo, and the switches for it.

use beaker::models;
use egui::{
    pos2, vec2, Align2, Color32, Painter, Pos2, Rect, Role, Sense, Ui, UiBuilder, Vec2, WidgetInfo,
};

use super::capital;
use crate::bones;
use crate::collection::Item;
use crate::outline::{Outlines, Traced};
use crate::parts::{self, Found, Mark, Part};
use crate::settings::Layer;
use crate::style::{ink, medium, BODY, SMALL};
use crate::view::{Action, Cx};
use crate::widgets::{self, Button};

/// The height of the switches, with the room above them.
pub const ROOM: f32 = 54.0;

/// The space between two switches.
const GAP: f32 = 4.0;

/// A switch for each layer. `button` is the one that shows and hides all of them, at the other end of the same line.
pub fn switches(ui: &mut Ui, cx: &mut Cx, area: Rect, button: Rect) {
    let place = Rect::from_min_max(
        pos2(area.left() + 10.0, area.top() + 10.0),
        pos2(button.left() - 6.0, area.top() + ROOM),
    );
    let layout = egui::Layout::left_to_right(egui::Align::Center);
    let builder = UiBuilder::new().max_rect(place.expand(widgets::BESIDE));
    ui.scope_builder(builder.layout(layout).id_salt("layers"), |ui| {
        widgets::on_photo(ui, |ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            let texts = Layer::ALL.map(|layer| {
                let text = widgets::elided(
                    ui.painter(),
                    layer.title(),
                    medium(BODY),
                    ink(),
                    f32::INFINITY,
                );
                text.size().x
            });
            // On a small phone, there is less room around the words.
            let count = texts.len() as f32;
            let room = place.width() - GAP * (count - 1.0) - texts.iter().sum::<f32>();
            let around = room / count;
            let is_narrow = around < 2.0 * 16.0;
            for (layer, text) in Layer::ALL.into_iter().zip(texts) {
                let is_on = cx.settings.layers.has(layer);
                let wide = is_narrow.then_some(text + around);
                let switch = Button::new(layer.title()).on(is_on).height(44.0).wide(wide);
                if switch.show(ui).clicked() {
                    let mut settings = cx.settings.clone();
                    settings.switch(layer);
                    cx.act(Action::Set(Box::new(settings)));
                }
            }
        });
    });
}

/// Draws the outlines and the bones of the birds in a photo that are known. `place` is where the whole photo is on the screen.
/// Only birds whose bones are in `marks` have room for them.
pub fn traced(
    painter: &Painter,
    cx: &Cx,
    outlines: &Outlines,
    item: Item,
    place: Rect,
    marks: &[Found],
) {
    let has_outline = cx.settings.layers.has(Layer::Outline);
    for bird in 0..cx.collection.photos[item.photo].birds().len() {
        let own = Item::bird(item.photo, bird);
        let Some(Ok(traced)) = outlines.get(cx.collection, own) else {
            continue;
        };
        let lines = traced.lines.iter().filter(|_| has_outline);
        for line in lines {
            let on_screen = line.iter().map(|at| on_photo(place, *at));
            parts::closed(painter, on_screen.collect());
        }
        let is_bone = |(bird, mark): &Found| *bird == own && matches!(mark.part, Part::Bone(_));
        if marks.iter().any(is_bone) {
            let length = traced.length() * place.width();
            bones::draw(painter, traced.bones(), length, |at| on_photo(place, at));
        }
    }
}

/// Where a point of a photo is on the screen, in widths of the photo.
fn on_photo(place: Rect, at: [f32; 2]) -> Pos2 {
    place.min + Vec2::from(at) * place.width()
}

/// Where each bone of a bird is, for the labels.
pub fn bones(traced: &Traced, place: Rect) -> Vec<Mark> {
    let mut marks = Vec::new();
    for (k, bone) in traced.bones().iter().enumerate() {
        for ends in bone.joints.windows(2) {
            marks.push(Mark {
                part: Part::Bone(k),
                ends: [ends[0], ends[1]].map(|at| on_photo(place, at)),
            });
        }
    }
    marks
}

/// The layers that are on and need a cutout.
pub fn slow(cx: &Cx) -> Vec<Layer> {
    let mut all = Layer::ALL.to_vec();
    all.retain(|layer| layer.is_slow() && cx.settings.layers.has(*layer));
    all
}

/// Says below the switches what is still to come, or why the bird has no outline or no bones.
pub fn say_why_not(ui: &Ui, cx: &Cx, outlines: &Outlines, item: Item, area: Rect) {
    let wanted = slow(cx);
    let sentence = |problem: &str| format!("{}.", capital(problem.trim_end_matches('.')));
    let loading = |what: &[Layer]| {
        let is_own = |role| matches!(role, models::Role::Cutout | models::Role::Joints);
        let mut loads = cx.status.loads.iter();
        if let Some(load) = loads.find(|load| is_own(load.role) && load.is_downloading()) {
            return match load.is_stuck() {
                true => "Waiting for data…".into(),
                false => format!("Downloading {}…", load.numbers()),
            };
        }
        let titles = what.iter().map(|layer| layer.title().to_lowercase());
        format!(
            "Looking for the {}…",
            Vec::from_iter(titles).join(" and the ")
        )
    };
    let traced = match outlines.get(cx.collection, item) {
        Some(Ok(traced)) => traced,
        Some(Err(problem)) => return say_on(ui, &sentence(problem), area),
        None => return say_on(ui, &loading(&wanted), area),
    };
    let bones = match &traced.bones {
        _ if !wanted.contains(&Layer::Bones) => None,
        None => Some(loading(&[Layer::Bones])),
        Some(Err(problem)) => Some(sentence(problem)),
        Some(Ok(bones)) if bones.all.is_empty() => Some("No bones found.".into()),
        Some(Ok(_)) => None,
    };
    let has_no_outline = traced.lines.is_empty() && wanted.contains(&Layer::Outline);
    let outline = has_no_outline.then(|| "This bird has no outline.".into());
    if let Some(text) = bones.or(outline) {
        say_on(ui, &text, area);
    }
}

fn say_on(ui: &Ui, text: &str, area: Rect) {
    let (painter, ink) = (ui.painter(), Color32::from_gray(0x12));
    let galley = widgets::elided(painter, text, medium(SMALL), ink, area.width() - 40.0);
    let corner = pos2(area.right() - 10.0, area.top() + ROOM + 8.0);
    let place = Align2::RIGHT_TOP.anchor_size(corner, galley.size() + vec2(16.0, 8.0));
    painter.rect_filled(place, 0.0, Color32::from_white_alpha(230));
    painter.galley(place.center() - galley.size() / 2.0, galley, ink);
    let response = ui.interact(place, ui.scope_id().with("outline"), Sense::hover());
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, text));
}
