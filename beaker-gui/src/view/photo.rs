//! One photo, large, with what beaker found in it.

use beaker::detector::Bird;
use egui::{pos2, vec2, Key, Rect, RichText, ScrollArea, Ui, UiBuilder};

use super::{Action, Cx, View};
use crate::collection::{direction, Item};
use crate::nav::Step;
use crate::picture::Picture;
use crate::style::{italic, sans, serif, INK, MARGIN, PENCIL, RED, STAGES};
use crate::widgets::{self, Button, Look};

/// How many photos before and after the one that is shown are decoded ahead.
const AHEAD: usize = 3;
pub const FACTS: f32 = 296.0;

#[derive(Default)]
pub struct OnePhoto {
    picture: Picture,
}

impl View for OnePhoto {
    fn sentence(&mut self, ui: &mut Ui, cx: &mut Cx) {
        super::path(ui, cx);
        let photos = &cx.shown.photos;
        let here = cx
            .nav
            .photo()
            .and_then(|item| photos.iter().position(|&photo| photo == item.photo));
        if let Some(here) = here {
            let text = format!(
                "{} of {}",
                here + 1,
                beaker::watch::grouped(photos.len() as u64)
            );
            widgets::note(ui, &text);
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(Item { photo, .. }) = cx.nav.photo() else {
            return;
        };
        let photos = &cx.shown.photos;
        let here = photos.iter().position(|&other| other == photo);
        let beside = |by: isize| {
            here.and_then(|here| photos.get(here.checked_add_signed(by)?))
                .copied()
        };
        let ahead = (1..=AHEAD as isize).flat_map(|by| [beside(by), beside(-by)]);
        cx.full
            .want([Some(photo)].into_iter().chain(ahead).flatten().collect());
        for (key, by) in [(Key::ArrowLeft, -1), (Key::ArrowRight, 1)] {
            if widgets::pressed(ui, key) {
                let next = beside(by).map(|photo| cx.collection.items(photo)[0]);
                next.into_iter()
                    .for_each(|item| cx.act(Action::Enter(Step::Photo(item))));
            }
        }
        super::rate_with_keys(ui, cx, &[photo]);
        let (stage_area, facts_area) = split(ui.available_rect_before_wrap());
        ui.scope_builder(UiBuilder::new().max_rect(stage_area), |ui| {
            stage(ui, cx, &mut self.picture, photo)
        });
        if let Some(area) = facts_area {
            ui.scope_builder(UiBuilder::new().max_rect(area), |ui| facts(ui, cx, photo));
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        cx.nav.photo().into_iter().collect()
    }

    fn bottom(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if let Some(item) = cx.nav.photo() {
            rating(ui, cx, item.photo);
            looks(ui, &mut self.picture);
        }
        super::hint(ui, |ui| {
            widgets::note(ui, "previous and next photo");
            widgets::key(ui, "→");
            widgets::key(ui, "←");
        });
    }
}

/// The area for the photo and that for the facts, if there is room for both.
pub fn split(area: Rect) -> (Rect, Option<Rect>) {
    if area.width() < 760.0 {
        return (area, None);
    }
    let x = area.right() - FACTS - 2.0 * MARGIN;
    let facts = Rect::from_min_max(pos2(x + MARGIN, area.top()), area.max - vec2(MARGIN, 0.0));
    (
        Rect::from_min_max(area.min, pos2(x, area.bottom())),
        Some(facts),
    )
}

/// The photo on its ground.
pub fn stage(ui: &mut Ui, cx: &mut Cx, picture: &mut Picture, photo: usize) {
    let area = ui.available_rect_before_wrap();
    ui.painter()
        .rect_filled(area, 0.0, STAGES[cx.settings.stage.min(STAGES.len() - 1)]);
    if widgets::pressed(ui, Key::Space) {
        picture.switch();
    }
    if widgets::pressed(ui, Key::B) {
        picture.with_boxes = !picture.with_boxes;
    }
    let one = &cx.collection.photos[photo];
    // The small copy that is kept of every photo stands in while the photo is read.
    let size = one.size().map_or(vec2(3.0, 2.0), |[width, height]| {
        vec2(width as f32, height as f32)
    });
    let small = (size * (512.0 / size.max_elem())) / ui.pixels_per_point();
    let tile = cx.picture(ui, small, photo, None);
    let focus = cx.collection.focus(photo);
    match cx.full.get(photo) {
        Some(Err(problem)) => {
            let text = format!("This photo cannot be shown: {problem}");
            super::empty(ui, &one.file_name(), &text);
        }
        full => {
            let full = full.and_then(|full| full.as_deref().ok());
            picture.show(ui, photo, one, focus, tile, full);
        }
    }
}

/// The choice between keeping and rejecting a photo.
pub fn rating(ui: &mut Ui, cx: &mut Cx, photo: usize) {
    let stars = cx.collection.stars(photo);
    let decision = cx.collection.decision(photo);
    let proposal = match cx.collection.place(photo) {
        _ if widgets::is_narrow(ui) => "Leave to beaker",
        Some(place) if place.keep => "Leave to beaker: keep",
        Some(place) if place.lacks_detail => "Leave to beaker: too little detail",
        Some(_) if cx.collection.photos[photo].birds().is_empty() => "Leave to beaker",
        Some(_) => "Leave to beaker: not the best",
        None => "Leave to beaker",
    };
    let choices = [
        ("Keep", "K", Some(5), Some(true)),
        ("Reject", "X", Some(1), Some(false)),
        (proposal, "U", None, None),
    ];
    for (text, key, stars, keeps) in choices {
        let is_on = decision == keeps;
        let look = if is_on && keeps.is_some() {
            Look::Own
        } else {
            Look::Plain
        };
        let button = Button::new(text).key(key).on(is_on);
        let button = if keeps.is_some() {
            button.look(look)
        } else {
            button
        };
        if button.show(ui).clicked() {
            cx.act(Action::Rate(vec![photo], stars));
        }
    }
    if let Some(stars) = stars {
        widgets::note(ui, &beaker::count(stars.into(), "star"));
    }
    ui.add_space(10.0);
}

/// The switches for how the photo is shown.
pub fn looks(ui: &mut Ui, picture: &mut Picture) {
    if Button::new("100%")
        .key("Space")
        .on(picture.is_close)
        .show(ui)
        .clicked()
    {
        picture.switch();
    }
    if Button::new("Boxes")
        .key("B")
        .on(picture.with_boxes)
        .show(ui)
        .clicked()
    {
        picture.with_boxes = !picture.with_boxes;
    }
}

/// What beaker knows about a photo.
pub fn facts(ui: &mut Ui, cx: &mut Cx, photo: usize) {
    let area = ScrollArea::vertical().auto_shrink(false).id_salt("facts");
    area.show(ui, |ui| {
        let one = &cx.collection.photos[photo];
        ui.spacing_mut().item_spacing.y = 3.0;
        if let Some(problem) = &one.problem {
            ui.label(
                RichText::new(format!("This photo could not be analyzed: {problem}")).color(RED),
            );
        } else if !one.is_analyzed() {
            ui.label(RichText::new("beaker has not analyzed this photo yet.").color(PENCIL));
        } else if one.birds().is_empty() {
            ui.label(RichText::new("No bird was found.").color(PENCIL));
        }
        for (k, bird) in one.birds().iter().enumerate() {
            about(ui, cx, Item::bird(photo, k), bird);
            ui.add_space(12.0);
        }
        ui.add_space(4.0);
        widgets::heading(ui, "Photo");
        let record = &one.record;
        let mut lines = vec![one.file_name()];
        let date = |taken: chrono::NaiveDateTime| taken.format("%B %-d, %Y, %H:%M").to_string();
        lines.extend(record.taken.map(date));
        lines.extend(
            one.size()
                .map(|[width, height]| format!("{width} x {height} pixels")),
        );
        lines.extend(record.focal_mm.map(|focal| format!("{focal:.0} mm")));
        lines.extend(
            record
                .quality
                .map(|quality| format!("Technical quality {quality:.0} of 100")),
        );
        for line in lines {
            ui.add(egui::Label::new(RichText::new(line).color(INK)).wrap());
        }
    });
}

fn about(ui: &mut Ui, cx: &mut Cx, item: Item, bird: &Bird) {
    let (_, name) = cx.collection.name(item);
    match name {
        Some(name) => {
            let key = name.scientific.clone();
            let title = name.english.as_ref().unwrap_or(&key);
            ui.label(RichText::new(title).font(serif(21.0)));
            ui.horizontal(|ui| {
                ui.label(RichText::new(&key).font(italic(16.0)));
                if name.probability < 1.0 {
                    let sure = format!("{:.0}% sure", 100.0 * name.probability);
                    ui.label(RichText::new(sure).font(sans(13.5)).color(PENCIL));
                }
            });
        }
        None => drop(ui.label(RichText::new("No name").font(serif(21.0)))),
    }
    let mut lines = Vec::new();
    if let Some(judged) = bird.sharpness {
        lines.push(format!(
            "{}, blur {:.0} of 100",
            capital(&judged.verdict.to_string()),
            judged.sharpness.blur
        ));
    }
    if let Some(angle) = bird.head.and_then(|head| head.angle_degrees) {
        lines.push(format!("Looks {}", direction(angle)));
    }
    for line in lines {
        ui.label(RichText::new(line).color(INK));
    }
    let guesses = bird.species.iter().flat_map(|answer| &answer.guesses);
    let others =
        guesses.filter(|guess| Some(&guess.scientific) != name.map(|name| &name.scientific));
    let others = others
        .filter(|guess| guess.probability >= 0.01)
        .take(3)
        .map(|guess| {
            let title = guess.english.as_ref().unwrap_or(&guess.scientific);
            format!("{title} {:.0}%", 100.0 * guess.probability)
        });
    let others = Vec::from_iter(others);
    if !others.is_empty() {
        let text = if name.is_some() { "Or" } else { "Maybe" };
        let text = format!("{text}: {}", others.join(", "));
        ui.add(egui::Label::new(RichText::new(text).color(PENCIL)).wrap());
    }
}

pub fn capital(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().map(|first| first.to_uppercase().to_string());
    first.unwrap_or_default() + letters.as_str()
}
