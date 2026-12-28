//! One photo, large, with what beaker found in it.

use egui::{pos2, vec2, Key, Rect, RichText, Ui, UiBuilder};

use super::{Action, Aside, Cx, Drawer, Tab, Title, Tone, Verb, View};
use crate::collection::{direction, Doing, Item};
use crate::nav::Over;
use crate::picture::Picture;
use crate::style::{bold, ink, italic, pencil, red, sans, serif, BODY, NAME, STAGES, TITLE};
use crate::widgets::{self, Button, Look, Segmented};

/// How many photos before and after the one that is shown are decoded ahead. A phone has less memory.
const AHEAD: usize = 3;
/// How far a finger has to slide to go to the next photo.
const SWIPE: f32 = 60.0;

#[derive(Default)]
pub struct OnePhoto {
    picture: Picture,
}

impl View for OnePhoto {
    fn title(&self, cx: &Cx) -> Title {
        let Some(item) = cx.nav.photo() else {
            return Title {
                text: String::new(),
                note: String::new(),
                aside: Aside::Nothing,
            };
        };
        let (_, name) = cx.collection.name(item);
        let name = name.map(|name| name.english.as_ref().unwrap_or(&name.scientific));
        let file = || cx.collection.photos[item.photo].file_name();
        let photos = &cx.shown.photos;
        let here = photos.iter().position(|&photo| photo == item.photo);
        let place = |here: usize| {
            let of = beaker::watch::grouped(photos.len() as u64);
            Aside::Text(format!("{} of {of}", here + 1))
        };
        Title {
            text: name.cloned().unwrap_or_else(file),
            note: String::new(),
            aside: here
                .filter(|_| photos.len() > 1)
                .map_or(Aside::Nothing, place),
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
        let most = if cx.frame.is_desk() { AHEAD } else { 1 } as isize;
        let ahead = (1..=most).flat_map(|by| [beside(by), beside(-by)]);
        cx.full
            .want([Some(photo)].into_iter().chain(ahead).flatten().collect());
        for (key, by) in [(Key::ArrowLeft, -1), (Key::ArrowRight, 1)] {
            if widgets::pressed(ui, key) {
                cx.act(Action::Beside(by));
            }
        }
        super::rate_with_keys(ui, cx, &[photo]);
        let area = ui.available_rect_before_wrap();
        stage(ui, cx, &mut self.picture, photo);
        let sides = [beside(-1).is_some(), beside(1).is_some()];
        controls(ui, cx, area, &mut self.picture, Some(sides));
        if let Some(by) = swiped(ui, area).filter(|_| !self.picture.is_close) {
            cx.act(Action::Beside(by));
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        cx.nav.photo().into_iter().collect()
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let Some(item) = cx.nav.photo() else {
            return Vec::new();
        };
        let mut verbs = vec![super::decide(cx, item.photo), Verb::Space];
        if super::can_save() {
            verbs.push(Verb::new("Save…", Action::Show(Over::Save)));
        }
        verbs
    }

    fn drawer(&mut self) -> Option<&mut dyn Drawer> {
        Some(self)
    }
}

/// Whether a finger has slid to the neighbor: -1 for the one before and 1 for the one after.
pub fn swiped(ui: &Ui, area: Rect) -> Option<i32> {
    let (start, end) = ui.input(|input| {
        let pointer = &input.pointer;
        let is_over = pointer.primary_released() && input.multi_touch().is_none();
        let ends = pointer.press_origin().zip(pointer.interact_pos());
        ends.filter(|_| is_over)
    })?;
    let by = end - start;
    let is_far = by.x.abs() > SWIPE && by.x.abs() > 2.0 * by.y.abs();
    (is_far && area.contains(start)).then_some(if by.x < 0.0 { 1 } else { -1 })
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
            let place = picture.show(ui, photo, one, focus, tile, full);
            if let Some(tile) = tile.filter(|_| !picture.is_close) {
                cx.note(photo, place, None, Some(tile));
            }
        }
    }
}

/// What lies on the photo, at the bottom: how close it is, and the ways to the photos beside it, if there are any.
pub fn controls(
    ui: &mut Ui,
    cx: &mut Cx,
    area: Rect,
    picture: &mut Picture,
    sides: Option<[bool; 2]>,
) {
    let line = Rect::from_min_max(
        pos2(area.left() + 10.0, area.bottom() - 50.0),
        pos2(area.right() - 10.0, area.bottom() - 10.0),
    );
    let builder = UiBuilder::new().max_rect(line).id_salt("controls");
    ui.scope_builder(builder, |ui| {
        ui.horizontal(|ui| {
            let close = usize::from(picture.is_close);
            let choice = Segmented::new(&["Photo", "100%"], close).tall();
            if choice.show(ui).is_some_and(|chosen| chosen != close) {
                picture.switch();
            }
            if ui.available_width() > 180.0 {
                let boxes = Button::new("Boxes").key("B").height(40.0);
                if boxes.on(picture.with_boxes).show(ui).clicked() {
                    picture.with_boxes = !picture.with_boxes;
                }
            }
            let Some([has_before, has_after]) = sides else {
                return;
            };
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let buttons = [
                    ("→", "Next photo", 1, has_after),
                    ("←", "Previous photo", -1, has_before),
                ];
                for (text, name, by, is_there) in buttons {
                    let button = Button::new(text).height(40.0).font(bold(BODY));
                    if button.name(name).enabled(is_there).show(ui).clicked() {
                        cx.act(Action::Beside(by));
                    }
                }
            });
        });
    });
}

impl Drawer for OnePhoto {
    fn tabs(&self, cx: &Cx) -> Vec<Tab> {
        cx.nav
            .photo()
            .map_or(Vec::new(), |item| fact_tabs(cx, item))
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        if let Some(item) = cx.nav.photo() {
            fact(ui, cx, item, tab);
        }
    }
}

const FACTS: [&str; 6] = ["Name", "Head", "Looks", "Doing", "Photo", "Stars"];

/// What beaker found, and what the owner decided, in a few words each.
pub fn fact_tabs(cx: &Cx, item: Item) -> Vec<Tab> {
    let one = &cx.collection.photos[item.photo];
    let bird = item.bird.and_then(|bird| one.birds().get(bird));
    let none = || (String::from("–"), Tone::Any);
    let set = |text: String| (text, Tone::Set);
    let stars = |stars: u8| "★".repeat(stars.into());
    let values = [
        match cx.collection.name(item).1 {
            Some(name) if name.probability < 1.0 => {
                set(format!("{:.0}% sure", 100.0 * name.probability))
            }
            Some(_) => ("Yours".into(), Tone::Own),
            None => none(),
        },
        bird.and_then(|bird| bird.sharpness)
            .map_or_else(none, |judged| {
                let text = judged.verdict.to_string();
                set(capital(text.trim_start_matches("head ")))
            }),
        bird.and_then(|bird| bird.head?.angle_degrees)
            .map_or_else(none, |angle| set(capital(direction(angle)))),
        bird.and_then(|bird| bird.body.pose)
            .map_or_else(none, |pose| set(Doing::of(Some(pose.name)).title().into())),
        one.record
            .taken
            .map_or_else(none, |taken| set(taken.format("%-d %b %Y").to_string())),
        match cx.collection.stars(item.photo) {
            Some(own) => (stars(own), Tone::Own),
            None => {
                let fate = cx.collection.fate(item.photo);
                fate.and_then(|fate| fate.stars)
                    .map_or_else(none, |count| set(stars(count)))
            }
        },
    ];
    let tabs = FACTS.into_iter().zip(values);
    tabs.map(|(name, (value, tone))| Tab { name, value, tone })
        .collect()
}

/// The content of one of `fact_tabs`.
pub fn fact(ui: &mut Ui, cx: &mut Cx, item: Item, tab: usize) {
    let one = &cx.collection.photos[item.photo];
    let bird = item.bird.and_then(|bird| one.birds().get(bird));
    ui.spacing_mut().item_spacing.y = 3.0;
    if let Some(problem) = &one.problem {
        say(
            ui,
            &format!("This photo could not be analyzed: {problem}"),
            red(),
        );
        return;
    }
    let missing = match bird {
        None if !one.is_analyzed() => Some("Beaker has not analyzed this photo yet."),
        None => Some("No bird was found."),
        Some(_) => None,
    };
    if let Some(missing) = missing.filter(|_| tab < 4) {
        say(ui, missing, pencil());
        return;
    }
    match (tab, bird) {
        (0, Some(bird)) => {
            let birds = one.birds().len();
            if birds > 1 {
                let titles = Vec::from_iter((1..=birds.min(6)).map(|k| format!("Bird {k}")));
                let titles = Vec::from_iter(titles.iter().map(String::as_str));
                let chosen = item.bird.unwrap_or(0);
                let choice = Segmented::new(&titles, chosen);
                let width = ui.available_width();
                if let Some(bird) = choice.fill(width).show(ui).filter(|k| *k != chosen) {
                    let photo = item.photo;
                    let bird = Some(bird);
                    cx.act(Action::Choose(Item { photo, bird }));
                }
                ui.add_space(4.0);
            }
            let name = cx.collection.name(item).1;
            match name {
                Some(name) => {
                    let title = name.english.as_ref().unwrap_or(&name.scientific);
                    ui.label(RichText::new(title).font(serif(TITLE)));
                    ui.label(RichText::new(&name.scientific).font(italic(NAME)));
                }
                None => drop(ui.label(RichText::new("No name").font(serif(TITLE)))),
            }
            let own = name.map(|name| &name.scientific);
            let guesses = bird.species.iter().flat_map(|answer| &answer.guesses);
            let guesses = guesses.filter(|guess| Some(&guess.scientific) != own);
            for guess in guesses.filter(|guess| guess.probability >= 0.01).take(3) {
                let title = guess.english.as_ref().unwrap_or(&guess.scientific);
                super::ends(
                    ui,
                    RichText::new(title).font(sans(BODY)),
                    RichText::new(format!("{:.0}%", 100.0 * guess.probability)).color(pencil()),
                );
            }
        }
        (1, Some(bird)) => match bird.sharpness {
            Some(judged) => {
                let sharpness = judged.sharpness;
                say(ui, &capital(&judged.verdict.to_string()), ink());
                let blur = format!("Blur {:.0} of 100", sharpness.blur);
                say(ui, &blur, pencil());
                if let Some(detail) = sharpness.detail {
                    let text =
                        format!("Detail {detail:.1}. This only compares the shots of one series.");
                    say(ui, &text, pencil());
                }
            }
            None => say(ui, "Beaker could not measure how sharp it is.", pencil()),
        },
        (2, Some(bird)) => {
            let text = match bird.head.and_then(|head| head.angle_degrees) {
                Some(angle) => format!("The bird looks {}.", direction(angle)),
                None => "The head cannot be seen well enough.".into(),
            };
            say(ui, &text, ink());
        }
        (3, Some(bird)) => {
            let sure = |confidence: f32| format!("{:.0}% sure", 100.0 * confidence);
            let pose = bird.body.pose;
            let line = pose.map_or("What it is doing is not clear.".into(), |pose| {
                format!("The bird is {} ({}).", pose.name, sure(pose.confidence))
            });
            say(ui, &line, ink());
            if let Some(habitat) = one.record.habitat {
                let text = format!("Habitat: {} ({}).", habitat.name, sure(habitat.confidence));
                say(ui, &text, ink());
            }
        }
        (4, _) => {
            let record = &one.record;
            let date = |taken: chrono::NaiveDateTime| taken.format("%B %-d, %Y, %H:%M").to_string();
            let mut lines = vec![one.file_name()];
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
            lines.iter().for_each(|line| say(ui, line, ink()));
        }
        _ => {
            let own = cx.collection.stars(item.photo);
            let proposed = cx.collection.fate(item.photo).and_then(|fate| fate.stars);
            let stars = own.or(proposed).unwrap_or(0);
            let width = (ui.available_width() / 5.0 - 6.0).min(60.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for k in 1..=5 {
                    let text = if k <= stars { "★" } else { "☆" };
                    let look = if own.is_some() && k <= stars {
                        Look::Own
                    } else {
                        Look::Plain
                    };
                    let name = beaker::count(k.into(), "star");
                    let button = Button::new(text).font(sans(BODY)).look(look).name(&name);
                    if button.wide(Some(width)).show(ui).clicked() {
                        cx.act(Action::Rate(vec![item.photo], Some(k)));
                    }
                }
            });
            ui.add_space(6.0);
            let leave = Button::new("Leave the stars to beaker").enabled(own.is_some());
            if leave.show(ui).clicked() {
                cx.act(Action::Rate(vec![item.photo], None));
            }
        }
    }
}

fn say(ui: &mut Ui, text: &str, color: egui::Color32) {
    let text = RichText::new(text).font(sans(BODY)).color(color);
    ui.add(egui::Label::new(text.line_height(Some(21.0))).wrap());
}

pub fn capital(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().map(|first| first.to_uppercase().to_string());
    first.unwrap_or_default() + letters.as_str()
}
