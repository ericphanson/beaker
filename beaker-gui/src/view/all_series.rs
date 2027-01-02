//! All series, one below the other, and the end of the way through them.

use beaker::watch::grouped;
use egui::{pos2, vec2, Rect, RichText, Sense, Ui, UiBuilder, WidgetInfo};

use super::series::{accept, after, name, rows, Row};
use super::{Action, Aside, Cx, Title, Verb, View};
use crate::collection::{around, grid_shape, Item};
use crate::frame::Frame;
use crate::nav::{Over, Place, Step};
use crate::style::{ink, pencil, sans, serif, BODY, NAME};
use crate::widgets::{self, justified, Button, Fate, Icon, Look};

#[derive(Default)]
pub struct AllSeries {
    goal: Option<f32>,
}

impl AllSeries {
    pub fn scroll_to_top(&mut self) {
        self.goal = Some(0.0);
    }
}

impl View for AllSeries {
    fn title(&self, cx: &Cx) -> Title {
        let rows = rows(cx);
        let open = rows.iter().filter(|row| !row.is_done(cx)).count();
        Title {
            text: match rows.len() {
                0 => "Series".into(),
                // One series is one series, and two are two series.
                all => format!("{} series", grouped(all as u64)),
            },
            note: match open {
                0 => String::new(),
                open if open == rows.len() => String::new(),
                open => format!("{} to go", grouped(open as u64)),
            },
            aside: Aside::Menu("Rules", Over::Rules),
        }
    }

    fn scrolls(&self) -> bool {
        true
    }

    fn has_filters(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let rows = rows(cx);
        if rows.is_empty() {
            none(ui, cx);
            return;
        }
        let area = ui.available_rect_before_wrap();
        let margin = cx.frame.margin();
        let width = area.width() - 2.0 * margin;
        // A heading and the link below the series need room, too.
        let all = layouts(&rows, width, area.height() - cx.room - cx.foot - 110.0);
        let goal = self.goal.take();
        widgets::scroll(ui, "all series", goal, true, |ui, visible| {
            ui.set_width(area.width());
            cx.scrolled = visible.min.y;
            let inner = ui.max_rect().shrink2(vec2(margin, 0.0));
            let head = ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
                super::heading(ui, cx);
            });
            let top = head.response.rect.bottom();
            let mut height = 0.0;
            for (row, own) in rows.iter().zip(&all) {
                let rect = Rect::from_min_size(
                    pos2(area.left() + margin, top + height),
                    vec2(width, own.height),
                );
                if rect.intersects(ui.clip_rect()) {
                    one(ui, cx, rect, row, own);
                }
                height += own.height;
            }
            ui.allocate_space(vec2(1.0, height));
            let alone = cx.shown.photos.len();
            let in_rows: usize = rows.iter().map(|row| row.shots.len()).sum();
            if let Some(alone) = alone.checked_sub(in_rows).filter(|alone| *alone > 0) {
                let line = Rect::from_min_size(
                    pos2(area.left() + margin, top + height + 6.0),
                    vec2(area.width() - 2.0 * margin, 48.0),
                );
                ui.scope_builder(UiBuilder::new().max_rect(line), |ui| {
                    let text = match alone {
                        1 => "1 other photo is in no series".into(),
                        _ => format!("{} other photos are in no series", grouped(alone as u64)),
                    };
                    if widgets::link(ui, &text).clicked() {
                        cx.act(Action::Home(Place::Photos));
                    }
                });
            }
            ui.add_space(cx.foot + 24.0);
        });
        if widgets::pressed(ui, egui::Key::Enter) {
            cx.act(go(after(cx, &rows, None)));
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        all_items(cx)
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let filters = cx.query.filter.clauses().len();
        let find = Verb::new("Find", Action::Show(Over::Filter)).key(egui::Key::F, "F");
        let mut verbs = vec![find.count(filters).icon(Icon::Find)];
        let rows = rows(cx);
        let open = rows.iter().filter(|row| !row.is_done(cx)).count();
        let begun = open < rows.len();
        // Whoever has begun has settled on the rules.
        if begun {
            verbs.extend(accept(cx, &rows, None));
        }
        verbs.push(Verb::Space);
        if !rows.is_empty() {
            let text = match cx.frame.is_desk() {
                true => "Save the best",
                false => "Save",
            };
            verbs.push(Verb::new(text, Action::Show(Over::Save)));
        }
        if !rows.is_empty() {
            let text = match (begun, open) {
                // Beside a phone on its side, buttons are narrow.
                (false, _) if cx.frame == Frame::Side => "Begin",
                (false, _) => "Go through them",
                (_, 0) => "Result",
                _ => "Go on",
            };
            let verb = Verb::new(text, go(after(cx, &rows, None))).look(Look::Main);
            verbs.push(verb.key(egui::Key::Enter, "↵"));
        }
        verbs
    }
}

fn go(step: Step) -> Action {
    Action::Enter(step)
}

/// How the shots of a series are arranged.
struct Layout {
    columns: usize,
    shot: egui::Vec2,
    height: f32,
}

/// The name above the shots with the space below them, and the space between shots.
const NAMES: f32 = 48.0;
const SPACE: f32 = 3.0;

/// A few series take all of the room, with large shots in several lines. Of many, each has a single line.
fn layouts(rows: &[Row], width: f32, room: f32) -> Vec<Layout> {
    let one = |row: &Row, columns: usize| {
        let shots = row.shots.len();
        // No line with one shot alone below a full one.
        let columns = if 2 * shots <= 3 * columns {
            shots
        } else {
            columns
        }
        .max(columns);
        let side = (width + SPACE) / columns as f32 - SPACE;
        let shot = vec2(side, side / 1.5);
        let lines = shots.div_ceil(columns) as f32;
        let height = NAMES + lines * (shot.y + SPACE);
        Layout {
            columns,
            shot,
            height,
        }
    };
    let least = ((width / 300.0).ceil() as usize).max(2);
    for columns in least..least + 5 {
        let all = Vec::from_iter(rows.iter().map(|row| one(row, columns)));
        if all.iter().map(|one| one.height).sum::<f32>() <= room {
            return all;
        }
    }
    let line = |row: &Row| {
        let columns = row.shots.len();
        let side = ((width + SPACE) / columns as f32 - SPACE).clamp(26.0, 96.0);
        Layout {
            columns,
            shot: vec2(side, 64.0),
            height: NAMES + 64.0 + SPACE,
        }
    };
    rows.iter().map(line).collect()
}

/// A series: its name, and its shots, of which those that are not kept are pale.
fn one(ui: &mut Ui, cx: &mut Cx, rect: Rect, row: &Row, own: &Layout) {
    let id = ui.scope_id().with(("series", row.first));
    let response = ui.interact(rect, id, Sense::click());
    let is_done = row.is_done(cx);
    let (painter, title) = (ui.painter().clone(), name(cx, row));
    let kept = row
        .shots
        .iter()
        .filter(|&&photo| cx.collection.keeps(photo))
        .count();
    let text = match is_done {
        true => format!("{kept} of {} kept", row.shots.len()),
        false => beaker::count(row.shots.len(), "shot"),
    };
    let count = painter.layout_no_wrap(text.clone(), sans(BODY), pencil());
    let room = rect.width() - count.size().x - 12.0;
    let shown = widgets::elided(&painter, &title, serif(NAME), ink(), room);
    let base = rect.top() + 26.0;
    painter.galley(pos2(rect.left(), base - shown.size().y), shown, ink());
    let at = pos2(rect.right() - count.size().x, base - count.size().y - 1.0);
    painter.galley(at, count, pencil());
    let corner = pos2(rect.left(), base + 6.0);
    for (k, &photo) in row.shots.iter().enumerate() {
        let (line, column) = (k / own.columns, k % own.columns);
        let step = own.shot + vec2(SPACE, SPACE);
        let min = corner + vec2(column as f32 * step.x, line as f32 * step.y);
        let place = Rect::from_min_size(min, own.shot);
        if place.right() > rect.right() + 1.0 {
            break;
        }
        let one = &cx.collection.photos[photo];
        let bird = cx.collection.best_bird_of_series(photo);
        let bird = bird.and_then(|bird| one.birds().get(bird));
        let shape = place.aspect_ratio();
        let part = one.size().zip(bird);
        let part = part.map(|(size, bird)| around(size, bird, false, shape, 0.85));
        cx.paint(ui, place, photo, part);
        match Fate::of(cx.collection.decision(photo), cx.collection.keeps(photo)) {
            Some(fate) => fate.draw(ui.painter(), place),
            None if one.is_analyzed() => widgets::pale(ui.painter(), place),
            None => {}
        }
    }
    widgets::focus_ring(ui, &response, rect.shrink2(vec2(0.0, 3.0)));
    let name = format!("{title}, {text}");
    response.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, &name));
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
    if response.clicked() {
        cx.act(go(row.open(cx, None)));
    }
}

/// Says why there are none.
fn none(ui: &mut Ui, cx: &mut Cx) {
    if cx.shown.photos.is_empty() {
        super::nothing(ui, cx);
        return;
    }
    let area = ui.available_rect_before_wrap();
    let inner = area.shrink2(vec2(cx.frame.margin(), 0.0));
    ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
        super::heading(ui, cx);
        let rules = cx.settings.rules;
        let text = format!(
            "Shots that follow each other within {}{} are a series. There are none here{}.",
            beaker::count(rules.gap as usize, "second"),
            if rules.by_pose {
                " and show the same pose"
            } else {
                ""
            },
            if cx.status.is_working() { " yet" } else { "" }
        );
        let mut change = |ui: &mut Ui| {
            if Button::new("Change the rules").show(ui).clicked() {
                cx.act(Action::Show(Over::Rules));
            }
        };
        super::note(ui, inner.width(), "No series", &text, Some(&mut change));
    });
}

/// The end: how many were kept, and which.
#[derive(Default)]
pub struct End;

fn all_items(cx: &Cx) -> Vec<Item> {
    let photos = cx.shown.photos.iter();
    photos
        .flat_map(|&photo| cx.collection.items(photo))
        .collect()
}

/// The best shots, and the photos that are in no series.
fn kept(cx: &Cx) -> Vec<usize> {
    let photos = cx.shown.photos.iter().copied();
    photos.filter(|&photo| cx.collection.keeps(photo)).collect()
}

/// Photos in rows. Returns the one that was touched.
pub fn mosaic(ui: &mut Ui, cx: &mut Cx, photos: &[usize]) -> Option<usize> {
    let shape = |&photo: &usize| grid_shape(cx.collection.photos[photo].size()).0;
    let target = match (cx.frame, photos.len()) {
        (Frame::Desk, ..4) => 320.0,
        (Frame::Desk, _) => 200.0,
        (_, ..4) => 240.0,
        _ => 125.0,
    };
    let shapes = photos.iter().map(shape);
    let layout = justified(shapes, ui.available_width(), target, 7.0, 0.0, 7.0);
    let origin = ui.cursor().min.to_vec2();
    let mut touched = None;
    for (cell, &photo) in layout.cells.iter().zip(photos) {
        let rect = cell.rect.translate(origin);
        if !rect.intersects(ui.clip_rect()) {
            continue;
        }
        let response = ui.interact(rect, ui.scope_id().with(photo), Sense::click());
        let part = grid_shape(cx.collection.photos[photo].size()).1;
        cx.paint(ui, rect, photo, part);
        widgets::focus_ring(ui, &response, rect);
        let name = cx.collection.photos[photo].file_name();
        response.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, &name));
        if response.clicked() {
            touched = Some(photo);
        }
    }
    ui.add_space(layout.height);
    touched
}

impl View for End {
    fn title(&self, _: &Cx) -> Title {
        Title {
            text: "All series are done".into(),
            note: String::new(),
            aside: Aside::Nothing,
        }
    }

    fn scrolls(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let (rows, photos) = (rows(cx), kept(cx));
        let margin = cx.frame.margin();
        widgets::scroll(ui, "end", None, true, |ui, visible| {
            cx.scrolled = visible.min.y;
            let inner = ui.max_rect().shrink2(vec2(margin, 0.0));
            ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.add_space(cx.room + 4.0);
                let shots = Vec::from_iter(rows.iter().flat_map(|row| row.shots.iter().copied()));
                let kept = shots
                    .iter()
                    .filter(|&&shot| cx.collection.keeps(shot))
                    .count();
                let shots = beaker::count(shots.len(), "shot");
                let text = match (kept, photos.len().saturating_sub(kept)) {
                    (0, 0) => format!("None of the {shots} is kept."),
                    (1, 0) => format!("1 of {shots} is kept."),
                    (_, 0) => format!("{} of {shots} are kept.", grouped(kept as u64)),
                    (_, others) => format!(
                        "{} of {shots} and {} outside of series are kept.",
                        grouped(kept as u64),
                        beaker::count(others, "photo")
                    ),
                };
                let empty = cx.shown.photos.iter().filter(|&&photo| {
                    let one = &cx.collection.photos[photo];
                    one.is_analyzed() && one.birds().is_empty() && !cx.collection.keeps(photo)
                });
                let empty = match empty.count() {
                    0 => String::new(),
                    1 => " 1 photo without a bird is not among them.".into(),
                    empty => format!(
                        " {} photos without birds are not among them.",
                        grouped(empty as u64)
                    ),
                };
                let text = format!("{text}{empty} Nothing was deleted.");
                let text = RichText::new(text).font(sans(BODY)).color(ink());
                ui.add(egui::Label::new(text.line_height(Some(22.0))).wrap());
                ui.add_space(16.0);
                if let Some(photo) = mosaic(ui, cx, &photos) {
                    let first = rows.iter().find(|row| row.shots.contains(&photo));
                    cx.act(match first {
                        Some(row) => Action::Visit(Place::Series, row.open(cx, Some(photo))),
                        None => {
                            let bird = cx.collection.photos[photo].best_bird();
                            go(Step::Photo(Item { photo, bird }))
                        }
                    });
                }
                ui.add_space(cx.foot + 16.0);
            });
        });
    }

    // Also what is not kept, because somebody may want to save or rate exactly that.
    fn all(&self, cx: &Cx) -> Vec<Item> {
        all_items(cx)
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let undo = Verb::new("Undo", Action::Undo).look(match cx.collection.can_undo() {
            true => Look::Bare,
            false => Look::Off,
        });
        let mut verbs = vec![undo, Verb::Space];
        let kept = kept(cx).len();
        if kept > 0 {
            let text = match cx.frame {
                // Beside a phone on its side, buttons are narrow.
                Frame::Side => "Save".into(),
                _ => format!("Save the {}", beaker::count(kept, "photo")),
            };
            let save = Verb::new(text, Action::Show(Over::Save));
            verbs.push(save.look(Look::Main));
        }
        verbs
    }
}
