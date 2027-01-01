//! One series: the shots at the same place and size, with the eye always at one point, so that only what differs changes.

use beaker::sharpness::Verdict;
use beaker::sort::Sort;
use egui::{pos2, vec2, Key, Rect, Sense, Ui, WidgetInfo};

use super::photo::{bird_at, controls, go_with_keys, ground, next, ways, CONTROLS};
use super::{Action, Aside, Cx, Title, Verb, View};
use crate::collection::Item;
use crate::frame::Frame;
use crate::nav::{Over, Place, Step};
use crate::parts::{self, Parts};
use crate::picture::{prepare, Near, Picture, Scene};
use crate::sheets::rules;
use crate::style::{blue, bold, ground as light, hair, ink, medium, paper, red, BODY, CORNER};
use crate::widgets::{self, film, Button, Film, Look, Shot};

/// How much memory the pictures of the other shots may take, in bytes.
const AHEAD: f32 = 90e6;

/// A series, and its shots in the order in which they were taken.
pub struct Row {
    /// The first photo, which stands for the series.
    pub first: usize,
    pub shots: Vec<usize>,
}

impl Row {
    /// The shot to begin with: what the owner keeps, or else beaker's best one.
    pub fn best(&self, cx: &Cx) -> usize {
        let kept = |photo: &&usize| cx.collection.decision(**photo) == Some(true);
        let ranked = cx.collection.series_of(self.first);
        let best = ranked.map_or(self.first, |ranked| ranked[0]);
        self.shots.iter().find(kept).copied().unwrap_or(best)
    }

    /// Whether the owner has decided about one of its shots, or gone on from it.
    pub fn is_done(&self, cx: &Cx) -> bool {
        let mut shots = self.shots.iter();
        cx.passed.contains(&self.first)
            || shots.any(|&photo| cx.collection.decision(photo).is_some())
    }

    pub fn step(&self, cx: &Cx) -> Step {
        Step::Series(self.first, self.best(cx))
    }
}

/// All series with at least one photo that passes the filter. A photo alone leaves nothing to choose.
pub fn rows(cx: &Cx) -> Vec<Row> {
    let mut is_shown = vec![false; cx.collection.photos.len()];
    let shown = cx.shown.photos.iter();
    shown.for_each(|&photo| is_shown[photo] = true);
    let several = cx
        .collection
        .series()
        .iter()
        .filter(|shots| shots.len() > 1);
    let some = several.filter(|shots| shots.iter().any(|&photo| is_shown[photo]));
    let row = |shots: &Vec<usize>| {
        let mut shots = shots.clone();
        shots.order_by_key(|&photo| (cx.collection.photos[photo].record.taken, photo));
        let first = shots.iter().copied().min().unwrap_or_default();
        Row { first, shots }
    };
    some.map(row).collect()
}

/// The first series after this one that the owner is not done with, or the end.
pub fn after(cx: &Cx, rows: &[Row], here: Option<usize>) -> Step {
    let from = here.map_or(0, |here| here + 1);
    let mut later = (from..rows.len()).chain(0..from.min(rows.len()));
    let open = later.find(|&k| Some(k) != here && !rows[k].is_done(cx));
    open.map_or(Step::End, |k| rows[k].step(cx))
}

/// Leaves all series to beaker that the owner has not come to, except this one.
pub fn accept(cx: &Cx, rows: &[Row], here: Option<usize>) -> Option<Verb> {
    let open = rows.iter().enumerate();
    let open = open.filter(|(k, row)| Some(*k) != here && !row.is_done(cx));
    let mut open = Vec::from_iter(open.map(|(_, row)| row.first));
    if open.is_empty() {
        return None;
    }
    open.extend(here.map(|here| rows[here].first));
    // Beside a phone on its side, buttons are narrow.
    let is_narrow = cx.frame == Frame::Side;
    let text = if is_narrow {
        "Accept all"
    } else {
        "Accept the rest"
    };
    Some(Verb::new(text, Action::Accept(open)).look(Look::Bare))
}

pub struct OneSeries {
    picture: Picture,
    /// The shot beside it, which moves in the same way.
    other: Picture,
    /// Whether two shots are shown, if the owner chose it.
    two: Option<bool>,
    /// The last shot in front that was not the best one.
    compared: Option<usize>,
    film: Film,
    /// The limit while the pointer holds it.
    limit: Option<Option<f32>>,
}

impl Default for OneSeries {
    fn default() -> Self {
        let mut picture = Picture::default();
        picture.go(Near::Head);
        Self {
            picture,
            other: Picture::default(),
            two: None,
            compared: None,
            film: Film::default(),
            limit: None,
        }
    }
}

/// The series and the shot in it that are shown.
fn here(cx: &Cx, rows: &[Row]) -> Option<(usize, usize)> {
    let Some(Step::Series(_, photo)) = cx.nav.steps().last() else {
        return None;
    };
    let find = |(k, row): (usize, &Row)| {
        let shot = row.shots.iter().position(|shot| shot == photo)?;
        Some((k, shot))
    };
    rows.iter().enumerate().find_map(find)
}

impl OneSeries {
    fn has_two(&self, cx: &Cx) -> bool {
        self.two.unwrap_or(cx.frame.is_desk())
    }
}

impl View for OneSeries {
    fn title(&self, cx: &Cx) -> Title {
        let rows = rows(cx);
        let Some((k, _)) = here(cx, &rows) else {
            return Title {
                text: "Series".into(),
                note: String::new(),
                aside: Aside::Nothing,
            };
        };
        let row = &rows[k];
        Title {
            text: name(cx, row),
            note: beaker::count(row.shots.len(), "shot"),
            aside: if cx.frame.is_desk() {
                Aside::Menu("Rules", Over::Rules)
            } else if rows.len() > 1 {
                let all = beaker::watch::grouped(rows.len() as u64);
                Aside::Text(format!("{} of {all}", k + 1))
            } else {
                Aside::Nothing
            },
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let rows = rows(cx);
        let Some((k, shot)) = here(cx, &rows) else {
            // Other rules have taken it apart, or the filters hide it.
            let why = match cx.settings.rules.by_pose {
                true => {
                    "Other photos show another pose, or were taken too long before and after it."
                }
                false => "Other photos were taken too long before and after it.",
            };
            super::empty(ui, "This photo is in no series", why);
            return;
        };
        let row = &rows[k];
        let photo = row.shots[shot];
        let go = |shot: usize| Action::Enter(Step::Series(row.first, row.shots[shot]));
        let last = row.shots.len() - 1;
        self.keys(ui, cx, &rows, [k, shot]);

        let area = ui.available_rect_before_wrap();
        let above = area.with_max_y(area.bottom() - film::height(cx.frame));
        // Whoever keeps a shot goes on with the film while a message is there.
        cx.foot = film::height(cx.frame) + CONTROLS;
        ground(ui, cx, above);
        // The controls belong to the series and not to a shot, so that they stay the same.
        let ranked = cx
            .collection
            .series_of(photo)
            .map_or(photo, |ranked| ranked[0]);
        let model = Scene {
            photo,
            sight: cx.collection.sight_in_series(ranked),
            is_series: true,
            beside: [None; 2],
            name: "",
        };
        let ways = ways(&model);
        if !ways.iter().any(|(near, _)| *near == self.picture.near) {
            self.picture.go(Near::Photo);
        }
        go_with_keys(ui, &mut self.picture, ways);

        let has_two = self.has_two(cx);
        if photo != ranked {
            self.compared = Some(photo);
        }
        let reference = reference(cx, photo, self.compared).filter(|_| has_two);
        let mut panes = match (reference, cx.frame) {
            (None, _) => [above, Rect::NOTHING],
            (_, Frame::Hand) => {
                let (first, second) = above.split_top_bottom_at_fraction(0.5);
                [
                    second.with_min_y(second.top() + 2.0),
                    first.with_max_y(first.bottom() - 2.0),
                ]
            }
            _ => {
                let (first, second) = above.split_left_right_at_fraction(0.5);
                [
                    second.with_min_x(second.left() + 2.0),
                    first.with_max_x(first.right() - 2.0),
                ]
            }
        };
        // The best shot is always on the same side, also while it is the one in front.
        if reference.is_some() && photo == ranked {
            panes.swap(0, 1);
        }
        let shown = [Some(photo), reference];
        cx.full.want(match self.picture.is_free() {
            true => shown.into_iter().flatten().collect(),
            false => Vec::new(),
        });
        for (pane, photo) in shown.into_iter().enumerate() {
            let Some(photo) = photo else {
                continue;
            };
            let name = format!("Shot {}", place(row, photo) + 1);
            let scene = Scene {
                photo,
                sight: cx.collection.sight_in_series(photo),
                name: &name,
                ..model
            };
            let view = panes[pane];
            let (own, other) = match pane {
                0 => (&mut self.picture, &mut self.other),
                _ => (&mut self.other, &mut self.picture),
            };
            if pane == 1 {
                own.follow(other);
            }
            let seen = ui.push_id(pane, |ui| own.show(ui, cx, view, &scene)).inner;
            if let Some(at) = seen.touched {
                let birds = cx.collection.photos[scene.photo].birds();
                if let Some(bird) = bird_at(birds, at) {
                    own.tap(ui.ctx(), scene.photo, birds[bird].body.bbox);
                }
                own.go(next(ways, own.near));
            }
            if !own.is_like(other) {
                other.follow(own);
                ui.ctx().request_repaint();
            }
            let to = seen
                .beside
                .and_then(|by| shot.checked_add_signed(by as isize));
            if let Some(shot) = to.filter(|shot| *shot <= last) {
                cx.act(go(shot));
            }
            if super::is_marked(cx, false) && seen.is_at_rest {
                if let Some(bird) = cx.collection.best_bird_of_series(photo) {
                    let one = &cx.collection.photos[photo];
                    let scale = seen.place.width() / one.size().map_or(1.0, |size| size[0] as f32);
                    let painter = ui.painter().with_clip_rect(view);
                    let what = Parts::without_outlines(cx.settings.layers);
                    parts::draw(&painter, seen.place, scale, &one.birds()[bird], what);
                }
            }
            label(ui, cx, view, row, photo, pane == 0);
        }
        self.prepare(ui, cx, panes[0], &rows, [k, shot], &model);
        controls(ui, cx, above, &mut self.picture, ways, None);
        if cx.collection.best_bird_of_series(row.shots[shot]).is_some() {
            super::mark_with_button(ui, cx, above, false);
        }
        two(ui, above, has_two, &mut self.two);

        let strip = area.with_min_y(above.bottom());
        let builder = egui::UiBuilder::new().max_rect(strip).id_salt("film");
        let did = ui
            .scope_builder(builder, |ui| self.film(ui, cx, row, shot))
            .inner;
        match did {
            Some(film::Did::Go(shot)) => cx.act(go(shot)),
            Some(film::Did::Toggle(shot)) => {
                cx.act(Action::Selecting(true));
                cx.act(Action::Toggle(cx.collection.items(row.shots[shot])));
            }
            Some(film::Did::Select(shots)) => {
                let items = shots
                    .iter()
                    .flat_map(|shot| cx.collection.items(row.shots[*shot]));
                let items = Vec::from_iter(items);
                cx.act(Action::Selecting(true));
                cx.act(Action::Select(items));
            }
            Some(film::Did::Limit(detail, is_held)) => {
                self.limit = is_held.then_some(detail);
                let own = cx.settings.rules;
                if own.detail != detail {
                    rules::set(cx, rules::with_limit(own, detail));
                }
            }
            None => self.limit = None,
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        let rows = rows(cx);
        let Some((k, _)) = here(cx, &rows) else {
            return Vec::new();
        };
        let shots = rows[k].shots.iter();
        shots
            .flat_map(|&photo| cx.collection.items(photo))
            .collect()
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let rows = rows(cx);
        let Some((k, shot)) = here(cx, &rows) else {
            let all = Verb::new("All series", Action::Home(Place::Series));
            return vec![Verb::Space, all.look(Look::Main)];
        };
        let selected = cx.collection.selected_photos();
        if cx.is_selecting {
            let photos = crate::collection::photos_of(cx.collection.selection.iter().copied());
            let rate = |text, stars| Verb::new(text, Action::Rate(photos.clone(), stars));
            let is_any = selected > 0;
            return vec![
                Verb::new(format!("{selected} selected ×"), Action::Selecting(false))
                    .look(Look::Own),
                Verb::Space,
                rate("Reject", Some(1)).enabled(is_any),
                rate("Keep", Some(5)).enabled(is_any),
            ];
        }
        let row = &rows[k];
        let photo = row.shots[shot];
        let undo = Verb::new("Undo", Action::Undo).look(Look::Bare);
        let undo = match cx.collection.can_undo() {
            true => undo,
            false => Verb::new("Undo", Action::Undo).look(Look::Off),
        };
        let decide = super::decide(cx, photo);
        let to = after(cx, &rows, Some(k));
        let text = match to {
            Step::End if cx.frame.is_desk() => "Save the best",
            Step::End => "Save",
            _ => "Next",
        };
        let next = Verb::new(text, Action::Done(row.first, to))
            .look(Look::Main)
            .key(Key::Enter, "↵");
        if cx.frame.is_desk() {
            let only = Verb::new("Keep only this", Action::Only(photo)).key(Key::O, "O");
            let mut verbs = vec![decide, only, undo, Verb::Space];
            verbs.extend(accept(cx, &rows, Some(k)));
            verbs.push(next);
            return verbs;
        }
        vec![undo, decide, Verb::Space, next]
    }
}

/// The name of the bird by which the best shot is judged, or when it was taken if nobody has looked for birds yet.
pub fn name(cx: &Cx, row: &Row) -> String {
    let ranked = cx.collection.series_of(row.first);
    let photo = ranked.map_or(row.first, |ranked| ranked[0]);
    let one = &cx.collection.photos[photo];
    let taken = one.record.taken.filter(|_| !one.is_analyzed());
    match (one.best_bird(), taken) {
        (Some(bird), _) => cx.collection.title_of(Item::bird(photo, bird)),
        (None, Some(taken)) => taken.format("%B %-d, %H:%M").to_string(),
        (None, None) => "No bird".into(),
    }
}

fn place(row: &Row, photo: usize) -> usize {
    row.shots
        .iter()
        .position(|shot| *shot == photo)
        .unwrap_or(0)
}

/// The shot to compare with: the best one. If that is in front, the one it was `compared` with stays, or it is the
/// second best.
fn reference(cx: &Cx, photo: usize, compared: Option<usize>) -> Option<usize> {
    let ranked = cx.collection.series_of(photo)?;
    let is_in_it = |other: &usize| *other != photo && ranked.contains(other);
    match compared.filter(is_in_it) {
        Some(compared) if photo == ranked[0] => Some(compared),
        _ => ranked.iter().copied().find(|other| *other != photo),
    }
}

/// What is decided about a shot, at its corner. It leads to the page of the photo.
fn label(ui: &mut Ui, cx: &mut Cx, view: Rect, row: &Row, photo: usize, is_current: bool) {
    let one = &cx.collection.photos[photo];
    let decision = cx.collection.decision(photo);
    let is_kept = cx.collection.keeps(photo);
    let painter = ui.painter().with_clip_rect(view);
    let (text, color) = match decision {
        Some(true) => ("you keep it", blue()),
        Some(false) => ("you reject it", red()),
        None if is_kept => ("beaker keeps it", ink()),
        None => ("", ink()),
    };
    let word = match one.judged().map(|judged| judged.verdict) {
        Some(Verdict::NoHead) => "head hidden".into(),
        _ => one.word().unwrap_or_default(),
    };
    let number = (place(row, photo) + 1).to_string();
    let has_both = !word.is_empty() && !text.is_empty();
    let first = format!("{word}{}", if has_both { ", " } else { "" });
    let layout = |text: &str, font, color| painter.layout_no_wrap(text.into(), font, color);
    let on_it = if is_current { paper() } else { ink() };
    let number_shown = layout(&number, bold(BODY), on_it);
    let first_shown = layout(&first, medium(BODY), ink());
    let last_shown = layout(text, bold(BODY), color);
    // Square if it is alone, so that a finger can hit it
    let high = 32.0;
    let lead = (number_shown.size().x + 16.0).max(high);
    let words = first_shown.size().x + last_shown.size().x;
    let wide = lead + if words > 0.0 { words + 18.0 } else { 0.0 };
    let rect = Rect::from_min_size(view.min + vec2(10.0, 10.0), vec2(wide, high));
    let id = ui.scope_id().with(("label", photo));
    let response = ui.interact(rect.expand(6.0), id, Sense::click());
    painter.rect_filled(rect, CORNER, light());
    if is_current {
        // The same mark as in the film.
        painter.rect_filled(rect.with_max_x(rect.left() + lead), CORNER, ink());
    }
    let middle = pos2(rect.left() + lead / 2.0, rect.center().y);
    let corner = middle - number_shown.size() / 2.0;
    painter.galley(corner, number_shown, on_it);
    let at = pos2(rect.left() + lead + 8.0, corner.y);
    let next = at + vec2(first_shown.size().x, 0.0);
    painter.galley(at, first_shown, ink());
    painter.galley(next, last_shown, color);
    widgets::focus_ring(ui, &response, rect);
    let comma = if words > 0.0 { ", " } else { "" };
    let name = format!("Shot {number}{comma}{first}{text}. Open the photo");
    response.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, &name));
    if response.on_hover_text("Open the photo").clicked() {
        let bird = cx.collection.best_bird_of_series(photo);
        cx.act(Action::Enter(Step::Photo(Item { photo, bird })));
    }
}

/// The button at the right that puts the best shot beside the one in front, or takes it away. It says what it will do.
fn two(ui: &mut Ui, area: Rect, has_two: bool, own: &mut Option<bool>) {
    let place = Rect::from_min_max(
        pos2(area.right() - 130.0, area.bottom() - 54.0),
        pos2(area.right() - 10.0, area.bottom() - 10.0),
    );
    let place = place.expand(widgets::BESIDE);
    let builder = egui::UiBuilder::new().max_rect(place).id_salt("two");
    let layout = egui::Layout::right_to_left(egui::Align::Center);
    ui.scope_builder(builder.layout(layout), |ui| {
        let (text, name) = match has_two {
            true => ("Show one", "Show only the current shot"),
            false => ("Compare", "Compare with the best shot"),
        };
        let button = Button::new(text).height(44.0).name(name);
        if widgets::on_photo(ui, |ui| button.show(ui)).clicked() || widgets::pressed(ui, Key::T) {
            *own = Some(!has_two);
        }
    });
}

impl OneSeries {
    fn keys(&mut self, ui: &Ui, cx: &mut Cx, rows: &[Row], [k, shot]: [usize; 2]) {
        let row = &rows[k];
        for (key, by) in [(Key::ArrowLeft, -1), (Key::ArrowRight, 1)] {
            if widgets::pressed(ui, key) {
                let to = shot
                    .checked_add_signed(by)
                    .and_then(|shot| row.shots.get(shot));
                if let Some(photo) = to {
                    cx.act(Action::Enter(Step::Series(row.first, *photo)));
                }
            }
        }
        for (key, by) in [(Key::ArrowUp, -1), (Key::ArrowDown, 1)] {
            if widgets::pressed(ui, key) {
                let to = k.checked_add_signed(by).and_then(|k| rows.get(k));
                if let Some(row) = to {
                    cx.act(Action::Enter(row.step(cx)));
                }
            }
        }
        super::mark_with_key(ui, cx, false);
        let selected = crate::collection::photos_of(cx.collection.selection.iter().copied());
        let photos = match cx.is_selecting && !selected.is_empty() {
            true => selected,
            false => vec![row.shots[shot]],
        };
        super::rate_with_keys(ui, cx, &photos);
    }

    fn film(&mut self, ui: &mut Ui, cx: &mut Cx, row: &Row, shot: usize) -> Option<film::Did> {
        let area = ui.available_rect_before_wrap();
        widgets::line(ui.painter(), area.left(), area.right(), area.top(), hair());
        let shots = row.shots.iter().enumerate().map(|(k, &photo)| {
            let one = &cx.collection.photos[photo];
            let decision = cx.collection.decision(photo);
            let is_kept = cx.collection.keeps(photo);
            let state = match (decision, is_kept) {
                (Some(true), _) => "kept",
                (Some(false), _) => "rejected",
                (None, true) => "beaker keeps it",
                (None, false) => "not kept",
            };
            let word = one.word().map_or(String::new(), |word| format!("{word}, "));
            Shot {
                photo,
                detail: one.judged().and_then(|judged| judged.sharpness.detail),
                decision,
                is_kept,
                is_selected: cx.collection.is_selected(photo),
                name: format!("Shot {} of {}, {word}{state}", k + 1, row.shots.len()),
            }
        });
        let shots = Vec::from_iter(shots);
        let limit = self.limit.unwrap_or(cx.settings.rules.detail);
        self.film.show(ui, cx, &shots, shot, limit)
    }

    /// Asks for the pictures of the other shots and of the next series, so that flipping is a matter of one frame.
    fn prepare(
        &self,
        ui: &Ui,
        cx: &mut Cx,
        view: Rect,
        rows: &[Row],
        [k, shot]: [usize; 2],
        model: &Scene,
    ) {
        let pixels = view.area() * ui.pixels_per_point().powi(2);
        let most = (AHEAD / (4.0 * pixels.max(1.0))) as usize;
        let shots = &rows[k].shots;
        let near = (1..shots.len()).flat_map(|by| [shot.checked_add(by), shot.checked_sub(by)]);
        let near = near.flatten().filter_map(|shot| shots.get(shot)).copied();
        let next = rows.get(k + 1).map(|row| row.best(cx));
        let all = Vec::from_iter(near.chain(next).take(most.max(2)));
        for photo in all {
            let scene = Scene {
                photo,
                sight: cx.collection.sight_in_series(photo),
                ..*model
            };
            prepare(ui, cx, view, &scene, self.picture.near);
        }
    }
}
