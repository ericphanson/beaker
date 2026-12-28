//! Choosing the shots to keep, series by series: beaker proposes the best ones, and the owner decides.

use beaker::watch::grouped;
use egui::{pos2, vec2, Key, Rect, ScrollArea, Sense, Ui, UiBuilder, WidgetInfo};

use super::photo::{controls, fact, fact_tabs, stage, swiped};
use super::{Action, Aside, Cx, Drawer, Tab, Title, Verb, View};
use crate::collection::{grid_shape, Item, Yours};
use crate::frame::Frame;
use crate::nav::Over;
use crate::picture::Picture;
use crate::style::{blue, ink};
use crate::widgets;

#[derive(Default)]
pub struct Series {
    /// The photo that is shown. Until the owner goes to one, it is the best of the first series.
    current: Option<usize>,
    picture: Picture,
    /// The photo to which the strip was scrolled last.
    scrolled: Option<usize>,
}

impl Series {
    /// The series with the photos that pass the filter, best shot first.
    fn rows(&self, cx: &Cx) -> Vec<Vec<usize>> {
        let mut is_shown = vec![false; cx.collection.photos.len()];
        cx.shown
            .photos
            .iter()
            .for_each(|&photo| is_shown[photo] = true);
        let shown = |series: &Vec<usize>| {
            Vec::from_iter(series.iter().copied().filter(|&photo| is_shown[photo]))
        };
        let mut rows = Vec::from_iter(cx.collection.series().iter().map(shown));
        rows.retain(|series| !series.is_empty());
        // A single photo leaves nothing to choose. Those come last.
        rows.sort_by_key(|series| series.len() == 1);
        rows
    }

    /// The series and the shot in it that are shown.
    fn here(&self, rows: &[Vec<usize>]) -> Option<(usize, usize)> {
        let place = |photo: usize| {
            let find = |(row, series): (usize, &Vec<usize>)| {
                Some((row, series.iter().position(|&other| other == photo)?))
            };
            rows.iter().enumerate().find_map(find)
        };
        self.current
            .and_then(place)
            .or((!rows.is_empty()).then_some((0, 0)))
    }

    fn photo(&self, cx: &Cx) -> Option<Item> {
        let rows = self.rows(cx);
        let (row, shot) = self.here(&rows)?;
        let photo = rows[row][shot];
        let bird = cx.collection.photos[photo].best_bird();
        Some(Item { photo, bird })
    }
}

impl View for Series {
    fn title(&self, cx: &Cx) -> Title {
        let rows = self.rows(cx);
        let Some((row, _)) = self.here(&rows) else {
            return Title {
                text: "Series".into(),
                note: String::new(),
                aside: Aside::Nothing,
            };
        };
        let name = self.photo(cx).and_then(|item| {
            let name = cx.collection.name(item).1?;
            Some(name.english.as_ref().unwrap_or(&name.scientific).clone())
        });
        let (here, all) = (grouped(row as u64 + 1), grouped(rows.len() as u64));
        Title {
            text: name.unwrap_or("Series".into()),
            note: String::new(),
            aside: Aside::Text(format!("{here} of {all}")),
        }
    }

    fn has_filters(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let rows = self.rows(cx);
        let Some((mut row, mut shot)) = self.here(&rows) else {
            super::nothing(ui, cx);
            return;
        };
        let area = ui.available_rect_before_wrap();
        let last = rows.len() - 1;
        let next = Rect::from_min_max(area.min, pos2(area.right(), area.bottom() - film(cx)));
        let slid = swiped(ui, next).filter(|_| !self.picture.is_close);
        if widgets::pressed(ui, Key::ArrowUp) {
            (row, shot) = (row.saturating_sub(1), 0);
        }
        if widgets::pressed(ui, Key::ArrowDown) {
            (row, shot) = if row < last {
                (row + 1, 0)
            } else {
                (row, shot)
            };
        }
        if widgets::pressed(ui, Key::ArrowLeft) || slid == Some(-1) {
            (row, shot) = match shot {
                0 if row > 0 => (row - 1, rows[row - 1].len() - 1),
                _ => (row, shot.saturating_sub(1)),
            };
        }
        if widgets::pressed(ui, Key::ArrowRight) || slid == Some(1) {
            // After the last shot comes the next series.
            (row, shot) = match shot + 1 {
                next if next < rows[row].len() => (row, next),
                _ if row < last => (row + 1, 0),
                _ => (row, shot),
            };
        }
        if widgets::pressed(ui, Key::V) {
            let mut filter = cx.query.filter.clone();
            let best = Some(Yours::ToKeep);
            filter.yours = best.filter(|_| filter.yours != best);
            cx.act(Action::Filter(filter));
        }
        let series = &rows[row];
        let photo = series[shot];
        if self.current.is_some_and(|current| current != photo) || (row, shot) != (0, 0) {
            self.current = Some(photo);
        }
        super::rate_with_keys(ui, cx, &[photo]);

        let shots = [
            Some(shot),
            Some(shot + 1),
            shot.checked_sub(1),
            Some(shot + 2),
        ];
        let shots = shots
            .into_iter()
            .flatten()
            .filter_map(|shot| series.get(shot));
        let others = [Some(row + 1), row.checked_sub(1)]
            .into_iter()
            .flatten()
            .filter_map(|row| rows.get(row));
        let wanted = shots.chain(others.map(|series| &series[0])).copied();
        let most = if cx.frame.is_desk() { 6 } else { 2 };
        cx.full.want(wanted.take(most).collect());

        let above = area.with_max_y(area.bottom() - film(cx));
        ui.scope_builder(UiBuilder::new().max_rect(above), |ui| {
            stage(ui, cx, &mut self.picture, photo);
            controls(ui, cx, above, &mut self.picture, None);
        });
        let strip = area.with_min_y(above.bottom());
        let clicked = ui.scope_builder(UiBuilder::new().max_rect(strip), |ui| {
            self.film(ui, cx, series, photo)
        });
        self.current = clicked.inner.or(self.current);
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        cx.shown
            .photos
            .iter()
            .flat_map(|&photo| cx.collection.items(photo))
            .collect()
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let filters = cx.query.filter.clauses().len();
        let find = Verb::new("Find", Action::Show(Over::Filter)).key(Key::F, "F");
        let mut verbs = vec![find.count(filters)];
        verbs.extend(self.photo(cx).map(|item| super::decide(cx, item.photo)));
        verbs.push(Verb::Space);
        if super::can_save() {
            verbs.push(Verb::new("Save…", Action::Show(Over::Save)));
        }
        verbs
    }

    fn drawer(&mut self) -> Option<&mut dyn Drawer> {
        Some(self)
    }
}

impl Drawer for Series {
    fn tabs(&self, cx: &Cx) -> Vec<Tab> {
        self.photo(cx)
            .map_or(Vec::new(), |item| fact_tabs(cx, item))
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        if let Some(item) = self.photo(cx) {
            fact(ui, cx, item, tab);
        }
    }
}

/// The height of the shots side by side.
fn film(cx: &Cx) -> f32 {
    match cx.frame {
        Frame::Desk => 108.0,
        Frame::Hand => 84.0,
        Frame::Side => 70.0,
    }
}

impl Series {
    /// The shots of a series side by side. Returns the one that was clicked.
    fn film(
        &mut self,
        ui: &mut Ui,
        cx: &mut Cx,
        series: &[usize],
        current: usize,
    ) -> Option<usize> {
        let mut clicked = None;
        let height = film(cx) - 22.0;
        ui.add_space(8.0);
        let area = ScrollArea::horizontal()
            .auto_shrink([false, true])
            .id_salt("strip");
        area.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add_space(cx.frame.margin() - 8.0);
                for &photo in series {
                    let one = &cx.collection.photos[photo];
                    let (shape, part) = grid_shape(one.size());
                    let size = vec2((height * shape).round().max(40.0), height);
                    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
                    if ui.is_rect_visible(rect) {
                        cx.paint(ui, rect, photo, part);
                        match cx.collection.decision(photo) {
                            Some(true) => widgets::kept_frame(ui.painter(), rect),
                            Some(false) => widgets::rejected_cross(ui.painter(), rect),
                            None if cx.collection.keeps(photo) => {
                                widgets::proposed_frame(ui.painter(), rect)
                            }
                            None => {}
                        }
                        if photo == current {
                            let below = Rect::from_min_max(
                                rect.left_bottom() + vec2(0.0, 3.0),
                                rect.max + vec2(0.0, 6.0),
                            );
                            let is_own = cx.collection.decision(photo) == Some(true);
                            ui.painter().rect_filled(
                                below,
                                0.0,
                                if is_own { blue() } else { ink() },
                            );
                        }
                    }
                    let state = match (cx.collection.decision(photo), cx.collection.keeps(photo)) {
                        (Some(true), _) => "kept",
                        (Some(false), _) => "rejected",
                        (None, true) => "Beaker proposes to keep it",
                        (None, false) => "not kept",
                    };
                    let name = [one.file_name(), one.verdict(), state.into()].join(", ");
                    response.widget_info(|| {
                        WidgetInfo::selected(egui::Role::Button, true, photo == current, &name)
                    });
                    if photo == current && self.scrolled != Some(photo) {
                        response.scroll_to_me(None);
                        self.scrolled = Some(photo);
                    }
                    if response.clicked() {
                        clicked = Some(photo);
                    }
                }
                ui.add_space(24.0);
            });
        });
        clicked
    }
}
