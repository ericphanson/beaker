//! Choosing the shots to keep, series by series: beaker proposes the best ones, and the owner decides.

use beaker::count;
use beaker::watch::grouped;
use egui::{pos2, vec2, Key, Rect, ScrollArea, Sense, Ui, UiBuilder, WidgetInfo};

use super::photo::{facts, looks, rating, split, stage};
use super::{facets, Action, Cx, View};
use crate::collection::{grid_shape, Fate, Item};
use crate::picture::Picture;
use crate::style::{BLUE, INK};
use crate::widgets::{self, Button};

const THUMBNAIL: f32 = 84.0;

#[derive(Default)]
pub struct Series {
    /// The photo that is shown. Until the owner goes to one, it is the best of the first series.
    current: Option<usize>,
    picture: Picture,
    /// The photo to which the strip was scrolled last.
    scrolled: Option<usize>,
    /// Whether only the photos to keep are shown.
    has_only_kept: bool,
}

impl Series {
    /// The series with the photos that pass the filter, best shot first.
    fn rows(&self, cx: &Cx) -> Vec<Vec<usize>> {
        let mut is_shown = vec![false; cx.collection.photos.len()];
        cx.shown
            .photos
            .iter()
            .for_each(|&photo| is_shown[photo] = true);
        let passes =
            |&photo: &usize| is_shown[photo] && (!self.has_only_kept || cx.collection.keeps(photo));
        let shown = |series: &Vec<usize>| {
            Vec::from_iter(series.iter().copied().filter(|photo| passes(photo)))
        };
        cx.collection
            .series()
            .iter()
            .map(shown)
            .filter(|series| !series.is_empty())
            .collect()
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
}

impl View for Series {
    fn sentence(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let rows = self.rows(cx);
        let Some((row, _)) = self.here(&rows) else {
            widgets::said(ui, "Series");
            super::filters(ui, cx);
            return;
        };
        let series = &rows[row];
        widgets::said(
            ui,
            &format!(
                "Series {} of {}",
                grouped(row as u64 + 1),
                grouped(rows.len() as u64)
            ),
        );
        let kept = series
            .iter()
            .filter(|&&photo| cx.collection.keeps(photo))
            .count();
        widgets::note(
            ui,
            &format!("{}, {kept} to keep", count(series.len(), "photo")),
        );
        super::filters(ui, cx);
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let mut area = ui.available_rect_before_wrap();
        if cx.has_column {
            facets::column(ui, &mut area, |ui| facets::filters(ui, cx));
        }
        if area.width() < 1.0 {
            return;
        }
        let rows = self.rows(cx);
        let Some((mut row, mut shot)) = self.here(&rows) else {
            ui.scope_builder(UiBuilder::new().max_rect(area), |ui| {
                if self.has_only_kept && !cx.shown.photos.is_empty() {
                    let text = "beaker proposes the sharpest shot of each series, if the head has enough detail.";
                    super::empty(ui, "None of these photos is to be kept", text);
                } else {
                    super::nothing(ui, cx);
                }
            });
            return;
        };
        let last = rows.len() - 1;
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
        if widgets::pressed(ui, Key::ArrowLeft) {
            (row, shot) = match shot {
                0 if row > 0 => (row - 1, rows[row - 1].len() - 1),
                _ => (row, shot.saturating_sub(1)),
            };
        }
        if widgets::pressed(ui, Key::ArrowRight) {
            // After the last shot comes the next series.
            (row, shot) = match shot + 1 {
                next if next < rows[row].len() => (row, next),
                _ if row < last => (row + 1, 0),
                _ => (row, shot),
            };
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
        cx.full.want(
            shots
                .chain(others.map(|series| &series[0]))
                .copied()
                .collect(),
        );

        let strip = Rect::from_min_max(
            pos2(area.left(), area.bottom() - THUMBNAIL - 24.0),
            area.max,
        );
        let above = Rect::from_min_max(area.min, pos2(area.right(), strip.top()));
        let (stage_area, facts_area) = split(above);
        ui.scope_builder(UiBuilder::new().max_rect(stage_area), |ui| {
            stage(ui, cx, &mut self.picture, photo)
        });
        if let Some(area) = facts_area {
            ui.scope_builder(UiBuilder::new().max_rect(area), |ui| facts(ui, cx, photo));
        }
        let clicked = ui.scope_builder(UiBuilder::new().max_rect(strip), |ui| {
            self.strip(ui, cx, series, photo)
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

    fn bottom(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let rows = self.rows(cx);
        let Some((row, shot)) = self.here(&rows) else {
            if self.has_only_kept {
                self.only_kept(ui);
            }
            return;
        };
        rating(ui, cx, rows[row][shot]);
        looks(ui, &mut self.picture);
        self.only_kept(ui);
        ui.add_space(10.0);
        save(ui, cx);
        if ui.available_width() > 210.0 {
            super::hint(ui, |ui| {
                widgets::note(ui, "series");
                widgets::key(ui, "↓");
                widgets::key(ui, "↑");
                widgets::note(ui, "shot");
                widgets::key(ui, "→");
                widgets::key(ui, "←");
            });
        }
    }
}

impl Series {
    fn only_kept(&mut self, ui: &mut Ui) {
        let button = Button::new("Only those to keep").key("V");
        let is_clicked = button.on(self.has_only_kept).show(ui).clicked();
        if is_clicked || widgets::pressed(ui, Key::V) {
            self.has_only_kept = !self.has_only_kept;
        }
    }

    /// The shots of a series side by side. Returns the one that was clicked.
    fn strip(
        &mut self,
        ui: &mut Ui,
        cx: &mut Cx,
        series: &[usize],
        current: usize,
    ) -> Option<usize> {
        let mut clicked = None;
        ui.add_space(8.0);
        let area = ScrollArea::horizontal()
            .auto_shrink([false, true])
            .id_salt("strip");
        area.show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add_space(24.0);
                for &photo in series {
                    let one = &cx.collection.photos[photo];
                    let (shape, part) = grid_shape(one.size());
                    let size = vec2((THUMBNAIL * shape).round(), THUMBNAIL);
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
                            ui.painter()
                                .rect_filled(below, 0.0, if is_own { BLUE } else { INK });
                        }
                    }
                    let state = match (cx.collection.decision(photo), cx.collection.keeps(photo)) {
                        (Some(true), _) => "kept",
                        (Some(false), _) => "rejected",
                        (None, true) => "beaker proposes to keep it",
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

/// The menu for saving the choice.
fn save(ui: &mut Ui, cx: &mut Cx) {
    let is_busy = cx.status.saving.is_some();
    ui.add_enabled_ui(!is_busy, |ui| {
        widgets::menu(ui, Button::new("Save").name("Save the choice"), |ui| {
            let photos = 0..cx.collection.photos.len();
            let fates = Vec::from_iter(photos.filter_map(|photo| cx.collection.fate(photo)));
            let kept = Vec::from_iter(fates.iter().copied().filter(|fate| fate.keep));
            let copy = format!(
                "Copy the {} to keep to a folder…",
                count(kept.len(), "photo")
            );
            if !kept.is_empty() && widgets::menu_item(ui, &copy, false).clicked() {
                cx.act(Action::Copy(fates.clone()));
            }
            let unsaved = cx.collection.unsaved_stars();
            let own = format!("Save your {} to XMP files", count(unsaved, "rating"));
            if unsaved > 0 && widgets::menu_item(ui, &own, false).clicked() {
                cx.act(Action::SaveStars);
            }
            let starred = |fate: &&Fate| fate.stars.is_some();
            let all = fates.iter().filter(starred).count();
            let all = format!(
                "Save the stars of all {} to XMP files, also beaker's",
                count(all, "photo")
            );
            if !fates.is_empty() && widgets::menu_item(ui, &all, false).clicked() {
                cx.act(Action::WriteStars(fates));
            }
        });
    });
}
