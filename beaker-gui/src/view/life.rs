//! The life list: the best photo of each species with all eyes on one line, in the order of field guides.

use chrono::Datelike;
use egui::{pos2, vec2, CursorIcon, Id, Rect, Ui};

use super::{facets, Action, Cx, View};
use crate::collection::{family_title, portrait, Item, Kind, KindOrder, EYE, TILE};
use crate::nav::Step;
use crate::style::{bold, italic, sans, serif, BLUE, INDEX, INK, MARGIN, PENCIL};
use crate::widgets::{self, columns, Button, Did, Grid, Tile, Tiles};

const GAP: f32 = 11.0;
/// The line with the name of the family above the pictures, and the name and numbers below them.
const ABOVE: f32 = 34.0;
const BELOW: f32 = 58.0;

#[derive(Default)]
pub struct LifeList {
    grid: Grid,
    /// The level and sorting for which the grid is scrolled.
    shown: Option<(crate::collection::Within, KindOrder)>,
}

impl View for LifeList {
    fn sentence(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if super::is_searching(cx) {
            widgets::said(ui, "Looking for photos");
            return;
        }
        super::path(ui, cx);
        let (species, photos) = (cx.shown.species, cx.shown.photos.len());
        let others = cx.shown.kinds.len() - species;
        // One species is one species, and two are two species.
        let mut text = format!("{} species", beaker::watch::grouped(species as u64));
        text += super::so_far(cx);
        if species == 0 && others > 0 {
            text = format!(
                "{} without a species",
                beaker::count(cx.shown.birds, "bird")
            );
        }
        if cx.nav.steps().is_empty() || ui.available_width() > 500.0 {
            text += &format!(" in {}", beaker::count(photos, "photo"));
        }
        if cx.nav.steps().is_empty() {
            let end = if cx.query.filter.is_empty() { "" } else { ":" };
            widgets::said(ui, &(text + end));
        } else {
            widgets::note(ui, &text);
        }
        super::filters(ui, cx);
    }

    fn sorting(&mut self, ui: &mut Ui, cx: &mut Cx) {
        super::size_slider(ui, cx);
        let order = super::sort_menu(ui, &KindOrder::ALL, cx.query.kinds, KindOrder::title);
        order
            .into_iter()
            .for_each(|order| cx.act(Action::SortKinds(order)));
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let mut area = ui.available_rect_before_wrap();
        if cx.has_column {
            facets::column(ui, &mut area, |ui| facets::filters(ui, cx));
        }
        if area.width() < 1.0 {
            return;
        }
        if cx.shown.kinds.is_empty() {
            ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
                super::nothing(ui, cx)
            });
            return;
        }
        // Another level or sorting starts at the top.
        let level = (cx.query.within.clone(), cx.query.kinds);
        if self.shown.as_ref() != Some(&level) {
            if self.shown.is_some() {
                self.grid = Grid::default();
                self.grid.scroll_to(0.0);
            }
            self.shown = Some(level);
        }
        let has_index = area.width() > 480.0;
        let right = if has_index { INDEX + 16.0 } else { MARGIN };
        let grid = Rect::from_min_max(area.min + vec2(MARGIN, 0.0), area.max - vec2(right, 0.0));
        let scale = super::scale(ui, cx);
        let kinds = &cx.shown.kinds;
        let layout = columns(
            kinds.len(),
            grid.width(),
            138.0 * scale,
            GAP,
            1.0 / TILE,
            ABOVE,
            BELOW,
        );
        if has_index {
            let index = Rect::from_min_max(
                pos2(area.right() - INDEX, area.top()),
                area.max - vec2(0.0, 8.0),
            );
            self.grid.index(ui, index, &cx.shown.kind_groups, &layout);
        }
        let shown = cx.shown;
        let collection = cx.collection;
        let is_selected = |k: usize| {
            shown.kinds[k]
                .items
                .iter()
                .any(|item| collection.selection.contains(item))
        };
        let name = |k: usize| {
            let kind = &shown.kinds[k];
            format!("{}, {}", kind.title(), beaker::count(kind.photos, "photo"))
        };
        let builder = egui::UiBuilder::new().max_rect(grid);
        let did = ui.scope_builder(builder, |ui| {
            // Flags stick out of their tiles, and focus rings as well.
            ui.set_clip_rect(ui.clip_rect().intersect(grid.expand2(vec2(6.0, 0.0))));
            let id = Id::unique("life list");
            let tiles = Tiles {
                key: &|k| shown.kinds[k].id,
                is_selected: &is_selected,
                name: &name,
            };
            self.grid.show(ui, &layout, id, &tiles, |ui, tile| {
                let next = layout.cells.get(tile.index + 1);
                let has_next = next.is_some_and(|next| next.row == layout.cells[tile.index].row);
                let end = grid.left()
                    + next
                        .filter(|_| has_next)
                        .map_or(grid.width(), |next| next.rect.left());
                paint(ui, cx, tile, has_next.then_some(end));
            })
        });
        let best = |k: usize| cx.shown.kinds[k].best;
        match did.inner {
            Some(Did::Open(k)) => {
                let key = cx.shown.kinds[k].key().to_string();
                cx.act(Action::Enter(Step::Kind(key)));
            }
            Some(Did::Toggle(k)) => {
                let items = &cx.shown.kinds[k].items;
                let own = items
                    .iter()
                    .filter(|item| cx.collection.selection.contains(item));
                let own = Vec::from_iter(own.copied());
                cx.act(Action::Toggle(if own.is_empty() {
                    vec![best(k)]
                } else {
                    own
                }));
            }
            Some(Did::Select(tiles)) => {
                // A species of which another photo is selected stays as it is.
                let new = tiles.into_iter().filter(|&k| !is_selected(k));
                cx.act(Action::Select(new.map(best).collect()));
            }
            None => {}
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        cx.shown.kinds.iter().map(|kind| kind.best).collect()
    }

    fn bottom(&mut self, ui: &mut Ui, cx: &mut Cx) {
        super::scope(ui, cx, "species");
        ui.add_space(14.0);
        super::export(ui, cx, |cx| self.all(cx));
        if ui.available_width() > 330.0 {
            super::hint(ui, |ui| {
                widgets::note(ui, "selects it");
                widgets::key(ui, "Space");
                widgets::note(ui, "A click opens a species.");
            });
        }
    }
}

fn paint(ui: &mut Ui, cx: &mut Cx, tile: Tile, next: Option<f32>) {
    let (rect, kind) = (tile.rect, &cx.shown.kinds[tile.index]);
    heading(ui, cx, tile, next);
    let Item { photo, bird } = kind.best;
    let one = &cx.collection.photos[photo];
    let part = one
        .size()
        .zip(bird)
        .map(|(size, bird)| portrait(size, &one.birds()[bird]));
    cx.paint(ui, rect, photo, part);
    let painter = ui.painter();
    if let Some(next) = next {
        // The line on which all birds have their eyes.
        let color = INK.gamma_multiply(0.6);
        widgets::line(
            painter,
            rect.right(),
            next,
            rect.top() + EYE * rect.height(),
            color,
        );
    }
    let color = if tile.is_selected { BLUE } else { INK };
    let font = if kind.is_species() || kind.name.is_none() {
        serif(14.5)
    } else {
        italic(15.5)
    };
    let title = widgets::lines(
        painter,
        kind.title(),
        font,
        color,
        rect.width(),
        2,
        Some(18.0),
    );
    let at = pos2(rect.left(), rect.bottom() + 5.0);
    let below = at + vec2(0.0, title.size().y + 1.0);
    painter.galley(at, title, color);
    let caption = widgets::elided(
        painter,
        &caption(cx, kind),
        sans(13.0),
        PENCIL,
        rect.width(),
    );
    painter.galley(below, caption, PENCIL);
}

fn caption(cx: &Cx, kind: &Kind) -> String {
    let photos = beaker::count(kind.photos, "photo");
    if kind.photos != kind.all_photos {
        return format!(
            "{} of {}",
            kind.photos,
            beaker::count(kind.all_photos, "photo")
        );
    }
    match kind.first {
        // In a collection of one year it says nothing.
        Some(first) if cx.shown.facets.when.len() > 1 => {
            format!("{photos}, since {}", first.year())
        }
        _ => photos,
    }
}

/// The name of the family, over a line that goes to the last of its species in the row.
fn heading(ui: &Ui, cx: &mut Cx, tile: Tile, next: Option<f32>) {
    let groups = &cx.shown.kind_groups;
    let group = groups.partition_point(|group| group.start <= tile.index) - 1;
    let group = &groups[group];
    let (rect, painter) = (tile.rect, ui.painter());
    let y = rect.top() - 8.0;
    let is_last = tile.index + 1 == group.start + group.len;
    let end = next.filter(|_| !is_last).unwrap_or(rect.right());
    widgets::line(painter, rect.left(), end, y, INK);
    let is_first = tile.index == group.start;
    // It is repeated in every row that the family has.
    if !is_first && rect.left() > ui.clip_rect().left() + 12.0 {
        return;
    }
    let count = if is_first && group.len > 1 {
        group.len.to_string()
    } else {
        String::new()
    };
    let count = painter.layout_no_wrap(count, sans(13.5), PENCIL);
    // A family with one species has little room, so then the short name has to do.
    let gap = rect.width() * (group.start + group.len - tile.index) as f32;
    let room = gap.min(ui.clip_rect().right() - rect.left()) - count.size().x - 8.0;
    let full = painter.layout_no_wrap(group.title.clone(), bold(13.5), INK);
    let title = if full.size().x <= room {
        full
    } else {
        widgets::elided(painter, &group.short, bold(13.5), INK, room)
    };
    let at = pos2(rect.left(), y - 2.0 - title.size().y);
    let place = Rect::from_min_size(at, title.size());
    painter.galley(at, title, INK);
    painter.galley(pos2(place.right() + 6.0, at.y), count, PENCIL);
    let id = ui.scope_id().with(("family", tile.index));
    let response = widgets::painted_title(ui, place, id, &group.title);
    // A click shows only this family.
    let family = cx.shown.kinds[tile.index].family();
    let is_family = cx.query.kinds == KindOrder::Family && cx.nav.steps().is_empty();
    if let Some(family) = family.filter(|family| is_family && group.title == family_title(family)) {
        if response.on_hover_cursor(CursorIcon::PointingHand).clicked() {
            cx.act(Action::Enter(Step::Family(family.scientific.into())));
        }
    }
}

/// The buttons to the species before and after this one, for the page of a species.
pub fn neighbors(ui: &mut Ui, cx: &mut Cx) {
    let sides = [
        ("Previous", "[", egui::Key::OpenBracket),
        ("Next", "]", egui::Key::CloseBracket),
    ];
    let neighbors = cx.neighbors;
    ui.add_space(8.0);
    for ((text, letter, key), neighbor) in sides.into_iter().zip(neighbors) {
        let button = Button::new(text).key(letter).enabled(neighbor.is_some());
        let is_clicked = button.show(ui).clicked();
        if let Some(neighbor) = neighbor
            .as_ref()
            .filter(|_| is_clicked || widgets::pressed(ui, key))
        {
            cx.act(Action::Enter(Step::Kind(neighbor.clone())));
        }
    }
}
