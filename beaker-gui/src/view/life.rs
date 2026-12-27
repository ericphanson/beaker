//! The life list: the best photo of each species with all eyes on one line, in the order of field guides.

use chrono::Datelike;
use egui::{pos2, vec2, CursorIcon, Id, Rect, Ui};

use super::{Action, Aside, Cx, Title, Verb, View};
use crate::collection::{family_title, portrait, Item, Kind, KindOrder, Within, EYE, TILE};
use crate::nav::{Over, Step};
use crate::settings::Size;
use crate::style::{bold, italic, sans, serif, BLUE, INK, PENCIL};
use crate::widgets::{self, columns, Did, Grid, Tile, Tiles};

/// Text sizes and distances, which depend on how many tiles are beside each other.
struct Look {
    gap: f32,
    /// The line with the name of the family above the pictures, and the name and numbers below them.
    above: f32,
    below: f32,
    name: f32,
    line: f32,
    count: f32,
}

fn look(cx: &Cx) -> Look {
    let (name, line, count) = match cx.settings.size {
        Size::Large if !cx.frame.is_desk() => (16.5, 20.0, 14.0),
        Size::Small if !cx.frame.is_desk() => (12.0, 14.5, 12.0),
        _ => (14.5, 17.5, 13.0),
    };
    Look {
        gap: if cx.frame.is_desk() { 11.0 } else { 9.0 },
        above: 32.0,
        below: 2.0 * line + count + 12.0,
        name,
        line,
        count,
    }
}

#[derive(Default)]
pub struct LifeList {
    grid: Grid,
    /// The level and sorting for which the grid is scrolled.
    shown: Option<(Within, KindOrder)>,
}

impl LifeList {
    pub fn scroll_to_top(&mut self) {
        self.grid.scroll_to(0.0);
    }
}

impl View for LifeList {
    fn title(&self, cx: &Cx) -> Title {
        let (species, photos) = (cx.shown.species, cx.shown.photos.len());
        // One species is one species, and two are two species.
        let mut text = format!("{} species", beaker::watch::grouped(species as u64));
        if species == 0 && cx.shown.kinds.is_empty() && cx.query.within == Within::Everything {
            text = beaker::count(photos, "photo");
        } else if species == 0 && !cx.shown.kinds.is_empty() {
            text = format!("{} without a name", beaker::count(cx.shown.birds, "bird"));
        } else if let Within::Family(key) = &cx.query.within {
            text = format!("{}: {text}", super::title_of_family(cx, key));
        } else if !super::is_searching(cx) {
            text += &format!(" in {}", beaker::count(photos, "photo"));
        }
        Title {
            text: match super::is_searching(cx) {
                true => "Looking for photos".into(),
                false => text,
            },
            aside: Aside::Menu("View", Over::View),
        }
    }

    fn scrolls(&self) -> bool {
        true
    }

    fn has_filters(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let area = ui.available_rect_before_wrap();
        if cx.shown.kinds.is_empty() {
            super::nothing(ui, cx);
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
        let (grid, index) = super::columns_of(area, cx.frame, true);
        let sizes = look(cx);
        // A tile is this wide, or a little wider.
        let least = match cx.frame {
            crate::frame::Frame::Hand => {
                let columns = cx.settings.size.columns() as f32;
                (grid.width() + sizes.gap) / columns - sizes.gap - 0.1
            }
            _ => 128.0 * cx.settings.size.scale(),
        };
        let kinds = &cx.shown.kinds;
        let layout = columns(
            kinds.len(),
            grid.width(),
            least,
            sizes.gap,
            1.0 / TILE,
            sizes.above,
            sizes.below,
        );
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
            let paint = |ui: &mut Ui, cx: &mut Cx, tile: Tile| {
                let next = layout.cells.get(tile.index + 1);
                let has_next = next.is_some_and(|next| next.row == layout.cells[tile.index].row);
                let end = grid.left()
                    + next
                        .filter(|_| has_next)
                        .map_or(grid.width(), |next| next.rect.left());
                paint(ui, cx, tile, has_next.then_some(end));
            };
            self.grid
                .show(ui, cx, &layout, id, &tiles, super::heading, paint)
        });
        if let Some(index) = index {
            self.grid.index(ui, index, &shown.kind_groups, &layout);
        }
        let best = |k: usize| shown.kinds[k].best;
        let own = |k: usize| {
            let items = shown.kinds[k].items.iter().copied();
            items.filter(|item| collection.selection.contains(item))
        };
        match did.inner {
            Some(Did::Open(k)) => {
                let key = shown.kinds[k].key().to_string();
                cx.act(Action::Enter(Step::Kind(key)));
            }
            Some(Did::Toggle(k)) => {
                let own = Vec::from_iter(own(k));
                cx.act(Action::Toggle(if own.is_empty() {
                    vec![best(k)]
                } else {
                    own
                }));
            }
            Some(Did::Hold(k)) => {
                cx.act(Action::Selecting(true));
                cx.act(Action::Select(vec![best(k)]));
            }
            Some(Did::Select(tiles)) => {
                // A species of which another photo is selected stays as it is.
                let new = tiles.into_iter().filter(|&k| !is_selected(k));
                cx.act(Action::Select(new.map(best).collect()));
            }
            Some(Did::Unselect(tiles)) => {
                let items = Vec::from_iter(tiles.into_iter().flat_map(own));
                cx.act(Action::Toggle(items));
            }
            None => {}
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        cx.shown.kinds.iter().map(|kind| kind.best).collect()
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        super::list_verbs(cx, || self.all(cx))
    }
}

fn paint(ui: &mut Ui, cx: &mut Cx, tile: Tile, next: Option<f32>) {
    let (rect, kind) = (tile.rect, &cx.shown.kinds[tile.index]);
    let sizes = look(cx);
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
        let y = rect.top() + EYE * rect.height();
        widgets::line(painter, rect.right(), next, y, color);
    }
    let color = if tile.is_selected { BLUE } else { INK };
    let font = if kind.is_species() || kind.name.is_none() {
        serif(sizes.name)
    } else {
        italic(sizes.name + 1.0)
    };
    let (width, line) = (rect.width(), Some(sizes.line));
    let title = widgets::lines(painter, kind.title(), font, color, width, 2, line);
    let at = pos2(rect.left(), rect.bottom() + 5.0);
    let below = at + vec2(0.0, title.size().y + 1.0);
    painter.galley(at, title, color);
    let text = caption(cx, kind);
    let caption = widgets::elided(painter, &text, sans(sizes.count), PENCIL, width);
    painter.galley(below, caption, PENCIL);
}

fn caption(cx: &Cx, kind: &Kind) -> String {
    let photos = beaker::count(kind.photos, "photo");
    if kind.photos != kind.all_photos {
        return format!("{} of {}", kind.photos, kind.all_photos);
    }
    match kind.first {
        // In a collection of one year it says nothing.
        Some(first) if cx.frame.is_desk() && cx.shown.facets.when.len() > 1 && kind.photos > 1 => {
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
    // In the next rows, the line says that they go on with the same family.
    if !is_first {
        return;
    }
    let count = if group.len > 1 {
        group.len.to_string()
    } else {
        String::new()
    };
    let count = painter.layout_no_wrap(count, sans(13.5), PENCIL);
    let font = bold(if cx.frame.is_desk() { 13.5 } else { 14.0 });
    // A family with one species has little room, so then the short name has to do.
    let gap = rect.width() * (group.start + group.len - tile.index) as f32;
    let room = gap.min(ui.clip_rect().right() - rect.left()) - count.size().x - 8.0;
    let full = painter.layout_no_wrap(group.title.clone(), font.clone(), INK);
    let title = if full.size().x <= room {
        full
    } else {
        widgets::elided(painter, &group.short, font, INK, room)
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
