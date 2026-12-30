//! All species: the best photo of each species with all eyes on one line, in the order of field guides.

use egui::{pos2, vec2, CursorIcon, Id, Rect, Ui};

use super::welcome::{self, Welcome};
use super::{Action, Aside, Cx, Title, Verb, View};
use crate::collection::{
    family_title, portrait, short, Group, Item, Kind, KindOrder, Within, TILE,
};
use crate::frame::Frame;
use crate::nav::{Over, Step};
use crate::settings::Size;
use crate::style::{blue, bold, ink, italic, pencil, sans, serif, BODY, NAME, SMALL};
use crate::widgets::{self, columns, sections, Did, Grid, Tile, Tiles};

/// The space between tiles, and the height of the name and the line below it.
const GAP: [f32; 2] = [14.0, 18.0];
const NAME_LINE: f32 = 21.0;
const NAMES: f32 = 6.0 + 2.0 * NAME_LINE + 20.0 + GAP[1];
/// The height of the heading of a family.
const HEADING: f32 = 44.0;

#[derive(Default)]
pub struct Species {
    grid: Grid,
    welcome: Welcome,
    /// The level and sorting for which the grid is scrolled.
    shown: Option<(Within, KindOrder)>,
}

impl Species {
    pub fn scroll_to_top(&mut self) {
        self.grid.scroll_to(0.0);
    }
}

impl View for Species {
    fn title(&self, cx: &Cx) -> Title {
        let (species, photos) = (cx.shown.species, cx.shown.photos.len());
        // One species is one species, and two are two species.
        let mut text = format!("{} species", beaker::watch::grouped(species as u64));
        let mut note = String::new();
        if species == 0 && cx.shown.kinds.is_empty() && cx.query.within == Within::Everything {
            text = beaker::count(photos, "photo");
        } else if species == 0 && !cx.shown.kinds.is_empty() {
            text = beaker::count(cx.shown.birds, "bird");
            let is_tried = cx.shown.kinds.iter().any(|kind| kind.is_identified);
            note = if is_tried {
                "species unsure"
            } else {
                "not named yet"
            }
            .into();
        } else if let Within::Family(key) = &cx.query.within {
            note = text;
            text = super::title_of_family(cx, key);
        } else if cx.has_examples {
            note = format!("in {}", beaker::count(photos, "example photo"));
        } else {
            note = format!("in {}", beaker::count(photos, "photo"));
        }
        if super::is_searching(cx) {
            (text, note) = ("Looking for photos".into(), String::new());
        }
        Title {
            text,
            note,
            aside: Aside::Menu("View", Over::View),
        }
    }

    fn above(&self, cx: &Cx, area: Rect) -> f32 {
        if welcomes(cx) {
            welcome::height(cx.frame, area)
        } else {
            0.0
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
        let (species, groups) = (cx.shown.species, &cx.shown.kind_groups);
        let (families, unsure) =
            groups.split_at(groups.partition_point(|group| group.start < species));
        // Families with many species have headings and begin a new row. Otherwise most rows would be half empty, so each
        // tile says its family.
        let has_families = |columns: usize| {
            let is_family = cx.query.kinds == KindOrder::Family && families.len() > 1;
            is_family && 2 * species >= 3 * columns * families.len()
        };
        // Birds whose species is not certain are always set apart, because their tiles are not species.
        let all_species = families.first().map(|first| Group {
            title: String::new(),
            len: species,
            ..first.clone()
        });
        let mut apart = Vec::from_iter(all_species.into_iter().chain(unsure.iter().cloned()));
        if let [only] = &mut apart[..] {
            // The first line says what they are.
            only.title.clear();
        }
        let wide = |width: f32, count: usize| {
            // A tile is this wide, or a little wider.
            let least = match cx.frame {
                Frame::Hand => {
                    let columns = 1.0 + cx.settings.size as usize as f32;
                    (width + GAP[0]) / columns - GAP[0] - 0.1
                }
                _ => 150.0 * cx.settings.size.scale(),
            };
            columns(count, width, least, GAP[0], 1.0 / TILE, 0.0, NAMES)
        };
        let headed = |width: f32| {
            let one_row = wide(width, 100);
            let columns = one_row.cells.iter().take_while(|cell| cell.row == 0);
            match has_families(columns.count()) {
                true => groups,
                false => &apart,
            }
        };
        let (grid, layout, index) = super::tiles_of(area, cx, groups.len() > 1, |width| {
            sections(headed(width), HEADING, |range| wide(width, range.len()))
        });
        let headed = headed(grid.width());
        let has_families = std::ptr::eq(headed, groups);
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
            let family = kind.family().filter(|_| kind.is_species());
            let family = family.map(|family| short(&family_title(family)));
            let photos = beaker::count(kind.photos, "photo");
            let words = [Some(kind.title().to_string()), family, Some(photos)];
            Vec::from_iter(words.into_iter().flatten()).join(", ")
        };
        let builder = egui::UiBuilder::new().max_rect(grid);
        let did = ui.scope_builder(builder, |ui| {
            let id = Id::unique("species");
            let tiles = Tiles {
                key: &|k| shown.kinds[k].id,
                is_selected: &is_selected,
                name: &name,
            };
            let paint = |ui: &mut Ui, cx: &mut Cx, tile: Tile| {
                let group = headed.iter().find(|group| group.start == tile.index);
                if let Some(group) = group.filter(|group| !group.title.is_empty()) {
                    heading(ui, cx, tile, grid, group);
                }
                paint(ui, cx, tile, !has_families);
            };
            let (welcome, above) = (&mut self.welcome, cx.above);
            let mut wants_names = false;
            let head = |ui: &mut Ui, cx: &mut Cx| {
                if above > 0.0 {
                    let min = ui.cursor().min;
                    let place =
                        Rect::from_min_size(pos2(area.left(), min.y), vec2(area.width(), above));
                    wants_names |= welcome.show(ui, cx, place);
                    ui.add_space(above);
                }
                super::heading(ui, cx);
            };
            let did = self.grid.show(ui, cx, &layout, id, &tiles, head, paint);
            if wants_names {
                self.grid.scroll_to(above);
                ui.ctx().request_repaint();
            }
            did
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
                let kind = &shown.kinds[k];
                cx.act(Action::Enter(match kind.is_species() {
                    true => Step::Kind(kind.key().into()),
                    false => Step::Photo(kind.best),
                }));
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

/// Whether the examples welcome somebody.
fn welcomes(cx: &Cx) -> bool {
    let is_first = cx.nav.steps().is_empty() && !cx.is_selecting;
    cx.has_examples && is_first && cx.query.filter.is_empty()
}

fn paint(ui: &mut Ui, cx: &mut Cx, tile: Tile, has_family: bool) {
    let (rect, kind) = (tile.rect, &cx.shown.kinds[tile.index]);
    let Item { photo, bird } = kind.best;
    let one = &cx.collection.photos[photo];
    let part = one
        .size()
        .zip(bird)
        .map(|(size, bird)| portrait(size, &one.birds()[bird]));
    cx.paint(ui, rect, photo, part);
    let painter = ui.painter();
    let color = if tile.is_selected { blue() } else { ink() };
    let is_small = cx.settings.size == Size::Small && !cx.frame.is_desk();
    let size = if is_small { SMALL } else { NAME };
    let font = if kind.is_species() || kind.name.is_none() {
        serif(size)
    } else {
        italic(size)
    };
    let (width, line) = (rect.width(), Some(if is_small { 17.0 } else { NAME_LINE }));
    // A long name takes the place of the family.
    let title = widgets::lines(painter, kind.title(), font, color, width, 3, line);
    let has_room = title.rows.len() < 3;
    let at = pos2(rect.left(), rect.bottom() + 6.0);
    let below = at + vec2(0.0, title.size().y);
    painter.galley(at, title, color);
    let text = caption(cx, kind, has_family);
    let caption = widgets::elided(painter, &text, sans(SMALL), pencil(), width);
    if has_room {
        painter.galley(below, caption, pencil());
    }
}

/// The family, and how many photos there are if it is more than one.
fn caption(cx: &Cx, kind: &Kind, has_family: bool) -> String {
    let family = kind.family().filter(|_| has_family && kind.is_species());
    let family = family.map(|family| short(&family_title(family)));
    let photos = if kind.photos != kind.all_photos {
        Some(format!("{} of {} photos", kind.photos, kind.all_photos))
    } else {
        (kind.photos > 1).then(|| beaker::count(kind.photos, "photo"))
    };
    // In a narrow tile, the number would be cut off.
    let family = family.filter(|_| photos.is_none() || cx.settings.size != Size::Small);
    Vec::from_iter([family, photos].into_iter().flatten()).join(", ")
}

/// The title of a group across the list, above its first tile.
fn heading(ui: &Ui, cx: &mut Cx, tile: Tile, grid: Rect, group: &Group) {
    let painter = ui.painter();
    let count = painter.layout_no_wrap(group.len.to_string(), sans(BODY), pencil());
    let width = grid.width() - count.size().x - 10.0;
    let title = widgets::elided(painter, &group.title, bold(BODY), ink(), width);
    let at = pos2(grid.left(), tile.rect.top() - 10.0 - title.size().y);
    let place = Rect::from_min_size(at, title.size());
    painter.galley(at, title, ink());
    painter.galley(pos2(place.right() + 8.0, at.y), count, pencil());
    let id = ui.scope_id().with(("family", tile.index));
    let response = widgets::painted_title(ui, place, id, &group.title);
    // A click shows only this family.
    let kind = &cx.shown.kinds[tile.index];
    let family = kind.family().filter(|_| kind.is_species());
    if let Some(family) = family.filter(|_| cx.nav.steps().is_empty()) {
        if response.on_hover_cursor(CursorIcon::PointingHand).clicked() {
            cx.act(Action::Enter(Step::Family(family.scientific.into())));
        }
    }
}
