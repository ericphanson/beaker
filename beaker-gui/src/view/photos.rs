//! Photos in rows, with their own shapes: all of them, or those of one species, with what is known about it.

use egui::text::LayoutJob;
use egui::{pos2, vec2, Id, Rect, TextFormat, Ui, UiBuilder};

use super::{facets, life, Action, Cx, View};
use crate::collection::{family_title, grid_shape, Collection, Item, PhotoOrder, Shown, Within};
use crate::nav::Step;
use crate::style::{bold, italic, sans, BLUE, INDEX, INK, MARGIN};
use crate::widgets::{self, justified, Did, Grid, Tile, Tiles};

const GAP: f32 = 8.0;
/// The line with the year above the pictures, and the caption below them.
const ABOVE: f32 = 28.0;
const BELOW: f32 = 22.0;

#[derive(Default)]
pub struct Photos {
    grid: Grid,
    shown: Option<(Within, PhotoOrder)>,
}

impl View for Photos {
    fn sentence(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if super::is_searching(cx) {
            widgets::said(ui, "Looking for photos");
            return;
        }
        super::path(ui, cx);
        if let Within::Kind(_) = cx.query.within {
            life::neighbors(ui, cx);
        } else {
            let mut text = beaker::count(cx.shown.photos.len(), "photo");
            if !cx.query.filter.is_empty() {
                text += &format!(
                    " of {}:",
                    beaker::watch::grouped(cx.collection.photos.len() as u64)
                );
            }
            widgets::said(ui, &text);
        }
        if !matches!(cx.query.within, Within::Kind(_)) || !cx.query.filter.is_empty() {
            super::filters(ui, cx);
        }
    }

    fn sorting(&mut self, ui: &mut Ui, cx: &mut Cx) {
        super::size_slider(ui, cx);
        let order = super::sort_menu(ui, &PhotoOrder::ALL, cx.query.photos, PhotoOrder::title);
        order
            .into_iter()
            .for_each(|order| cx.act(Action::SortPhotos(order)));
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let mut area = ui.available_rect_before_wrap();
        let kind = match &cx.query.within {
            Within::Kind(key) => Some(key.clone()),
            _ => None,
        };
        match &kind {
            Some(_) if widgets::is_narrow(ui) => {}
            Some(key) => facets::column(ui, &mut area, |ui| {
                about(ui, cx, key);
                facets::parts(ui, cx);
            }),
            None if cx.has_column => {
                facets::column(ui, &mut area, |ui| facets::filters(ui, cx));
            }
            None => {}
        }
        if area.width() < 1.0 {
            return;
        }
        if cx.shown.photos.is_empty() {
            ui.scope_builder(UiBuilder::new().max_rect(area), |ui| super::nothing(ui, cx));
            return;
        }
        let level = (cx.query.within.clone(), cx.query.photos);
        if self.shown.as_ref() != Some(&level) {
            if self.shown.is_some() {
                self.grid = Grid::default();
                self.grid.scroll_to(0.0);
            }
            self.shown = Some(level);
        }
        let photos = &cx.shown.photos;
        let has_index = kind.is_none() && area.width() > 480.0 && cx.shown.photo_groups.len() > 1;
        let right = if has_index { INDEX + 16.0 } else { MARGIN };
        let grid = Rect::from_min_max(area.min + vec2(MARGIN, 0.0), area.max - vec2(right, 0.0));
        let shape = |&photo: &usize| grid_shape(cx.collection.photos[photo].size()).0;
        let target = 200.0 * super::scale(ui, cx);
        let layout = justified(
            photos.iter().map(shape),
            grid.width(),
            target,
            GAP,
            ABOVE,
            BELOW,
        );
        if has_index {
            let index = Rect::from_min_max(
                pos2(area.right() - INDEX, area.top()),
                area.max - vec2(0.0, 8.0),
            );
            self.grid.index(ui, index, &cx.shown.photo_groups, &layout);
        }
        let (collection, shown) = (cx.collection, cx.shown);
        let is_selected = |k: usize| collection.is_selected(shown.photos[k]);
        let is_kind = kind.is_some();
        let name = |k: usize| {
            let photo = shown.photos[k];
            let (words, is_best) = caption(collection, shown, photo, is_kind);
            let mut parts = vec![collection.photos[photo].file_name(), words];
            parts.extend(is_best.then(|| BEST.to_string()));
            parts.extend(collection.decision(photo).map(|keep| {
                let verdict = if keep { "kept" } else { "rejected" };
                verdict.to_string()
            }));
            parts.retain(|part| !part.is_empty());
            parts.join(", ")
        };
        let did = ui.scope_builder(UiBuilder::new().max_rect(grid), |ui| {
            ui.set_clip_rect(ui.clip_rect().intersect(grid.expand2(vec2(6.0, 0.0))));
            let id = Id::unique("photos");
            let tiles = Tiles {
                key: &|k| shown.photos[k],
                is_selected: &is_selected,
                name: &name,
            };
            self.grid
                .show(ui, &layout, id, &tiles, |ui, tile| paint(ui, cx, tile))
        });
        let items = |k: usize| items(cx, shown.photos[k]);
        match did.inner {
            Some(Did::Open(k)) => cx.act(Action::Enter(Step::Photo(items(k)[0]))),
            Some(Did::Toggle(k)) => cx.act(Action::Toggle(items(k))),
            Some(Did::Select(tiles)) => {
                cx.act(Action::Select(tiles.into_iter().flat_map(items).collect()));
            }
            None => {}
        }
        // Keys rate the photo with the cursor, or all that are selected if it is among them.
        if let Some(&photo) = self.grid.cursor.and_then(|cursor| shown.photos.get(cursor)) {
            let selected = || crate::collection::photos_of(collection.selection.iter().copied());
            let photos = if collection.is_selected(photo) {
                selected()
            } else {
                vec![photo]
            };
            super::rate_with_keys(ui, cx, &photos);
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        cx.shown
            .photos
            .iter()
            .flat_map(|&photo| items(cx, photo))
            .collect()
    }

    fn bottom(&mut self, ui: &mut Ui, cx: &mut Cx) {
        super::scope(ui, cx, "photo");
        ui.add_space(14.0);
        super::export(ui, cx, |cx| self.all(cx));
        let decisions = cx
            .shown
            .photos
            .iter()
            .filter_map(|&photo| cx.collection.decision(photo));
        let (kept, rejected): (Vec<bool>, Vec<bool>) = decisions.partition(|&keep| keep);
        if kept.len() + rejected.len() > 0 && ui.available_width() > 250.0 {
            let text = format!("You kept {} and rejected {}.", kept.len(), rejected.len());
            super::hint(ui, |ui| drop(widgets::note(ui, &text)));
        }
    }
}

/// The birds of a photo that this page is about. On the page of a species these are not the others in the photo.
fn items(cx: &Cx, photo: usize) -> Vec<Item> {
    let mut items = cx.collection.items(photo);
    if let Within::Kind(key) = &cx.query.within {
        let is_own = |item: &Item| {
            let (_, name) = cx.collection.name(*item);
            name.map_or("", |name| &name.scientific) == key
        };
        items.retain(is_own);
    }
    items
}

fn paint(ui: &mut Ui, cx: &mut Cx, tile: Tile) {
    let (rect, photo) = (tile.rect, cx.shown.photos[tile.index]);
    let one = &cx.collection.photos[photo];
    cx.paint(ui, rect, photo, grid_shape(one.size()).1);
    let painter = ui.painter();
    match cx.collection.decision(photo) {
        Some(true) => widgets::kept_frame(painter, rect),
        Some(false) => widgets::rejected_cross(painter, rect),
        None => {}
    }
    let mut groups = cx.shown.photo_groups.iter();
    if let Some(group) = groups.find(|group| group.start == tile.index) {
        let title = widgets::elided(
            painter,
            &group.title,
            bold(13.5),
            INK,
            rect.width().max(120.0),
        );
        let at = pos2(rect.left(), rect.top() - 6.0 - title.size().y);
        let place = Rect::from_min_size(at, title.size());
        painter.galley(at, title, INK);
        let id = ui.scope_id().with(("group", tile.index));
        widgets::painted_title(ui, place, id, &group.title);
    }
    let is_kind = matches!(cx.query.within, Within::Kind(_));
    let (words, is_best) = caption(cx.collection, cx.shown, photo, is_kind);
    let mut job = LayoutJob::simple_singleline(words, sans(13.5), INK);
    if is_best {
        job.append(", ", 0.0, TextFormat::simple(sans(13.5), INK));
        job.append(BEST, 0.0, TextFormat::simple(bold(13.5), BLUE));
    }
    job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width());
    painter.galley(
        pos2(rect.left(), rect.bottom() + 2.0),
        painter.layout_job(job),
        INK,
    );
}

const BEST: &str = "your best photo";

/// The species and how sharp the bird is, and whether it is the best photo of the species on whose page one is.
fn caption(collection: &Collection, shown: &Shown, photo: usize, is_kind: bool) -> (String, bool) {
    let one = &collection.photos[photo];
    // On the page of a species, its name would be the same everywhere.
    let name = one
        .best_bird()
        .map(|bird| collection.name(Item::bird(photo, bird)));
    let name = name.and_then(|(_, name)| Some(name?.english.as_ref()?.to_string()));
    let verdict = match one.problem {
        Some(_) => "failed".into(),
        None => one.verdict(),
    };
    let mut words = Vec::from_iter(name.filter(|_| !is_kind));
    words.extend(Some(verdict).filter(|verdict| !verdict.is_empty()));
    let kind = shown.kinds.first().filter(|_| is_kind);
    let is_best = kind.is_some_and(|kind| kind.best.photo == photo && kind.photos > 1);
    (words.join(", "), is_best)
}

/// What is known about the species on whose page one is.
fn about(ui: &mut Ui, cx: &mut Cx, key: &str) {
    let color = |text: &str| egui::RichText::new(text).color(INK);
    let Some(kind) = cx.shown.kinds.iter().find(|kind| kind.key() == key) else {
        if !key.is_empty() {
            ui.label(color(key).font(italic(23.0)));
        }
        return;
    };
    let mut text = beaker::count(kind.all_photos, "photo") + ".";
    let date = |date: chrono::NaiveDateTime| date.format("%B %-d, %Y").to_string();
    if let Some((first, last)) = kind.first.zip(kind.last) {
        text += &if first.date() == last.date() {
            format!(" Seen on {}.", date(first))
        } else {
            format!(" First seen on {}, last on {}.", date(first), date(last))
        };
    }
    if kind.is_species() {
        ui.label(color(key).font(italic(23.0)));
        if let Some(number) = cx.collection.number_on_list(key) {
            text += &format!(" Number {number} on your list.");
        }
    } else if let Some(family) = kind.family() {
        text += &if family.scientific == key {
            format!(
                " Beaker is only sure of the family: {}.",
                family_title(family)
            )
        } else {
            format!(
                " Beaker is only sure of the genus. Its family: {}.",
                family_title(family)
            )
        };
    } else {
        text += if kind.is_identified {
            " Beaker is not sure what these birds are."
        } else {
            " Beaker has not identified these birds."
        };
    }
    ui.add_space(-2.0);
    ui.label(color(&text));

    // Birds that may be of this species, too.
    let Some(family) = kind.family().filter(|_| kind.is_species()) else {
        return;
    };
    let genus = key.split(' ').next().unwrap_or_default().to_string();
    for other in [genus, family.scientific.to_string()] {
        let photos = cx.collection.photos_named(&other);
        if photos > 0 {
            let text = format!("{} named only {other}", beaker::count(photos, "photo"));
            if widgets::link(ui, &text).clicked() {
                cx.act(Action::Enter(Step::Kind(other)));
            }
        }
    }
}
