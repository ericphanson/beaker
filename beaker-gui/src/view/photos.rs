//! Photos: all of them, or those of one species, after its best photo and what is known about it.

use egui::text::LayoutJob;
use egui::{pos2, vec2, Id, Rect, RichText, Sense, TextFormat, Ui, UiBuilder, WidgetInfo};

use super::{Action, Aside, Cx, Title, Verb, View};
use crate::collection::{
    around, around_at_least, family_title, grid_shape, middle_square, Collection, Item, Kind,
    PhotoOrder, Shown, Within,
};
use crate::frame::Frame;
use crate::nav::{Over, Place, Step};
use crate::settings::TileOf;
use crate::style::{bold, ink, italic, pencil, sans, BODY, NAME, SMALL};
use crate::widgets::{self, columns, justified, sections, Did, Grid, Tile, Tiles};

/// The line with the year above the pictures, and the caption below them.
const ABOVE: f32 = 30.0;
const CAPTION: f32 = 22.0;

#[derive(Default)]
pub struct Photos {
    grid: Grid,
    shown: Option<(Within, PhotoOrder)>,
}

impl Photos {
    pub fn scroll_to_top(&mut self) {
        self.grid.scroll_to(0.0);
    }
}

/// What tiles show. Whole photos need more room than a phone has.
pub fn tile_of(cx: &Cx) -> TileOf {
    let usual = if cx.frame.is_desk() {
        TileOf::Photo
    } else {
        TileOf::Bird
    };
    cx.settings.tiles.unwrap_or(usual)
}

fn kind_of<'a>(cx: &Cx<'a>) -> Option<&'a Kind> {
    let Within::Kind(key) = &cx.query.within else {
        return None;
    };
    cx.shown.kinds.iter().find(|kind| kind.key() == key)
}

impl View for Photos {
    fn title(&self, cx: &Cx) -> Title {
        let photos = beaker::count(cx.shown.photos.len(), "photo");
        if let Within::Kind(key) = &cx.query.within {
            let all = kind_of(cx).map_or(0, |kind| kind.all_photos);
            let photos = if all > cx.shown.photos.len() {
                let all = beaker::count(all, "photo");
                format!("{} of {all}", cx.shown.photos.len())
            } else {
                photos
            };
            return Title {
                text: cx.kind_title(key),
                note: String::new(),
                aside: match all {
                    0 | 1 => Aside::Nothing,
                    _ => Aside::Text(photos),
                },
            };
        }
        Title {
            text: match super::is_searching(cx) {
                true => "Looking for photos".into(),
                false => photos,
            },
            note: String::new(),
            aside: Aside::Menu("View", Over::View),
        }
    }

    fn above(&self, cx: &Cx, area: Rect) -> f32 {
        let has_picture = cx.frame == Frame::Hand && kind_of(cx).is_some();
        if has_picture {
            (0.86 * area.width()).min(0.48 * area.height())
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
        let is_kind = matches!(cx.query.within, Within::Kind(_));
        if cx.shown.photos.is_empty() {
            super::nothing(ui, cx);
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
        let shown = cx.shown;
        let collection = cx.collection;
        // On a phone, a tile of a bird is too small for a caption, but on the page of a species there is the verdict.
        let has_caption = cx.frame.is_desk() || is_kind;
        let below = if has_caption { CAPTION } else { 0.0 };
        let tiles_of = tile_of(cx);
        let gap = if cx.frame.is_desk() { 8.0 } else { 7.0 };
        let scale = cx.settings.size.scale();
        let row = |photos: &[usize], width: f32, above: f32, below: f32| {
            if tiles_of == TileOf::Photo || is_kind {
                let shape = |&photo: &usize| grid_shape(collection.photos[photo].size()).0;
                let target = match cx.frame {
                    Frame::Desk => 180.0 * scale,
                    _ => 118.0 * scale,
                };
                let shapes = photos.iter().map(shape);
                return justified(shapes, width, target, gap, above, below);
            }
            let least = match cx.frame {
                Frame::Hand => {
                    let columns = cx.settings.size.columns() as f32;
                    (width + gap) / columns - gap - 0.1
                }
                _ => 128.0 * scale,
            };
            columns(photos.len(), width, least, gap, 1.0, above, below)
        };
        // Large groups begin a new row. For small ones that would leave most of the screen empty.
        let groups = &shown.photo_groups;
        let has_groups = !is_kind && groups.len() > 1;
        // The only photo of a species is above the tiles already.
        let is_alone = kind_of(cx).is_some() && shown.photos.len() == 1 && !cx.is_selecting;
        let (grid, layout, index) = super::tiles_of(area, cx, has_groups, |width| {
            if is_alone {
                row(&[], width, 0.0, 0.0)
            } else if shown.photos.len() >= 8 * groups.len() {
                sections(groups, ABOVE, |range| {
                    row(&shown.photos[range], width, 0.0, below + gap)
                })
            } else {
                row(&shown.photos, width, ABOVE, below)
            }
        });
        let is_selected = |k: usize| collection.is_selected(shown.photos[k]);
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
            let id = Id::unique("photos");
            let tiles = Tiles {
                key: &|k| shown.photos[k],
                is_selected: &is_selected,
                name: &name,
            };
            let paint = |ui: &mut Ui, cx: &mut Cx, tile: Tile| paint(ui, cx, tile, has_caption);
            let head = |ui: &mut Ui, cx: &mut Cx| head(ui, cx, area);
            self.grid.show(ui, cx, &layout, id, &tiles, head, paint)
        });
        if let Some(index) = index {
            self.grid.index(ui, index, groups, &layout);
        }
        let items = |k: usize| items(cx, shown.photos[k]);
        match did.inner {
            Some(Did::Open(k)) => cx.act(Action::Enter(Step::Photo(items(k)[0]))),
            Some(Did::Toggle(k)) => cx.act(Action::Toggle(items(k))),
            Some(Did::Hold(k)) => {
                let items = items(k);
                cx.act(Action::Selecting(true));
                cx.act(Action::Select(items));
            }
            Some(Did::Select(tiles)) => {
                cx.act(Action::Select(tiles.into_iter().flat_map(items).collect()));
            }
            Some(Did::Unselect(tiles)) => {
                let mut items = Vec::from_iter(tiles.into_iter().flat_map(items));
                items.retain(|item| collection.selection.contains(item));
                cx.act(Action::Toggle(items));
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

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        super::list_verbs(cx, || self.all(cx))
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

fn paint(ui: &mut Ui, cx: &mut Cx, tile: Tile, has_caption: bool) {
    let (rect, photo) = (tile.rect, cx.shown.photos[tile.index]);
    let is_kind = matches!(cx.query.within, Within::Kind(_));
    let one = &cx.collection.photos[photo];
    let own = items(cx, photo)
        .iter()
        .find_map(|item| Some(&one.birds()[item.bird?]));
    let own = one
        .best_bird()
        .map(|k| &one.birds()[k])
        .filter(|_| !is_kind)
        .or(own);
    let part = match (tile_of(cx), one.size().zip(own)) {
        (TileOf::Bird, Some((size, bird))) if !is_kind => Some(around(size, bird, false, 1.0, 0.8)),
        (TileOf::Head, Some((size, bird))) if !is_kind => Some(around(size, bird, true, 1.0, 0.55)),
        (TileOf::Photo, _) | (_, Some(_)) => grid_shape(one.size()).1,
        // A photo without birds fills the square, too.
        (_, None) => one.size().map(middle_square),
    };
    cx.paint(ui, rect, photo, part);
    let painter = ui.painter();
    match cx.collection.decision(photo) {
        Some(true) => widgets::kept_frame(painter, rect),
        Some(false) => widgets::rejected_cross(painter, rect),
        None => {}
    }
    let mut groups = cx.shown.photo_groups.iter();
    if let Some(group) = groups.find(|group| group.start == tile.index) {
        let width = rect.width().max(60.0);
        let title = widgets::elided(painter, &group.title, bold(SMALL), ink(), width);
        let at = pos2(rect.left(), rect.top() - 6.0 - title.size().y);
        let place = Rect::from_min_size(at, title.size());
        painter.galley(at, title, ink());
        let id = ui.scope_id().with(("group", tile.index));
        widgets::painted_title(ui, place, id, &group.title);
    }
    if !has_caption {
        return;
    }
    let (words, is_best) = caption(cx.collection, cx.shown, photo, is_kind);
    let words = match words.as_str() {
        // It is only worth a word if something is wrong.
        "head sharp" | "sharp" if is_kind => String::new(),
        _ => words,
    };
    let mut job = LayoutJob::simple_singleline(words, sans(SMALL), ink());
    if is_best && cx.frame.is_desk() {
        job.append(", ", 0.0, TextFormat::simple(sans(SMALL), ink()));
        job.append(BEST, 0.0, TextFormat::simple(bold(SMALL), ink()));
    }
    job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width());
    let at = pos2(rect.left(), rect.bottom() + 2.0);
    painter.galley(at, painter.layout_job(job), ink());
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

/// What is above the photos. On the page of a species, that is its best photo and what is known about it.
fn head(ui: &mut Ui, cx: &mut Cx, area: Rect) {
    let Some(kind) = kind_of(cx) else {
        super::heading(ui, cx);
        return;
    };
    let best = kind.best;
    let photo = |ui: &mut Ui, cx: &mut Cx, rect: Rect| {
        let one = &cx.collection.photos[best.photo];
        let part = one.size().zip(best.bird).map(|(size, bird)| {
            let bird = &one.birds()[bird];
            // A small bird is shown with what is around it, not enlarged until it is blurred.
            let least = rect.width() * ui.pixels_per_point() / 1.5;
            around_at_least(least, size, bird, false, rect.aspect_ratio(), 0.7)
        });
        let response = ui.interact(rect, ui.scope_id().with("best"), Sense::click());
        cx.paint(ui, rect, best.photo, part);
        widgets::focus_ring(ui, &response, rect.shrink(3.0));
        let name = format!("The best photo of {}", kind.title());
        response.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, &name));
        if response.clicked() {
            cx.act(Action::Enter(Step::Photo(best)));
        }
    };
    if cx.above > 0.0 {
        // On a phone it reaches both edges, and the name stands below it.
        let min = pos2(area.left(), ui.cursor().top());
        photo(
            ui,
            cx,
            Rect::from_min_size(min, vec2(area.width(), cx.above)),
        );
        ui.add_space(cx.above);
        super::heading(ui, cx);
        about(ui, cx, kind);
    } else {
        super::heading(ui, cx);
        let width = ui.available_width();
        // The only photo has all of the page.
        let share = if kind.photos == 1 { 0.78 } else { 0.5 };
        let height = (share * area.height()).min(0.42 * width);
        let size = vec2(1.5 * height, height);
        ui.horizontal_top(|ui| {
            let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
            photo(ui, cx, rect);
            ui.add_space(16.0);
            ui.vertical(|ui| about(ui, cx, kind));
        });
    }
    ui.add_space(16.0);
}

/// What is known about the species on whose page one is.
fn about(ui: &mut Ui, cx: &mut Cx, kind: &Kind) {
    ui.spacing_mut().item_spacing.y = 3.0;
    let color = |text: &str| RichText::new(text).color(ink()).line_height(Some(21.0));
    let key = kind.key();
    let mut text = String::new();
    let date = |date: chrono::NaiveDateTime| date.format("%B %-d, %Y").to_string();
    if let Some((first, last)) = kind.first.zip(kind.last) {
        text += &if first.date() == last.date() {
            format!("Seen on {}.", date(first))
        } else {
            format!("First seen on {}, last on {}.", date(first), date(last))
        };
    }
    if kind.is_species() {
        ui.label(RichText::new(key).color(pencil()).font(italic(NAME)));
        ui.add_space(4.0);
        if let Some(number) = cx.collection.number_on_list(key) {
            text += &format!(" Number {number} on your list.");
        }
    } else if let Some(family) = kind.family() {
        text += if family.scientific == key {
            " Beaker is only sure of the family."
        } else {
            " Beaker is only sure of the genus."
        };
    } else {
        text += if kind.is_identified {
            " Beaker is not sure what these birds are."
        } else {
            " Beaker has not identified these birds."
        };
    }
    ui.add(egui::Label::new(color(text.trim()).font(sans(BODY))).wrap());

    let Some(family) = kind.family() else {
        return;
    };
    if widgets::link(ui, &family_title(family)).clicked() {
        let step = Step::Family(family.scientific.into());
        cx.act(Action::Visit(Place::LifeList, step));
    }
    // Birds that may be of this species, too.
    if !kind.is_species() {
        return;
    }
    let genus = key.split(' ').next().unwrap_or_default().to_string();
    for (other, is_family) in [(genus, false), (family.scientific.to_string(), true)] {
        let photos = cx.collection.photos_named(&other);
        if photos > 0 {
            let photos = beaker::count(photos, "photo");
            let text = if is_family {
                format!("{photos} with only the family known")
            } else {
                format!("{photos} named only {other}")
            };
            if widgets::link(ui, &text).clicked() {
                cx.act(Action::Enter(Step::Kind(other)));
            }
        }
    }
}
