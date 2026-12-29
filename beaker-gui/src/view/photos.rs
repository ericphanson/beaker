//! Photos: all of them, or those of one species, after its best photo and what is known about it.

use beaker::detector::Bird;
use beaker::geometry::PixelRect;
use beaker::sharpness::Verdict;
use beaker::species::Rank;
use egui::{pos2, vec2, Id, Rect, RichText, Sense, Ui, UiBuilder, WidgetInfo};

use super::{Action, Aside, Cx, Title, Verb, View};
use crate::collection::{
    around, around_at_least, family_title, grid_shape, title_of, Collection, Item, Kind,
    PhotoOrder, Shown, Within,
};
use crate::frame::Frame;
use crate::nav::{Over, Place, Step};
use crate::parts::{self, Parts};
use crate::picture::Magnifier;
use crate::style::{bold, ink, italic, medium, pencil, sans, BODY, NAME, SMALL};
use crate::widgets::{self, has_keys, justified, sections, Did, Fate, Grid, Slider, Tile, Tiles};

/// The line with the date above the pictures, and the caption below them.
const ABOVE: f32 = 36.0;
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

/// The names of 0, 1 and 2 on the way from the whole photo to the head.
const WAY: [&str; 3] = ["Photo", "Bird", "Head"];

fn held(ctx: &egui::Context) -> Option<f32> {
    ctx.data(|data| data.get_temp(Id::unique("near")))
}

/// How close the tiles are. On the page of a species, one wants to see the bird.
fn chosen(cx: &Cx) -> f32 {
    let is_kind = matches!(cx.query.within, Within::Kind(_));
    cx.settings.near.unwrap_or(if is_kind { 1.0 } else { 0.0 })
}

/// How close the tiles are, for all at once: a slider from the whole photo to the bird and its head.
pub fn near(ui: &mut Ui, cx: &mut Cx, width: f32) {
    let own = held(ui.ctx()).unwrap_or(chosen(cx));
    let name = WAY[own.round() as usize % 3];
    let id = Id::unique("near");
    ui.scope(|ui| {
        ui.set_max_width(width);
        let new = Slider {
            name: "From the whole photo to the head",
            value: own / 2.0,
            text: name,
            is_own: false,
            step: 0.25,
            ends: ["Photo", "Head"],
        };
        let new = new.show(ui);
        let Some((share, is_held)) = new else {
            return;
        };
        let near = 2.0 * share;
        // The three names are easy to hit.
        let near = if (near - near.round()).abs() < 0.12 {
            near.round()
        } else {
            near
        };
        if is_held {
            ui.data_mut(|data| data.insert_temp(id, near));
            return;
        }
        ui.data_mut(|data| data.remove::<f32>(id));
        let mut settings = cx.settings.clone();
        // Not every step in between is made and kept.
        settings.near = Some((8.0 * near).round() / 8.0);
        cx.act(Action::Set(Box::new(settings)));
    });
}

/// The part of a photo on a tile of this shape.
fn part_of(
    size: Option<[u32; 2]>,
    bird: Option<&Bird>,
    shape: f32,
    near: f32,
) -> Option<PixelRect> {
    let whole = grid_shape(size).1;
    let (Some(size), Some(bird), true) = (size, bird, near > 0.0) else {
        return whole;
    };
    let whole = whole.unwrap_or(PixelRect {
        x: 0,
        y: 0,
        width: size[0],
        height: size[1],
    });
    let close = around(size, bird, false, shape, 0.8);
    let (from, to, share) = match near {
        ..1.0 => (whole, close, near),
        _ => (close, around(size, bird, true, shape, 0.5), near - 1.0),
    };
    let mix = |from: u32, to: u32| (from as f32 + (to as f32 - from as f32) * share).round() as u32;
    Some(PixelRect {
        x: mix(from.x, to.x),
        y: mix(from.y, to.y),
        width: mix(from.width, to.width).max(1),
        height: mix(from.height, to.height).max(1),
    })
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
        // On a phone the photos speak for themselves, but on the page of a species there is the verdict.
        let has_caption = cx.frame.is_desk() || is_kind;
        let below = if has_caption { CAPTION } else { 0.0 };
        let gap = if cx.frame.is_desk() { 8.0 } else { 6.0 };
        let scale = cx.settings.size.scale();
        let row = |photos: &[usize], width: f32, above: f32, below: f32| {
            let shape = |&photo: &usize| grid_shape(collection.photos[photo].size()).0;
            let target = match cx.frame {
                Frame::Desk => 190.0 * scale,
                _ => 125.0 * scale,
            };
            justified(photos.iter().map(shape), width, target, gap, above, below)
        };
        // Large groups begin a new row. For small ones that would leave most of the screen empty.
        let groups = &shown.photo_groups;
        let has_groups = !is_kind && groups.len() > 1;
        // The only photo of a species is above the tiles already.
        let is_alone = kind_of(cx).is_some() && shown.photos.len() == 1 && !cx.is_selecting;
        let (grid, layout, index) = super::tiles_of(area, cx, has_groups, |width| {
            if is_alone {
                row(&[], width, 0.0, 0.0)
            } else if shown.photos.len() >= if cx.frame.is_desk() { 8 } else { 2 } * groups.len() {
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
            parts.extend(is_best.then(|| "your best photo".to_string()));
            parts.extend(collection.decision(photo).map(|keep| {
                let verdict = if keep { "kept" } else { "rejected" };
                verdict.to_string()
            }));
            parts.retain(|part| !part.is_empty());
            parts.join(", ")
        };
        let mut magnified = None;
        let did = ui.scope_builder(UiBuilder::new().max_rect(grid), |ui| {
            let id = Id::unique("photos");
            let tiles = Tiles {
                key: &|k| shown.photos[k],
                is_selected: &is_selected,
                name: &name,
            };
            let paint = |ui: &mut Ui, cx: &mut Cx, tile: Tile| {
                magnified = paint(ui, cx, tile, has_caption).or(magnified);
            };
            let head = |ui: &mut Ui, cx: &mut Cx| head(ui, cx, area);
            self.grid.show(ui, cx, &layout, id, &tiles, head, paint)
        });
        if let Some(index) = index {
            self.grid.index(ui, index, groups, &layout);
        }
        if let Some((photo, at, pointer)) = magnified {
            Magnifier::show(ui, cx, photo, at, pointer);
        }
        super::mark_with_keys(ui, cx, false);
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

/// Paints a tile. Returns what the magnifier shows if it is over it: the photo, the pixel, and the pointer.
fn paint(
    ui: &mut Ui,
    cx: &mut Cx,
    tile: Tile,
    has_caption: bool,
) -> Option<(usize, egui::Pos2, egui::Pos2)> {
    let (rect, photo) = (tile.rect, cx.shown.photos[tile.index]);
    let is_kind = matches!(cx.query.within, Within::Kind(_));
    let one = &cx.collection.photos[photo];
    let own = items(cx, photo).iter().find_map(|item| item.bird);
    let own = one.best_bird().filter(|_| !is_kind).or(own);
    let (size, bird) = (one.size(), own.map(|bird| &one.birds()[bird]));
    let shape = rect.aspect_ratio();
    let near = chosen(cx);
    match held(ui.ctx()) {
        Some(held) => cx.paint_roughly(ui, rect, photo, part_of(size, bird, shape, held)),
        None => cx.paint(ui, rect, photo, part_of(size, bird, shape, near)),
    }
    let near = held(ui.ctx()).unwrap_or(near);
    let painter = ui.painter();
    // Where all of the photo would be.
    let place = size.map(|[width, height]| {
        let part = part_of(size, bird, shape, near).unwrap_or(PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        });
        let scale = rect.width() / part.width as f32;
        let min = rect.min - vec2(part.x as f32, part.y as f32) * scale;
        (
            Rect::from_min_size(min, vec2(width as f32, height as f32) * scale),
            scale,
        )
    });
    let what = super::marks(cx, false);
    if let Some((place, scale)) = place.filter(|_| what != Parts::default()) {
        let painter = painter.with_clip_rect(rect.intersect(ui.clip_rect()));
        let what = Parts {
            head: what.head && near >= 0.5,
            ..what
        };
        for bird in one.birds() {
            parts::draw(&painter, place, scale, bird, what);
        }
    }
    // What beaker proposes is a matter of the page Series.
    if let Some(fate) = Fate::of(cx.collection.decision(photo), false) {
        fate.draw(painter, rect);
    }
    let mut groups = cx.shown.photo_groups.iter();
    if let Some(group) = groups.find(|group| group.start == tile.index) {
        let width = rect.width().max(150.0);
        let title = widgets::elided(painter, &group.title, medium(BODY), pencil(), width);
        let at = pos2(rect.left(), rect.top() - 5.0 - title.size().y);
        let place = Rect::from_min_size(at, title.size());
        painter.galley(at, title, pencil());
        let id = ui.scope_id().with(("group", tile.index));
        widgets::painted_title(ui, place, id, &group.title);
    }
    if has_caption {
        let (words, is_best) = caption(cx.collection, cx.shown, photo, is_kind);
        let (words, font) = match is_best {
            true => ("Best".into(), bold(SMALL)),
            false => (words, sans(SMALL)),
        };
        let words = widgets::elided(painter, &words, font, ink(), rect.width());
        painter.galley(pos2(rect.left(), rect.bottom() + 2.0), words, ink());
    }
    let is_magnified = ui.input(|input| input.key_down(egui::Key::Z) && input.modifiers.is_none());
    let pointer = ui.input(|input| input.pointer.hover_pos());
    let pointer = pointer.filter(|at| is_magnified && rect.contains(*at) && has_keys(ui.ctx()));
    let ((place, scale), at) = place.zip(pointer)?;
    Some((photo, ((at - place.min) / scale).to_pos2(), at))
}

/// The species, and what is wrong with the photo, and whether it is the best photo of the species on whose page one is.
/// That a photo is sharp is not worth a word.
fn caption(collection: &Collection, shown: &Shown, photo: usize, is_kind: bool) -> (String, bool) {
    let one = &collection.photos[photo];
    let bird = one.best_bird();
    let is_named = |bird: usize| {
        let has_name = collection.name(Item::bird(photo, bird)).1.is_some();
        has_name || one.birds()[bird].species.is_some()
    };
    let named = bird.filter(|bird| is_named(*bird));
    let name = named.map(|bird| collection.title_of(Item::bird(photo, bird)));
    // On the page of a species, its name would be the same everywhere.
    let mut words = Vec::from_iter(name.filter(|_| !is_kind));
    let judged = bird.and_then(|bird| one.birds()[bird].sharpness);
    let is_blurred = judged.is_some_and(|judged| judged.verdict == Verdict::Blurred);
    if one.problem.is_some() {
        words.push("failed".into());
    } else if is_blurred {
        words.push("blurred".into());
    } else if one.is_analyzed() && bird.is_none() {
        words.push("no bird".into());
    }
    let kind = shown.kinds.first().filter(|_| is_kind);
    let is_best = kind.is_some_and(|kind| kind.best.photo == photo && kind.photos > 1);
    (super::photo::capital(&words.join(", ")), is_best)
}

/// `an American Robin`, `a Eurasian Magpie`
fn with_article(name: &str) -> String {
    let has_vowel = name.starts_with(['A', 'E', 'I', 'O', 'U']) && !name.starts_with("Eu");
    format!("{} {name}", if has_vowel { "an" } else { "a" })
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
            format!("Taken on {}.", date(first))
        } else {
            format!("Taken between {} and {}.", date(first), date(last))
        };
    }
    if kind.is_species() {
        ui.label(RichText::new(key).color(pencil()).font(italic(NAME)));
        ui.add_space(4.0);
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
    if !kind.is_species() {
        // Which species it may be, as on the page of the photo that is shown here.
        let best = kind.best.bird;
        let bird = best.map(|bird| &cx.collection.photos[kind.best.photo].birds()[bird]);
        if let Some(guess) = bird.and_then(|bird| super::photo::guesses(bird).next()) {
            let of = if kind.items.len() > 1 {
                " for this photo"
            } else {
                ""
            };
            let title = title_of(Rank::Species, Some(guess), true);
            let share = super::photo::percent(guess.probability);
            text += &format!(" Best guess{of}: {title}, {share}.");
        }
    }
    ui.add(egui::Label::new(color(text.trim()).font(sans(BODY))).wrap());

    let Some(family) = kind.family() else {
        return;
    };
    if widgets::link(ui, &family_title(family)).clicked() {
        let step = Step::Family(family.scientific.into());
        cx.act(Action::Visit(Place::Species, step));
    }
    // Birds that may be of this species, too.
    if !kind.is_species() {
        return;
    }
    let candidates = cx.collection.candidates(key);
    let is_alone = candidates.len() == 1;
    for (other, photos) in candidates {
        let species = with_article(kind.title());
        let text = match photos {
            _ if !is_alone => {
                let title = cx.collection.title(&other).unwrap_or_default();
                let photos = beaker::count(photos, "photo");
                format!("{title}: {photos} may show {species}")
            }
            1 => format!("1 more photo may show {species}"),
            _ => format!("{photos} more photos may show {species}"),
        };
        if widgets::link(ui, &text).clicked() {
            cx.act(Action::Enter(Step::Kind(other)));
        }
    }
}
