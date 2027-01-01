//! All photos in a grid.

use beaker::detector::Bird;
use beaker::geometry::PixelRect;
use beaker::sharpness::Verdict;
use egui::{pos2, vec2, Id, Rect, Ui, UiBuilder};

use super::{Action, Aside, Cx, Title, Verb, View};
use crate::collection::{around, grid_shape, Collection, Item, PhotoOrder};
use crate::frame::Frame;
use crate::nav::{Over, Step};
use crate::parts::{self, Parts};
use crate::picture::Magnifier;
use crate::style::{ink, medium, pencil, sans, BODY, SMALL};
use crate::widgets::{self, has_keys, justified, sections, Did, Fate, Grid, Slider, Tile, Tiles};

/// The line with the date above the pictures, and the caption below them.
const ABOVE: f32 = 36.0;
const CAPTION: f32 = 22.0;

#[derive(Default)]
pub struct Photos {
    grid: Grid,
    /// The sorting for which the grid is scrolled.
    shown: Option<PhotoOrder>,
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

/// How close the tiles are.
fn chosen(cx: &Cx) -> f32 {
    cx.settings.near.unwrap_or(0.0)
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

impl View for Photos {
    fn title(&self, cx: &Cx) -> Title {
        Title {
            text: match super::is_searching(cx) {
                true => "Looking for photos".into(),
                false => beaker::count(cx.shown.photos.len(), "photo"),
            },
            note: String::new(),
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
        if cx.shown.photos.is_empty() {
            super::nothing(ui, cx);
            return;
        }
        let order = cx.query.photos;
        if self.shown.replace(order).is_some_and(|old| old != order) {
            self.grid = Grid::default();
            self.grid.scroll_to(0.0);
        }
        let shown = cx.shown;
        let collection = cx.collection;
        // On a phone the photos speak for themselves.
        let has_caption = cx.frame.is_desk();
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
        let (grid, layout, index) = super::tiles_of(area, cx, groups.len() > 1, |width| {
            if shown.photos.len() >= if cx.frame.is_desk() { 8 } else { 2 } * groups.len() {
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
            let mut parts = vec![collection.photos[photo].file_name()];
            parts.push(caption(collection, photo));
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
            self.grid
                .show(ui, cx, &layout, id, &tiles, super::heading, paint)
        });
        if let Some(index) = index {
            self.grid.index(ui, index, groups, &layout);
        }
        if let Some((photo, at, pointer)) = magnified {
            Magnifier::show(ui, cx, photo, at, pointer);
        }
        super::mark_with_key(ui, cx, false);
        let items = |k: usize| collection.items(shown.photos[k]);
        match did.inner {
            Some(Did::Open(k)) => {
                let item = collection.focus(shown, cx.query, shown.photos[k]);
                cx.act(Action::Enter(Step::Photo(item)));
            }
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
            .flat_map(|&photo| cx.collection.items(photo))
            .collect()
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        super::list_verbs(cx, || self.all(cx))
    }
}

/// Paints a tile. Returns what the magnifier shows if it is over it: the photo, the pixel, and the pointer.
fn paint(
    ui: &mut Ui,
    cx: &mut Cx,
    tile: Tile,
    has_caption: bool,
) -> Option<(usize, egui::Pos2, egui::Pos2)> {
    let (rect, photo) = (tile.rect, cx.shown.photos[tile.index]);
    let one = &cx.collection.photos[photo];
    let (size, bird) = (one.size(), one.best_bird().map(|bird| &one.birds()[bird]));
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
    if let Some((place, scale)) = place.filter(|_| super::is_marked(cx, false)) {
        let painter = painter.with_clip_rect(rect.intersect(ui.clip_rect()));
        let what = Parts::without_outlines(cx.settings.layers);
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
        let words = caption(cx.collection, photo);
        let words = widgets::elided(painter, &words, sans(SMALL), ink(), rect.width());
        painter.galley(pos2(rect.left(), rect.bottom() + 2.0), words, ink());
    }
    let is_magnified = ui.input(|input| input.key_down(egui::Key::Z) && input.modifiers.is_none());
    let pointer = ui.input(|input| input.pointer.hover_pos());
    let pointer = pointer.filter(|at| is_magnified && rect.contains(*at) && has_keys(ui.ctx()));
    let ((place, scale), at) = place.zip(pointer)?;
    Some((photo, ((at - place.min) / scale).to_pos2(), at))
}

/// The species, and what is wrong with the photo. That a photo is sharp is not worth a word.
pub fn caption(collection: &Collection, photo: usize) -> String {
    let one = &collection.photos[photo];
    let bird = one.best_bird();
    let is_named = |bird: usize| {
        let has_name = collection.name(Item::bird(photo, bird)).1.is_some();
        has_name || one.birds()[bird].species.is_some()
    };
    let named = bird.filter(|bird| is_named(*bird));
    let name = named.map(|bird| collection.title_of(Item::bird(photo, bird)));
    let mut words = Vec::from_iter(name);
    let judged = bird.and_then(|bird| one.birds()[bird].sharpness);
    let is_blurred = judged.is_some_and(|judged| judged.verdict == Verdict::Blurred);
    if one.problem.is_some() {
        words.push("failed".into());
    } else if is_blurred {
        words.push("blurred".into());
    } else if one.is_analyzed() && bird.is_none() {
        words.push("no bird".into());
    }
    super::photo::capital(&words.join(", "))
}
