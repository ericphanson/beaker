//! A person's own photo behind a scene: the page on which they choose it, and the one on which they say where the sky, the
//! water and the ground are. Birds only get places there.

use std::collections::BTreeMap;

use beaker::collage::{Names, Point, Rect as Area};
use egui::{
    pos2, vec2, Color32, CursorIcon, Id, Key, Painter, Pos2, Rect, Role, Sense, Shape, Stroke, Ui,
    UiBuilder, WidgetInfo,
};

use super::{quiet, Collages};
use crate::collage::animation::{Band, Bands};
use crate::collage::studio::scene::Background;
use crate::collage::{Closeness, Paper};
use crate::collection::{grid_shape, Collection, Item};
use crate::frame::Frame;
use crate::nav::{Place as Page, Step};
use crate::view::photos::caption;
use crate::view::{Action, Cx};
use crate::why;
use crate::widgets::{self, justified, Button, Did, Grid, Tile, Tiles};
use crate::work::Excerpt;

/// Pixels on the longest side of the photo in the studio: for a scene, for the file of a collage, and for previews.
const LONGEST: f32 = 2000.0;
const LONGEST_IN_FILE: f32 = 3000.0;
const LONGEST_IN_PREVIEW: f32 = 1000.0;
/// The room beside the photo, and below it on a phone.
const BESIDE: f32 = 304.0;
const BELOW: f32 = 128.0;
/// An edge is taken by a finger or a mouse that is so close to it, in points.
const REACH: f32 = 30.0;
/// An edge that is as far away is the next one if its grip is so much closer.
const ASIDE: f32 = 0.15;
const GRIP: egui::Vec2 = vec2(40.0, 24.0);
/// How far an edge goes with an arrow key.
const STEP: f32 = 0.01;

/// What to do on the page with the bands, and what for.
const HINT: &str = "Add what you see in the photo, and drag the edges to match. Birds swim in the water, walk on the \
     ground, and sit on wires in front of the sky.";

#[derive(Default)]
pub struct Backgrounds {
    grid: Grid,
    /// The photos in the order in which they are offered.
    photos: Vec<usize>,
    /// For which visit of the page and which version of the collection that was found.
    seen: Option<(u64, u64)>,
    /// The edge under the finger, and how far it was from it.
    drag: Option<(Band, usize, f32)>,
}

impl Backgrounds {
    /// While photos are analyzed, those that are there keep their places.
    fn look(&mut self, cx: &Cx) {
        let now = (cx.visit, cx.collection.version());
        if self.seen == Some(now) {
            return;
        }
        if self.seen.is_none_or(|(visit, _)| visit != cx.visit) {
            self.photos.clear();
        }
        self.seen = Some(now);
        let mut new = landscapes(cx.collection);
        self.photos.retain(|photo| new.contains(photo));
        new.retain(|photo| !self.photos.contains(photo));
        self.photos.extend(new);
    }
}

/// The photo with the most landscape of each series. Those without birds are the first ones, and then those with small birds.
fn landscapes(collection: &Collection) -> Vec<usize> {
    let mut best = BTreeMap::new();
    for (k, photo) in collection.photos.iter().enumerate() {
        let Some([width, height]) = photo.size().filter(|_| photo.is_analyzed()) else {
            continue;
        };
        let whole = width as f32 * height as f32;
        let areas = photo.birds().iter().map(|bird| bird.body.bbox.area());
        // In thousandths, so that the order of similar ones is that of the photos.
        let birds = (1000.0 * areas.fold(0.0, f32::max) / whole).ceil() as u32;
        let own = best.entry(collection.first_of(k)).or_insert((birds, k));
        *own = (*own).min((birds, k));
    }
    let mut all = Vec::from_iter(best.into_values());
    all.sort_unstable();
    all.into_iter().map(|(_, photo)| photo).collect()
}

/// The color in which a band is drawn.
fn color(band: Band) -> Color32 {
    match band {
        Band::Sky => Color32::from_rgb(0x8f, 0xdc, 0xff),
        Band::Water => Color32::from_rgb(0x1f, 0x4f, 0xe0),
        Band::Ground => Color32::from_rgb(0xe0, 0x94, 0x1c),
    }
}

/// What an edge is called.
fn name(band: Band, edge: usize, at: f32) -> String {
    let end = if edge == 0 { "Top" } else { "Bottom" };
    let band = band.title().to_lowercase();
    format!("{end} of the {band}: {:.0}%", 100.0 * at)
}

/// Where the grip of an edge is. Two bands can touch, so each has its own place from the left to the right.
fn grip(place: Rect, band: Band, at: f32) -> Pos2 {
    let across = match band {
        Band::Sky => 0.5,
        Band::Water => 0.34,
        Band::Ground => 0.66,
    };
    // It is never outside of the photo.
    let room = place.shrink2(vec2(0.0, GRIP.y / 2.0 + 2.0));
    let y = place.top() + at * place.height();
    pos2(
        place.left() + across * place.width(),
        y.max(room.top()).min(room.bottom()),
    )
}

/// A white plate with an arrow up and an arrow down.
fn draw_grip(painter: &Painter, at: Pos2, is_held: bool) {
    let plate = Rect::from_center_size(at, GRIP);
    let (ink, paper) = (Color32::from_gray(0x12), Color32::WHITE);
    painter.rect_filled(
        plate.expand(1.0),
        GRIP.y / 2.0 + 1.0,
        Color32::from_black_alpha(70),
    );
    let (fill, color) = if is_held { (ink, paper) } else { (paper, ink) };
    painter.rect_filled(plate, GRIP.y / 2.0, fill);
    for side in [-1.0, 1.0] {
        let corners = [(-4.5, 3.0), (0.0, 7.5), (4.5, 3.0)];
        let arrow = corners.map(|(x, y)| at + vec2(x, side * y));
        painter.add(Shape::line(arrow.to_vec(), Stroke::new(1.7_f32, color)));
    }
}

impl Collages {
    /// The photo that is behind the scene, and where its bands are.
    fn background(&self) -> Option<(u32, Bands)> {
        let number = self.choice.background?;
        Some((number, *self.choice.bands.get(&number)?))
    }

    /// What the studio has to know about the photo behind the scene. `birds` are those that could be in it.
    pub(super) fn background_of_scene(
        &self,
        collection: &Collection,
        birds: impl Iterator<Item = u32>,
    ) -> Option<Background> {
        let (number, bands) = self.background()?;
        let own = self.cast.item(number).photo;
        let photo = &collection.photos[own];
        let [width, height] = photo.size()?.map(|side| side as f32);
        let found = photo.birds().iter().map(|bird| bird.body.bbox);
        let found = found.map(|at| [at.x1 / width, at.y1 / height, at.x2 / width, at.y2 / height]);
        let mut stage = bands.stage(width / height, found.collect());
        let traits = |bird| {
            let name = collection.name(Item::bird(own, bird)).1?;
            Names::from(name).traits
        };
        stage.traits = (0..photo.birds().len()).map(traits).collect();
        // Other photos of the same series show the same birds.
        let series = collection.first_of(own);
        let is_there = |bird: &u32| collection.first_of(self.cast.item(*bird).photo) == series;
        Some(Background {
            number,
            stage,
            there: birds.filter(is_there).collect(),
        })
    }

    /// Asks for the pixels of the photo with this number.
    pub(super) fn excerpt_of_background(
        &self,
        cx: &Cx,
        number: u32,
        is_scene: bool,
    ) -> Option<Action> {
        let photo = &cx.collection.photos[self.cast.item(number).photo];
        let [width, height] = photo.size()?.map(|side| side as f32);
        let whole = Area::of_size(Point::new(1.0, height / width));
        let across = width / width.max(height);
        let parts = match is_scene {
            true => vec![(Closeness::Whole, whole, LONGEST * across)],
            false => vec![
                (Closeness::Near, whole, LONGEST_IN_PREVIEW * across),
                (Closeness::Sharp, whole, LONGEST_IN_FILE * across),
            ],
        };
        Some(Action::Excerpt(Excerpt {
            bird: number,
            path: photo.source.path.clone(),
            parts,
        }))
    }

    /// Puts a photo behind the collage, or behind the scene. Whoever chooses it for the first time for a scene says next where
    /// birds have a place in it.
    fn put_behind(&mut self, cx: &mut Cx, photo: usize) {
        let number = self.cast.number(Item { photo, bird: None });
        if cx.nav.place == Page::Collages {
            let kind = self.kind();
            self.library.know(number);
            self.commit(|choice| choice.recipe.take_paper(Some(Paper::Photo(number)), kind));
            return cx.act(Action::BackTo(0, None));
        }
        let is_new = !self.choice.bands.contains_key(&number);
        self.commit(|choice| {
            choice.background = Some(number);
            choice.bands.entry(number).or_default();
        });
        cx.act(Action::BackTo(0, is_new.then_some(Step::Places)));
    }

    /// The page on which the photo is chosen.
    pub(super) fn choose_background(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect) {
        let mut own = std::mem::take(&mut self.backgrounds);
        own.look(cx);
        let Backgrounds { grid, photos, .. } = &mut own;
        let (collection, scale) = (cx.collection, cx.settings.size.scale());
        let (high, gap) = match cx.frame {
            Frame::Desk => (190.0 * scale, 8.0),
            _ => (125.0 * scale, 4.0),
        };
        let shape = |photo: &usize| grid_shape(collection.photos[*photo].size());
        let (tiles_at, layout, _) = crate::view::tiles_of(area, cx, false, |width| {
            let shapes = photos.iter().map(|photo| shape(photo).0);
            justified(shapes, width, high, gap, 0.0, gap)
        });
        let now = match (cx.nav.place, self.choice.recipe.paper) {
            (Page::Collages, Paper::Photo(number)) => Some(number),
            (Page::Collages, _) => None,
            _ => self.choice.background,
        };
        let now = now.map(|number| self.cast.item(number).photo);
        let is_selected = |k: usize| now == Some(photos[k]);
        let name = |k: usize| {
            let (file, what) = (
                collection.photos[photos[k]].file_name(),
                caption(collection, photos[k]),
            );
            format!("{file}, {}", what.to_lowercase())
        };
        let tiles = Tiles {
            key: &|k| photos[k],
            is_selected: &is_selected,
            name: &name,
        };
        let head = |ui: &mut Ui, _: &mut Cx| {
            ui.spacing_mut().item_spacing.y = 0.0;
            quiet(ui, "Photos with water, grass or sky work best.");
            ui.add_space(10.0);
        };
        let paint = |ui: &mut Ui, cx: &mut Cx, tile: Tile| {
            let photo = photos[tile.index];
            cx.paint(ui, tile.rect, photo, shape(&photo).1);
        };
        let builder = UiBuilder::new().max_rect(tiles_at);
        let did = ui.scope_builder(builder, |ui| {
            grid.show(
                ui,
                cx,
                &layout,
                Id::unique("backgrounds"),
                &tiles,
                head,
                paint,
            )
        });
        let chosen = match did.inner {
            Some(Did::Open(k) | Did::Toggle(k) | Did::Hold(k)) => Some(photos[k]),
            _ => None,
        };
        self.backgrounds = own;
        if let Some(photo) = chosen {
            self.put_behind(cx, photo);
        }
    }

    /// The page with the whole photo, on which the sky, the water and the ground can be added and moved.
    pub(super) fn show_places(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect) {
        let Some((number, bands)) = self.background() else {
            // Somebody has taken the photo back, or opened this address.
            let mut choose = |ui: &mut Ui| {
                if Button::new("Your photos").show(ui).clicked() {
                    cx.act(Action::Enter(Step::Background));
                }
            };
            let (title, text) = (
                "No photo selected",
                "Any of your photos can be the background.",
            );
            return crate::view::note(ui, area.width(), title, text, Some(&mut choose));
        };
        let photo = self.cast.item(number).photo;
        let size = cx.collection.photos[photo].size().unwrap_or([3, 2]);
        let size = vec2(size[0] as f32, size[1] as f32);
        let is_hand = cx.frame == Frame::Hand;
        let margin = if is_hand { 8.0 } else { cx.frame.margin() };
        let area = area.shrink2(vec2(margin, 6.0));
        let room = match is_hand {
            true => area.size() - vec2(0.0, BELOW),
            false => area.size() - vec2(BESIDE, 0.0),
        };
        let place = Rect::from_min_size(area.min, size * (room / size).min_elem().max(0.01));
        // On a phone, the photo is in the middle from left to right.
        let aside = if is_hand { room.x - place.width() } else { 0.0 };
        let place = place.translate(vec2(aside / 2.0, 0.0));
        cx.paint(ui, place, photo, None);
        self.touch_edges(ui, place);
        self.press_edges(ui, place);
        let bands = self.background().map_or(bands, |(_, bands)| bands);
        self.draw_bands(ui, place, &bands);
        let panel = match is_hand {
            true => area
                .with_min_y(place.bottom() + 12.0)
                .shrink2(vec2(6.0, 0.0)),
            false => area.with_min_x(place.right() + 24.0),
        };
        let panel = panel.with_max_x(panel.right().min(panel.left() + 420.0));
        ui.scope_builder(UiBuilder::new().max_rect(panel), |ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 12.0);
            quiet(ui, HINT);
            ui.horizontal_wrapped(|ui| {
                for band in Band::ALL {
                    let button = Button::new(band.title()).dot(color(band));
                    let button = button.on(bands.get(band).is_some());
                    if button.show(ui).clicked() {
                        self.commit(|choice| {
                            choice.bands.entry(number).or_default().toggle(band);
                        });
                    }
                }
            });
        });
    }

    fn draw_bands(&self, ui: &Ui, place: Rect, bands: &Bands) {
        let painter = ui.painter().with_clip_rect(place.expand(1.0));
        let y = |at: f32| place.top() + at * place.height();
        let all = Band::ALL.into_iter();
        for (band, [upper, lower]) in all.filter_map(|band| Some((band, bands.get(band)?))) {
            let own = place.with_min_y(y(upper)).with_max_y(y(lower));
            painter.rect_filled(own, 0.0, color(band).gamma_multiply(0.42));
            let size = why::size(&painter, band.title());
            let down = (own.height() / 2.0).min(8.0 + size.y / 2.0);
            let tag = own.left_top() + vec2(8.0 + size.x / 2.0, down);
            let tag = Rect::from_center_size(tag, size);
            why::tag(&painter, tag, band.title(), 1.0);
        }
        for (_, _, at) in bands.edges() {
            for (width, color) in [
                (3.5_f32, Color32::from_black_alpha(90)),
                (2.0, Color32::WHITE),
            ] {
                painter.hline(place.x_range(), y(at), Stroke::new(width, color));
            }
        }
        let held = self.backgrounds.drag.map(|(band, edge, _)| (band, edge));
        for (band, edge, at) in bands.edges() {
            let is_held = held == Some((band, edge));
            draw_grip(ui.painter(), grip(place, band, at), is_held);
        }
    }

    fn move_edge(&mut self, (band, edge): (Band, usize), to: f32) {
        let number = self.choice.background;
        let bands = number.and_then(|number| self.choice.bands.get_mut(&number));
        if let Some(bands) = bands {
            bands.move_edge(band, edge, to);
        }
    }

    /// A finger or the mouse moves the nearest edge.
    fn touch_edges(&mut self, ui: &Ui, place: Rect) {
        let id = ui.scope_id().with("edges");
        let around = place.expand(GRIP.y / 2.0);
        let response = ui.interact(around, id, Sense::drag());
        let (origin, at, is_down) = ui.input(|input| {
            let pointer = &input.pointer;
            (
                pointer.press_origin(),
                pointer.latest_pos(),
                pointer.any_down(),
            )
        });
        if let Some((band, edge, off)) = self.backgrounds.drag {
            ui.set_cursor_icon(CursorIcon::ResizeVertical);
            if !is_down {
                self.backgrounds.drag = None;
                return self.commit(|_| {});
            }
            // Who only touches it does not want to move it.
            let has_moved = |at: &Pos2| origin.is_some_and(|origin| at.distance(origin) > 3.0);
            if let Some(at) = at.filter(|at| self.before.is_some() || has_moved(at)) {
                self.begin();
                let to = (at.y + off - place.top()) / place.height();
                self.move_edge((band, edge), to);
            }
            return;
        }
        let Some((_, bands)) = self.background() else {
            return;
        };
        let nearest = |from: Pos2| {
            let edges = bands.edges().map(|(band, edge, at)| {
                let off = place.top() + at * place.height() - from.y;
                let aside = (grip(place, band, at).x - from.x).abs();
                (off.abs() + ASIDE * aside, off, band, edge)
            });
            let edges = edges.filter(|(_, off, ..)| off.abs() < REACH);
            edges.min_by(|a, b| a.0.total_cmp(&b.0))
        };
        let pressed = origin.filter(|_| response.is_pointer_button_down_on());
        if let Some((_, off, band, edge)) = pressed.and_then(nearest) {
            self.backgrounds.drag = Some((band, edge, off));
            ui.ctx().request_repaint();
        } else if response.hovered() && at.and_then(nearest).is_some() {
            ui.set_cursor_icon(CursorIcon::ResizeVertical);
        }
    }

    /// The edges can also be reached with the keyboard, and moved with its arrows.
    fn press_edges(&mut self, ui: &Ui, place: Rect) {
        let Some((_, bands)) = self.background() else {
            return;
        };
        for (band, edge, at) in bands.edges() {
            let id = ui.scope_id().with((band, edge));
            let plate = Rect::from_center_size(grip(place, band, at), GRIP);
            let response = ui.interact(plate, id, Sense::focusable_noninteractive());
            let text = name(band, edge, at);
            response.widget_info(|| WidgetInfo::labeled(Role::Slider, true, &text));
            widgets::focus_ring(ui, &response, plate.expand(2.0));
            let (back, forth) = (
                [Key::ArrowUp, Key::ArrowLeft],
                [Key::ArrowDown, Key::ArrowRight],
            );
            let steps = widgets::steps(ui, &response, back, forth);
            if steps != 0.0 {
                self.begin();
                self.move_edge((band, edge), at + steps * STEP);
                self.commit(|_| {});
            }
        }
    }
}
