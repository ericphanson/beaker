//! A person's own photo behind a scene: the page on which they choose it, and the one on which they can change where the sky, the
//! water and the ground are. Birds only get places there. Beaker looks for them by itself, and `Choice::bands` only has what a person
//! has said.

use std::collections::{BTreeMap, HashMap};

use beaker::animation::scene::{Needs, Stage};
use beaker::collage::{Names, Point, Rect as Area};
use beaker::geometry::PixelRect;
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
use crate::work::cuts::Survey;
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

/// What the bands are for.
const HINT: &str =
    "Birds swim in the water, walk on the ground, and sit on wires above them. Drag the edges \
     to match your photo.";
const MISSING: &str = "Tap Water or Ground to add it. Birds that swim or walk need one of them.";
/// How long the photo needs to move to the place for the birds, in seconds.
const GLIDE: f32 = 0.4;

#[derive(Default)]
pub struct Backgrounds {
    grid: Grid,
    /// The photos in the order in which they are offered.
    photos: Vec<usize>,
    /// For which visit of the page and which version of the collection that was found.
    seen: Option<(u64, u64)>,
    /// The edge under the finger, and how far it was from it.
    drag: Option<(Band, usize, f32)>,
    /// What beaker has found in each photo, or why it could not look, with the question that this answers.
    found: Found,
}

type Found = HashMap<usize, (Survey, Result<Stage, String>)>;

/// The answer to exactly this question.
fn answer<'a>(found: &'a Found, survey: &Survey) -> Option<&'a Result<Stage, String>> {
    let (asked, answer) = found.get(&survey.photo)?;
    (asked == survey).then_some(answer)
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
            // Whoever comes back can try again.
            self.found.retain(|_, (_, found)| found.is_ok());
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

/// Where a band is from the left to the right. The sky has all of the width.
fn part(place: Rect, band: Band, [left, right]: [f32; 2]) -> Rect {
    let x = |share: f32| place.left() + share * place.width();
    match band {
        Band::Sky => place,
        _ => place.with_min_x(x(left)).with_max_x(x(right)),
    }
}

/// Where the grip of an edge is. Two bands can touch, so each has its own place from the left to the right.
fn grip(place: Rect, (band, at): (Band, f32), bands: &Bands) -> Pos2 {
    let across = match band {
        Band::Sky => 0.5,
        Band::Water => 0.34,
        Band::Ground => 0.66,
    };
    // It is never outside of the photo.
    let room = place.shrink2(vec2(0.0, GRIP.y / 2.0 + 2.0));
    let y = place.top() + at * place.height();
    let own = part(place, Band::Ground, bands.across);
    pos2(
        own.left() + across * own.width(),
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
    /// Takes what beaker has found in a photo.
    pub fn know_places(&mut self, survey: Survey, found: Result<Stage, String>) {
        let answer = (survey.photo, (survey, found));
        self.backgrounds.found.extend([answer]);
    }

    /// The question about the photo behind the scene.
    fn survey(&self, collection: &Collection) -> Option<Survey> {
        Survey::of(collection, self.cast.item(self.choice.background?).photo)
    }

    /// Asks where the sky, the water and the ground are in the photo behind the scene, unless that is known.
    pub(super) fn survey_background(&self, cx: &mut Cx) {
        if self.stage_behind(cx.collection).is_none() {
            cx.surveys.extend(self.survey(cx.collection));
        }
    }

    /// Where birds have places in the photo behind the scene: as somebody has said, and else as beaker sees it. `None` while it looks.
    pub(super) fn stage_behind(&self, collection: &Collection) -> Option<Stage> {
        let survey = self.survey(collection)?;
        let by_hand = |bands: Bands| bands.stage(survey.ratio, survey.birds.clone());
        let found = answer(&self.backgrounds.found, &survey);
        if let Some(bands) = self.choice.bands.get(&self.choice.background?) {
            let mut stage = by_hand(*bands);
            if let Some(Ok(found)) = found {
                stage.tones = found.tones.clone();
            }
            return Some(stage);
        }
        Some(found?.clone().unwrap_or_else(|_| by_hand(Bands::default())))
    }

    /// The bands of this stage.
    fn bands_behind(&self, collection: &Collection) -> Option<Bands> {
        let by_hand = self.choice.bands.get(&self.choice.background?).copied();
        by_hand.or_else(|| Some(Bands::of(&self.stage_behind(collection)?)))
    }

    /// From now on, the bands in the photo behind the scene are those of the person.
    fn place_bands(&mut self, bands: Bands) {
        if let Some(number) = self.choice.background {
            self.choice.bands.insert(number, bands);
        }
    }

    /// What the studio has to know about the photo behind the scene. `birds` are those that could be in it.
    pub(super) fn background_of_scene(
        &self,
        collection: &Collection,
        birds: impl Iterator<Item = u32>,
    ) -> Option<Background> {
        let number = self.choice.background?;
        let mut stage = self.stage_behind(collection)?;
        let own = self.cast.item(number).photo;
        let traits = |bird| {
            let name = collection.name(Item::bird(own, bird)).1?;
            Names::from(name).traits
        };
        stage.traits = (0..stage.birds.len()).map(traits).collect();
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

    /// Paints the photo that somebody has just chosen, until the scene in front of it is there. It is the part that the scene shows,
    /// as soon as that is known.
    pub(super) fn paint_background(&self, ui: &Ui, cx: &mut Cx, canvas: Rect) {
        let Some(number) = self.choice.background else {
            return;
        };
        let photo = self.cast.item(number).photo;
        let Some(size) = cx.collection.photos[photo].size() else {
            return;
        };
        let size = vec2(size[0] as f32, size[1] as f32);
        let stage = self.stage_behind(cx.collection).unwrap_or_else(|| Stage {
            water: Some([0.0, 1.0]),
            ..Bands::default().stage(size.x / size.y, Vec::new())
        });
        let needs = Needs {
            water: 1,
            ground: 1,
            ..Needs::default()
        };
        let part = stage.part(needs, canvas.width() / canvas.height());
        let corner = [part.left, part.top];
        let id = Id::unique("behind").with(number);
        let now = [0, 1].map(|axis| {
            let id = id.with((axis, canvas.width() as u32));
            ui.ctx().animate_value_with_time(id, corner[axis], GLIDE)
        });
        let pixels = PixelRect {
            x: (now[0] * size.x) as u32,
            y: (now[1] * size.y) as u32,
            width: ((part.right - part.left) * size.x) as u32,
            height: ((part.bottom - part.top) * size.y) as u32,
        };
        match now == corner {
            true => cx.paint(ui, canvas, photo, Some(pixels)),
            false => cx.paint_roughly(ui, canvas, photo, Some(pixels)),
        }
    }

    /// Opens the page with the bands if the scene is there, but beaker has found neither water nor ground in the photo, and birds have no
    /// place for that reason. From then on, it is the person who says where they are, so this happens once for each photo.
    pub(super) fn offer_places(&mut self, cx: &mut Cx, lacks_places: bool) {
        let number = self.choice.background.filter(|_| lacks_places);
        let is_beakers = number.is_some_and(|number| !self.choice.bands.contains_key(&number));
        let survey = self.survey(cx.collection).filter(|_| is_beakers);
        let found = survey.and_then(|survey| answer(&self.backgrounds.found, &survey));
        let bands = found.and_then(|found| Some(Bands::of(found.as_ref().ok()?)));
        if let Some(bands) = bands.filter(|bands| !bands.has_surface()) {
            self.place_bands(bands);
            cx.act(Action::Enter(Step::Places));
        }
    }

    /// Puts a photo behind the collage, or behind the scene.
    fn put_behind(&mut self, cx: &mut Cx, photo: usize) {
        let number = self.cast.number(Item { photo, bird: None });
        self.library.know(number);
        if cx.nav.place == Page::Collages {
            let kind = self.kind();
            self.commit(|choice| choice.recipe.take_paper(Some(Paper::Photo(number)), kind));
            return cx.act(Action::BackTo(0, None));
        }
        self.commit(|choice| choice.background = Some(number));
        cx.act(Action::BackTo(0, None));
    }

    /// The page on which the photo is chosen.
    pub(super) fn choose_background(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect) {
        let mut own = std::mem::take(&mut self.backgrounds);
        own.look(cx);
        let Backgrounds {
            grid,
            photos,
            found,
            ..
        } = &mut own;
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
        // Whoever chooses one of those that can be seen doesn't have to wait then.
        let is_ahead = cx.nav.place == Page::Animation && cx.cuts.is_empty();
        let paint = |ui: &mut Ui, cx: &mut Cx, tile: Tile| {
            let photo = photos[tile.index];
            cx.paint(ui, tile.rect, photo, shape(&photo).1);
            let survey = Survey::of(collection, photo).filter(|_| is_ahead);
            let is_new =
                |survey: &Survey| answer(found, survey).is_none() && !cx.surveys.contains(survey);
            let survey = survey.filter(is_new);
            cx.surveys.extend(survey);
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
        let Some(number) = self.choice.background else {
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
        if let Some(bands) = self.bands_behind(cx.collection) {
            self.touch_edges(ui, place, bands);
            self.press_edges(ui, place, bands);
        }
        let bands = self.bands_behind(cx.collection);
        if let Some(bands) = &bands {
            self.draw_bands(ui, place, bands);
        }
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
                    let button = button.on(bands.is_some_and(|bands| bands.get(band).is_some()));
                    if button.show(ui).clicked() {
                        let mut bands = bands.unwrap_or_default();
                        bands.toggle(band);
                        self.begin();
                        self.place_bands(bands);
                        self.commit(|_| {});
                    }
                }
            });
            // It is the last one, so that nothing moves when it goes.
            match bands {
                None => quiet(ui, "Looking for sky, water and ground…"),
                Some(bands) if !bands.has_surface() => quiet(ui, MISSING),
                _ => {}
            }
        });
    }

    fn draw_bands(&self, ui: &Ui, place: Rect, bands: &Bands) {
        let painter = ui.painter().with_clip_rect(place.expand(1.0));
        let y = |at: f32| place.top() + at * place.height();
        let all = Band::ALL.into_iter();
        for (band, [upper, lower]) in all.filter_map(|band| Some((band, bands.get(band)?))) {
            let own = part(place, band, bands.across);
            let own = own.with_min_y(y(upper)).with_max_y(y(lower));
            painter.rect_filled(own, 0.0, color(band).gamma_multiply(0.42));
            let size = why::size(&painter, band.title());
            let down = (own.height() / 2.0).min(8.0 + size.y / 2.0);
            let tag = own.left_top() + vec2(8.0 + size.x / 2.0, down);
            let tag = Rect::from_center_size(tag, size);
            why::tag(&painter, tag, band.title(), 1.0);
        }
        for (band, _, at) in bands.edges() {
            let across = part(place, band, bands.across).x_range();
            for (width, color) in [
                (3.5_f32, Color32::from_black_alpha(90)),
                (2.0, Color32::WHITE),
            ] {
                painter.hline(across, y(at), Stroke::new(width, color));
            }
        }
        let held = self.backgrounds.drag.map(|(band, edge, _)| (band, edge));
        for (band, edge, at) in bands.edges() {
            let is_held = held == Some((band, edge));
            draw_grip(ui.painter(), grip(place, (band, at), bands), is_held);
        }
    }

    /// A finger or the mouse moves the nearest edge.
    fn touch_edges(&mut self, ui: &Ui, place: Rect, mut bands: Bands) {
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
                bands.move_edge(band, edge, to);
                self.place_bands(bands);
            }
            return;
        }
        let nearest = |from: Pos2| {
            let edges = bands.edges().map(|(band, edge, at)| {
                let off = place.top() + at * place.height() - from.y;
                let aside = (grip(place, (band, at), &bands).x - from.x).abs();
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
    fn press_edges(&mut self, ui: &Ui, place: Rect, bands: Bands) {
        for (band, edge, at) in bands.edges() {
            let id = ui.scope_id().with((band, edge));
            let plate = Rect::from_center_size(grip(place, (band, at), &bands), GRIP);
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
                let mut bands = bands;
                bands.move_edge(band, edge, at + steps * STEP);
                self.place_bands(bands);
                self.commit(|_| {});
            }
        }
    }
}
