//! One photo, large, with what beaker found in it.

use beaker::detector::{Bird, Class, Found};
use beaker::sharpness;
use beaker::species::{LocationSource, Name, Rank};
use egui::{pos2, vec2, Align2, Color32, Key, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use egui::{OpenUrl, StrokeKind, UiBuilder, WidgetInfo};

mod layers;
mod typical;

use super::series::Row;
use super::{Action, Aside, Cx, Drawer, Tab, Title, Tone, Verb, View};
use crate::collection::{
    along, around, direction, family_title, short, title_of, Doing, Item, Within,
};
use crate::examples;
use crate::nav::{Over, Place, Step};
use crate::outline::{Outlines, Traced};
use crate::parts::{self, Asked, Part, Parts};
use crate::picture::{prepare, Near, Picture, Scene, Seen};
use crate::settings::Layer;
use crate::stir;
use crate::style::{
    blue, bold, field, ink, italic, pencil, rail, red, sans, serif, BODY, NAME, SMALL, STAGES,
    TITLE,
};
use crate::wait::Missing;
use crate::widgets::{self, Button, Icon, Segmented};

/// How many photos before and after the one that is shown are decoded ahead. A phone decodes none.
const AHEAD: isize = 3;
/// The side of a head to choose among several birds.
const FACE: f32 = 48.0;

/// The space between and around the pictures of a species below one of them.
const GAP: f32 = 4.0;

/// Smaller birds have no room for a box together with arrows or bones on the screen, in a flock on a phone for example.
const CLEAR: f32 = 72.0;

/// The notes about a photo, in the order of the tabs.
const NOTES: [&str; 7] = [
    "Name", "Head", "Facing", "Pose", "Species", "Photo", "Stars",
];

#[derive(Default)]
pub struct OnePhoto {
    picture: Picture,
    /// The note that is open on a phone, and the one before.
    open: Option<usize>,
    before: Option<usize>,
    /// The mark whose label is shown.
    asked: Asked,
    pub outlines: Outlines,
}

impl View for OnePhoto {
    fn title(&self, cx: &Cx) -> Title {
        let Some(item) = cx.nav.photo() else {
            return Title {
                text: String::new(),
                note: String::new(),
                aside: Aside::Nothing,
            };
        };
        let photos = &cx.shown.photos;
        let here = photos.iter().position(|&photo| photo == item.photo);
        let place = |here: usize| {
            let of = beaker::watch::grouped(photos.len() as u64);
            Aside::Text(format!("{} of {of}", here + 1))
        };
        Title {
            text: match item.bird {
                Some(_) => cx.collection.title_of(item),
                None => cx.collection.photos[item.photo].file_name(),
            },
            note: String::new(),
            aside: here
                .filter(|_| photos.len() > 1)
                .map_or(Aside::Nothing, place),
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(item) = cx.nav.photo() else {
            return;
        };
        let photo = item.photo;
        let photos = &cx.shown.photos;
        let here = photos.iter().position(|&other| other == photo);
        let beside = |by: isize| {
            here.and_then(|here| photos.get(here.checked_add_signed(by)?))
                .copied()
        };
        let one = &cx.collection.photos[photo];
        // A phone has less memory, and needs all pixels only where somebody has gone by hand.
        let ahead = (1..=AHEAD).flat_map(|by| [beside(by), beside(-by)]);
        let all = [Some(photo)].into_iter().chain(ahead).flatten();
        cx.full.want(match cx.frame.is_desk() {
            true => all.collect(),
            false if self.picture.is_free() || one.problem.is_some() => vec![photo],
            false => Vec::new(),
        });
        for (key, by) in [(Key::ArrowLeft, -1), (Key::ArrowRight, 1)] {
            if widgets::pressed(ui, key) {
                cx.act(Action::Beside(by));
            }
        }
        super::rate_with_keys(ui, cx, &[photo]);
        super::mark_with_key(ui, cx, self.is_marked(cx));

        // A note that opens leads to what it is about.
        let open = self.open.take().filter(|_| !cx.frame.is_desk());
        if open.is_some() && open != self.before {
            match open {
                Some(0 | 2 | 3) => self.picture.go(Near::Bird),
                Some(1) => self.picture.go(Near::Head),
                Some(5) => self.picture.go(Near::Photo),
                _ => {}
            }
        }
        self.before = open;

        let mut area = ui.available_rect_before_wrap();
        cx.foot = CONTROLS;
        // All photos of a species at once, if that leaves enough of this one.
        let is_kind = matches!(cx.query.within, Within::Kind(_));
        let side = if cx.frame.is_desk() { 72.0 } else { 52.0 };
        let row = area.with_min_y(area.bottom() - side - 2.0 * GAP);
        if is_kind && photos.len() > 1 && area.height() > 5.0 * row.height() {
            area.max.y = row.top();
            cx.foot += row.height();
            self.others(ui, cx, row, photo);
        }
        ground(ui, cx, area);
        let sides = [beside(-1), beside(1)];
        let name = format!("{}. Touch it to go closer", one.file_name());
        let scene = Scene {
            photo,
            sight: cx.collection.sight(item),
            is_series: false,
            beside: sides,
            name: &name,
        };
        let ways = ways(&scene);
        go_with_keys(ui, &mut self.picture, ways);
        let seen = self.picture.show(ui, cx, area, &scene);
        if let Some(Err(problem)) = cx.full.get(photo) {
            let text = format!("This photo cannot be shown: {problem}");
            super::empty(ui, &one.file_name(), &text);
        }
        if let Some(by) = seen.beside {
            cx.act(Action::Beside(by));
        }
        let scale = seen.place.width() / one.size().map_or(1.0, |size| size[0] as f32);
        let marks = self.marks(cx, item, open, &seen);
        let painter = ui.painter().with_clip_rect(area);
        let is_marked = super::is_marked(cx, self.is_marked(cx));
        let is_traced = is_marked && item.bird.is_some() && !layers::slow(cx).is_empty();
        if is_traced {
            let has_bones = cx.settings.layers.has(Layer::Bones);
            cx.cuts = self.outlines.missing(cx.collection, item, has_bones);
            if seen.is_at_rest {
                layers::traced(&painter, cx, &self.outlines, item, seen.place, &marks);
            }
        }
        marks.iter().for_each(|(_, mark)| mark.draw(&painter));
        // The note that is open says already what its marks are.
        let about = if is_marked { marks.as_slice() } else { &[] };
        self.name_marks(ui, cx, area, about);
        self.asked.follow(ui, about, item, seen.pointer);
        if let Some(at) = seen.touched {
            if let Some(bird) = bird_at(one.birds(), at) {
                let bbox = one.birds()[bird].body.bbox;
                self.picture.tap(ui.ctx(), photo, bbox);
            }
            let other = bird_at(one.birds(), at).filter(|bird| Some(*bird) != item.bird);
            let at = seen.place.min + at.to_vec2() * scale;
            // Another bird is chosen, and then the title has its name.
            let is_question = other.is_none() && self.asked.touch(about, item, at);
            let other = other.filter(|_| self.picture.near != Near::Eye);
            if let Some(bird) = other {
                cx.act(Action::Choose(Item::bird(photo, bird)));
                self.picture.go(self.picture.near.max(Near::Head));
            } else if !is_question {
                self.picture.go(next(ways, self.picture.near));
            }
        }
        for photo in sides.into_iter().flatten() {
            let item = cx.collection.focus(cx.shown, cx.query, photo);
            let sight = cx.collection.sight(item);
            let scene = Scene {
                photo,
                sight,
                beside: [None; 2],
                ..scene
            };
            prepare(ui, cx, area, &scene, self.picture.near);
        }

        if !one.birds().is_empty() {
            let button = super::mark_with_button(ui, cx, area, self.is_marked(cx));
            if is_marked {
                layers::switches(ui, cx, area, button);
            }
            if is_traced && layers::say_why_not(ui, cx, &self.outlines, item, area) {
                self.outlines.forget_problems();
            }
        }
        let line = controls(ui, cx, area, &mut self.picture, ways, Some(sides));
        let mut room = area.shrink(8.0).with_max_y(line.top() - 8.0);
        room.min.y = area.top() + layers::ROOM + 8.0;
        if one.birds().len() > 1 {
            faces(ui, cx, line, item, &mut self.picture);
            room.max.y -= FACE + 8.0;
        }
        if let Some((bird, mark)) = self.asked.now() {
            let heads = one.birds().iter().filter_map(|bird| bird.head);
            let heads = heads.map(|head| parts::framed(seen.place, scale, head.bbox));
            let text = self.what_it_is(cx, bird, mark.part) + &how_sure(cx, bird, mark.part);
            parts::label(&painter, &mark, &text, room, &Vec::from_iter(heads));
        }
    }

    fn missing(&self, cx: &Cx) -> Missing {
        let photo = cx.nav.photo().map(|item| &cx.collection.photos[item.photo]);
        let birds = photo.map_or(0, |photo| photo.birds().len());
        let [birds, bones] = self.outlines.parts(birds, &cx.cuts);
        Missing {
            birds,
            bones,
            ..Missing::default()
        }
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        cx.nav.photo().into_iter().collect()
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let Some(item) = cx.nav.photo() else {
            return Vec::new();
        };
        let mut verbs = vec![super::decide(cx, item.photo), Verb::Space];
        let series = cx.collection.series_of(item.photo);
        if let Some(series) = series.filter(|series| series.len() > 1) {
            let step = Row::of(cx, series).open(cx, Some(item.photo));
            let text = format!("{} shots", series.len());
            verbs.push(Verb::new(text, Action::Visit(Place::Series, step)).icon(Icon::Series));
        }
        verbs.push(Verb::new("Save", Action::Show(Over::Save)));
        verbs
    }

    fn drawer(&mut self, _: &Cx) -> Option<&mut dyn Drawer> {
        Some(self)
    }
}

/// The ground on which photos are judged.
pub fn ground(ui: &Ui, cx: &Cx, area: Rect) {
    let stage = STAGES[cx.settings.stage.min(STAGES.len() - 1)];
    ui.painter().rect_filled(area, 0.0, stage);
}

/// The steps that a photo has: without a bird, there is no way to it.
pub fn ways(scene: &Scene) -> &'static [(Near, &'static str)] {
    match scene.sight {
        Some(sight) if sight.has_head => &[
            (Near::Photo, "Photo"),
            (Near::Bird, "Bird"),
            (Near::Head, "Head"),
            (Near::Eye, "Eye"),
        ],
        Some(_) => &[
            (Near::Photo, "Photo"),
            (Near::Bird, "Bird"),
            (Near::Eye, "100%"),
        ],
        None => &[(Near::Photo, "Photo"), (Near::Eye, "100%")],
    }
}

/// Where a touch leads.
pub fn next(ways: &[(Near, &str)], near: Near) -> Near {
    let mut to = near.closer();
    while !ways.iter().any(|(way, _)| *way == to) {
        to = to.closer();
    }
    to
}

/// Space switches between all of the photo and the eye, and + and - go step by step.
pub fn go_with_keys(ui: &Ui, picture: &mut Picture, ways: &[(Near, &str)]) {
    if widgets::pressed(ui, Key::Space) {
        picture.go(match picture.near {
            Near::Photo if !picture.is_free() => Near::Eye,
            _ => Near::Photo,
        });
    }
    let here = ways.iter().position(|(near, _)| *near == picture.near);
    let keys = [(Key::Plus, 1), (Key::Equals, 1), (Key::Minus, -1)];
    for (key, by) in keys {
        let to = here.and_then(|here| ways.get(here.checked_add_signed(by)?));
        if let Some((near, _)) = to.filter(|_| widgets::pressed(ui, key)) {
            picture.go(*near);
        }
    }
}

pub fn bird_at(birds: &[Bird], at: Pos2) -> Option<usize> {
    let holds = |(_, bird): &(usize, &Bird)| {
        let bbox = bird.body.bbox;
        (bbox.x1..bbox.x2).contains(&at.x) && (bbox.y1..bbox.y2).contains(&at.y)
    };
    let all = birds.iter().enumerate().filter(holds);
    // A small bird can be in front of a large one.
    let area = |bird: &Bird| bird.body.bbox.area();
    let found = all.min_by(|a, b| area(a.1).total_cmp(&area(b.1)));
    found.map(|(k, _)| k)
}

/// How far the controls reach up from the bottom of the picture.
pub const CONTROLS: f32 = 54.0;

/// What lies on the photo, at the bottom: how close it is, and the ways to the photos beside it. Returns its place.
pub fn controls(
    ui: &mut Ui,
    cx: &mut Cx,
    area: Rect,
    picture: &mut Picture,
    ways: &[(Near, &str)],
    sides: Option<[Option<usize>; 2]>,
) -> Rect {
    let line = Rect::from_min_max(
        pos2(area.left() + 10.0, area.bottom() - CONTROLS),
        pos2(area.right() - 10.0, area.bottom() - 10.0),
    );
    let place = line.expand(widgets::BESIDE);
    let builder = UiBuilder::new().max_rect(place).id_salt("controls");
    ui.scope_builder(builder, |ui| {
        ui.horizontal(|ui| {
            let names = Vec::from_iter(ways.iter().map(|(_, name)| *name));
            let here = ways.iter().position(|(near, _)| *near == picture.near);
            let here = here.filter(|_| !picture.is_free()).unwrap_or(ways.len());
            let choice = Segmented::new(&names, here).height(44.0);
            if let Some(k) = widgets::on_photo(ui, |ui| choice.show(ui)) {
                picture.go(ways[k].0);
            }
            // A finger slides to the next photo, too.
            let has_room = ui.available_width() > 110.0;
            let is_alone = sides == Some([None; 2]);
            let Some(sides) = sides.filter(|_| has_room && !is_alone) else {
                return;
            };
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let ways = [
                    ("→", "Next photo", 1, sides[1]),
                    ("←", "Previous photo", -1, sides[0]),
                ];
                widgets::on_photo(ui, |ui| {
                    for (text, name, by, photo) in ways {
                        let button = Button::new(text).height(44.0).font(bold(NAME));
                        let button = button.name(name).wide(Some(48.0));
                        if button.enabled(photo.is_some()).show(ui).clicked() {
                            cx.act(Action::Beside(by));
                        }
                    }
                });
            });
        });
    });
    line
}

/// The heads of several birds, to choose the one that all is about.
fn faces(ui: &mut Ui, cx: &mut Cx, below: Rect, item: Item, picture: &mut Picture) {
    let one = &cx.collection.photos[item.photo];
    let Some(size) = one.size() else {
        return;
    };
    let room = below.width() + 6.0;
    let most = ((room / (FACE + 6.0)) as usize).max(1);
    let place = |k: usize| {
        let left = below.left() + k as f32 * (FACE + 6.0);
        Rect::from_min_size(pos2(left, below.top() - FACE - 8.0), vec2(FACE, FACE))
    };
    let all = place(0).union(place(one.birds().len().min(most) - 1));
    // A touch between them does not reach the photo.
    let id = ui.scope_id().with("faces");
    ui.interact(all.expand(widgets::BESIDE), id, Sense::CLICK);
    for (k, bird) in one.birds().iter().enumerate().take(most) {
        let rect = place(k);
        let response = ui.interact(rect, ui.scope_id().with(("face", k)), Sense::click());
        let is_chosen = item.bird == Some(k);
        if is_chosen {
            for (by, color) in [(4.0, Color32::from_gray(0x12)), (2.5, Color32::WHITE)] {
                ui.painter().rect_filled(rect.expand(by), 0.0, color);
            }
        }
        let part = Some(around(size, bird, true, 1.0, 0.7));
        stir::press(ui, response.id, rect, response.clicked(), |ui| {
            cx.paint(ui, rect, item.photo, part);
        });
        if response.clicked() {
            picture.tap(ui.ctx(), item.photo, bird.body.bbox);
        }
        widgets::focus_ring(ui, &response, rect);
        let name = format!(
            "Bird {}: {}",
            k + 1,
            cx.collection.title_of(Item::bird(item.photo, k))
        );
        response
            .widget_info(|| WidgetInfo::selected(egui::Role::RadioButton, true, is_chosen, &name));
        if response.clicked() && !is_chosen {
            cx.act(Action::Choose(Item::bird(item.photo, k)));
            if picture.is_free() {
                picture.go(picture.near);
            }
        }
    }
}

impl OnePhoto {
    /// All photos of a species in a row, below the one that is open.
    fn others(&self, ui: &mut Ui, cx: &mut Cx, area: Rect, open: usize) {
        let area = area.shrink2(vec2(cx.frame.margin() - 3.0, GAP));
        let builder = UiBuilder::new().max_rect(area).id_salt("others");
        ui.scope_builder(builder, |ui| {
            widgets::row(ui, "others", GAP, false, |row| {
                let photos = &cx.shown.photos;
                let here = photos.iter().position(|&photo| photo == open);
                let size = Vec2::splat(area.height());
                row.items(photos.len(), size, here, |ui, k, rect| {
                    let (photo, is_open) = (photos[k], here == Some(k));
                    let id = ui.scope_id().with(photo);
                    let response = ui.interact(rect, id, Sense::click());
                    let item = cx.collection.focus(cx.shown, cx.query, photo);
                    let one = &cx.collection.photos[photo];
                    let bird = item.bird.map(|bird| &one.birds()[bird]);
                    let part = one.size().zip(bird);
                    let part = part.map(|(size, bird)| around(size, bird, false, 1.0, 0.8));
                    stir::press(ui, id, rect, response.clicked(), |ui| {
                        cx.paint(ui, rect, photo, part);
                        if is_open {
                            let line = Stroke::new(3.0_f32, ink());
                            ui.painter()
                                .rect_stroke(rect, 0.0, line, StrokeKind::Inside);
                        }
                    });
                    widgets::focus_ring(ui, &response, rect);
                    let name = format!("Photo {} of {}", k + 1, photos.len());
                    response.widget_info(|| {
                        WidgetInfo::selected(egui::Role::RadioButton, true, is_open, &name)
                    });
                    if response.clicked() && !is_open {
                        cx.act(Action::Choose(item));
                    }
                });
            });
        });
    }

    /// The bird and the part of it that has a label.
    #[cfg(test)]
    pub fn asked(&self) -> Option<(Item, Part)> {
        self.asked.now().map(|(bird, mark)| (bird, mark.part))
    }

    /// What beaker found, on the photo. A phone also shows what the open note is about.
    fn marks(&self, cx: &Cx, item: Item, open: Option<usize>, seen: &Seen) -> Vec<parts::Found> {
        let one = &cx.collection.photos[item.photo];
        let Some(size) = one.size().filter(|_| seen.is_at_rest) else {
            return Vec::new();
        };
        let is_marked = super::is_marked(cx, self.is_marked(cx));
        let layers = match is_marked {
            true => Parts::of(cx.settings.layers),
            false => Parts::default(),
        };
        let what = Parts {
            body: layers.body || matches!(open, Some(0 | 3)),
            head: layers.head || open == Some(1),
            looks: layers.looks || open == Some(2),
        };
        let scale = seen.place.width() / size[0] as f32;
        let mut marks = Vec::new();
        for (k, bird) in one.birds().iter().enumerate() {
            let own = Item::bird(item.photo, k);
            let is_small = || {
                let size = parts::framed(seen.place, scale, bird.body.bbox).size();
                size.max_elem() < CLEAR
            };
            let has_room = own == item || !layers.body || !is_small();
            let what = match own == item {
                true => what,
                // A note is not about the others, but one sees that they are there.
                false => Parts {
                    body: layers.body || !is_marked && what != Parts::default(),
                    head: false,
                    looks: layers.looks && has_room,
                },
            };
            let traced = self.traced(cx, own);
            let has_bones = is_marked && cx.settings.layers.has(Layer::Bones) && has_room;
            let bones = traced.filter(|_| has_bones);
            let bones = bones.map_or(Vec::new(), |traced| layers::bones(traced, seen.place));
            let found = parts::marks(seen.place, scale, bird, what).into_iter();
            // The bones show already where the body points.
            let has_arrow = bones.is_empty() || open == Some(2);
            let found = found.filter(|mark| has_arrow || mark.part != Part::Points);
            marks.extend(found.chain(bones.iter().copied()).map(|mark| (own, mark)));
        }
        marks
    }

    /// The outline and the bones of a bird, if they are known.
    fn traced(&self, cx: &Cx, bird: Item) -> Option<&Traced> {
        self.outlines.get(cx.collection, bird)?.as_ref().ok()
    }

    /// The marks for a screen reader, in their places.
    fn name_marks(&self, ui: &Ui, cx: &Cx, area: Rect, marks: &[parts::Found]) {
        for (k, (bird, mark)) in marks.iter().enumerate() {
            let place = mark.rect().expand(1.0).intersect(area);
            if place.is_positive() {
                let response = ui.interact(place, ui.scope_id().with(("mark", k)), Sense::hover());
                let text = || self.what_it_is(cx, *bird, mark.part);
                response.widget_info(|| WidgetInfo::labeled(egui::Role::Label, true, text()));
            }
        }
    }

    /// What a mark on a bird is.
    fn what_it_is(&self, cx: &Cx, item: Item, part: Part) -> String {
        let birds = cx.collection.photos[item.photo].birds();
        let bird = item.bird.and_then(|bird| birds.get(bird));
        let points = |found: Option<Found>| {
            let angle = found.and_then(|found| found.angle_degrees);
            angle.map(tilt).unwrap_or_default().to_lowercase()
        };
        match part {
            Part::Bird => cx.collection.title_of(item),
            Part::Head => "Head".into(),
            Part::Beak => "Beak".into(),
            Part::Eye => "Eye".into(),
            Part::Looks => format!("Looks {}", points(bird.and_then(|bird| bird.head))),
            Part::Points => format!("Body points {}", points(bird.map(|bird| bird.body))),
            Part::Bone(k) => {
                let bone = self
                    .traced(cx, item)
                    .and_then(|traced| traced.bones().get(k));
                bone.map_or(String::new(), |bone| bone.label.clone())
            }
        }
    }

    /// Whether what beaker found is drawn on the photo as long as nobody has chosen.
    fn is_marked(&self, cx: &Cx) -> bool {
        cx.frame.is_desk() && self.picture.near < Near::Head && !self.picture.is_free()
    }
}

/// How sure beaker is that a part is there. The title of a bird has the name, and how sure that is stands beside it.
fn how_sure(cx: &Cx, item: Item, part: Part) -> String {
    let birds = cx.collection.photos[item.photo].birds();
    let Some(bird) = item.bird.and_then(|bird| birds.get(bird)) else {
        return String::new();
    };
    let found = match part {
        Part::Head => bird.head,
        Part::Beak => bird.beak,
        Part::Eye => bird.eyes.first().copied(),
        Part::Bird | Part::Looks | Part::Points | Part::Bone(_) => None,
    };
    let text = found.map(|found| format!(", {} sure", percent(found.confidence)));
    text.unwrap_or_default()
}

/// The note that has more about a mark.
fn note_about(part: Part) -> usize {
    match part {
        Part::Bird => 0,
        Part::Head | Part::Beak | Part::Eye => 1,
        Part::Looks | Part::Points => 2,
        Part::Bone(_) => 3,
    }
}

impl Drawer for OnePhoto {
    fn controls(&mut self, cx: &Cx) -> (Vec<Verb>, Vec<Tab>) {
        (
            Vec::new(),
            cx.nav.photo().map_or(Vec::new(), |item| tabs(cx, item)),
        )
    }

    fn heading(&self, tab: usize, cx: &Cx) -> Option<String> {
        heading(cx, cx.nav.photo()?, tab)
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        self.open = Some(tab);
        let Some(item) = cx.nav.photo() else {
            return;
        };
        note(ui, cx, item, tab);
        if tab == 3 && cx.settings.layers.has(Layer::Bones) {
            let bones = self
                .traced(cx, item)
                .and_then(|traced| traced.bones.as_ref()?.as_ref().ok());
            if let Some(text) = bones.and_then(|bones| bones.missing.as_ref()) {
                say(ui, text, ink());
            }
        }
        let asked = self.asked.now().filter(|(bird, _)| *bird == item);
        if cx.frame.is_desk() && asked.is_some_and(|(_, mark)| note_about(mark.part) == tab) {
            // A line beside the note, which begins at its title.
            let heading = if tab == 0 { 0.0 } else { 26.0 };
            let place = ui.min_rect();
            let line = Rect::from_min_max(
                pos2(place.left() - 12.0, place.top() - heading),
                pos2(place.left() - 9.0, place.bottom()),
            );
            ui.painter().rect_filled(line, 0.0, ink());
        }
    }
}

/// `Right, 14° down`
fn tilt(angle: f32) -> String {
    let angle = angle.rem_euclid(360.0);
    let (side, down) = match angle {
        0.0..90.0 => ("Right", angle),
        90.0..270.0 => ("Left", 180.0 - angle),
        _ => ("Right", angle - 360.0),
    };
    match down {
        72.0.. => "Down".into(),
        ..=-72.0 => "Up".into(),
        -6.0..6.0 => side.into(),
        0.0.. => format!("{side}, {down:.0}° down"),
        _ => format!("{side}, {:.0}° up", -down),
    }
}

/// Nothing that beaker finds is certain, and a guess is not impossible.
pub fn percent(share: f32) -> String {
    match 100.0 * share {
        ..1.0 => "below 1%".into(),
        share => format!("{:.0}%", share.floor().min(99.0)),
    }
}

/// What beaker found, and what the owner decided, in a few words each.
fn tabs(cx: &Cx, item: Item) -> Vec<Tab> {
    let one = &cx.collection.photos[item.photo];
    let bird = item.bird.and_then(|bird| one.birds().get(bird));
    let none = || (String::from("–"), Tone::Any);
    let set = |text: String| (text, Tone::Set);
    let stars = |stars: u8| "★".repeat(stars.into());
    let values = [
        match cx.collection.name(item) {
            _ if cx.collection.own().names.contains_key(&item) => ("Yours".into(), Tone::Own),
            (Rank::Species, Some(name)) => set(format!("{} sure", percent(name.probability))),
            // How sure beaker is of the genus says nothing about the species.
            _ if bird.is_some_and(|bird| bird.species.is_some()) => set("Unsure".into()),
            _ => none(),
        },
        bird.and_then(|bird| bird.sharpness)
            .and_then(|judged| {
                let detail = |detail: f32| format!("detail {detail:.1}");
                judged.word().or(judged.sharpness.detail.map(detail))
            })
            .map_or_else(none, |text| set(capital(&text))),
        bird.and_then(|bird| bird.head?.angle_degrees)
            .map_or_else(none, |angle| set(tilt(angle))),
        bird.and_then(|bird| bird.body.pose)
            .map_or_else(none, |pose| set(Doing::of(Some(pose.name)).title().into())),
        typical::of(cx.collection, item).map_or_else(none, |traits| set(typical::weight(&traits))),
        one.record
            .taken
            .map_or_else(none, |taken| set(taken.format("%-d %b %Y").to_string())),
        match cx.collection.stars(item.photo) {
            Some(own) => (stars(own), Tone::Own),
            None => {
                let fate = cx.collection.fate(item.photo);
                fate.and_then(|fate| fate.stars)
                    .map_or_else(none, |count| set(stars(count)))
            }
        },
    ];
    let tabs = NOTES.into_iter().zip(values);
    tabs.map(|(name, (value, tone))| Tab { name, value, tone })
        .collect()
}

/// The title of a note on a computer, which says the most important already.
fn heading(cx: &Cx, item: Item, tab: usize) -> Option<String> {
    let one = &cx.collection.photos[item.photo];
    let bird = one.birds().get(item.bird?)?;
    Some(match tab {
        0 => String::new(),
        1 => {
            let judged = bird.sharpness.filter(|judged| judged.part == Class::Head);
            let word = judged.and_then(|judged| judged.word());
            word.map_or("The head".into(), |word| format!("The head is {word}"))
        }
        2 => match bird.head.and_then(|head| head.angle_degrees) {
            Some(angle) => format!("It looks {}", direction(angle)),
            None => "Where it looks".into(),
        },
        3 => match bird.body.pose {
            Some(pose) => format!("It is {}", pose.name),
            None => "What it is doing".into(),
        },
        4 => typical::title(cx.collection, item).into(),
        5 => "The photo".into(),
        _ => "Stars".into(),
    })
}

/// The content of a note.
fn note(ui: &mut Ui, cx: &mut Cx, item: Item, tab: usize) {
    let one = &cx.collection.photos[item.photo];
    let bird = item.bird.and_then(|bird| one.birds().get(bird));
    ui.spacing_mut().item_spacing.y = 3.0;
    if let Some(problem) = one.problem.as_ref().filter(|_| tab == 0) {
        say(
            ui,
            &format!("This photo could not be analyzed: {problem}"),
            red(),
        );
        return;
    }
    match (tab, bird) {
        (0, None) => {
            let text = match one.is_analyzed() {
                false => "Beaker has not looked at this photo yet.",
                true => "Beaker found no bird here. Small birds are easy to miss: there is a setting for them.",
            };
            say(ui, text, pencil());
        }
        (1..=4, None) => {}
        (0, Some(bird)) => names(ui, cx, item, bird),
        (1, Some(bird)) => sharp(ui, cx, item, bird),
        (2, Some(bird)) => looks(ui, cx, bird),
        (3, Some(bird)) => doing(ui, cx, item, bird),
        (4, Some(_)) => species(ui, cx, item),
        (5, _) => about(ui, cx, item),
        _ => rating(ui, cx, item),
    }
}

/// The name, and what else beaker thinks it can be. One touch corrects it. Everything that a touch changes is below these
/// guesses, so that they stay where they are.
fn names(ui: &mut Ui, cx: &mut Cx, item: Item, bird: &Bird) {
    let (rank, name) = cx.collection.name(item);
    let is_own = cx.collection.own().names.contains_key(&item);
    if cx.frame.is_desk() {
        let color = if is_own { blue() } else { ink() };
        let title = cx.collection.title_of(item);
        let painter = ui.painter();
        let long = painter.layout_no_wrap(title.clone(), serif(TITLE), color);
        // A long name is smaller and not in two lines.
        let size = (TITLE * (ui.available_width() / long.size().x).min(1.0)).floor();
        let title = RichText::new(title).font(serif(size)).color(color);
        ui.add(egui::Label::new(title.line_height(Some(29.0))).truncate());
    }
    let known = name.map(|name| name.scientific.as_str());
    let few = Vec::from_iter(guesses(bird).take(4));
    let is_certain = bird.species.as_ref().map(|answer| answer.rank) == Some(Rank::Species);
    // On a computer, the title has the only one already.
    if !(cx.frame.is_desk() && is_certain && few.len() == 1) {
        for guess in few {
            let is_it = known == Some(guess.scientific.as_str());
            let title = title_of(Rank::Species, Some(guess), true);
            let share = percent(guess.probability);
            if candidate(ui, &title, &share, is_it, is_own) && !is_it {
                let mut name = guess.clone();
                name.probability = 1.0;
                cx.act(Action::Name(vec![(item, Some(name))]));
            }
        }
    }
    if let Some(name) = name {
        // Then the link has the same middle as the text beside it.
        ui.spacing_mut().interact_size.y = widgets::touch_height(ui);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 16.0;
            ui.label(RichText::new(&name.scientific).font(italic(NAME)));
            // A phone says it in the tab.
            if cx.frame.is_desk() && (is_own || rank == Rank::Species) {
                let note = match is_own {
                    true => "named by you".into(),
                    false => format!("{} sure", percent(name.probability)),
                };
                ui.label(RichText::new(note).font(sans(BODY)).color(pencil()));
            }
            if let Some(family) = name.family() {
                if widgets::link(ui, &short(&family_title(family))).clicked() {
                    let step = Step::Family(family.scientific.into());
                    cx.act(Action::Visit(Place::Species, step));
                }
            }
        });
    }
    // The place decides between species that look alike.
    let place = cx.collection.photos[item.photo].record.location_source;
    let is_placeless = place == Some(LocationSource::Unknown) && !cx.has_examples;
    let may_help = rank != Rank::Species && is_placeless && !cx.settings.options.anywhere;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 22.0;
        if widgets::link(ui, "Another name…").clicked() {
            cx.act(Action::Show(Over::Name));
        }
        if is_own && widgets::link(ui, "Leave it to beaker").clicked() {
            cx.act(Action::Name(vec![(item, None)]));
        }
        if may_help && widgets::link(ui, "Say where it was taken").clicked() {
            cx.act(Action::ShowPlace);
        }
    });
}

/// The species that the bird may be, the most likely first.
pub fn guesses(bird: &Bird) -> impl Iterator<Item = &Name> {
    let guesses = bird.species.iter().flat_map(|answer| &answer.guesses);
    guesses.filter(|guess| guess.probability >= 0.01)
}

/// A name to choose. Returns whether it was touched.
fn candidate(ui: &mut Ui, title: &str, share: &str, is_chosen: bool, is_own: bool) -> bool {
    let height = widgets::touch_height(ui).max(34.0);
    let size = vec2(ui.available_width(), height);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter();
    if response.hovered() {
        painter.rect_filled(rect.expand2(vec2(6.0, 0.0)), 4.0, field());
    }
    let color = if is_chosen && is_own { blue() } else { ink() };
    let font = if is_chosen { bold(BODY) } else { sans(BODY) };
    let title_shown = widgets::elided(painter, title, font, color, rect.width() - 56.0);
    let at = pos2(rect.left(), rect.center().y - title_shown.size().y / 2.0);
    painter.galley(at, title_shown, color);
    let end = rect.right_center();
    painter.text(end, Align2::RIGHT_CENTER, share, sans(BODY), pencil());
    widgets::focus_ring(ui, &response, rect);
    let name = format!("{title}, {share}");
    response.widget_info(|| WidgetInfo::selected(egui::Role::RadioButton, true, is_chosen, &name));
    let hint = if is_chosen {
        "This is the name"
    } else {
        "Use this name"
    };
    response.on_hover_text(hint).clicked()
}

/// How sharp the head is, on a line from sharp to blurred, and on a computer the eye with all of its pixels.
fn sharp(ui: &mut Ui, cx: &mut Cx, item: Item, bird: &Bird) {
    let Some(own) = bird.sharpness.and_then(|judged| judged.sharpness.detail) else {
        say(
            ui,
            "Beaker cannot see the head well enough to say how sharp it is.",
            pencil(),
        );
        return;
    };
    if cx.frame.is_desk() {
        if let Some(sight) = cx.collection.sight(item) {
            let size = vec2(ui.available_width(), 112.0);
            let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
            ui.painter().rect_filled(rect, 0.0, field());
            let name = "The eye with all pixels of the photo";
            let scene = Scene {
                photo: item.photo,
                sight: Some(sight),
                is_series: true,
                beside: [None; 2],
                name,
            };
            crate::picture::still(ui, cx, rect, &scene, Near::Eye);
        }
        ui.add_space(8.0);
    }
    let [sharp, blurred] = sharpness::LIMITS.map(along);
    let size = vec2(ui.available_width(), 46.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter();
    let x = |share: f32| rect.left() + rect.width() * share / 100.0;
    let zones = [
        (0.0, sharp, ink()),
        (sharp, blurred, pencil()),
        (blurred, 100.0, rail()),
    ];
    for (from, to, color) in zones {
        let bar = Rect::from_min_max(
            pos2(x(from), rect.top() + 12.0),
            pos2(x(to) - 1.0, rect.top() + 20.0),
        );
        painter.rect_filled(bar, 0.0, color);
    }
    for (x, align, word) in [
        (rect.left(), Align2::LEFT_TOP, "sharp"),
        (rect.right(), Align2::RIGHT_TOP, "blurred"),
    ] {
        let at = pos2(x, rect.top() + 23.0);
        painter.text(at, align, word, sans(SMALL), pencil());
    }
    let at = pos2(x(along(own)), rect.top() + 16.0);
    let mark = Rect::from_center_size(at, vec2(4.0, 26.0));
    painter.rect_filled(mark.expand(2.0), 0.0, crate::style::ground());
    painter.rect_filled(mark, 0.0, ink());
    let name = format!("Detail {own:.1}");
    response.widget_info(|| WidgetInfo::labeled(egui::Role::Label, true, &name));
    let detail = |photo: usize| {
        let place = cx.collection.photos[photo].best_bird()?;
        let bird = &cx.collection.photos[photo].birds()[place];
        bird.sharpness?.sharpness.detail
    };
    let series = cx
        .collection
        .series_of(item.photo)
        .filter(|series| series.len() > 1);
    if let Some(series) = series {
        let more = series
            .iter()
            .filter(|photo| detail(**photo).is_some_and(|d| d > own));
        let text = match more.count() {
            0 => format!("It shows the most detail of the {} shots.", series.len()),
            k => format!("{k} of the {} shots show more detail.", series.len()),
        };
        say(ui, &text, ink());
    } else if !cx.frame.is_desk() {
        say(
            ui,
            "Measured in the middle of the head, at full size.",
            pencil(),
        );
    }
}

/// Where the bird looks, on a dial.
fn looks(ui: &mut Ui, cx: &mut Cx, bird: &Bird) {
    let head = bird.head.and_then(|head| head.angle_degrees);
    let body = bird.body.angle_degrees;
    let Some(angle) = head else {
        say(
            ui,
            "Beaker cannot see the head well enough to say where it looks.",
            pencil(),
        );
        return;
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 16.0;
        let side = if cx.frame.is_desk() { 84.0 } else { 104.0 };
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
        let (center, radius) = (rect.center(), side / 2.0 - 2.0);
        let painter = ui.painter();
        painter.circle(center, radius, field(), Stroke::NONE);
        for k in 0..12 {
            let along = parts::along(30.0 * k as f32);
            let inner = if k % 3 == 0 { 7.0 } else { 4.0 };
            let ends = [center + along * radius, center + along * (radius - inner)];
            painter.line_segment(ends, Stroke::new(1.0, pencil()));
        }
        for (angle, long, stroke) in [
            (body, 0.56, Stroke::new(2.0, pencil())),
            (Some(angle), 0.78, Stroke::new(3.0, ink())),
        ] {
            let Some(angle) = angle else {
                continue;
            };
            let along = parts::along(angle);
            let (tip, side) = (center + along * long * radius, along.rot90());
            painter.line_segment([center - along * 0.3 * radius, tip], stroke);
            let wings = [side, -side].map(|side| tip - along * 9.0 + side * 6.0);
            painter.add(egui::Shape::line(vec![wings[0], tip, wings[1]], stroke));
        }
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            say(ui, &format!("Head: {}", tilt(angle).to_lowercase()), ink());
            if let Some(body) = body {
                say(
                    ui,
                    &format!("Body: {}", tilt(body).to_lowercase()),
                    pencil(),
                );
            }
            if widgets::link(ui, "Others like this").clicked() {
                let mut filter = cx.query.filter.clone();
                filter.looks = Some([angle - 30.0, angle + 30.0].map(|a| a.rem_euclid(360.0)));
                cx.act(Action::Filter(filter));
                cx.act(Action::Home(Place::Photos));
            }
        });
    });
}

fn doing(ui: &mut Ui, cx: &Cx, item: Item, bird: &Bird) {
    let sure = |confidence: f32| format!("{} sure", percent(confidence));
    // On a computer, the heading says what it is doing.
    let text = match bird.body.pose {
        Some(pose) if cx.frame.is_desk() => format!("Beaker is {}.", sure(pose.confidence)),
        Some(pose) => format!("The bird is {} ({}).", pose.name, sure(pose.confidence)),
        None => "Beaker cannot tell.".into(),
    };
    say(ui, &text, ink());
    if let Some(habitat) = cx.collection.photos[item.photo].record.habitat {
        let text = format!("Habitat: {} ({}).", habitat.name, sure(habitat.confidence));
        say(ui, &text, ink());
    }
    let photo = &cx.collection.photos[item.photo];
    let own = item.bird.zip(photo.size());
    if let Some(text) = own.and_then(|(own, size)| missing(photo.birds(), own, size)) {
        say(ui, text, ink());
    }
}

/// Why a part of this one of the birds may be missing.
fn missing(birds: &[Bird], own: usize, size: [u32; 2]) -> Option<&'static str> {
    /// It touches the edge if less than this fraction of the photo is between them, like `EDGE` in `view/collages/cast.rs`.
    const EDGE: f32 = 0.005;
    /// Birds may hide each other if this fraction of the box is also in that of another one.
    const SHARED: f32 = 0.1;
    let (bbox, [width, height]) = (birds[own].body.bbox, size.map(|side| side as f32));
    let room = [bbox.x1, bbox.y1, width - bbox.x2, height - bbox.y2];
    if room.iter().any(|room| *room < EDGE * width.max(height)) {
        return Some("It touches the edge of the photo, so a part of it may be missing.");
    }
    let mut others = birds.iter().enumerate().filter(|(k, _)| *k != own);
    others
        .any(|(_, other)| other.body.bbox.intersection(&bbox) > SHARED * bbox.area())
        .then_some("Another bird is so close that it may hide a part of this one.")
}

/// What is typical of the species, which the photo may not show.
fn species(ui: &mut Ui, cx: &Cx, item: Item) {
    let Some(traits) = typical::of(cx.collection, item) else {
        let text = match crate::names::has_families() {
            true => "Beaker does not know which species it is.",
            false => "Beaker has not loaded this yet.",
        };
        say(ui, text, pencil());
        return;
    };
    let size = format!(
        "About {}, wingspan {:.0} cm",
        typical::weight(&traits),
        traits.wingspan()
    );
    say(ui, &size, ink());
    for line in typical::lines(&traits) {
        say(ui, line, ink());
    }
    let source = "From a table about all species, not from this photo.";
    ui.label(RichText::new(source).font(sans(SMALL)).color(pencil()));
}

fn about(ui: &mut Ui, cx: &Cx, item: Item) {
    let one = &cx.collection.photos[item.photo];
    let record = &one.record;
    let mut lines = Vec::new();
    lines.extend(
        record
            .taken
            .map(|taken| taken.format("%B %-d, %Y, %H:%M").to_string()),
    );
    let size = one.size().map(|[width, height]| {
        let millions = f64::from(width) * f64::from(height) / 1e6;
        format!("{width} × {height} pixels, {millions:.0} MP")
    });
    lines.extend(size);
    lines.extend(record.focal_mm.map(|focal| format!("{focal:.0} mm")));
    let quality = record.quality;
    lines.extend(quality.map(|quality| format!("Technical quality {quality:.0} of 100")));
    lines.iter().for_each(|line| say(ui, line, ink()));
    let example = examples::at(&one.source.path).filter(|_| cx.has_examples);
    if let Some(example) = example {
        let text = format!("Photo by {}, {}", example.author, example.license);
        if widgets::link(ui, &text).clicked() {
            ui.ctx().open_url(OpenUrl::new_tab(&example.source));
        }
    }
    let name = RichText::new(one.file_name())
        .font(sans(SMALL))
        .color(pencil());
    ui.add(egui::Label::new(name).wrap());
}

fn rating(ui: &mut Ui, cx: &mut Cx, item: Item) {
    let own = cx.collection.stars(item.photo);
    let proposed = cx.collection.fate(item.photo).and_then(|fate| fate.stars);
    let count = own.or(proposed).unwrap_or(0);
    let width = ui.available_width().min(320.0);
    if let Some(k) = widgets::stars(ui, count, own.is_some(), width) {
        cx.act(Action::Rate(vec![item.photo], Some(k)));
    }
    match (own, proposed) {
        (Some(_), _) => {
            if widgets::link(ui, "Leave the stars to beaker").clicked() {
                cx.act(Action::Rate(vec![item.photo], None));
            }
        }
        (None, Some(_)) => say(
            ui,
            if cx.frame.is_desk() {
                "Beaker's choice"
            } else {
                "Beaker's choice. Touch a star to decide yourself."
            },
            pencil(),
        ),
        (None, None) => say(ui, "Photos with 3 stars or more are kept.", pencil()),
    }
}

fn say(ui: &mut Ui, text: &str, color: Color32) {
    let text = RichText::new(text).font(sans(BODY)).color(color);
    ui.add(egui::Label::new(text.line_height(Some(21.0))).wrap());
}

pub fn capital(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().map(|first| first.to_uppercase().to_string());
    first.unwrap_or_default() + letters.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directions_are_said_as_people_say_them() {
        let all = [0.0, 14.0, 128.6, 210.0, 268.0, 350.0].map(tilt);
        let expected = [
            "Right",
            "Right, 14° down",
            "Left, 51° down",
            "Left, 30° up",
            "Up",
            "Right, 10° up",
        ];
        assert_eq!(all, expected);
    }

    #[test]
    fn birds_at_the_edge_or_behind_others_may_miss_a_part() {
        let at = |x: f32, y: f32| {
            let mut bird = crate::collection::tests::bird(None, 10.0, 0.0);
            bird.body.bbox = beaker::geometry::BBox::new(x, y, x + 100.0, y + 100.0);
            bird
        };
        let size = [600, 400];
        let says = |birds: &[Bird], word: &str| {
            missing(birds, 0, size).is_some_and(|text| text.contains(word))
        };
        assert_eq!(
            missing(&[at(200.0, 200.0), at(310.0, 200.0)], 0, size),
            None
        );
        assert!(says(&[at(200.0, 200.0), at(280.0, 200.0)], "Another bird"));
        for (x, y) in [(1.0, 200.0), (200.0, 2.0), (498.0, 200.0), (200.0, 300.0)] {
            assert!(says(&[at(x, y)], "edge"));
        }
    }
}
