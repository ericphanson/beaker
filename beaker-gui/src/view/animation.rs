//! What a collage whose birds move has beside a still one: the knobs for the motions, the joints that somebody can correct, the
//! reasons for what birds do, and the files. The studio finds the joints, bends the birds ahead of time and makes the files.
//! `docs/development/animation.md` explains how.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use beaker::collage::{Bird, Place, Point};
use beaker_animation::scene::explain::{beside_all, texts, Still, Tag};
use beaker_animation::{Bone, Fix, Joint, Reason, Source};
use egui::epaint::Mesh;
use egui::{
    pos2, vec2, Color32, CursorIcon, Key, Pos2, Rect, Response, RichText, Role, Sense, Shape,
    Stroke, TextureId, Ui, Vec2, WidgetInfo,
};

use super::panels::chip;
use super::{pill, quiet, Collages};
use crate::bones;
use crate::collage::animation::{FileKind, Make, Motion, Move, Pace, MOST};
use crate::collage::studio::scene::Sheet;
use crate::collage::studio::{film, Order as Any};
use crate::collage::{self, Choice};
use crate::sheets::collage::can_share;
use crate::style::{blue, bold, paper, sans, BODY};
use crate::view::{Action, Cx, Verb};
use crate::why;
use crate::widgets::{self, knob, row, Button, Icon, Look, Segmented, Turned, KNOB};

/// A joint is taken by a finger or a mouse that is so close to it, in points.
const REACH: f32 = 28.0;
/// The room around a bird that beats its wings, in units.
const BEAT: f32 = 0.15;
/// How far a joint goes with an arrow key, in units of the bird.
const STEP: f32 = 0.02;
/// The radius of the button that plays a paused animation, in points.
const PLAY: f32 = 28.0;
/// How long a hint stays, in seconds.
const HINT: f64 = 4.0;
/// How long the pointer stays on a bird before its reasons appear, in seconds.
const STAY: f64 = 0.15;

/// Bends the picture of a bird. It gets the number of the bird, its texture, which area that shows in units of the bird, and
/// where a point of the bird is on the screen.
pub type Bend<'a> = &'a dyn Fn(u32, TextureId, [f32; 4], &dyn Fn(Point) -> Pos2) -> Option<Mesh>;

#[derive(Default)]
pub struct Animation {
    /// Until somebody touches the button, this is what the system asks for.
    is_paused: Option<bool>,
    /// The seat of the bird whose joints a person corrects, as long as it is held.
    corrected: Option<u32>,
    /// The joint that is dragged, and how far it was from the finger.
    drag: Option<(Joint, egui::Vec2)>,
    gif: Option<Gif>,
    /// The number of the last GIF.
    number: u64,
    /// The tags of the birds, and what their places depend on. `None` while the birds fly to other places.
    tags: Tags,
    /// The bird under the pointer, and since when.
    pointed: (Option<u32>, f64),
    /// Since when there was each hint over the picture, see `Collages::hint`.
    hints: [Option<f64>; 3],
}

/// A knob of the tab "Motion".
struct Dial {
    name: &'static str,
    /// Its marks are at the same distance from each other.
    marks: &'static [f32],
    part: fn(&mut Motion) -> &mut f32,
}

/// Long names are not beside each other. The last one is only there if something moves in the wind.
const DIALS: [Dial; 4] = [
    Dial {
        name: "How often",
        marks: &[0.0, 0.5, 1.0, 2.0, 5.0, 10.0],
        part: |motion| &mut motion.lively.often,
    },
    Dial {
        name: "Speed",
        marks: &[0.25, 0.5, 1.0, 2.0],
        part: |motion| &mut motion.lively.speed,
    },
    Dial {
        name: "How much",
        marks: &[0.0, 0.5, 1.0, 1.5],
        part: |motion| &mut motion.lively.much,
    },
    Dial {
        name: "Wind",
        marks: &[0.0, 0.5, 1.0, 2.0, 3.0],
        part: |motion| &mut motion.wind,
    },
];

impl Dial {
    /// Where a value is, from 0 to the number of the last mark.
    fn place(&self, value: f32) -> f32 {
        let pairs = self.marks.windows(2);
        let part = |pair: &[f32]| ((value - pair[0]) / (pair[1] - pair[0])).clamp(0.0, 1.0);
        pairs.map(part).sum()
    }

    /// The round value at a place.
    fn value(&self, place: f32) -> f32 {
        let last = (place as usize).min(self.marks.len() - 2);
        let [from, to] = [self.marks[last], self.marks[last + 1]];
        let value = from + (to - from) * (place - last as f32);
        let parts = match value {
            ..0.5 => 100.0,
            ..=2.0 => 20.0,
            ..=3.0 => 10.0,
            _ => 2.0,
        };
        (value * parts).round() / parts
    }
}

struct Tags {
    all: Option<Vec<Tag>>,
    birds: Vec<(Place, Vec<String>)>,
    canvas: Rect,
}

impl Default for Tags {
    fn default() -> Self {
        Self {
            all: None,
            birds: Vec::new(),
            canvas: Rect::NOTHING,
        }
    }
}

/// A GIF, or another file with the animation, that is made or ready.
struct Gif {
    number: u64,
    kind: FileKind,
    of: Shown,
    /// The studio begins as soon as it has planned how the birds move.
    is_ordered: bool,
    share: f32,
    done: Option<Result<Arc<Vec<u8>>, String>>,
}

/// What a GIF shows: what a person has chosen, the birds, and whether it has bones and tags. A GIF stays when a phone is turned.
type Shown = (Choice, BTreeMap<u32, u32>, bool);

impl Animation {
    /// Somebody who has started an animation on a device that is set to reduce motion wants the next ones to play, too.
    pub fn begin(&mut self, plays: bool) {
        self.is_paused = (plays && crate::is_calm()).then_some(false);
    }

    pub fn is_paused(&self) -> bool {
        self.is_paused.unwrap_or_else(crate::is_calm)
    }

    /// The bird under the pointer, once that has stayed on it for a moment. `bird` is the one that is there now.
    pub fn rests_on(&mut self, ui: &Ui, response: &Response, bird: Option<u32>) -> Option<u32> {
        let time = ui.input(|input| input.time);
        // A finger selects the bird.
        let is_pointer = response.contains_pointer() && !ui.input(|input| input.any_touches());
        let hovered = bird.filter(|_| is_pointer);
        if self.pointed.0 != hovered {
            self.pointed = (hovered, time);
        }
        // On the way of the pointer across the picture, nothing appears.
        let left = self.pointed.1 + STAY - time;
        if hovered.is_some() && left > 0.0 {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f64(left));
        }
        hovered.filter(|_| left <= 0.0)
    }

    /// Takes an answer about the file that is made.
    pub fn take_film(&mut self, answer: film::Answer, bytes: Option<Vec<u8>>) {
        let (film::Answer::Share { number, .. } | film::Answer::Done { number, .. }) = answer;
        let Some(gif) = self.gif.as_mut().filter(|gif| gif.number == number) else {
            return;
        };
        match answer {
            film::Answer::Share { share, .. } => gif.share = share,
            film::Answer::Done { result, .. } => {
                gif.done = Some(result.map(|()| bytes.unwrap_or_default().into()));
            }
        }
    }

    /// The studio has to be opened again, and does not know anything any more. Returns whether it was making a GIF. A phone
    /// may not have enough memory for that.
    pub fn forget(&mut self) -> bool {
        let mut gif = self.gif.take();
        let unfinished = gif.as_mut().filter(|gif| gif.done.is_none());
        let has_failed = unfinished.map(|gif| gif.done = Some(Err(super::STOPPED.into())));
        *self = Self {
            is_paused: self.is_paused,
            number: self.number,
            hints: self.hints,
            gif,
            ..Self::default()
        };
        has_failed.is_some()
    }
}

/// What a joint is called.
fn title(joint: Joint) -> &'static str {
    match joint {
        Joint::Body => "Middle of the body",
        Joint::Head => "Head",
        Joint::Bill => "Tip of the bill",
        Joint::Neck => "Neck",
        Joint::TailBase => "Base of the tail",
        Joint::TailTip => "Tip of the tail",
        Joint::Hip(_) => "Hip",
        Joint::Ankle(_) => "Ankle",
        Joint::Foot(_) => "Foot",
        Joint::Shoulder(_) => "Shoulder",
        Joint::Wrist(_) => "Wrist of the wing",
        Joint::WingTip(_) => "Tip of the wing",
    }
}

/// Where a button covers as little as possible of the birds. If there are several such places, it is the first of these: the
/// middle, the middle of the lower edge, and the corners.
fn free_place(canvas: Rect, birds: &[Rect]) -> Pos2 {
    let inner = canvas.shrink(PLAY + 12.0);
    let places = [
        inner.center(),
        inner.center_bottom(),
        inner.left_bottom(),
        inner.right_bottom(),
        inner.left_top(),
        inner.right_top(),
    ];
    let covered = |center: &Pos2| {
        let button = Rect::from_center_size(*center, Vec2::splat(2.0 * PLAY));
        let areas = birds.iter().map(|bird| button.intersect(*bird));
        let areas = areas.filter(|area| area.is_positive());
        areas.map(|area| area.area() as u32).sum::<u32>()
    };
    places
        .into_iter()
        .min_by_key(covered)
        .unwrap_or(canvas.center())
}

impl Collages {
    pub fn is_paused(&self) -> bool {
        self.animation.is_paused()
    }

    pub(super) fn make_animation(&mut self, make: Make) {
        let animation = &mut self.animation;
        match make {
            Make::Play => animation.is_paused = Some(!animation.is_paused()),
            Make::Pace(pace) => self.commit(|choice| choice.recipe.motion.pace = Some(pace)),
            Make::Arrange => self.commit(|choice| choice.arranged += 1),
            Make::File(kind) => {
                animation.number += 1;
                let number = animation.number;
                self.animation.gif = self.now_shown().map(|of| Gif {
                    number,
                    kind,
                    of,
                    is_ordered: false,
                    share: 0.0,
                    done: None,
                });
            }
            Make::NoFile => {
                if let Some(live) = &self.live {
                    live.order(Any::Film(None));
                }
                self.animation.gif = None;
            }
        }
    }

    /// What a GIF of this moment shows. `None` while that is not finished.
    pub(super) fn now_shown(&self) -> Option<Shown> {
        let is_scene = self.kind().has_ground();
        let scene = self.scenes.finished(is_scene);
        let is_there = match is_scene {
            true => scene.is_some(),
            false => self.sheet().is_some() && !self.is_waiting(),
        };
        // With their joints, the birds move in other ways.
        let is_there = is_there && self.cut().is_none() && self.has_joints();
        let choice = || Choice {
            // What beaker decides by itself can also be about other designs.
            decided: Default::default(),
            ..self.choice.clone()
        };
        let birds = || self.ready().into_iter().collect();
        let is_explained = scene.is_some_and(|(_, is_explained)| is_explained);
        is_there.then(|| (choice(), birds(), is_explained))
    }

    /// What the collage on the screen depends on while its birds move. `None` if they don't, or if another picture is coming.
    pub(super) fn sheet(&self) -> Option<Sheet> {
        let (number, _, asked) = self.ordered.as_ref()?;
        let arranged = self.stage.arranged.as_ref()?;
        let is_there = *number == arranged.number && asked.plan.print.is_none();
        // While a joint is dragged, or a knob is turned, they move as before.
        let before = self.before.as_ref().map(|(choice, _)| choice);
        let moves = is_there && self.moves();
        moves.then(|| Sheet {
            picture: *number,
            fixes: before.unwrap_or(&self.choice).fixes.clone(),
            how: self.motion().how(),
        })
    }

    /// What a file of a scene or of birds that move is called, without its ending, and which kinds there are. There is no name while
    /// there is nothing to save.
    pub fn film_to_save(&self) -> (Option<String>, &'static [FileKind]) {
        let kinds = match (self.kind().has_ground(), self.moves()) {
            (true, true) => &FileKind::ALL[..],
            (true, false) => &FileKind::ALL[..1],
            (false, _) => &FileKind::ALL[1..],
        };
        let name = (self.now_shown()).map(|_| self.file_name(self.kind()));
        (name, kinds)
    }

    pub(super) fn pace(&self) -> Pace {
        self.choice.recipe.pace(self.kind())
    }

    pub fn moves(&self) -> bool {
        self.pace() != Pace::Still
    }

    /// Whether the studio plans what the birds do. Everything else is a single picture.
    pub(super) fn has_set(&self) -> bool {
        self.moves() || self.kind().has_ground()
    }

    /// Whether everything stays as it is on the screen.
    pub fn is_at_rest(&self) -> bool {
        self.is_paused() || !self.moves()
    }

    /// The bird whose joints a person corrects, if it is on the canvas.
    pub(super) fn corrected_bird(&self) -> Option<u32> {
        let is_held = self.held.is_some() && self.held == self.animation.corrected;
        self.held_bird().filter(|_| is_held && self.moves())
    }

    /// Whoever lets go of a bird is done with its joints.
    pub(super) fn forget_joints(&mut self) {
        let corrected = &mut self.animation.corrected;
        corrected.take_if(|seat| self.held != Some(*seat));
    }

    /// The name of the joint that a person drags.
    pub(super) fn dragged_joint(&self) -> Option<&'static str> {
        self.animation.drag.map(|(joint, _)| title(joint))
    }

    /// How much of a file is made, as long as it is not finished.
    pub(super) fn share_of_gif(&self) -> Option<f32> {
        let gif = self.animation.gif.as_ref();
        gif.filter(|gif| gif.done.is_none()).map(|gif| gif.share)
    }

    pub(super) fn play_verb(&self) -> Option<Verb> {
        let (name, icon) = match self.is_paused() {
            true => ("Play", Icon::Play),
            false => ("Pause", Icon::Pause),
        };
        let play = Action::Make(collage::Make::Animate(Make::Play));
        let play = Verb::new(name, play).key(Key::Space, "Space");
        self.moves().then(|| play.symbol(icon, false))
    }

    /// What can be done with the file that somebody wants. `None` if there is none.
    pub(super) fn gif_verbs(&self) -> Option<Vec<Verb>> {
        let gif = self.animation.gif.as_ref()?;
        let noun = gif.kind.noun();
        let close = Action::Make(collage::Make::Animate(Make::NoFile));
        let close = |text: &str| Verb::new(text, close.clone());
        let bytes = match &gif.done {
            None => {
                let text = format!("Making the {noun}: {:.0}%", 100.0 * gif.share);
                return Some(vec![Verb::Say(text), Verb::Space, close("Stop")]);
            }
            Some(Err(_)) => {
                let text = format!("The {noun} could not be made");
                return Some(vec![Verb::Say(text), Verb::Space, close("Close")]);
            }
            Some(Ok(bytes)) => bytes,
        };
        let name = format!("{}.{}", self.file_name(self.kind()), gif.kind.extension());
        let (mime, size) = (gif.kind.mime(), bytes.len() as f64 / 1e6);
        let can_share = can_share(&name, mime);
        let give = |text: &str, is_shared: bool| {
            let act = Action::Give(name.clone(), mime, bytes.clone(), is_shared);
            Verb::new(text, act)
        };
        let mut verbs = vec![
            Verb::Say(format!("{size:.1} MB")),
            Verb::Space,
            close("Close").look(Look::Bare),
        ];
        let text = match cfg!(target_arch = "wasm32") {
            true => "Download",
            false => "Save…",
        };
        if can_share {
            let share = give("Share…", true).look(Look::Main);
            verbs.extend([give("Download", false), share]);
        } else {
            verbs.push(give(text, false).look(Look::Main));
        }
        Some(verbs)
    }

    /// The bird that is selected, if it is on the canvas.
    pub(super) fn held_bird(&self) -> Option<u32> {
        self.held_seat()?.shown
    }

    pub(super) fn undo_verbs(&self, cx: &Cx) -> Vec<Verb> {
        let make = |text: &str, make| Verb::new(text, Action::Make(make)).look(Look::Bare);
        let undo = make("Undo", collage::Make::Undo).symbol(Icon::Undo, false);
        let undo = undo.enabled(!self.past.is_empty());
        let redo = make("Redo", collage::Make::Redo);
        let redo = (cx.frame.is_desk() && !self.future.is_empty()).then_some(redo);
        [undo].into_iter().chain(redo).collect()
    }

    /// Has the GIF made that somebody wants. One of something else is not wanted any more.
    pub(super) fn look_at_gif(&mut self) {
        let gif = self.animation.gif.as_ref();
        // That it failed can still be read.
        let Some(gif) = gif.filter(|gif| !matches!(gif.done, Some(Err(_)))) else {
            return;
        };
        if !self.has_set() || self.now_shown().is_some_and(|now| now != gif.of) {
            return self.make_animation(Make::NoFile);
        }
        let planned = self.scenes.finished(self.kind().has_ground());
        let (Some(live), Some((of, is_explained))) = (&self.live, planned) else {
            return;
        };
        if let Some(gif) = self.animation.gif.as_mut().filter(|gif| !gif.is_ordered) {
            gif.is_ordered = true;
            live.order(Any::Film(Some(film::Order {
                number: gif.number,
                kind: gif.kind,
                of,
                is_explained,
                size: self.size,
            })));
        }
    }

    /// While the animation is paused, there is a button on it, as on a video. If something is held, it would be in the way, and there
    /// is still the one in the bar. It comes after the last bird, so that it stays where it is. `area_of` is where a bird is.
    pub(super) fn offer_to_play(
        &self,
        ui: &Ui,
        cx: &mut Cx,
        canvas: Rect,
        area_of: impl Fn(u32) -> Option<Rect>,
    ) {
        let is_busy = self.held.is_some() || cx.status.wait.is_on() || !cx.nav.steps().is_empty();
        if !self.moves() || !self.is_paused() || is_busy {
            return;
        }
        let birds = self.ready().into_iter();
        let birds = Vec::from_iter(birds.filter_map(|(_, bird)| area_of(bird)));
        let (center, text) = (free_place(canvas, &birds), "Play the animation");
        let button = Rect::from_center_size(center, Vec2::splat(2.0 * PLAY));
        // The bar has the same button for the keyboard.
        let response = ui.interact(button, ui.scope_id().with("play"), Sense::CLICK);
        response.widget_info(|| WidgetInfo::labeled(Role::Button, true, text));
        let painter = ui.painter().with_clip_rect(canvas);
        let plate = match response.hovered() {
            true => why::PLATE.to_opaque(),
            false => why::PLATE,
        };
        painter.circle_filled(center, PLAY, plate);
        let corners = [(-0.28, -0.45), (0.5, 0.0), (-0.28, 0.45)];
        let corners = corners.map(|(x, y)| center + PLAY * vec2(x, y));
        painter.add(Shape::convex_polygon(
            corners.to_vec(),
            Color32::WHITE,
            Stroke::NONE,
        ));
        if response.on_hover_cursor(CursorIcon::PointingHand).clicked() {
            cx.act(Action::Make(collage::Make::Animate(Make::Play)));
        }
    }

    pub(super) fn draw_bones(&self, ui: &Ui, canvas: Rect, birds: &[Vec<Bone>]) {
        let painter = ui.painter().with_clip_rect(canvas);
        for bones in birds {
            let ends = bones.iter().flat_map(|bone| bone.ends);
            let ends = Vec::from_iter(ends.map(|end| pos2(end.at.x, end.at.y)));
            let size = Rect::from_points(&ends).size().length();
            bones::draw_rig(&painter, bones, size, |at| pos2(at.x, at.y));
        }
    }

    /// Why a bird moves as it does.
    fn reasons(&self, bird: u32) -> Option<&[Reason]> {
        let reasons = self.scenes.reasons(Some(bird));
        (!reasons.is_empty()).then_some(reasons)
    }

    /// Draws a tag beside each bird, and the reasons for the motions of the one under the pointer. Those of the bird that is
    /// selected are in the drawer.
    pub(super) fn explain(&mut self, ui: &Ui, cx: &Cx, canvas: Rect, response: &Response) {
        let now = self.stage.places().iter();
        let now = now.filter_map(|place| Some((*place, texts(self.reasons(place.bird as u32)?))));
        let now = Vec::from_iter(now);
        let tags = &self.animation.tags;
        if (&tags.birds, tags.canvas) != (&now, canvas) {
            self.animation.tags = Tags {
                all: None,
                birds: now,
                canvas,
            };
            ui.ctx().request_repaint();
        } else if tags.all.is_none() {
            self.animation.tags.all = Some(self.find_tags(ui, canvas, &now));
        }
        let at = ui.input(|input| input.pointer.hover_pos());
        let hovered = at.and_then(|at| self.stage.bird_at(&self.cast.birds, at));
        let hovered = self.animation.rests_on(ui, response, hovered);
        let asked = hovered.filter(|bird| Some(*bird) != self.held_bird());
        let painter = ui.painter().with_clip_rect(canvas.expand(1.0));
        for tag in self.animation.tags.all.iter().flatten() {
            why::tag(&painter, on_screen(canvas, tag), &tag.lines.concat(), 1.0);
        }
        let Some((bird, reasons)) = asked.and_then(|bird| Some((bird, self.reasons(bird)?))) else {
            return;
        };
        if let Some(area) = self.stage.area_of(&self.cast.birds, bird) {
            let title = cx.collection.title_of(self.cast.item(bird));
            let room = ui.ctx().content_rect().shrink(8.0);
            why::beside(ui, area, room, &title, reasons);
        }
    }

    /// Either all birds have a tag or none has.
    fn find_tags(&self, ui: &Ui, canvas: Rect, birds: &[(Place, Vec<String>)]) -> Vec<Tag> {
        type Area = beaker::collage::Rect;
        let all = &self.cast.birds;
        let on_canvas = |at: Pos2| Point::new(at.x - canvas.left(), at.y - canvas.top());
        let still = Vec::from_iter(birds.iter().map(|(place, texts)| {
            let corners = place.bounds(&all[place.bird]).corners();
            let corners = corners.map(|at| on_canvas(self.stage.to_screen(canvas, at)));
            Still {
                texts: texts.clone(),
                area: Area::around(corners),
            }
        }));
        let size = |text: &str| {
            let size = why::size(ui.painter(), text);
            Point::new(size.x, size.y)
        };
        let distance = |bird: usize, at: Point| {
            let (at, place) = (canvas.min + vec2(at.x, at.y), &birds[bird].0);
            let own = self.scenes.jointed(place.bird as u32);
            let beats = own.is_some_and(|own| own.flaps);
            let room = if beats { BEAT } else { 0.0 };
            self.stage.distance(all, place, room, canvas, at)
        };
        // The joints of some birds are still to come.
        let places = self.stage.places().iter();
        let all_birds = places.filter(|place| !self.is_decoration(place.bird as u32));
        if still.len() < all_birds.count() {
            return Vec::new();
        }
        let whole = Point::new(canvas.width(), canvas.height());
        beside_all(whole, &still, size, distance)
    }

    /// The joints of a bird, and where they are: as it moves, or as a person drags them.
    fn joints(&self, bird: u32) -> Vec<(Joint, Point)> {
        let mut joints = self.scenes.joints(bird);
        if let Some(fix) = self.choice.fixes.get(&bird) {
            // The studio needs a moment to follow a finger.
            for (joint, at) in &mut joints {
                *at = fix
                    .get(*joint)
                    .filter(|_| self.before.is_some())
                    .unwrap_or(*at);
            }
        }
        joints
    }

    /// Selects birds, and moves joints.
    pub(super) fn touch_joints(&mut self, ui: &Ui, response: &Response, canvas: Rect) {
        let (origin, at, is_down) = ui.input(|input| {
            let pointer = &input.pointer;
            (
                pointer.press_origin(),
                pointer.interact_pos(),
                pointer.any_down(),
            )
        });
        let bird = self.held_bird();
        let place = bird.and_then(|bird| self.stage.place(bird));
        if let Some((joint, off)) = self.animation.drag {
            let Some((bird, place)) = bird.zip(place).filter(|_| is_down) else {
                self.animation.drag = None;
                return self.commit(|_| {});
            };
            // Who only touches it does not want to move it.
            let has_moved = |at: &Pos2| origin.is_some_and(|origin| at.distance(origin) > 3.0);
            if let Some(at) = at.filter(|at| self.before.is_some() || has_moved(at)) {
                let own = place
                    .frame()
                    .to_bird(self.stage.to_canvas(canvas, at + off));
                self.begin();
                self.put_joint(bird, joint, own);
            }
            return;
        }
        if let Some((bird, place)) = bird.zip(place) {
            let joints = self.joints(bird);
            let on_screen = |at: Point| self.stage.to_screen(canvas, place.frame().to_canvas(at));
            let joints = joints.into_iter().map(|(joint, at)| (joint, on_screen(at)));
            let joints = Vec::from_iter(joints);
            let is_pressed = response.is_pointer_button_down_on();
            if let Some(origin) = origin.filter(|_| is_pressed) {
                let away = |(_, at): &(Joint, Pos2)| at.distance(origin);
                let nearest = joints.iter().min_by(|a, b| away(a).total_cmp(&away(b)));
                if let Some((joint, at)) = nearest.filter(|joint| away(joint) < REACH) {
                    self.animation.drag = Some((*joint, *at - origin));
                    return;
                }
            }
            self.press_joints(ui, bird, &joints);
        }
        if response.clicked() {
            let seat = self.seat_at(at).filter(|seat| !self.is_decoration(*seat));
            self.held = if seat == self.held { None } else { seat };
            self.answer(ui, at);
        }
    }

    /// Joints can also be reached with the keyboard, and moved with its arrows.
    fn press_joints(&mut self, ui: &Ui, bird: u32, joints: &[(Joint, Pos2)]) {
        for (joint, at) in joints {
            let id = ui.scope_id().with((bird, joint));
            let place = Rect::from_center_size(*at, vec2(26.0, 26.0));
            let response = ui.interact(place, id, Sense::focusable_noninteractive());
            response.widget_info(|| WidgetInfo::labeled(Role::Slider, true, title(*joint)));
            widgets::focus_ring(ui, &response, place);
            let right = widgets::steps(ui, &response, [Key::ArrowLeft], [Key::ArrowRight]);
            let down = widgets::steps(ui, &response, [Key::ArrowUp], [Key::ArrowDown]);
            if (right, down) != (0.0, 0.0) {
                let own = self.scenes.jointed(bird);
                let joints = own.into_iter().flat_map(|own| &own.joints);
                let known = joints.copied().find(|own| own.joint == *joint);
                if let Some(known) = known {
                    let to = known.at + Point::new(right, down) * STEP;
                    self.begin();
                    self.put_joint(bird, *joint, to);
                    self.commit(|_| {});
                }
            }
        }
    }

    /// Joints stay in the box around the bird.
    fn put_joint(&mut self, bird: u32, joint: Joint, at: Point) {
        let bounds = self.cast.birds.get(bird as usize).map(upright);
        let at = bounds.map_or(at, |bounds| {
            Point::new(
                at.x.clamp(bounds.left, bounds.right),
                at.y.clamp(bounds.top, bounds.bottom),
            )
        });
        self.choice.fixes.entry(bird).or_default().set(joint, at);
    }

    /// Draws the joints of the selected bird.
    pub(super) fn show_joints(&self, ui: &Ui, canvas: Rect, bird: u32) {
        let own = self.scenes.jointed(bird);
        let Some((place, own)) = self.stage.place(bird).zip(own) else {
            return;
        };
        let joints = self.joints(bird);
        let answer = self.stage.answer(ui.ctx(), bird, &place);
        let on_screen = |at: Point| {
            let at = self.stage.to_screen(canvas, place.frame().to_canvas(at));
            answer.map_or(at, |(stir, pivot, height)| stir.at(at, pivot, height))
        };
        let painter = ui.painter().with_clip_rect(canvas.expand(8.0));
        let bones = self.scenes.bones(bird).into_iter().map(|bone| {
            bone.ends.map(|end| {
                let dragged = joints.iter().find(|(joint, _)| *joint == end.joint);
                on_screen(dragged.map_or(end.at, |(_, at)| *at))
            })
        });
        let bones = Vec::from_iter(bones);
        for (width, color) in [(4.5_f32, paper()), (2.0, blue())] {
            for bone in &bones {
                painter.line_segment(*bone, Stroke::new(width, color));
            }
        }
        for ((_, at), end) in joints.iter().zip(&own.joints) {
            let at = on_screen(*at);
            painter.circle_filled(at, 8.0, paper());
            // A joint that was only guessed from the outline is a ring. It can be dragged to where it is.
            match end.from != Source::Outline {
                true => painter.circle_filled(at, 6.0, blue()),
                false => painter.circle_stroke(at, 5.5, Stroke::new(2.0_f32, blue())),
            };
        }
    }

    /// A knob for a part of the motion. Returns its new value, and whether that is the last one.
    pub(super) fn turn_motion(
        &mut self,
        turned: Option<Turned>,
        to: impl Fn(&mut Motion, Option<f32>),
    ) {
        let (value, is_done) = match turned {
            None => return,
            Some(Turned::To(value)) => (Some(value), false),
            Some(Turned::Done(value)) => (Some(value), true),
            Some(Turned::Reset) => (None, true),
        };
        self.begin();
        to(&mut self.choice.recipe.motion, value);
        if is_done {
            self.commit(|_| {});
        }
    }

    /// How often and how much the birds move, how fast, and in a collage, which motions there are.
    pub(super) fn show_motion(&mut self, ui: &mut Ui, cx: &mut Cx) {
        const GAP: f32 = 4.0;
        let is_desk = cx.frame.is_desk();
        let has_ground = self.kind().has_ground();
        let has_wind = has_ground && self.scenes.shows(|plan| plan.has_wind);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            // The others stay where they are if there is no wind.
            let count = DIALS.len() as f32;
            let width = (ui.available_width() - (count - 1.0) * GAP) / count;
            let width = width.min(KNOB.x);
            for dial in &DIALS[..if has_wind { 4 } else { 3 }] {
                let value = *(dial.part)(&mut self.choice.recipe.motion);
                let usual = *(dial.part)(&mut Motion::default());
                let (text, is_own) = (format!("{:.0}%", 100.0 * value), value != usual);
                let range = [0.0, dial.marks.len() as f32 - 1.0, 0.1];
                let place = dial.place(value);
                let turned = knob(ui, width, dial.name, &text, place, range, false, is_own);
                self.turn_motion(turned, |motion, place| {
                    *(dial.part)(motion) = place.map_or(usual, |at| dial.value(at));
                });
            }
        });
        if has_ground {
            return;
        }
        ui.add_space(if is_desk { 10.0 } else { 6.0 });
        let mut touched = None;
        row(ui, "moves", 6.0, is_desk, |row| {
            for one in Move::ALL {
                let is_on = !self.choice.recipe.motion.off.contains(&one);
                if row.item(false, |ui| chip(ui, one.title(), is_on)) {
                    touched = Some(one);
                }
            }
        });
        if let Some(one) = touched {
            self.commit(|choice| {
                let off = &mut choice.recipe.motion.off;
                if !off.remove(&one) {
                    off.insert(one);
                }
            });
        }
        if is_desk {
            ui.add_space(10.0);
            quiet(ui, "Birds that fly in their photo beat their wings. The others flick their tails, and can hop.");
        }
    }

    /// How many birds a scene can have at most.
    pub(super) fn show_most(&mut self, ui: &mut Ui) {
        let most = self.ready().len().min(MOST);
        let value = self.choice.recipe.motion.most.min(most);
        let is_own = self.choice.recipe.motion.most != Motion::default().most;
        let range = [1.0, most as f32, 1.0];
        let (text, value) = (value.to_string(), value as f32);
        let turned = knob(ui, KNOB.x, "How many", &text, value, range, false, is_own);
        self.turn_motion(turned, |motion, value| {
            let usual = Motion::default().most;
            motion.most = value.map_or(usual, |value| value.round() as usize);
        });
    }

    /// How the birds move. While a knob is turned, that is as before.
    pub(super) fn motion(&self) -> Motion {
        let before = self.before.as_ref().map(|(choice, _)| choice);
        let recipe = &before.unwrap_or(&self.choice).recipe;
        recipe.motion(self.kind())
    }

    /// Why a bird moves as it does.
    pub(super) fn show_why(&self, ui: &mut Ui, cx: &Cx, bird: u32) {
        let reasons = self.scenes.reasons(Some(bird));
        let name = cx.collection.title_of(self.cast.item(bird));
        ui.label(RichText::new(name).font(bold(BODY)));
        ui.add_space(4.0);
        why::list(ui, reasons);
    }

    /// For a moment, one line over the picture says what a person can do, once all birds are there.
    pub(super) fn hint(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        if self.held.is_some() || cx.status.wait.is_on() || !self.kind().can_move() {
            return;
        }
        let (is_desk, explains) = (
            cx.frame.is_desk(),
            cx.settings.shows_bones && self.has_set(),
        );
        let is_paused = self.moves() && self.is_paused() && self.animation.is_paused.is_none();
        let why = is_paused.then_some((0, "Paused: your device is set to reduce motion"));
        let what = match (explains, self.can_move()) {
            (true, _) if is_desk => Some((2, "Point at a bird to see why it does what it does")),
            (true, _) => Some((2, "Touch a bird to see why it does what it does")),
            _ if cx.settings.knows_collages => None,
            (_, true) if is_desk => Some((1, "Click a bird to change it, or drag it")),
            (_, true) => Some((1, "Touch a bird to change it, or drag it")),
            _ if is_desk => Some((1, "Click a bird to change it")),
            _ => Some((1, "Touch a bird to change it")),
        };
        let now = ui.input(|input| input.time);
        for (number, text) in why.into_iter().chain(what) {
            let since = self.animation.hints[number].get_or_insert(now);
            let left = *since + HINT - now;
            if left > 0.0 {
                let left = Duration::from_secs_f64(left);
                ui.ctx().request_repaint_after(left);
                pill(ui, canvas, text, None);
                return;
            }
        }
    }

    /// What can be corrected about a bird, apart from its joints.
    pub(super) fn show_fix(&mut self, ui: &mut Ui, cx: &mut Cx, bird: u32) {
        let own = self.scenes.jointed(bird);
        let found = own.is_some_and(|own| own.seems_to_fly);
        let fix = self.choice.fixes.get(&bird);
        let is_flying = fix.and_then(|fix| fix.is_flying).unwrap_or(found);
        let width = ui.available_width();
        let choice = Segmented::new(&["Sitting", "Flying"], is_flying.into());
        let new = choice.height(44.0).fill(width).show(ui).map(|k| k == 1);
        if let Some(new) = new.filter(|new| *new != is_flying) {
            self.commit(|choice| {
                let fix = choice.fixes.entry(bird).or_default();
                fix.is_flying = (new != found).then_some(new);
                if *fix == Fix::default() {
                    choice.fixes.remove(&bird);
                }
            });
        }
        ui.add_space(6.0);
        let is_on = self.corrected_bird().is_some();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            if chip(ui, "Correct the joints", is_on) {
                self.animation.corrected = self.held.filter(|_| !is_on);
            }
            self.show_reset(ui, bird);
        });
        if is_on {
            ui.add_space(6.0);
            quiet(ui, "Drag a joint to where it belongs.");
        }
        if is_on && cx.frame.is_desk() {
            ui.add_space(8.0);
            let tail = "If no tail can be seen, drag its tip into the body.";
            quiet(ui, tail);
            ui.add_space(8.0);
            let points = "Filled points were found in the photo, and open ones were guessed from the outline.";
            quiet(ui, points);
        }
    }

    fn show_reset(&mut self, ui: &mut Ui, bird: u32) {
        let has_fix = self.choice.fixes.contains_key(&bird);
        let look = if has_fix { Look::Plain } else { Look::Off };
        let back = Button::new("Back to beaker's joints").look(look);
        let height = widgets::touch_height(ui).min(40.0);
        let back = back.height(height).font(sans(BODY));
        if back.show(ui).clicked() && has_fix {
            self.commit(|choice| _ = choice.fixes.remove(&bird));
        }
    }
}

fn on_screen(canvas: Rect, tag: &Tag) -> Rect {
    let corners = tag.area.corners();
    Rect::from_points(&corners.map(|at| canvas.min + vec2(at.x, at.y)))
}

/// The box around a bird in its own units, as it was photographed.
fn upright(bird: &Bird) -> beaker::collage::Rect {
    Place::new(0, Point::default(), 1.0).bounds(bird)
}

#[cfg(test)]
impl Collages {
    /// Whether all birds on the canvas move as they were ordered to do last. Those of some designs cannot move.
    pub fn can_all_move(&self) -> bool {
        if !self.can_move() {
            return true;
        }
        let places = self.stage.poses().iter();
        let mut birds = places.map(|place| place.bird as u32);
        self.sheet()
            .is_some_and(|sheet| self.scenes.has_come(&sheet, self.cast.joints))
            && birds.all(|bird| self.scenes.jointed(bird).is_some())
    }

    /// The furthest that any point of a bird went at once since the last time because other frames came.
    pub fn furthest_jump(&mut self) -> f32 {
        self.scenes.jump()
    }

    /// The birds as they are bent now.
    pub fn shapes(&self) -> BTreeMap<u32, Vec<Point>> {
        let places = self.stage.poses().iter().map(|place| place.bird as u32);
        let birds = places.filter(|bird| !self.is_decoration(*bird));
        birds
            .filter_map(|bird| Some((bird, self.scenes.shape_of(bird)?)))
            .collect()
    }

    pub fn joints_on_screen(&self) -> Vec<(Joint, [f32; 2])> {
        let bird = self.held_bird().unwrap();
        let (canvas, place) = (self.stage.canvas.unwrap(), self.stage.place(bird).unwrap());
        let at = |at| self.stage.to_screen(canvas, place.frame().to_canvas(at));
        let joints = self.joints(bird).into_iter();
        joints.map(|(joint, own)| (joint, at(own).into())).collect()
    }

    /// The tags and the heads of all birds, on the screen.
    pub fn tags(&self) -> (Vec<(String, Rect)>, Vec<Rect>) {
        let canvas = self.stage.canvas.unwrap();
        let head = |place: &Place| {
            let head = beaker_animation::Rig::of(&self.cast.birds[place.bird]).head?;
            let sides = [-1.0, 1.0].map(|side| head.middle + Point::new(side, side) * head.radius);
            let to_screen = |at| self.stage.to_screen(canvas, place.frame().to_canvas(at));
            Some(Rect::from_points(&sides.map(to_screen)))
        };
        let heads = self.stage.poses().iter().filter_map(head).collect();
        let tags = self.animation.tags.all.iter().flatten();
        let tags = tags.map(|tag| (tag.lines.concat(), on_screen(canvas, tag)));
        (tags.collect(), heads)
    }

    pub fn selected(&self) -> Option<u32> {
        self.held_bird()
    }

    pub fn is_fixed(&self, bird: u32) -> bool {
        self.choice.fixes.contains_key(&bird)
    }

    pub fn is_flying(&self, bird: u32) -> bool {
        self.scenes.jointed(bird).unwrap().is_flying
    }

    /// Whether a film is made that is not done yet.
    pub fn is_filming(&self) -> bool {
        self.animation
            .gif
            .as_ref()
            .is_some_and(|gif| gif.done.is_none())
    }

    pub fn gif(&self) -> Option<Arc<Vec<u8>>> {
        let done = self.animation.gif.as_ref()?.done.as_ref()?;
        Some(done.as_ref().unwrap().clone())
    }

    /// The boxes around the birds: left, top, right and bottom as fractions of the picture.
    pub fn birds_in_picture(&self) -> Vec<[f32; 4]> {
        let canvas = self.stage.canvas.unwrap();
        let area = |place: &Place| {
            let area = self
                .stage
                .area_of(&self.cast.birds, place.bird as u32)
                .unwrap();
            let [from, to] = [area.min, area.max].map(|at| {
                ((at - canvas.min) / canvas.size()).clamp(egui::Vec2::ZERO, egui::Vec2::splat(1.0))
            });
            [from.x, from.y, to.x, to.y]
        };
        self.stage.poses().iter().map(area).collect()
    }

    /// Begins with a design and with how its birds move, as if the settings had them.
    pub fn begin_with(&mut self, kind: collage::Kind, pace: Pace) {
        self.choice.recipe.kind = Some(kind);
        self.choice.recipe.motion.pace = Some(pace);
    }

    pub fn is_print(&self) -> bool {
        let plan = self.ordered.as_ref().map(|(.., asked)| &asked.plan);
        plan.is_some_and(|plan| plan.print.is_some())
    }

    pub fn print_dots(&mut self) {
        let dots = beaker::collage::print::Technique::Inks;
        self.commit(|choice| choice.recipe.print = Some(dots));
    }
}

#[cfg(test)]
mod tests {
    use beaker_animation::{Lively, Wind};

    use super::*;

    #[test]
    fn a_dial_has_round_values_up_to_what_the_library_allows() {
        for dial in &DIALS {
            let of = |mut motion: Motion| *(dial.part)(&mut motion);
            let [least, most] = [(Lively::LEAST, 0), (Lively::MOST, 1)].map(|(lively, end)| {
                of(Motion {
                    lively,
                    wind: Wind::STRENGTHS[end],
                    ..Motion::default()
                })
            });
            let last = dial.marks.len() - 1;
            assert_eq!(
                [dial.marks[0], dial.marks[last]],
                [least, most],
                "{}",
                dial.name
            );
            assert!(dial.marks.contains(&of(Motion::default())));
            // Each key goes on, in both directions.
            for (from, by) in [(0.0, 0.1), (last as f32, -0.1)] {
                let mut place = from;
                let mut value = dial.value(from);
                while (0.0..last as f32).contains(&(place + by)) {
                    let next = dial.value(place + by);
                    assert!((next - value) * by > 0.0, "{}: {value}, {next}", dial.name);
                    (place, value) = (dial.place(next), next);
                }
            }
        }
    }
}
