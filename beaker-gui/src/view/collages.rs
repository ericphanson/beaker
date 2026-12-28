//! Collages. Whoever opens this place sees a finished collage of their birds at once, and changes it with small pictures,
//! knobs and a finger on the canvas. This module decides what is made: `cast` which birds, `panels` what can be chosen.
//! The studio (`crate::collage::studio`) makes the pictures in the background, and `stage` shows them.

mod cast;
mod film;
mod panels;
mod stage;

use std::collections::BTreeSet;
use std::sync::Arc;

use beaker::collage::print::Technique;
use beaker::collage::{Aiming, Look, Point, Style};
use beaker::count;
use egui::{
    pos2, vec2, Align2, Context, Key, Pos2, Rect, RichText, Role, Sense, Ui, UiBuilder, Vec2,
    WidgetInfo,
};

use self::cast::{Cast, Source};
use self::film::Film;
use self::stage::{Stage, Wish};
use super::{Aside, Cx, Drawer, Title, Verb, View};
use crate::collage::cutouts::Cutout;
use crate::collage::studio::{self, Answer, Desk, Order};
use crate::collage::{
    reason, Choice, Format, Hand, Kind, Knob, Looks, Make, Offer, Paper, Plan, Recipe,
};
use crate::collection::{Collection, Item};
use crate::frame::Frame;
use crate::nav::Over;
use crate::style::{bold, ground, hair, ink, pencil, sans, BODY, SMALL};
use crate::view::Action;
use crate::widgets::{self, Look as Tone, Turned};

/// Previews show no more birds than this, because they are small.
const FEW: usize = 9;
/// The pictures for previews need no more pixels than this.
const SMALL_CUTOUT: u32 = 360;
/// Birds that cannot turn far enough are given this turn, in degrees.
const FAR: f32 = 60.0;
/// The first picture waits for so many birds, unless there are fewer.
const FIRST: usize = 5;
/// How long to wait before saying that it takes time, in seconds.
const PATIENCE: f64 = 0.5;
/// Why nothing is made any more after a browser has stopped the studio twice in a row.
const STOPPED: &str = "the browser stopped it";

/// What the finger or the mouse does on the canvas.
#[derive(Clone, Copy, PartialEq)]
enum Touch {
    /// The birds look at it.
    Fly,
    /// It moves a bird, which was so far from it.
    Carry(u32, Point),
}

/// The size of a picture, and its file.
type Finished = ([u32; 2], Arc<Vec<u8>>);

/// A file that is made or ready.
struct File {
    number: u64,
    plan: Plan,
    kind: studio::Kind,
    /// As in `Asked`.
    round: u32,
    done: Option<Result<Finished, String>>,
}

#[derive(Default)]
pub struct Collages {
    is_open: bool,
    /// Whether the browser leaves so little room that a square is larger than an upright picture. This does not change
    /// while the collage is open.
    is_short: bool,
    /// For how many seconds a mouse has moved over the picture.
    flown: f32,
    cast: Cast,
    choice: Choice,
    past: Vec<Choice>,
    future: Vec<Choice>,
    /// What the collage was before a knob was turned or a text was typed.
    before: Option<Choice>,
    turning: Option<Knob>,
    is_typing: bool,
    /// Whether the knobs that matter less are there, too.
    is_more: bool,
    /// The bird that was touched.
    held: Option<u32>,
    touch: Option<Touch>,
    /// Whether a bird has got another place that the picture from the studio does not show yet.
    has_moved: bool,

    /// One works on what is shown and saved, the other on previews.
    live: Option<Desk>,
    side: Option<Desk>,
    stage: Stage,
    film: Film,
    /// What was ordered last: its number, when, and everything that it depends on.
    ordered: Option<(u64, f64, Asked)>,
    /// Pictures up to this number that are not on the screen yet are not wanted any more.
    outdated: u64,

    file: Option<File>,
    file_kind: Option<studio::Kind>,
    /// Which collage a browser has stopped, and how often.
    broken: Option<(Choice, u32)>,
    /// In pixels.
    screen: [u32; 2],
    /// The size of the picture as a file, unless the birds are too small for it.
    size: [u32; 2],
}

/// What the large picture depends on.
#[derive(Clone, PartialEq)]
struct Asked {
    plan: Plan,
    view: [u32; 2],
    is_rough: bool,
    round: u32,
}

impl View for Collages {
    fn title(&self, _: &Cx) -> Title {
        let kind = self.kind();
        if let Some(knob) = self.turning {
            // The finger may lie on the knob.
            let (value, _) = self.choice.recipe.value(knob, kind, self.size);
            return Title {
                text: format!("{} {}", knob.title(kind), knob.text(value)),
                note: String::new(),
                aside: Aside::Nothing,
            };
        }
        if self.cast.now.is_empty() {
            return Title {
                text: "Collages".into(),
                note: String::new(),
                aside: Aside::Nothing,
            };
        }
        let [cut, all] = self.cast.cut();
        let is_cutting = self.cast.has_asked && cut < all;
        let out = self.out().len();
        let note = if is_cutting && self.cast.problem.is_none() {
            format!("{cut} of {all} cut out")
        } else {
            let all = match kind.is_of_one() {
                true => out,
                false => self.cast.now.len(),
            };
            match all.saturating_sub(out) {
                0 => String::new(),
                birds => count(birds, "bird"),
            }
        };
        Title {
            text: kind.title().into(),
            note,
            aside: match out {
                0 => Aside::Nothing,
                out => Aside::Text(format!("{out} left out")),
            },
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if !self.is_open {
            self.choice.recipe = cx.settings.collage.clone();
            self.is_open = true;
            let area = ui.available_size();
            self.is_short = area.y < 1.05 * area.x;
        }
        let pixels = ui.pixels_per_point();
        let screen = ui.ctx().viewport_rect().size() * pixels;
        self.screen = [screen.x.round() as u32, screen.y.round() as u32];
        self.size = self.format(cx.frame).size(self.screen);
        self.hear(ui.ctx());
        let is_own = !self.past.is_empty();
        self.cast.look(cx, is_own);
        let area = ui.available_rect_before_wrap();
        if self.cast.now.is_empty() {
            return empty(ui, cx, area);
        }
        self.cut(cx);
        let (canvas, film) = self.places(cx.frame, area);
        self.canvas(ui, cx, canvas);
        if let Some(film) = film {
            // The frame around the chosen one needs a little more.
            let clip = ui.clip_rect().intersect(film.expand(3.0));
            let builder = UiBuilder::new().max_rect(film).id_salt("film");
            ui.scope_builder(builder, |ui| {
                ui.set_clip_rect(clip);
                self.designs(ui, cx);
            });
        }
        self.make_files(cx);
        self.order(ui, canvas);
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        if self.cast.now.is_empty() {
            return Vec::new();
        }
        let make = |text: &str, make: Make| Verb::new(text, Action::Make(make));
        if let Some(held) = self.held {
            let mut verbs = Vec::new();
            if self.count() > 1 {
                verbs.push(make("Take out", Make::TakeOut).key(Key::Delete, "Del"));
            }
            let star = self.kind().star();
            if let Some(star) = star.filter(|_| self.choice.star != Some(held)) {
                verbs.push(make(star, Make::Star));
            } else if self.can_move() {
                verbs.push(make("Flip", Make::Flip).key(Key::F, "F"));
            }
            if self.can_move() {
                verbs.push(make("−", Make::Grow(1.0 / 1.15)).key(Key::Minus, "−"));
                verbs.push(make("+", Make::Grow(1.15)).key(Key::Plus, "+"));
            }
            verbs.push(Verb::Space);
            verbs.push(make("Done", Make::Done).look(Tone::Main));
            return verbs;
        }
        let undo = make("Undo", Make::Undo).look(Tone::Bare);
        let mut verbs = vec![undo.enabled(!self.past.is_empty())];
        if cx.frame.is_desk() && !self.future.is_empty() {
            verbs.push(make("Redo", Make::Redo).look(Tone::Bare));
        }
        let shuffle = make("Shuffle", Make::Shuffle).key(Key::S, "S");
        verbs.push(shuffle.enabled(self.kind().can_shuffle()));
        verbs.push(Verb::Space);
        let save = Verb::new("Save", Action::Show(Over::Collage)).look(Tone::Main);
        verbs.push(save.enabled(!self.stage.is_empty()));
        verbs
    }

    fn drawer(&mut self) -> Option<&mut dyn Drawer> {
        (!self.cast.now.is_empty()).then_some(self as &mut dyn Drawer)
    }

    fn all(&self, _: &Cx) -> Vec<Item> {
        let now = self.cast.now.iter();
        now.map(|&number| self.cast.item(number)).collect()
    }
}

/// What `App` calls.
impl Collages {
    /// Carries out what a button in the strip or in a sheet asked for.
    pub fn make(&mut self, make: Make) {
        match make {
            Make::Of(items) => self.choose(Some(Source::Chosen(items))),
            Make::Shuffle => {
                let kind = self.kind();
                self.commit(|choice| choice.recipe.tune(kind).seed += 1);
            }
            Make::Undo => self.undo(),
            Make::Redo => self.redo(),
            Make::Done => self.held = None,
            Make::File(kind) => self.file_kind = Some(kind),
            Make::TakeOut => {
                // Without any bird there is no collage.
                if let Some(held) = self.held.take().filter(|_| self.count() > 1) {
                    self.commit(|choice| {
                        choice.wanted.remove(&held);
                        choice.out.insert(held);
                        if choice.star == Some(held) {
                            choice.star = None;
                        }
                    });
                }
            }
            Make::Star => {
                if let Some(held) = self.held.take() {
                    self.commit(|choice| choice.star = Some(held));
                }
            }
            Make::Flip => self.handle(|hand| hand.is_flipped = !hand.is_flipped),
            Make::Grow(times) => {
                self.handle(|hand| hand.grown = (hand.grown * times).clamp(0.3, 4.0));
            }
        }
    }

    pub fn undo(&mut self) {
        if let Some(before) = self.past.pop() {
            let now = std::mem::replace(&mut self.choice, before);
            self.future.push(now);
        }
    }

    pub fn redo(&mut self) {
        if let Some(after) = self.future.pop() {
            let now = std::mem::replace(&mut self.choice, after);
            self.past.push(now);
        }
    }

    /// Lets go of a bird. Returns whether there was one.
    pub fn let_go(&mut self) -> bool {
        self.held.take().is_some()
    }

    /// What to keep in the settings, if it has changed. Titles belong to one collage.
    pub fn recipe(&self, known: &Recipe) -> Option<Recipe> {
        let is_busy = self.turning.is_some() || self.is_typing || !self.is_open;
        let recipe = Recipe {
            title: String::new(),
            ..self.choice.recipe.clone()
        };
        (!is_busy && recipe != *known).then_some(recipe)
    }

    /// Takes a picture of a bird from `work::cut`.
    pub fn put(&mut self, ctx: &Context, number: u32, cutout: Result<Box<Cutout>, String>) {
        if self.gives_up() || !self.cast.put(number, &cutout) {
            return;
        }
        let Ok(cutout) = cutout else {
            return;
        };
        self.live
            .get_or_insert_with(|| Desk::open(ctx))
            .add(number, &cutout);
        self.side
            .get_or_insert_with(|| Desk::open(ctx))
            .add(number, &cutout.at_most(SMALL_CUTOUT));
    }

    /// No more pictures of birds come.
    pub fn end(&mut self, result: Result<(), String>) {
        self.cast.end(result);
    }

    /// What the sheet for saving shows.
    pub fn offer(&self, collection: &Collection) -> Offer {
        let (kinds, kind) = self.file_kinds();
        let done = self.file.as_ref().and_then(|file| file.done.as_ref());
        let plan = self.file.as_ref().map(|file| &file.plan);
        let birds = plan.map_or(&[][..], |plan| &plan.birds);
        let photos = birds.iter().map(|&number| {
            let photo = &collection.photos[self.cast.item(number).photo];
            photo.source.path.display().to_string()
        });
        let mut photos = Vec::from_iter(photos);
        photos.sort();
        photos.dedup();
        Offer {
            kinds,
            kind,
            size: match done {
                Some(Ok((size, _))) => Some(*size),
                _ => self.stage.full,
            },
            file: match done {
                Some(Ok((_, bytes))) => Some(bytes.clone()),
                _ => None,
            },
            problem: match done {
                Some(Err(problem)) => Some(problem.clone()),
                _ => self.gives_up().then(|| STOPPED.into()),
            },
            name: format!(
                "{}.{}",
                self.kind()
                    .title()
                    .to_lowercase()
                    .replace([' ', ','], "-")
                    .replace("--", "-"),
                kind.extension()
            ),
            command: plan.map(|plan| plan.command(&photos)).unwrap_or_default(),
            has_hands: plan.is_some_and(|plan| !plan.hands.is_empty()),
        }
    }
}

impl Collages {
    /// How many birds there are to choose a design for.
    fn count(&self) -> usize {
        let is_in = |number: &&u32| !self.choice.out.contains(number);
        self.cast.now.iter().filter(is_in).count()
    }

    /// The birds that have a picture for this collage.
    fn ready(&self) -> Vec<u32> {
        self.cast.ready()
    }

    /// The birds that are not in the collage, and why.
    fn out(&self) -> Vec<(u32, &'static str)> {
        let own = self.choice.out.iter().map(|&number| (number, "Taken out"));
        let left_out = self.stage.left_out().iter();
        let left_out = left_out.map(|&(number, flaw)| (number, reason(flaw)));
        let mut out = Vec::from_iter(own.chain(left_out));
        let mut seen = BTreeSet::new();
        out.retain(|(number, _)| seen.insert(*number));
        out
    }

    fn kind(&self) -> Kind {
        self.choice.recipe.kind(self.count())
    }

    /// Whether there are birds to touch. Patterns are a single picture.
    fn has_birds(&self) -> bool {
        self.kind().pattern().is_none()
    }

    /// Whether birds can be moved by hand. In some designs they have several places, and only one of them would move.
    fn can_move(&self) -> bool {
        self.has_birds() && !matches!(self.kind(), Kind::Word | Kind::Wrapping)
    }

    /// Whether this collage has stopped the browser's workers so often that it is not tried again.
    fn gives_up(&self) -> bool {
        let is_this = |(choice, times): &(Choice, u32)| *times > 1 && *choice == self.choice;
        self.broken.as_ref().is_some_and(is_this)
    }

    fn format(&self, frame: Frame) -> Format {
        let usual = match (frame, self.is_short) {
            (Frame::Hand, false) => Format::Portrait,
            (Frame::Hand, true) => Format::Square,
            _ => Format::Landscape,
        };
        self.choice.recipe.format.unwrap_or(usual)
    }

    /// The middle of the picture, or a little above it, where a finger does not hide it.
    fn middle(&self) -> Point {
        Point::new(0.5, 0.45)
    }

    /// Changes the collage, so that it can be undone.
    fn commit(&mut self, change: impl FnOnce(&mut Choice)) {
        let before = self.before.take().unwrap_or_else(|| self.choice.clone());
        change(&mut self.choice);
        if before != self.choice {
            self.past.push(before);
            self.future.clear();
        }
    }

    fn design(&mut self, kind: Kind) {
        self.held = None;
        self.commit(|choice| {
            if choice.recipe.kind != Some(kind) {
                choice.recipe.kind = Some(kind);
                choice.hands.clear();
            }
        });
    }

    fn choose(&mut self, source: Option<Source>) {
        self.cast.choose(source);
        // Other birds are another collage.
        let recipe = self.choice.recipe.clone();
        self.choice = Choice {
            recipe,
            ..Choice::default()
        };
        (self.held, self.before, self.broken) = (None, None, None);
        self.past.clear();
        self.future.clear();
    }

    fn turn(&mut self, knob: Knob, turned: Turned) {
        let kind = self.kind();
        match turned {
            Turned::To(value) => {
                self.before.get_or_insert_with(|| self.choice.clone());
                self.turning = Some(knob);
                self.choice.recipe.turn(knob, kind, Some(value));
            }
            Turned::Done(value) => {
                self.turning = None;
                self.commit(|choice| choice.recipe.turn(knob, kind, Some(value)));
            }
            Turned::Reset => {
                self.turning = None;
                self.commit(|choice| choice.recipe.turn(knob, kind, None));
            }
        }
    }

    /// Everything that is typed until the field is left is one step for undoing.
    fn type_text(&mut self, field: impl Fn(&mut Recipe) -> &mut String, text: String) {
        self.before.get_or_insert_with(|| self.choice.clone());
        self.is_typing = true;
        *field(&mut self.choice.recipe) = text;
    }

    /// Changes the bird that is held.
    fn handle(&mut self, change: impl FnOnce(&mut Hand)) {
        if let Some(held) = self.held.filter(|_| self.can_move()) {
            self.commit(|choice| change(choice.hand(held)));
        }
    }

    /// Asks for pictures of the birds that have none yet.
    fn cut(&mut self, cx: &mut Cx) {
        if self.cast.has_asked || self.gives_up() {
            return;
        }
        (self.cast.has_asked, self.cast.problem) = (true, None);
        let cuts = self.cast.cuts(cx.collection);
        if !cuts.is_empty() {
            cx.act(Action::Cut(cuts));
        }
    }

    /// Takes what the studio has made.
    fn hear(&mut self, ctx: &Context) {
        let mut is_broken = false;
        // While a bird is moved, the others stay where they are.
        let live = self.live.as_ref().filter(|_| !self.is_carrying());
        while let Some(told) = live.and_then(Desk::answer) {
            match told {
                (Answer::Broken, _) => is_broken = true,
                (Answer::Saved(number, result), bytes) => {
                    self.broken = None;
                    let file = self.file.as_mut();
                    if let Some(file) = file.filter(|file| file.number == number) {
                        let bytes = Arc::new(bytes.unwrap_or_default());
                        file.done = Some(result.map(|size| (size, bytes)));
                    }
                }
                (told, _) if told.number().is_some_and(|number| number <= self.outdated) => {}
                told => self.stage.take(ctx, self.cast.birds.len(), told),
            }
        }
        while let Some(told) = self.side.as_ref().and_then(Desk::answer) {
            match told {
                (Answer::Broken, _) => is_broken = true,
                told => self.film.take(ctx, told),
            }
        }
        if is_broken {
            (self.live, self.side) = (None, None);
            (self.ordered, self.file) = (None, None);
            self.outdated = 0;
            self.film.forget();
            self.cast.forget();
            let before = self.broken.take();
            let before = before.filter(|(choice, _)| *choice == self.choice);
            let times = before.map_or(1, |(_, times)| times + 1);
            self.broken = Some((self.choice.clone(), times));
        }
    }

    /// Where the canvas is, and on a computer the designs below it.
    fn places(&self, frame: Frame, area: Rect) -> (Rect, Option<Rect>) {
        let (mut rest, mut film) = (area, None);
        if frame.is_desk() {
            let place = area.with_min_y(area.bottom() - 148.0);
            film = Some(place.shrink2(vec2(frame.margin() - 8.0, 8.0)));
            rest.max.y = place.top();
            rest = rest.shrink2(vec2(frame.margin(), 6.0));
        } else {
            rest = rest.shrink2(vec2(8.0, 6.0));
        }
        let [width, height] = self.format(frame).size(self.screen);
        let size = vec2(width as f32, height as f32);
        let scale = (rest.size() / size).min_elem().max(0.01);
        (Rect::from_center_size(rest.center(), size * scale), film)
    }

    /// Where the birds look and how far they turn while nothing is ready that was arranged so.
    fn aim(&self) -> (Option<Look>, Aiming) {
        let kind = self.kind();
        let center = self.stage.arranged.as_ref().map(|arranged| arranged.center);
        let aiming = Aiming {
            max_turn: self.choice.recipe.max_turn(kind),
            may_mirror: !self.choice.recipe.is_never_mirrored,
            slack: Style::of(beaker::collage::Layout::Packed).aiming().slack,
        };
        let look = center.filter(|_| self.turning == Some(Knob::Turn));
        let look = look.and_then(|center| match self.choice.recipe.looks(kind) {
            Looks::Middle => Some(Look::At(center)),
            Looks::Outward => Some(Look::AwayFrom(center)),
            Looks::Left => Some(Look::Toward(180.0)),
            Looks::Right => Some(Look::Toward(0.0)),
            _ => None,
        });
        (look, aiming)
    }

    fn canvas(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        let response = ui.interact(
            canvas,
            ui.scope_id().with("canvas"),
            Sense::click_and_drag(),
        );
        let kind = self.kind();
        let name = format!(
            "{}: {}",
            kind.title(),
            count(
                self.stage
                    .arranged
                    .as_ref()
                    .map_or(1, |arranged| arranged.places.len()),
                "bird"
            )
        );
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, &name));
        self.touch(ui, cx, &response, canvas);
        if self.stage.is_whole() && kind.pattern().is_some() {
            self.stage.leave_birds();
        }

        // Birds look at a mouse, and at a finger beside them. A finger on a bird touches or moves it.
        let is_touch = ui.input(|input| input.any_touches());
        let pointer = match self.touch {
            Some(Touch::Fly) => ui.input(|input| input.pointer.interact_pos()),
            _ => response.hover_pos().filter(|_| !is_touch),
        };
        let (look, aiming) = self.aim();
        let grown = match (self.turning, &self.ordered) {
            // The birds answer at once, and are arranged a moment later.
            (Some(Knob::Space), Some((number, _, asked))) if *number > self.stage.shown => {
                let new = self.choice.recipe.value(Knob::Space, kind, self.size).0 / 100.0;
                let _ = asked;
                (1.0 - 0.35 * (new - self.stage_space(kind))).clamp(0.6, 1.5)
            }
            _ => 1.0,
        };
        let pin = match self.choice.recipe.looks(kind) {
            Looks::At(at) if kind.pattern().is_none() => Some(at),
            _ => None,
        };
        let wish = Wish {
            look,
            aiming,
            follows: kind.pattern().is_none() && self.held.is_none() && self.turning.is_none(),
            is_moving: self.is_carrying() || self.has_moved,
            hands: &self.choice.hands,
            grown,
            held: self.held.filter(|_| self.has_birds()),
            pin,
            is_transparent: self.choice.recipe.paper == Paper::Transparent,
        };
        self.stage
            .paint(ui, canvas, &self.cast.birds, &wish, pointer);
        self.say(ui, cx, canvas, pin, &aiming);
    }

    /// The space between birds in the arrangement that is shown.
    fn stage_space(&self, kind: Kind) -> f32 {
        let before = self.before.as_ref().unwrap_or(&self.choice);
        before.recipe.value(Knob::Space, kind, self.size).0 / 100.0
    }

    /// What a finger or a mouse does on the canvas.
    fn touch(&mut self, ui: &Ui, cx: &mut Cx, response: &egui::Response, canvas: Rect) {
        if self.is_typing && !ui.ctx().text_edit_focused() {
            self.is_typing = false;
            self.commit(|_| {});
        }
        if !self.has_birds() {
            self.touch = None;
            return;
        }
        let kind = self.kind();
        // After a long touch, egui forgets that the finger is on the canvas, so `response` is not enough.
        let (origin, at) =
            ui.input(|input| (input.pointer.press_origin(), input.pointer.interact_pos()));
        let (is_down, has_moved) = ui.input(|input| {
            (
                input.pointer.any_down(),
                input.pointer.delta() != Vec2::ZERO,
            )
        });
        let is_touch = ui.input(|input| input.any_touches());
        let hit = |at: Option<Pos2>| self.stage.bird_at(&self.cast.birds, at?);
        let is_pinned = matches!(self.choice.recipe.looks(kind), Looks::At(_));
        if response.clicked() {
            let bird = hit(at);
            if let Some(at) = at.filter(|_| bird.or(self.held).is_none() && is_pinned) {
                self.pin(kind, canvas, at);
            }
            // A second touch lets go of it.
            self.held = if bird == self.held { None } else { bird };
        } else if self.touch.is_none() {
            let (begins, is_long) = (response.drag_started(), response.long_touched());
            let is_on_it = begins || is_long || response.is_pointer_button_down_on();
            match hit(origin.filter(|_| is_on_it)) {
                Some(bird) if begins && self.can_move() || is_long => {
                    if !begins {
                        crate::buzz(10);
                    }
                    self.held = Some(bird);
                    // From here on, so that it does not jump.
                    self.touch = at.and_then(|at| self.carry(bird, canvas, at));
                }
                bird if begins || is_touch && is_on_it && bird.is_none() => {
                    self.touch = Some(Touch::Fly);
                }
                _ => {}
            }
        }
        if response.drag_started() && self.touch == Some(Touch::Fly) {
            self.held = None;
        }
        match (self.touch, at) {
            (Some(Touch::Carry(bird, off)), Some(at)) if is_down => {
                if has_moved {
                    self.before.get_or_insert_with(|| self.choice.clone());
                    let at = fraction(canvas, at) + off;
                    let at = Point::new(at.x.clamp(0.0, 1.0), at.y.clamp(0.0, 1.0));
                    self.choice.hand(bird).at = Some(at);
                }
            }
            (Some(Touch::Carry(..)), _) => {
                self.touch = None;
                self.has_moved = self.before.is_some();
                if self.has_moved {
                    // What is being arranged would move all the others.
                    self.outdated = self.ordered.as_ref().map_or(0, |(number, ..)| *number);
                }
                self.commit(|_| {});
            }
            (Some(Touch::Fly), at) if !is_down => {
                self.touch = None;
                if let Some(at) = at.filter(|_| is_pinned && !response.clicked()) {
                    self.pin(kind, canvas, at);
                }
            }
            _ => {}
        }
        if !is_touch && response.hovered() {
            let is_moving = ui.input(|input| input.pointer.is_moving());
            self.flown += ui.input(|input| input.stable_dt) * f32::from(is_moving);
        }
        let has_seen =
            response.clicked() || response.drag_stopped() || self.has_moved || self.flown > 2.0;
        if has_seen && !cx.settings.knows_collages {
            // The hint is not needed any more.
            let mut settings = cx.settings.clone();
            settings.knows_collages = true;
            cx.act(Action::Set(settings.into()));
        }
        for (key, make) in [
            (Key::Backspace, Make::TakeOut),
            (Key::Equals, Make::Grow(1.15)),
        ] {
            if self.held.is_some() && widgets::pressed(ui, key) {
                self.make(make);
            }
        }
    }

    fn is_carrying(&self) -> bool {
        matches!(self.touch, Some(Touch::Carry(..)))
    }

    fn carry(&self, bird: u32, canvas: Rect, at: Pos2) -> Option<Touch> {
        if !self.can_move() {
            return None;
        }
        let place = self.stage.on_screen(bird)?;
        let off = fraction(canvas, place) - fraction(canvas, at);
        Some(Touch::Carry(bird, off))
    }

    /// Makes the birds look at a point all the time.
    fn pin(&mut self, kind: Kind, canvas: Rect, at: Pos2) {
        let at = fraction(canvas, at);
        let at = Point::new(at.x.clamp(0.0, 1.0), at.y.clamp(0.0, 1.0));
        self.commit(|choice| choice.recipe.tune(kind).looks = Some(Looks::At(at)));
    }

    /// At most one line over the lower edge of the canvas: a problem, something to decide, or a hint.
    fn say(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect, pin: Option<Point>, aiming: &Aiming) {
        let time = ui.input(|input| input.time);
        let shown = self.stage.shown;
        let waits =
            |(number, since, _): &(u64, f64, Asked)| (*number > shown).then_some(time - since);
        let waiting = self.ordered.as_ref().and_then(waits);
        let stopped = self.gives_up().then(|| STOPPED.into());
        if let Some(problem) = stopped.or(self.stage.problem.clone()) {
            let problem = format!("This does not work: {problem}");
            pill(ui, canvas, &problem, None);
            return;
        }
        if self.stage.is_empty() {
            let is_slow = waiting.is_none_or(|since| since > PATIENCE);
            if is_slow {
                let color = pencil();
                let middle = Align2::CENTER_CENTER;
                let text = match self.cast.is_waiting() {
                    true => "Reading your photos…",
                    false => "Arranging the birds…",
                };
                ui.painter()
                    .text(canvas.center(), middle, text, sans(BODY), color);
            }
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(300));
            return;
        }
        if let Some(since) = waiting {
            busy(ui, canvas, since);
        }
        if self.turning.is_some() || self.touch.is_some() || self.held.is_some() {
            return;
        }
        let kind = self.kind();
        if let Some(pin) = pin.filter(|_| !self.stage.is_whole()) {
            let astray = self.stage.astray(&self.cast.birds, pin, aiming);
            if astray > 0 && 4 * astray >= self.count() && aiming.max_turn < FAR {
                let text = format!("{} cannot turn that far", count(astray, "bird"));
                if pill(ui, canvas, &text, Some("Let them")) {
                    self.commit(|choice| choice.recipe.tune(kind).turn = Some(FAR));
                }
                return;
            }
        }
        let new = self.cast.new_birds();
        if new > 0 && !cx.status.is_working() {
            let text = format!("{} not in it yet", count(new, "bird"));
            if pill(ui, canvas, &text, Some("Add")) {
                self.cast.take(self.cast.next.clone());
            }
            return;
        }
        let [cut, all] = self.cast.cut();
        if self.cast.problem.is_some() && cut < all {
            let text = format!("{} could not be cut out", count(all - cut, "bird"));
            if pill(ui, canvas, &text, Some("Try again")) {
                self.cast.has_asked = false;
            }
            return;
        }
        if !cx.settings.knows_collages && kind.pattern().is_none() {
            let text = match (cx.frame.is_desk(), self.can_move()) {
                (true, true) => "The birds follow your pointer. Drag one to move it",
                (true, false) => "The birds follow your pointer",
                (false, true) => "Drag a bird to move it",
                (false, false) => "Put a finger on the picture",
            };
            pill(ui, canvas, text, None);
        }
    }

    /// The plan of a design for these birds.
    fn plan(&self, kind: Kind, birds: &[u32], size: [u32; 2]) -> Plan {
        self.choice.plan(kind, birds, size)
    }

    /// Orders what is not up to date.
    fn order(&mut self, ui: &Ui, canvas: Rect) {
        if self.is_carrying() {
            return;
        }
        let ready = self.ready();
        let is_first = self.stage.is_empty();
        let enough = FIRST.min(self.cast.now.len());
        if is_first && self.cast.is_waiting() && ready.len() < enough {
            return;
        }
        let (Some(live), Some(side)) = (&self.live, &self.side) else {
            return;
        };
        let time = ui.input(|input| input.time);
        let pixels = ui.pixels_per_point();
        let view =
            [canvas.width(), canvas.height()].map(|side| ((side * pixels).round() as u32).max(16));
        let is_waiting = self
            .ordered
            .as_ref()
            .is_some_and(|(number, ..)| *number > self.stage.shown.max(self.outdated));
        // Birds that have just come wait until many have, so that the others are not moved all the time. If a person has
        // moved some, they wait for the last one.
        let known = self
            .ordered
            .as_ref()
            .map(|(.., asked)| asked.plan.birds.clone());
        let is_joining = known.as_ref().is_some_and(|known| {
            self.cast.is_waiting()
                && ready.len() > known.len()
                && (2 * ready.len() < 3 * known.len() || !self.choice.hands.is_empty())
                && known.iter().all(|bird| ready.contains(bird))
        });
        let birds = known.filter(|_| is_joining).unwrap_or(ready.clone());
        let kind = self.kind();
        let asked = Asked {
            plan: self.plan(kind, &birds, self.size),
            view,
            is_rough: self.turning.is_some() || self.is_typing,
            round: self.cast.round,
        };
        let last = self.ordered.as_ref().map(|(.., asked)| asked);
        if last != Some(&asked) && !is_waiting && !asked.plan.birds.is_empty() {
            let number = self.ordered.as_ref().map_or(0, |(number, ..)| *number) + 1;
            live.order(Order::Show {
                number,
                plan: asked.plan.clone().into(),
                view,
                is_rough: asked.is_rough,
                // What a person has changed is not arranged anew by itself.
                stays: (last.is_some_and(|last| last.round == asked.round)
                    || !self.choice.hands.is_empty())
                .then_some(self.stage.shown),
            });
            self.ordered = Some((number, time, asked));
            return;
        }
        self.has_moved &= is_waiting;
        let is_quiet = self.turning.is_none() && self.touch.is_none() && !self.is_typing;
        if is_waiting || !is_quiet || self.cast.is_waiting() {
            return;
        }
        let is_in =
            |bird: &&u32| !self.choice.out.contains(bird) && Some(**bird) != self.choice.star;
        let star = self.choice.star.filter(|star| birds.contains(star));
        let few = star.into_iter().chain(birds.iter().filter(is_in).copied());
        let few = Vec::from_iter(few.take(FEW));
        let plan = |id: u32| {
            let size = [900, 900];
            let mut choice = self.choice.clone();
            choice.recipe.title.clear();
            choice.hands.clear();
            // The same background as in the large picture, although fewer birds would suggest another one.
            let ground = self
                .stage
                .arranged
                .as_ref()
                .and_then(|arranged| arranged.ground);
            let kind = if id >= panels::PRINTS {
                let technique = (id - panels::PRINTS).checked_sub(1);
                choice.recipe.print = technique.map(|k| Technique::ALL[k as usize]);
                kind
            } else {
                choice.recipe.print = None;
                Kind::ALL[id as usize]
            };
            if let (Paper::Auto, None, Some(ground)) = (choice.recipe.paper, kind.pattern(), ground)
            {
                if choice.recipe.print.is_none() {
                    choice.recipe.paper = Paper::Color(ground);
                }
            }
            choice.recipe.format = None;
            choice.plan(kind, &few, size)
        };
        self.film.order(side, self.cast.round, plan);
    }

    fn file_kinds(&self) -> (Vec<studio::Kind>, studio::Kind) {
        use studio::Kind::{Jpeg, Png, Svg};
        let recipe = &self.choice.recipe;
        let is_lines = matches!(recipe.print, Some(Technique::Lines | Technique::Spiral));
        let is_transparent = recipe.paper == Paper::Transparent && recipe.print.is_none();
        let kinds = if is_transparent {
            vec![Png]
        } else if is_lines {
            vec![Jpeg, Png, Svg]
        } else {
            vec![Jpeg, Png]
        };
        let kind = self.file_kind.filter(|kind| kinds.contains(kind));
        let kind = kind.unwrap_or(kinds[0]);
        (kinds, kind)
    }

    /// While the sheet for saving is open, the file is made, so that it is there when the button is touched.
    fn make_files(&mut self, cx: &Cx) {
        if cx.nav.over != Some(Over::Collage) {
            return;
        }
        let (_, kind) = self.file_kinds();
        let (Some(live), Some((.., asked))) = (&self.live, &self.ordered) else {
            return;
        };
        let is_known =
            |file: &File| (file.kind, file.round, &file.plan) == (kind, asked.round, &asked.plan);
        if !self.file.as_ref().is_some_and(is_known) {
            let number = self.file.as_ref().map_or(0, |file| file.number) + 1;
            live.order(Order::Save {
                number,
                plan: asked.plan.clone().into(),
                kind,
            });
            self.file = Some(File {
                number,
                round: asked.round,
                plan: asked.plan.clone(),
                kind,
                done: None,
            });
        }
    }
}

#[cfg(test)]
impl Collages {
    /// Whether the picture on the screen is the one that was asked for.
    pub fn is_done(&self) -> bool {
        let is_shown = |(number, ..): &(u64, f64, Asked)| *number == self.stage.shown;
        let is_whole = self.stage.is_whole() || !self.stage.poses().is_empty();
        !self.cast.is_waiting() && self.ordered.as_ref().is_some_and(is_shown) && is_whole
    }

    pub fn state(&self) -> String {
        let ordered = self.ordered.as_ref().map(|(number, ..)| number);
        let is_whole = (self.stage.is_whole(), self.stage.poses().len());
        let [shown, outdated] = [self.stage.shown, self.outdated];
        format!("ordered {ordered:?}, shown {shown}, outdated {outdated}, whole {is_whole:?}")
    }

    pub fn choose_design(&mut self, kind: Kind) {
        self.design(kind);
    }

    pub fn middle_on_screen(&self) -> [f32; 2] {
        self.stage
            .canvas
            .expect("there is a canvas")
            .center()
            .into()
    }

    /// Where a bird is that no other one covers.
    pub fn a_bird(&self) -> [f32; 2] {
        self.a_bird_but(None)
    }

    pub fn a_bird_but(&self, other: Option<u32>) -> [f32; 2] {
        // At the lower edge there can be a question.
        let lowest = self
            .stage
            .canvas
            .map_or(0.0, |canvas| canvas.bottom() - 0.3 * canvas.height());
        let mut birds = self.cast.now.iter().filter(|bird| Some(**bird) != other);
        let at = birds.find_map(|&bird| {
            let at = self.stage.on_screen(bird)?;
            let hit = self.stage.bird_at(&self.cast.birds, at);
            (at.y < lowest && hit == Some(bird)).then_some(at)
        });
        at.expect("there are birds").into()
    }

    /// Where the birds are on the screen, from back to front.
    pub fn poses(&self) -> Vec<(Pos2, beaker::collage::Place)> {
        let poses = self.stage.poses().iter();
        let at = |place: &beaker::collage::Place| self.stage.on_screen(place.bird as u32);
        poses.map(|place| (at(place).unwrap(), *place)).collect()
    }

    /// A point of the canvas without a bird.
    pub fn a_gap(&self) -> [f32; 2] {
        let canvas = self.stage.canvas.expect("there is a canvas");
        let all = (0..40 * 40).map(|k| vec2((k % 40) as f32, (k / 40) as f32) / 40.0);
        let mut all = all.map(|at| canvas.min + at * canvas.size());
        let is_free = |at: &Pos2| self.stage.bird_at(&self.cast.birds, *at).is_none();
        all.find(is_free).expect("there is a gap").into()
    }

    pub fn birds(&self) -> usize {
        let arranged = self.stage.arranged.as_ref();
        arranged.map_or(0, |arranged| arranged.places.len())
    }

    pub fn keep_cutouts(&mut self) {
        self.cast.keep_cutouts();
    }

    /// As after the model has cut out birds that were round before.
    pub fn cut_better(&mut self) {
        self.cast.round += 1;
    }

    /// Narrower cutouts take the place of some, as at the end of the work, so that all birds are arranged anew.
    pub fn cut_anew(&mut self) {
        use beaker::collage::image::imageops::{crop_imm, resize, FilterType};
        for &number in &self.cast.now[1..7] {
            let bird = &mut self.cast.birds[number as usize];
            let (width, height) = bird.pixels.dimensions();
            let piece = crop_imm(&*bird.pixels, 0, 0, 3 * width / 4, height).to_image();
            // Large enough for a collage.
            let size = (640 * piece.width() / height, 640);
            let cutout = Cutout {
                pixels: resize(&piece, size.0, size.1, FilterType::Triangle),
                about: beaker::collage::About::default(),
                is_round: false,
            };
            *bird = cutout.small().expect("there is a bird");
            let live = self.live.as_mut().expect("there is a studio");
            live.add(number, &cutout);
        }
        self.cast.round += 1;
    }

    /// How many birds were moved, enlarged or flipped by hand.
    pub fn hands(&self) -> usize {
        self.choice.hands.len()
    }

    /// As after a browser has stopped the worker that makes the pictures.
    pub fn break_down(&mut self) {
        self.live = Some(Desk::broken());
    }

    pub fn has_studio(&self) -> bool {
        self.live.is_some()
    }

    /// Whether nothing was changed.
    pub fn is_new(&self) -> bool {
        self.choice == Choice::default() && self.past.is_empty()
    }
}

/// A point of the canvas in fractions of its width and height.
fn fraction(canvas: Rect, at: Pos2) -> Point {
    let at = (at - canvas.min) / canvas.size();
    Point::new(at.x, at.y)
}

/// A line of text over the lower edge of the canvas, with a button if there is something to do. Returns whether it was
/// touched.
fn pill(ui: &mut Ui, canvas: Rect, text: &str, button: Option<&str>) -> bool {
    let screen = ui.clip_rect();
    let is_desk = !widgets::is_phone(ui);
    let room = (screen.width() - 24.0).min(520.0);
    let painter = ui.painter();
    let button = button.map(|text| painter.layout_no_wrap(text.into(), bold(BODY), ink()));
    let extra = button.as_ref().map_or(0.0, |button| button.size().x + 22.0);
    let text_line = widgets::elided(painter, text, sans(BODY), ink(), room - extra - 28.0);
    let width = text_line.size().x + extra + 28.0;
    let center = pos2(
        canvas
            .center()
            .x
            .min(screen.right() - width / 2.0 - 8.0)
            .max(screen.left() + width / 2.0 + 8.0),
        // On a tall phone there is some room below the picture.
        screen.bottom() - 26.0 - if is_desk { 170.0 } else { 0.0 },
    );
    let rect = Rect::from_center_size(center, vec2(width, 44.0));
    painter.rect_filled(rect, 22.0, ground().gamma_multiply(0.95));
    let edge = egui::Stroke::new(1.0_f32, hair());
    painter.rect_stroke(rect, 22.0, edge, egui::StrokeKind::Inside);
    let y = |galley: &egui::Galley| rect.center().y - galley.size().y / 2.0;
    let at = pos2(rect.left() + 14.0, y(&text_line));
    let place = Rect::from_min_size(at, text_line.size());
    painter.galley(at, text_line, ink());
    ui.interact(place, ui.scope_id().with(("pill", text)), Sense::hover())
        .widget_info(|| WidgetInfo::labeled(Role::Label, true, text));
    let Some(button) = button else {
        return false;
    };
    let place = rect.with_min_x(rect.right() - extra - 4.0);
    let response = ui.interact(place, ui.scope_id().with("pill button"), Sense::click());
    let at = pos2(place.left() + 12.0, y(&button));
    let name = button.text().to_string();
    let bottom = at.y + button.size().y;
    let right = at.x + button.size().x;
    ui.painter().galley(at, button, ink());
    widgets::line(ui.painter(), at.x, right, bottom, ink());
    widgets::focus_ring(ui, &response, place);
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, &name));
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
}

/// A line that moves along the lower edge of the canvas while the next picture is made.
fn busy(ui: &Ui, canvas: Rect, since: f64) {
    let wait = (since - PATIENCE).max(0.0) as f32;
    let left = std::time::Duration::from_millis(60);
    ui.ctx().request_repaint_after(left);
    if wait == 0.0 {
        return;
    }
    // It gets slower, because nobody knows how long it takes.
    let share = 1.0 - (-wait / 2.5).exp();
    let line = Rect::from_min_size(
        pos2(canvas.left(), canvas.bottom() - 3.0),
        vec2(canvas.width() * share, 3.0),
    );
    ui.painter().rect_filled(line, 0.0, ink());
}

/// A quieter sentence.
fn quiet(ui: &mut Ui, text: &str) {
    let text = RichText::new(text).font(sans(SMALL)).color(pencil());
    ui.add(egui::Label::new(text).wrap());
}

fn empty(ui: &mut Ui, cx: &mut Cx, area: Rect) {
    let margin = vec2(cx.frame.margin(), 0.0);
    let inner = Rect::from_min_max(area.min + margin, area.max - margin);
    ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
        ui.shrink_clip_rect(area);
        if cx.status.is_working() || cx.status.is_waiting() {
            // Whoever has just added photos wants to see that they are there.
            let text = "The collage appears here as soon as beaker has found the first birds.";
            ui.add(egui::Label::new(RichText::new(text).font(sans(BODY)).color(pencil())).wrap());
            ui.add_space(12.0);
            let photos = cx.shown.photos.clone();
            super::all_series::mosaic(ui, cx, &photos);
            return;
        }
        let (title, text) = (
            "No birds for a collage",
            "Beaker found no birds in these photos.",
        );
        super::note(ui, inner.width(), title, text, None);
    });
}
