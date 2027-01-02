//! Collages. Whoever opens this place sees a finished collage of their birds at once, and changes it with small pictures,
//! knobs and a finger on the canvas. This module decides what is made: `cast` which birds, `decide` what nobody has chosen,
//! and `panels` what can be chosen. The studio (`crate::collage::studio`) makes the pictures in the background, and `stage` shows them.

#[path = "animation.rs"]
pub mod animation;
mod backdrops;
#[path = "background.rs"]
mod background;
mod cast;
mod choose;
mod decide;
mod decorations;
mod film;
mod fonts;
#[path = "frames.rs"]
mod frames;
mod lettering;
pub mod library;
mod page;
mod panels;
mod piece;
#[path = "scene.rs"]
mod scene;
mod stage;
mod table;

#[cfg(test)]
pub use scene::Seen;

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use beaker::collage::dial::Dial;
use beaker::collage::geometry::wrap;
use beaker::collage::joints::Joints;
use beaker::collage::pattern::kaleidoscope::Way;
use beaker::collage::print::Technique;
use beaker::collage::{Aiming, Decoration, Layout, Look, Point, Scenery, Sizes, Stance};
use beaker::count;
use beaker::sort::{gather, Sort};
use beaker::species::Name;
use egui::{
    pos2, vec2, Align2, Context, CursorIcon, Key, Pos2, Rect, RichText, Role, Sense, Ui, UiBuilder,
    Vec2, WidgetInfo,
};

use self::backdrops::Backdrops;
use self::background::Backgrounds;
use self::cast::{Cast, New, Seat};
use self::choose::Chooser;
use self::decorations::Decor;
use self::film::Film;
use self::fonts::Fonts;
pub use self::panels::{text_field, title};
use self::piece::{Original, Place};
use self::stage::{Stage, Wish};
#[cfg(test)]
pub use self::table::knobs;
use super::{Aside, Cx, Drawer, Title, Verb, View};
use crate::collage::animation::{self as movement, Marks, Pace};
use crate::collage::cutouts::{Cut, Cutout, NoCutout};
use crate::collage::studio::{self, Answer, Desk, Order};
use crate::collage::{
    reason, Choice, Closeness, Decided, Decorated, Detail, Format, Hand, Kind, Knob, Looks, Make,
    Offer, Paper, Plan, Recipe, Source,
};
use crate::collection::{Collection, Item};
use crate::frame::Frame;
use crate::nav::{Over, Step};
use crate::stir;
use crate::style::{bold, ground, hair, ink, pencil, sans, BODY, SMALL};
use crate::view::{toggle_bones, Action};
use crate::wait::{Missing, Part};
use crate::widgets::{self, Button, Icon, Look as Tone, Turned};
use crate::work::Post;

/// Previews show no more birds than this, because they are small.
const FEW: usize = 9;
/// The pictures for previews need no more pixels than this.
const SMALL_CUTOUT: u32 = 360;
/// Birds that cannot turn far enough are given this turn, in degrees.
const FAR: f32 = 60.0;
/// How small and how large a person can make a bird, compared with the size that it had.
const LEAST: f32 = 0.3;
const MOST: f32 = 4.0;
/// The collage follows the letters that are typed when no other has come for so long, in seconds.
const PAUSE: f64 = 0.4;
/// How often to look whether it is time to decide without more cutouts.
const WAIT: Duration = Duration::from_millis(100);
/// Why nothing is made any more after a browser has stopped the studio twice in a row.
const STOPPED: &str = "the browser stopped it";

/// What the finger or the mouse does on the canvas.
#[derive(Clone, Copy, PartialEq)]
enum Touch {
    /// It moves the circle that the birds look at, which was so far from it.
    Aim(Point),
    /// It moves the bird of a seat, which was so far from it.
    Carry(u32, Point),
    /// It turns the bird of a seat, which was turned so far from the direction in which the finger was, in degrees. The last
    /// number is the size that the bird has on the stage if nobody has changed it.
    Turn(u32, f32, f32),
    /// Two fingers turn, enlarge and move the bird of a seat. The number is the same size, which only a collage has.
    Both(u32, Option<f32>),
}

/// A bird that comes in the place of another one. Until its picture is made, it is a piece of its photo.
struct Fresh {
    bird: u32,
    /// Where the other one was, in fractions of the canvas.
    area: Rect,
}

/// A picture that is or was on the screen.
#[derive(Clone, Default)]
struct Shown {
    number: u64,
    /// The seats of its birds.
    seats: Vec<u32>,
    /// See `Plan::places`.
    places: usize,
    /// The scene in which they have their places.
    scene: Option<u64>,
}

/// The size of a picture, and its file.
type Finished = ([u32; 2], Arc<Vec<u8>>);

/// A file that is made or ready.
struct File {
    number: u64,
    plan: Plan,
    kind: studio::Kind,
    /// As in `Asked`.
    cut: usize,
    fits: u32,
    joints: u32,
    planted: u32,
    done: Option<Result<Finished, String>>,
}

#[derive(Default)]
pub struct Collages {
    is_open: bool,
    /// Whether the browser leaves so little room that a square is larger than an upright picture. This does not change
    /// while the collage is open.
    is_short: bool,
    cast: Cast,
    choice: Choice,
    /// Each choice comes with the picture that showed it, so that every bird goes back to its place.
    past: Vec<(Choice, Shown)>,
    future: Vec<(Choice, Shown)>,
    /// What the collage was before a knob was turned, a text was typed or a bird was moved.
    before: Option<(Choice, Shown)>,
    /// What is on the screen.
    shown: Shown,
    /// What "Undo" or "Redo" goes back to, until it is on the screen, and the number of the order for this, or 0.
    back: Option<(Shown, u64)>,
    /// Birds that a person has put in while the collage was open. They do not wait for others.
    called: BTreeSet<u32>,
    turning: Option<Knob>,
    /// When the last letter was typed, while somebody types.
    typed: Option<f64>,
    /// The tab of which a phone shows the rare settings, because there is no room for all of them.
    turned_over: Option<table::Tab>,
    /// The seat of the bird that was touched.
    held: Option<u32>,
    touch: Option<Touch>,
    /// The side of a held bird on which its handle is, see `Wish::handle`.
    grip: Option<(u32, f32)>,
    /// The seat of the bird on which a finger or a mouse button has come down, which may be the start of a move.
    pressed: Option<u32>,
    /// Whether a bird or the circle has got another place that the picture from the studio does not show yet.
    has_moved: bool,
    /// Whether birds that were cut out later may move the ones that a person has arranged.
    takes_new: bool,
    /// Whether birds join while photos are being analyzed, until the last one is cut out.
    is_growing: bool,
    /// For how many birds there are places, as long as some are still to come. Otherwise this is 0.
    expected: usize,
    /// The same, but it stays when somebody moves a bird before all are there, so that the design does, too.
    planned: usize,
    /// Whether all birds have come, and the next picture is the one that stays.
    settles: bool,
    /// Since when beaker waits for cutouts to decide something.
    since: Option<f64>,
    /// How many birds are still to be cut out, and since when it has been so many.
    last_cut: (usize, f64),
    /// The birds in the previews with their seats, and how many of them were cut out.
    sample: Vec<(u32, u32)>,
    sampled: usize,
    fresh: Option<Fresh>,
    /// The photo that flowers and kaleidoscopes are cut from.
    original: Original,
    /// Whether a finger or the mouse moves the piece of it.
    is_dragging: bool,
    backdrops: Backdrops,
    backgrounds: Backgrounds,
    decor: Decor,
    /// The pictures behind the birds in the order in which they suit the birds.
    sceneries: Vec<Scenery>,
    library: library::Library,
    /// The decorations in the order in which they suit the birds and this picture behind them.
    offered: Vec<Decoration>,
    offered_on: Option<Scenery>,
    /// Whether beaker chooses decorations as soon as all birds have their places.
    decorates_soon: bool,
    fonts: Fonts,
    chooser: Chooser,
    /// While birds are chosen, the first one is shown as it is, and not as a pattern.
    is_first_plain: bool,

    /// One works on what is shown and saved, the other on previews.
    live: Option<Desk>,
    side: Option<Desk>,
    stage: Stage,
    film: Film,
    /// What was ordered last: its number, and everything that it depends on.
    ordered: Option<(u64, Asked)>,
    /// Pictures up to this number that are not on the screen yet are not wanted any more.
    outdated: u64,

    file: Option<File>,
    file_kind: Option<studio::Kind>,
    credits: page::Credits,
    /// Which collage a browser has stopped, and how often.
    broken: Option<(Choice, u32)>,
    animation: animation::Animation,
    scenes: scene::Scenes,
    /// In pixels.
    screen: [u32; 2],
    /// The size of the picture as a file, unless the birds are too small for it.
    size: [u32; 2],
}

/// What the large picture depends on.
#[derive(Clone, PartialEq)]
struct Asked {
    plan: Plan,
    /// Of the birds in `plan`, in the same order.
    seats: Vec<u32>,
    view: [u32; 2],
    is_rough: bool,
    /// Whether the studio has all the pixels of the photo that this needs.
    is_sharp: bool,
    /// How many birds were cut out. Others were round pieces of their photos.
    cut: usize,
    /// See `Cast`.
    fits: u32,
    /// The same if the birds sit on a branch, which they hold with their feet.
    joints: u32,
    /// See `Decor`.
    planted: u32,
}

impl View for Collages {
    fn title(&self, cx: &Cx) -> Title {
        let kind = self.kind();
        if let Some(knob) = self.turning {
            // The finger may lie on the knob.
            let (value, _) = self.knob_value(knob);
            return Title {
                text: format!("{} {}", knob.title(kind), knob.text(value)),
                note: String::new(),
                aside: Aside::Nothing,
            };
        }
        let turned = self.touch.filter(|_| self.is_loose());
        if let Some(Touch::Turn(seat, ..) | Touch::Both(seat, _)) = turned {
            let hand = self.choice.hands.get(&seat);
            if let Some(stance) = hand.and_then(|hand| hand.stance) {
                return Title {
                    text: match stance.turn.round() {
                        0.0 => "Upright".into(),
                        turn => format!("Turned {turn}°").replace('-', "−"),
                    },
                    note: String::new(),
                    aside: Aside::Nothing,
                };
            }
        }
        let seats = self.seats();
        let (there, out, unused) = match kind {
            Kind::Scene => (self.scenes.count(), self.scenes.without_place().len(), 0),
            _ => {
                let out = self.left_out(&seats).len();
                let unused = match kind {
                    Kind::Mosaic => self.unused(&seats).len(),
                    _ => 0,
                };
                (seats.len() - out - unused, out, unused)
            }
        };
        let birds = match there {
            0 => String::new(),
            birds => count(birds, "bird"),
        };
        let has_birds = !seats.is_empty();
        let left_out = match (out, unused) {
            (0, 0) => None,
            (out, 0) => Some(format!("{out} left out")),
            // Nothing is wrong with them: they don't help to make the large bird.
            (out, unused) => Some(format!("{} not used", out + unused)),
        };
        let of_page = match cx.nav.steps().last() {
            Some(Step::Background) => Some("Background"),
            Some(Step::Places) => Some("Places for birds"),
            _ => library::shelf(cx).map(library::Shelf::title),
        };
        if let Some(text) = of_page.or(self.dragged_joint()) {
            return Title {
                text: text.into(),
                note: String::new(),
                aside: Aside::Nothing,
            };
        }
        if is_choosing(cx) || !has_birds {
            let text = if is_choosing(cx) {
                "Choose birds"
            } else {
                "Collages"
            };
            return Title {
                text: text.into(),
                note: birds,
                aside: left_out.map_or(Aside::Nothing, Aside::Text),
            };
        }
        let note = if kind.is_of_one() || !kind.has_ground() && self.count() < 2 {
            String::new()
        } else if self.is_growing && !kind.has_ground() {
            // The number would go up before the birds are there.
            let there = self.base().seats.len();
            let birds = (there > 0).then(|| count(there, "bird"));
            birds.unwrap_or_default()
        } else {
            birds
        };
        // On a phone, the movement is chosen beside the designs.
        let has_paces = cx.frame.is_desk() && kind.can_move();
        let (note, aside) = match left_out {
            left_out if has_paces => {
                let parts = [Some(note).filter(|note| !note.is_empty()), left_out];
                let note = parts.into_iter().flatten().collect::<Vec<_>>().join(", ");
                let choices = Pace::ALL.map(|pace| {
                    let make = Make::Animate(movement::Make::Pace(pace));
                    (pace.title(), Action::Make(make))
                });
                (note, Aside::Choice(choices.into(), self.pace() as usize))
            }
            Some(left_out) => (note, Aside::Text(left_out)),
            None => (note, Aside::Nothing),
        };
        Title {
            text: kind.title(self.count()).into(),
            note,
            aside,
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if !self.is_open {
            // It can have been changed already, if somebody has selected birds for a collage.
            let past = self.past.iter_mut().map(|(choice, _)| choice);
            for choice in past.chain([&mut self.choice]) {
                choice.recipe = cx.settings.collage.clone();
            }
            self.animation.begin(cx.settings.plays);
            self.is_open = true;
            let area = ui.available_size();
            self.is_short = area.y < 1.05 * area.x;
        }
        let pixels = ui.pixels_per_point();
        let screen = ui.ctx().viewport_rect().size() * pixels;
        self.screen = [screen.x.round() as u32, screen.y.round() as u32];
        self.size = self.format(cx.frame).size(self.screen);
        self.hear(ui.ctx());
        let time = ui.input(|input| input.time);
        self.look(cx, time);
        if self.kind().has_ground() {
            self.survey_background(cx);
        }
        if self.since.is_some() {
            // Beaker doesn't wait for cutouts for ever.
            ui.ctx().request_repaint_after(WAIT);
        }
        let behind = self.choice.recipe.behind(self.kind());
        if let Some(photo) = self.backdrops.look(behind) {
            let excerpt = self.excerpt_of_background(cx, photo, false);
            cx.actions.extend(excerpt);
        }
        self.look_at_decorations(ui.ctx());
        self.fonts.look(&self.choice.recipe.fonts(self.kind()));
        let is_over =
            |input: &egui::InputState| !input.pointer.any_down() && !input.pointer.any_released();
        if self.is_dragging && ui.input(is_over) {
            // The picker was closed under the finger.
            self.is_dragging = false;
            self.commit(|_| {});
        }
        self.is_first_plain = is_choosing(cx);
        let area = ui.available_rect_before_wrap();
        if self.list().is_empty() {
            self.stage.clear();
            // What was ordered is not there any more.
            if let Some((.., asked)) = &mut self.ordered {
                asked.plan.birds.clear();
                self.shown.seats.clear();
            }
        }
        if self.list().is_empty() && (!is_choosing(cx) || cx.shown.kinds.is_empty()) {
            return self.empty(ui, cx, area);
        }
        let step = cx.nav.steps().last();
        if step.is_some() {
            self.held = None;
        }
        if is_choosing(cx) {
            self.choose_birds(ui, cx, area);
        } else if let Some(&Step::Library(shelf)) = step {
            self.library_page(ui, cx, shelf, area);
        } else if step == Some(&Step::Background) {
            self.choose_background(ui, cx, area);
        } else if step == Some(&Step::Places) {
            self.show_places(ui, cx, area);
        } else {
            let (canvas, film) = self.places(cx.frame, area);
            self.show(ui, cx, canvas);
            if let Some(film) = film {
                // The frame around the chosen one needs a little more.
                let clip = ui.clip_rect().intersect(film.expand(3.0));
                let builder = UiBuilder::new().max_rect(film).id_salt("film");
                ui.scope_builder(builder, |ui| {
                    ui.set_clip_rect(clip);
                    match self.holds_bird() {
                        true => self.other_photos(ui, cx),
                        false => self.designs(ui, cx),
                    }
                });
            }
            self.order(ui, cx, canvas);
        }
        if library::shelf(cx).is_none() {
            self.library.close();
        }
        if self.held.is_some() && !cx.settings.knows_collages {
            // The hint is not needed any more.
            let mut settings = cx.settings.clone();
            settings.knows_collages = true;
            cx.act(Action::Set(settings.into()));
        }
        self.forget_joints();
        for (key, make) in [
            (Key::Backspace, Make::TakeOut),
            (Key::Equals, Make::Grow(1.15)),
        ] {
            if self.held.is_some() && widgets::pressed(ui, key) {
                self.make(make, cx.collection);
            }
        }
        self.make_files(cx);
        self.make_page(ui, cx);
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let make = |text: &str, make: Make| Verb::new(text, Action::Make(make));
        let undo = self.undo_verbs(cx);
        let step = cx.nav.steps().last();
        if step == Some(&Step::Background) {
            return Vec::new();
        }
        if is_choosing(cx) || library::shelf(cx).is_some() || step == Some(&Step::Places) {
            let done = Verb::new("Done", Action::Up).look(Tone::Main);
            return undo.into_iter().chain([Verb::Space, done]).collect();
        }
        if self.list().is_empty() {
            return match self.past.is_empty() {
                true => Vec::new(),
                false => undo,
            };
        }
        let (is_desk, has_ground) = (cx.frame.is_desk(), self.kind().has_ground());
        let why = || {
            let is_on = cx.settings.shows_bones;
            let verb = Verb::new("Show why", toggle_bones(cx)).key(Key::B, "B");
            self.has_set().then(|| verb.symbol(Icon::Why, is_on))
        };
        if let Some(held) = self.held {
            let mut verbs = Vec::new();
            let is_bird = self.holds_bird();
            // On a phone, there is no room for all of them. The photo before is among the others, and the drawer has the layers and the
            // reasons. Whoever corrects the joints looks at how the bird moves then.
            let has_room = cx.frame != Frame::Hand || !self.can_move();
            let is_about_joints = !has_room && self.corrected_bird().is_some();
            if (self.present() > 1 || !is_bird) && !is_about_joints {
                verbs.push(make("Take out", Make::TakeOut).key(Key::Delete, "Del"));
            }
            let star = self.kind().star().filter(|_| is_bird);
            if let Some(star) = star.filter(|_| self.choice.stars != [held]) {
                verbs.push(make(star, Make::Star));
            } else if self.can_flip() && !is_about_joints {
                verbs.push(make("Flip", Make::Flip).key(Key::F, "F"));
            }
            if self.can_move() && !is_about_joints {
                verbs.push(make("−", Make::Grow(1.0 / 1.15)).key(Key::Minus, "−"));
                verbs.push(make("+", Make::Grow(1.15)).key(Key::Plus, "+"));
            }
            if is_bird && has_room && self.hand().is_some_and(Hand::is_changed) {
                verbs.push(make("Beaker's place", Make::Back));
            }
            if let Some((text, in_front)) = self.other_layer().filter(|_| has_room) {
                verbs.push(make(text, in_front));
            }
            if has_room || is_about_joints {
                verbs.extend(self.play_verb().into_iter().chain(undo));
            }
            verbs.push(Verb::Space);
            verbs.extend(why().filter(|_| has_room));
            verbs.push(make("Done", Make::Done).look(Tone::Main));
            return verbs;
        }
        let mut verbs = Vec::from_iter(self.play_verb());
        if let Some(of_file) = self.gif_verbs() {
            verbs.extend(of_file);
            return verbs;
        }
        verbs.extend(undo);
        let shuffle = make("Shuffle", Make::Shuffle).key(Key::S, "S");
        verbs.push(shuffle.enabled(self.kind().can_shuffle()));
        if has_ground && is_desk {
            // A phone has this button beside the birds, where there is more room.
            let arrange = Make::Animate(movement::Make::Arrange);
            verbs.push(make("Auto position", arrange));
        }
        verbs.push(Verb::Space);
        verbs.extend(why());
        // On a phone, the sheet that saves the collage leads there.
        if is_desk && !has_ground {
            let credits = Verb::new("Credits", Action::Show(Over::Credits));
            verbs.push(credits.enabled(!self.stage.is_empty()));
        }
        let save = Verb::new("Save", Action::Show(self.saving())).look(Tone::Main);
        verbs.push(save.enabled(self.can_be_saved()));
        verbs
    }

    fn missing(&self, cx: &Cx) -> Missing {
        let needs = self.needs();
        // What is on the screen is saved. While a sheet is open, no bird joins it, also if more were to come, and beaker decides nothing
        // about those that are not whole. So only birds that are asked for are missing.
        let mut seats = self.cast.seats(self.coming(), &self.choice.wanted);
        (seats.iter_mut()).for_each(|seat| seat.waits = seat.next.is_some());
        let [birds, bones] = self.cast.parts(&seats);
        let (birds, bones, has_picture) = match (cx.nav.over, cx.nav.steps().last()) {
            _ if self.gives_up() => return needs,
            (Some(Over::Collage), _) => (birds, Part::default(), self.made().is_some()),
            (Some(Over::Credits), _) => (birds, bones, self.has_page()),
            // The collage isn't on these pages.
            (_, Some(Step::Background | Step::Places)) => (needs.birds, Part::default(), true),
            _ => return needs,
        };
        Missing {
            birds,
            bones,
            pictures: !has_picture,
            ..Missing::default()
        }
    }

    fn drawer(&mut self, cx: &Cx) -> Option<&mut dyn Drawer> {
        let has_drawer = !self.list().is_empty() && cx.nav.steps().is_empty();
        has_drawer.then_some(self as &mut dyn Drawer)
    }

    fn all(&self, _: &Cx) -> Vec<Item> {
        let seats = self.seats().into_iter();
        seats.map(|seat| self.cast.item(seat.bird)).collect()
    }

    fn progress(&self) -> Option<f32> {
        self.share_of_gif()
    }
}

/// Whether a bird has no picture yet.
fn is_waiting(seat: &Seat) -> bool {
    seat.out.is_none() && seat.shown.is_none()
}

/// Sorts seats by their places in another list. Those that are not in it come last.
fn sort_like(seats: &mut [u32], others: &[u32]) {
    let place = |seat: &u32| others.iter().position(|other| other == seat);
    seats.order_by_key(|seat| place(seat).unwrap_or(usize::MAX));
}

/// What `App` calls.
impl Collages {
    /// Carries out what a button in the strip or in a sheet asked for.
    pub fn make(&mut self, make: Make, collection: &Collection) {
        match make {
            Make::Of(items) => {
                let bird = |item: Item| {
                    let best = || collection.photos[item.photo].best_bird();
                    Some(Item::bird(item.photo, item.bird.or_else(best)?))
                };
                let birds = items.into_iter().filter_map(bird);
                let birds = gather(birds.map(|item| self.cast.number(item)));
                self.choose(Source::Nobody, birds);
            }
            Make::Swap(item) => self.swap(item),
            Make::Shuffle if self.kind().has_ground() => {
                self.commit(|choice| choice.recipe.motion.seed += 1);
            }
            Make::Shuffle => {
                let kind = self.kind();
                let others = self.shuffled_decorations();
                // Now beaker decides anew, and only the photos count, and not which bird came first.
                let mut own = self.choice.seats.clone();
                let in_order = own.iter_mut();
                in_order.for_each(|own| own.order_by_key(|seat| self.cast.item(*seat)));
                let is_free = own.is_none() && !self.is_growing;
                let seats = is_free.then(|| self.cast.best());
                self.sample.clear();
                self.commit(|choice| {
                    choice.recipe.tune(kind).seed += 1;
                    choice.pieces.remove(&kind);
                    choice.seats = own;
                    choice.decided = Decided {
                        seats,
                        ..Decided::default()
                    };
                    if let Some((decorations, tried)) = others {
                        choice.decorate(decorations);
                        choice.tried = tried;
                    }
                });
            }
            Make::Undo => self.undo(),
            Make::Redo => self.redo(),
            Make::Done => self.held = None,
            Make::File(kind) => self.file_kind = Some(kind),
            Make::Words(words) => self.credits.write(words),
            Make::Animate(make) => self.make_animation(make),
            Make::InFront(is_in_front) => {
                let held = self.held;
                self.commit(|choice| {
                    let mut all = choice.decorations.iter_mut();
                    if let Some(one) = all.find(|one| Some(one.number) == held) {
                        one.is_in_front = Some(is_in_front);
                    }
                });
            }
            Make::TakeOut if !self.holds_bird() => {
                let held = self.held.take();
                let mut left = self.choice.decorations.clone();
                left.retain(|one| Some(one.number) != held);
                self.commit(|choice| choice.decorate(left));
            }
            Make::TakeOut => {
                // Whoever wants no birds at all touches "None".
                let seat = self.held_seat().filter(|_| self.present() > 1);
                self.held = None;
                self.take_out(seat.into_iter().map(|seat| seat.bird).collect());
            }
            Make::Star => {
                if let Some(held) = self.held.take() {
                    self.make_special(vec![held]);
                }
            }
            Make::Flip => {
                let now = self.held.and_then(|held| self.stance(held));
                self.handle(|hand| {
                    hand.stance = now.map(|Stance { turn, is_mirrored }| Stance {
                        turn: -turn,
                        is_mirrored: !is_mirrored,
                    });
                });
            }
            Make::Back => {
                let held = self.held;
                self.commit(|choice| _ = held.map(|held| choice.hands.remove(&held)));
            }
            Make::Grow(times) => {
                self.handle(|hand| hand.grown = (hand.grown * times).clamp(LEAST, MOST));
            }
        }
    }

    pub fn undo(&mut self) {
        if let Some(before) = self.past.pop() {
            let now = self.become_like(before);
            self.future.push(now);
        }
    }

    pub fn redo(&mut self) {
        if let Some(after) = self.future.pop() {
            let now = self.become_like(after);
            self.past.push(now);
        }
    }

    /// The same collage after photos were added, which have other places in the collection. `photos` are the paths before.
    /// If all of its birds are gone, it is a new one.
    pub fn move_to(mut self, photos: &[PathBuf], collection: &Collection) -> Self {
        let paths = collection.photos.iter().map(|photo| &photo.source.path);
        let now = HashMap::<&PathBuf, usize>::from_iter(paths.zip(0..));
        let gone = self.cast.move_to(|item| {
            let photo = *now.get(photos.get(item.photo)?)?;
            Some(Item { photo, ..item })
        });
        if self.list().iter().all(|seat| gone.contains(seat)) {
            return Self::default();
        }
        if !gone.is_empty() {
            self.choice.drop(&gone);
            self.library.own.retain(|photo| !gone.contains(photo));
            self.past.clear();
            self.future.clear();
        }
        (self.before, self.held, self.touch, self.fresh) = (None, None, None, None);
        (self.chooser, self.backgrounds) = Default::default();
        self.scenes.ask_again();
        self.backdrops.ask_again();
        self.original.ask_again();
        self
    }

    /// Returns the choice before. Whoever has touched a bird can go on with the one that has its place then.
    fn become_like(&mut self, (choice, shown): (Choice, Shown)) -> (Choice, Shown) {
        let place = |seat: u32| self.list().iter().position(|one| *one == seat);
        let place = self.held.and_then(place);
        let now = self.now();
        if shown.places > 0 {
            // More birds were to come then.
            (self.is_growing, self.expected) = (true, shown.places);
        }
        self.scenes.go_back(shown.scene);
        (self.choice, self.back) = (choice, Some((shown, 0)));
        let decoration = self.held.filter(|held| self.is_decoration(*held));
        self.held = place.and_then(|place| self.list().get(place).copied());
        self.held = self.held.or(decoration);
        self.fresh = None;
        now
    }

    /// Lets go of a bird. Returns whether there was one.
    pub fn let_go(&mut self) -> bool {
        self.held.take().is_some()
    }

    pub fn can_be_saved(&self) -> bool {
        match self.has_set() {
            true => self.now_shown().is_some(),
            false => !self.stage.is_empty(),
        }
    }

    /// The sheet that saves it.
    pub fn saving(&self) -> Over {
        match self.has_set() {
            true => Over::Animation,
            false => Over::Collage,
        }
    }

    /// What to keep in the settings, if it has changed. Titles belong to one collage.
    pub fn recipe(&self, known: &Recipe) -> Option<Recipe> {
        let is_busy = self.turning.is_some() || self.typed.is_some() || !self.is_open;
        let paper = match self.choice.recipe.paper {
            Paper::Photo(_) => known.paper,
            paper => paper,
        };
        let recipe = Recipe {
            title: String::new(),
            paper,
            ..self.choice.recipe.clone()
        };
        (!is_busy && recipe != *known).then_some(recipe)
    }

    /// Takes a picture of a bird from `work::Cutting`.
    pub fn put(&mut self, post: &Post, number: u32, cutout: Result<Box<Cutout>, NoCutout>) {
        if self.gives_up() || !self.cast.put(number, &cutout, &self.choice.wanted) {
            return;
        }
        let Ok(cutout) = cutout else {
            return;
        };
        self.live
            .get_or_insert_with(|| Desk::open(post, "picture"))
            .add(number, &cutout);
        self.side
            .get_or_insert_with(|| Desk::open(post, "previews"))
            .add(number, &cutout.at_most(SMALL_CUTOUT));
    }

    /// Takes the joints of a bird, if beaker has found them.
    pub fn put_joints(&mut self, number: u32, joints: Option<Box<Joints>>) {
        let is_new = self.cast.put_joints(number, joints.is_some());
        if let (true, Some(live), Some(joints)) = (is_new, &self.live, joints) {
            live.order(Order::Joints(number, joints));
        }
    }

    /// Takes a part of a photo from `work::excerpt`.
    pub fn see(
        &mut self,
        ctx: &Context,
        bird: u32,
        closeness: Closeness,
        detail: Result<Detail, String>,
    ) {
        if closeness != Closeness::Whole && self.backdrops.has_asked(bird) {
            return self.backdrops.see(closeness, detail);
        }
        if self.scenes.has_asked(bird) {
            return self.scenes.see(detail);
        }
        let live = self.live.as_ref();
        self.original.take(ctx, bird, closeness, detail, live);
    }

    /// What the sheet for saving shows.
    pub fn offer(&self, collection: &Collection) -> Offer {
        let (kinds, kind) = self.file_kinds();
        let done = self.made();
        let plan = self.file.as_ref().map(|file| &file.plan);
        let birds = plan.map_or(&[][..], |plan| &plan.birds);
        let mut photos = Vec::from_iter(birds.iter().map(|&bird| self.cast.item(bird).photo));
        photos.order_by(Ord::cmp);
        photos.dedup();
        let photos = photos.into_iter().map(|photo| &collection.photos[photo]);
        let in_front = |birds: &Vec<_>| beaker::collage::in_front(birds).count();
        let found = photos
            .clone()
            .filter_map(|photo| photo.record.birds.as_ref());
        let has_others = birds.len() < found.map(in_front).sum();
        let mut photos =
            Vec::from_iter(photos.map(|photo| photo.source.path.display().to_string()));
        photos.order_by(Ord::cmp);
        let own = &collection.own().names;
        let is_own = |number: &u32| own.contains_key(&self.cast.item(*number));
        let differs = |plan: &Plan| {
            let is_moved = plan.decorations.iter().any(|(_, hand)| hand.is_changed());
            let differs = [
                (
                    !plan.hands.is_empty(),
                    "does not move the birds that you moved",
                ),
                (is_moved, "does not move the decorations that you moved"),
                (
                    has_others && plan.choices.piece.is_none(),
                    "adds the other birds in these photos",
                ),
            ];
            Vec::from_iter(
                differs
                    .into_iter()
                    .filter_map(|(is, what)| is.then_some(what)),
            )
        };
        let is_corrected =
            plan.is_some_and(|plan| !plan.names.is_empty()) && birds.iter().any(is_own);
        let has_text = |plan: &Plan| {
            let has_names = self.kind().has_names() && plan.style.has_names;
            has_names || !plan.title.text.trim().is_empty()
        };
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
            name: format!("{}.{}", self.file_name(self.kind()), kind.extension()),
            // It does not know the names that somebody has corrected.
            command: plan
                .filter(|_| !is_corrected)
                .map(|plan| {
                    let mut plan = plan.clone();
                    // Without a color, the command would take the photo.
                    let is_cut_out = self.kind().is_from_photo() && !plan.is_from_photo;
                    if let (true, Paper::Auto) = (is_cut_out, plan.paper) {
                        plan.paper = Paper::Color(self.paper_color());
                    }
                    let path_of = |number: u32| {
                        let photo = &collection.photos[self.cast.item(number).photo];
                        photo.source.path.display().to_string()
                    };
                    let main = plan.stars().into_iter().map(path_of);
                    let behind = match plan.paper {
                        Paper::Photo(number) => path_of(number),
                        _ => String::new(),
                    };
                    plan.command(&photos, &Vec::from_iter(main), &behind)
                })
                .unwrap_or_default(),
            differs: plan.map(differs).unwrap_or_default(),
            has_text: plan.is_some_and(has_text),
            lacks: plan.map_or_else(Vec::new, |plan| {
                let lacks = self.lacks(plan).into_iter();
                lacks
                    .filter_map(|(what, lacks, _)| lacks.then_some(what))
                    .collect()
            }),
        }
    }
}

impl Collages {
    /// The seats of the collage. See `Choice`.
    fn list(&self) -> &[u32] {
        let Choice { seats, decided, .. } = &self.choice;
        let seats = seats.as_deref().or(decided.seats.as_deref());
        seats.unwrap_or(&self.cast.offered)
    }

    fn seats(&self) -> Vec<Seat> {
        let mut seats = self.cast.seats(self.list(), &self.choice.wanted);
        for seat in &mut seats {
            if let Some(&why) = self.choice.empty.get(&seat.id) {
                (seat.shown, seat.out) = (None, Some(why));
            }
        }
        seats
    }

    /// The seats in the order of the photos, which doesn't change when a bird takes a place in the picture.
    fn in_row(&self) -> Vec<Seat> {
        let mut seats = self.seats();
        seats.order_by_key(|seat| self.cast.item(seat.id));
        seats
    }

    fn held_seat(&self) -> Option<Seat> {
        let held = self.held?;
        self.seats().into_iter().find(|seat| seat.id == held)
    }

    /// Whether this is the number of a decoration, and not that of a seat.
    fn is_decoration(&self, number: u32) -> bool {
        let mut all = self.choice.decorations.iter();
        all.any(|one| one.number == number)
    }

    /// Whether a bird is held, and not a decoration.
    pub fn holds_bird(&self) -> bool {
        self.held.is_some_and(|held| !self.is_decoration(held))
    }

    /// What is shown in a seat. Decorations are their own.
    fn shown_in(&self, seat: u32) -> Option<u32> {
        if self.is_decoration(seat) {
            return Some(seat);
        }
        let seats = self.seats();
        seats.into_iter().find(|one| one.id == seat)?.shown
    }

    /// What was tapped moves a little. In a pattern, nobody knows which bird it is.
    fn answer(&mut self, ui: &Ui, at: Option<Pos2>) {
        let Some(at) = at else {
            return;
        };
        let birds = &self.cast.birds;
        if self.kind().has_ground() {
            if let Some(bird) = self.scenes.bird_at(at) {
                let way = stir::Way::of_bird(bird, birds[bird as usize].about.pose);
                stir::tap(ui.ctx(), scene::Set::id(bird), way);
            }
            return;
        }
        let number = self.stage.bird_at(birds, at);
        let mut decorations = self.choice.decorations.iter();
        let decoration = decorations.find(|one| Some(one.number) == number);
        let way = match decoration {
            Some(one) => stir::Way::of(one.what.origin()),
            None => {
                let pose = number.and_then(|number| birds[number as usize].about.pose);
                stir::Way::of_bird(number.unwrap_or_default(), pose)
            }
        };
        if number.is_some() || self.stage.is_whole() && self.stage.places().is_empty() {
            self.stage.tap(ui.ctx(), birds, number, at, way);
        }
    }

    /// The seat of the bird at a point of the screen, or a decoration.
    fn seat_at(&self, at: Option<Pos2>) -> Option<u32> {
        let shown = match self.kind().has_ground() {
            true => self.scenes.bird_at(at?)?,
            false => self.stage.bird_at(&self.cast.birds, at?)?,
        };
        if self.is_decoration(shown) {
            return Some(shown);
        }
        let seat = |seat: Seat| (seat.shown == Some(shown)).then_some(seat.id);
        self.seats().into_iter().find_map(seat)
    }

    /// How many birds there are to choose a design for, or will be.
    fn count(&self) -> usize {
        self.present().max(self.expected).max(self.planned)
    }

    /// The seats that the collage has or is going to have.
    fn coming(&self) -> &[u32] {
        self.cast.coming.as_deref().unwrap_or(self.list())
    }

    /// How many of the birds with these seats have their final picture, and how many have their joints.
    fn parts(&self, seats: &[u32]) -> [Part; 2] {
        // All of them matter for what happens to each.
        let mut all = self.cast.seats(self.coming(), &self.choice.wanted);
        all.retain(|seat| seats.contains(&seat.id));
        self.cast.parts(&all)
    }

    /// What the collage still needs, whatever is open beside it.
    pub fn needs(&self) -> Missing {
        if self.gives_up() {
            return Missing::default();
        }
        let [mut birds, _] = self.parts(self.coming());
        let [_, mut bones] = self.parts(&self.with_joints(self.coming()));
        let has_set = self.has_set();
        if self.is_growing {
            // Photos that are left can have other birds.
            birds.all = birds.all.max(self.planned);
            bones.all = bones.all.max(if has_set { self.planned } else { 0 });
        }
        let comes = self.is_growing || birds.left() > 0 || bones.left() > 0;
        let is_still = !self.is_handled();
        let pictures = !self.kind().has_ground() && (comes || is_still && self.draws());
        let scene = has_set && (comes || pictures || is_still && self.plans());
        Missing {
            birds,
            bones,
            scene,
            pictures,
            frames: scene || has_set && is_still && self.scenes.lacks_frames(),
            ..Missing::default()
        }
    }

    /// Whether the large picture of the birds that are there is still being made, or a file for it is on its way.
    pub fn draws(&self) -> bool {
        let has_birds = !self.ready().is_empty();
        let Some((_, asked)) = self.ordered.as_ref().filter(|_| has_birds) else {
            return has_birds;
        };
        if self.has_failed() {
            return false;
        }
        self.is_ordered()
            || !self.stage.is_whole() && !self.stage.has_all_birds()
            || !self.is_decided(self.kind())
            || self.kind().is_from_photo() && self.original.is_waiting()
            || self.waits_for_files(&asked.plan)
    }

    /// Whether there is no picture of the birds that are there, because the studio could not make it. Then they cannot move in it, either.
    pub(super) fn has_failed(&self) -> bool {
        let ordered = self.ordered.as_ref().map(|(number, _)| *number);
        !self.kind().has_ground()
            && self.stage.problem.is_some()
            && ordered == Some(self.stage.shown)
    }

    /// Whether the plan for the birds that are there is still being made, or the picture of its place is on its way.
    fn plans(&self) -> bool {
        if self.kind().has_ground() {
            return self.plans_scene();
        }
        if self.has_failed() {
            return false;
        }
        let is_planned = |sheet| self.scenes.has_planned(&sheet, self.cast.joints);
        !self.ready().is_empty() && !self.sheet().is_some_and(is_planned)
    }

    /// How many there are now.
    fn present(&self) -> usize {
        let seats = self.seats();
        seats.iter().filter(|seat| seat.out.is_none()).count()
    }

    /// Whether more birds are to come by themselves.
    fn is_open(&self) -> bool {
        let waits = || self.parts(self.coming())[0].left() > 0;
        let has_round = || self.expected > 0 && !self.gives_up() && waits();
        self.is_growing || self.is_waiting() || has_round()
    }

    /// The seats with a picture, and the birds in the pictures.
    fn ready(&self) -> Vec<(u32, u32)> {
        let seats = self.seats().into_iter();
        seats
            .filter_map(|seat| Some((seat.id, seat.shown?)))
            .collect()
    }

    /// The seats of the birds that have a place in the picture.
    fn in_place(&self) -> Vec<u32> {
        let ready = self.ready().into_iter();
        let in_place = ready.filter(|(_, bird)| self.stage.home(*bird).is_some());
        in_place.map(|(seat, _)| seat).collect()
    }

    /// The seats of the birds whose joints the design needs: those that move, or that hold on to a branch. Beaker looks for them when no more
    /// birds are to come. Nothing may wait for the joints of others.
    fn with_joints(&self, seats: &[u32]) -> Vec<u32> {
        let special = || self.special_in(Kind::Branch);
        match self.kind() {
            _ if self.has_set() => seats.to_vec(),
            Kind::Branch => Some(special())
                .filter(|some| !some.is_empty())
                .unwrap_or(seats.to_vec()),
            _ => Vec::new(),
        }
    }

    /// The birds that beaker leaves out, and why.
    fn left_out(&self, seats: &[Seat]) -> Vec<(u32, &'static str)> {
        let left_out = self.stage.left_out();
        let out = seats.iter().filter_map(|seat| {
            let flaw = left_out.iter().find(|(bird, _)| Some(*bird) == seat.shown);
            let flaw = flaw.filter(|_| !self.choice.stays(seat.id));
            let why = seat.out.or(flaw.map(|(_, flaw)| reason(*flaw)))?;
            Some((seat.bird, why))
        });
        out.collect()
    }

    /// The birds that are not in a pattern, although nothing is wrong with them. A pattern of a few birds doesn't even get the
    /// others.
    fn unused(&self, seats: &[Seat]) -> Vec<u32> {
        let plan = self.ordered.as_ref().map(|(.., asked)| &asked.plan);
        let plan = plan.filter(|_| self.stage.is_whole() && !self.has_birds());
        let Some(plan) = plan else {
            return Vec::new();
        };
        let (unused, kind) = (self.stage.unused(), self.kind());
        let is_of_few = kind.is_of_one() && !kind.is_from_photo();
        let is_unused =
            |bird: u32| unused.contains(&bird) || is_of_few && !plan.birds.contains(&bird);
        let seats = seats.iter().filter(|seat| seat.out.is_none());
        let seats = seats.filter(|seat| seat.shown.is_some_and(is_unused));
        seats.map(|seat| seat.bird).collect()
    }

    fn kind(&self) -> Kind {
        let kind = self.choice.kind(self.count());
        let is_own = self.choice.recipe.kind == Some(kind);
        match self.is_first_plain && kind.is_of_one() && !is_own {
            true => Kind::Page,
            false => kind,
        }
    }

    /// Whether there are birds to touch. Patterns are a single picture.
    fn has_birds(&self) -> bool {
        self.kind().pattern().is_none()
    }

    /// Whether birds can be moved by hand. In some designs they have several places, and only one of them would move.
    fn can_move(&self) -> bool {
        self.is_loose() || self.kind().has_ground()
    }

    /// Whether each bird lies on paper in one place. So it can be turned around its middle, and decorations can be beside it.
    fn is_loose(&self) -> bool {
        self.choice.recipe.is_loose(self.kind())
    }

    /// Whether the held bird can look to the other side. One that goes around in a scene does so anyway.
    fn can_flip(&self) -> bool {
        let side = || self.scenes.is_mirrored(self.held_bird()?);
        self.is_loose() || self.kind().has_ground() && side().is_some()
    }

    /// What a person did to the bird that is held, or to a decoration.
    fn hand(&self) -> Option<&Hand> {
        self.choice.hands.get(&self.held?)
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

    /// The picture in which the birds have the places that they should keep.
    fn base(&self) -> &Shown {
        self.back.as_ref().map_or(&self.shown, |(shown, _)| shown)
    }

    fn now(&self) -> (Choice, Shown) {
        let shown = Shown {
            scene: self.scenes.last(),
            ..self.base().clone()
        };
        (self.choice.clone(), shown)
    }

    /// Everything from here to the next `commit` is one step for undoing.
    fn begin(&mut self) {
        if self.before.is_none() {
            self.before = Some(self.now());
        }
    }

    /// Changes the collage, so that it can be undone.
    fn commit(&mut self, change: impl FnOnce(&mut Choice)) {
        self.begin();
        change(&mut self.choice);
        let before = self.before.take();
        if let Some(before) = before.filter(|(choice, _)| *choice != self.choice) {
            self.past.push(before);
            self.future.clear();
        }
    }

    /// The bird of this seat is the one in the middle, the large one and so on, or a pattern repeats the birds of these seats.
    /// Without any, beaker chooses.
    fn make_special(&mut self, seats: Vec<u32>) {
        self.commit(|choice| {
            choice.stars = seats;
            choice.pieces.clear();
        });
    }

    fn design(&mut self, kind: Kind) {
        // The bird has another place now, also if a finger is still on it.
        (self.held, self.touch, self.pressed) = (None, None, None);
        self.commit(|choice| {
            if choice.recipe.kind != Some(kind) {
                choice.recipe.kind = Some(kind);
                choice.hands.clear();
            }
        });
    }

    /// Another collage: of the birds that beaker chooses in this way, or of these.
    fn choose(&mut self, source: Source, birds: BTreeSet<u32>) {
        (self.held, self.expected, self.planned) = (None, 0, 0);
        self.credits.write(Default::default());
        self.commit(|choice| {
            *choice = Choice {
                recipe: choice.recipe.clone(),
                decorations: choice.decorations.clone(),
                source,
                fixes: std::mem::take(&mut choice.fixes),
                seats: (source == Source::Nobody).then(|| birds.iter().copied().collect()),
                wanted: birds,
                ..Choice::default()
            };
        });
        self.scenes.go_back(None);
    }

    /// Changes the birds. From now on, the person decides which there are.
    fn change_birds(&mut self, change: impl FnOnce(&mut Choice)) {
        let list = self.list().to_vec();
        self.commit(|choice| {
            let count = list.len();
            choice.seats.get_or_insert(list);
            change(choice);
            if choice.seats.as_ref().is_some_and(|all| all.len() != count) {
                // Beaker chooses a design for so many.
                choice.decided.count = 0;
            }
        });
    }

    /// Puts birds in, whatever they look like.
    fn put_in(&mut self, birds: Vec<u32>) {
        let seats = self.seats();
        let mut taken = BTreeSet::new();
        // One that beaker has left out gets its seat, and so does another photo of it.
        let birds = birds.into_iter().map(|bird| {
            let is_its = |seat: &&Seat| seat.bird == bird || self.cast.is_empty_for(seat, bird);
            let seat = seats.iter().find(is_its).map(|seat| seat.id);
            (bird, seat.filter(|seat| taken.insert(*seat)))
        });
        self.seat(birds.collect());
    }

    /// Gives birds the seats of others, or new ones.
    fn seat(&mut self, birds: Vec<(u32, Option<u32>)>) {
        let seats = self.seats();
        // On a branch there is room for a few, and whoever puts a bird in wants to see it there.
        let is_branch = self.kind() == Kind::Branch;
        let mut sitting = is_branch.then(|| self.in_place());
        let count = sitting.as_ref().map_or(0, Vec::len);
        self.called.extend(birds.iter().map(|(bird, _)| *bird));
        self.change_birds(|choice| {
            for (bird, seat) in birds {
                // Beaker can have given the seat that was meant for this bird to another one, which stays.
                let other = seats.iter().find(|one| one.id == bird && one.bird != bird);
                if let Some(other) = other.filter(|_| seat != Some(bird)) {
                    choice.replace(bird, other.bird);
                }
                match seat {
                    Some(seat) => choice.replace(seat, bird),
                    None => {
                        choice.seats.get_or_insert_default().push(bird);
                        choice.want(bird);
                        sitting.iter_mut().for_each(|all| all.push(bird));
                    }
                }
            }
            if let Some(all) = sitting.filter(|all| all.len() > count) {
                choice.stars = all;
            }
        });
    }

    fn take_out(&mut self, birds: Vec<u32>) {
        let seats = self.seats();
        if !seats.iter().any(|seat| birds.contains(&seat.bird)) {
            return;
        }
        // Without this bird, others could be too small or too blurred, or not any more.
        let left_out = self.left_out(&seats);
        let there = self.base().seats.clone();
        self.change_birds(|choice| {
            for Seat { id, bird, .. } in seats {
                if !birds.contains(&bird) {
                    match left_out.iter().find(|(other, _)| *other == bird) {
                        Some((_, why)) => _ = choice.empty.insert(id, why),
                        None => choice.kept.extend(there.contains(&id).then_some(id)),
                    }
                    continue;
                }
                choice
                    .seats
                    .iter_mut()
                    .for_each(|all| all.retain(|one| *one != id));
                choice.wanted.remove(&id);
                choice.kept.remove(&id);
                choice.empty.remove(&id);
                choice.out.push(bird);
                choice.stars.retain(|star| *star != id);
                let decided = choice.decided.stars.values_mut();
                decided.for_each(|stars| stars.retain(|star| *star != id));
            }
        });
    }

    /// Another photo in place of the bird that is held, at the same place.
    fn swap(&mut self, item: Item) {
        let Some(seat) = self.held_seat() else {
            return;
        };
        let bird = self.cast.number(item);
        if bird == seat.bird {
            return;
        }
        let canvas = self.stage.canvas;
        let area = seat
            .shown
            .and_then(|shown| self.stage.area_of(&self.cast.birds, shown));
        let area = canvas.zip(area).map(|(canvas, area)| {
            let at = |at: Pos2| ((at - canvas.min) / canvas.size()).to_pos2();
            Rect::from_min_max(at(area.min), at(area.max))
        });
        let last = self.fresh.take().filter(|fresh| fresh.bird == seat.bird);
        let area = last.map(|fresh| fresh.area).or(area);
        self.fresh = area.map(|area| Fresh { bird, area });
        self.cast.swap(seat.shown.unwrap_or(seat.bird), bird);
        self.seat(vec![(bird, Some(seat.id))]);
        self.held = Some(bird);
    }

    /// The value of a knob, and whether somebody has set it.
    fn knob_value(&self, knob: Knob) -> (f32, bool) {
        match knob {
            Knob::Piece | Knob::Angle => self.piece_value(knob),
            Knob::Most | Knob::Own(Dial::Sizes) => {
                let (value, is_own) = self.choice.recipe.value(knob, self.kind(), self.size);
                (value.min(self.knob_range(knob)[1]), is_own)
            }
            _ => {
                let (mut value, is_own) = self.choice.recipe.value(knob, self.kind(), self.size);
                if knob == Knob::Own(Dial::Symmetry) && !is_own {
                    let way = self.piece_now().map(|(_, piece, _)| piece.way);
                    let way = Way::WALLPAPER.iter().position(|known| Some(*known) == way);
                    value = way.map_or(0.0, |way| way as f32 + 1.0);
                }
                // What a rosette or a layout has decided itself.
                let ring = self.stage.ring;
                match (
                    knob,
                    ring.filter(|_| !is_own && self.kind() == Kind::Rosette),
                ) {
                    (Knob::Copies, Some((count, _))) => value = count as f32,
                    (Knob::Space, Some((_, gap))) => value = (100.0 * gap).round(),
                    _ => {}
                }
                if let (Knob::Own(dial), false) = (knob, is_own) {
                    let arranged = self.stage.arranged.as_ref();
                    let found = arranged.and_then(|arranged| arranged.dials.own(dial));
                    value = found.unwrap_or(value);
                }
                // There are no more rings or kinds than birds, but a bird can be in several rings.
                let most = match (knob, self.special_count()) {
                    (Knob::Own(Dial::Birds), count @ 1..) => {
                        value = count as f32;
                        count
                    }
                    (Knob::Own(Dial::Birds), 0) => self.count().max(1),
                    (Knob::Own(Dial::Rings), 0) if !is_own => self.count().max(1),
                    (Knob::Own(Dial::Rings), count) if !is_own => count,
                    _ => usize::MAX,
                };
                let [least, highest, _] = self.knob_range(knob);
                (value.min(most as f32).clamp(least, highest), is_own)
            }
        }
    }

    /// The least and the greatest value with which these birds look good, and the step for keys.
    fn knob_range(&self, knob: Knob) -> [f32; 3] {
        let [least, most, step] = knob.range(self.kind());
        let arranged = self.stage.arranged.as_ref();
        let mut limits = arranged.into_iter().flat_map(|arranged| &arranged.limits);
        let limits = limits.find(|(dial, _)| knob == Knob::Own(*dial));
        // Each chosen bird has a ring.
        let least = match knob {
            Knob::Own(Dial::Rings) => least.max(self.special_count() as f32),
            _ => least,
        };
        let most = match knob {
            Knob::Most => most.min(self.ready().len().max(1) as f32),
            _ => most,
        };
        limits.map_or([least, most, step], |(_, [least, most])| {
            [*least, *most, step]
        })
    }

    /// How many birds somebody has chosen for this design.
    fn special_count(&self) -> usize {
        let stars = self.choice.stars.iter();
        let count = stars.filter(|star| self.list().contains(star)).count();
        count.min(self.choice.most_stars(self.kind(), self.size))
    }

    fn turn(&mut self, knob: Knob, turned: Turned) {
        let (value, is_done) = match turned {
            Turned::To(value) => (Some(value), false),
            Turned::Done(value) => (Some(value), true),
            Turned::Reset => (None, true),
        };
        self.begin();
        self.turning = (!is_done).then_some(knob);
        match knob {
            Knob::Piece | Knob::Angle => self.shape_piece(knob, value),
            _ => {
                let kind = self.kind();
                self.choice.recipe.turn(knob, kind, value);
            }
        }
        if is_done {
            self.commit(|_| {});
        }
    }

    /// What is typed is undone at once.
    fn type_text(&mut self, ui: &Ui, field: impl Fn(&mut Recipe) -> &mut String, text: String) {
        self.begin();
        self.typed = Some(ui.input(|input| input.time));
        *field(&mut self.choice.recipe) = text;
    }

    /// Changes the bird that is held.
    fn handle(&mut self, change: impl FnOnce(&mut Hand)) {
        if let Some(held) = self.held.filter(|_| self.can_move()) {
            self.commit(|choice| change(choice.hand(held)));
        }
    }

    /// Looks which birds there are, asks for pictures of those that have none yet, and decides what follows from them.
    fn look(&mut self, cx: &mut Cx, time: f64) {
        // Whoever saves the collage or its credits wants what is on the screen.
        let is_fixed = is_saving(cx) && self.ordered.is_some();
        let new = (!is_fixed).then(|| self.look_for_birds(cx));
        if !self.gives_up() {
            self.ask(cx, new);
        }
        if is_fixed {
            return;
        }
        self.expect(cx);
        self.decide(cx, time);
        let is_out = |seat: Option<Seat>| seat.is_none_or(|seat| seat.out.is_some());
        if self.holds_bird() && is_out(self.held_seat()) {
            self.held = None;
        }
    }

    /// Finds out which birds the collage has and which ones come, and returns what happens to these.
    fn look_for_birds(&mut self, cx: &Cx) -> New {
        // Other birds are another collage, which begins without changes.
        let source = self.choice.source;
        let is_changed = self.past.iter().any(|(past, _)| past.source == source);
        // Another design does not keep new birds away, but other birds and other places do.
        let has_own = self.choice.seats.is_some()
            // In a scene, the others stay where they are when one more comes.
            || !self.choice.hands.is_empty() && !self.kind().has_ground();
        let is_working = cx.status.is_working();
        let begins = is_working && (!is_changed || self.list().is_empty());
        self.is_growing = !has_own && (self.is_growing || begins);
        let new = match self.is_growing {
            true if is_working => New::Join,
            false if has_own || is_changed => New::Wait,
            _ => New::Complete,
        };
        let seats = self.choice.seats.as_deref();
        let seats = seats.or(self.choice.decided.seats.as_deref());
        let special = self.in_use();
        self.cast.look(cx, source, seats, new, &special);
        new
    }

    /// Asks for everything that can be made now: what the open sheet shows, then the birds, and then their joints.
    fn ask(&mut self, cx: &mut Cx, new: Option<New>) {
        let mut seats = self.coming().to_vec();
        if !self.is_growing {
            // Those on which a decision depends come first.
            let first = self.in_order(cx);
            let place = |seat: &u32| first.iter().position(|one| one.id == *seat);
            seats.order_by_key(|seat| place(seat).unwrap_or(usize::MAX));
        }
        let (collection, has_set) = (cx.collection, self.has_set());
        let ask = |own: &Self, seats: &[u32]| {
            let wanted = &own.choice.wanted;
            own.cast.ask(collection, seats, wanted, has_set)
        };
        let mut cuts = ask(self, &seats);
        let is_new = self.is_growing || self.cast.coming.is_some();
        if new == Some(New::Complete) && cuts.is_empty() && is_new {
            self.cast.complete(&self.choice.wanted);
            (self.is_growing, self.settles, self.planned) = (false, true, 0);
        }
        let is_last = new.is_some_and(|new| new != New::Join) && cuts.is_empty();
        // The last birds get the places that are kept for them before others leave, so that the picture changes only once.
        if is_last && !(self.keeps_places() && self.takes_places()) {
            let seats = self.list().to_vec();
            self.cast.judge(&seats, &self.choice.wanted);
            cuts = ask(self, &seats);
        }
        if cuts.is_empty() && !self.is_growing {
            let seats = self.with_joints(self.list());
            cuts = self
                .cast
                .ask_joints(collection, &seats, &self.choice.wanted);
        }
        if cuts.is_empty() && !self.is_open() && self.choice.seats.is_none() {
            cuts = self
                .cast
                .ask_ahead(collection, &self.choice.wanted, has_set);
        }
        if cx.nav.over == Some(Over::Credits) {
            // On the page with the credits, birds stand on an edge.
            let seats = self.coming().to_vec();
            cx.cuts = self
                .cast
                .ask_joints(collection, &seats, &self.choice.wanted);
            let is_other = |cut: &Cut| cx.cuts.iter().all(|own| own.number != cut.number);
            cuts.retain(is_other);
            cuts.iter_mut().for_each(|cut| cut.is_rest = true);
        }
        cx.cuts.extend(cuts);
    }

    /// The seats of the birds that are special in a design.
    fn special_in(&self, kind: Kind) -> Vec<u32> {
        self.choice.special(kind, self.size, self.list())
    }

    /// The seats of the birds that are special in the picture, and of the one whose photo it repeats a piece of.
    fn in_use(&self) -> Vec<u32> {
        let mut all = self.special_in(self.kind());
        all.extend(self.choice.pieces.values().map(|(bird, _)| *bird));
        all
    }

    /// Finds out how many birds there will be, and keeps places for them. The number is decided together with the paper, and stays,
    /// because another one would move all birds.
    fn expect(&mut self, cx: &Cx) {
        // Nothing may slip away from a finger that comes to the handle of the held bird.
        if self.held.is_some() && !self.is_arranged() {
            return;
        }
        let present = self.present();
        let is_begun = !self.choice.decided.colors.is_empty();
        // The free places end when the birds that are ready for them are in the picture, and not when the last bird has come. A bird
        // that comes in without a place moves all others.
        if !self.is_open() && !self.is_arranged() && self.takes_places() {
            return;
        }
        if !self.is_open() || self.is_arranged() {
            self.settles |= self.expected > 0 && !self.is_arranged();
            self.expected = 0;
        } else if !self.is_growing {
            // All birds are known, and some have no picture yet.
            if !is_begun || self.expected > 0 {
                self.expected = self.expected.clamp(present, self.list().len());
            }
        } else if !is_begun || self.expected == 0 {
            // Places for a few birds more would move all others, so these birds come in at the end.
            let to_come = self.cast.to_come(cx);
            if !is_begun || to_come >= present {
                let most = cast::most(cx).max(present);
                self.expected = (present + to_come).min(most);
            }
            if is_begun && self.expected > 0 {
                self.choice.decided.count = self.expected;
            }
        }
        if self.is_growing {
            self.planned = self.planned.max(self.expected);
        }
    }

    /// Whether the present design keeps places for birds that are still to come.
    fn keeps_places(&self) -> bool {
        let (kind, seats) = (self.kind(), self.list());
        self.choice.places(kind, self.size, self.expected, seats) > 0
    }

    /// Whether birds are ready for the free places of the last picture that was ordered. Once they are ordered, too, it doesn't matter
    /// whether the studio shows them.
    fn takes_places(&self) -> bool {
        let ready = self.ready();
        self.ordered.as_ref().is_some_and(|(.., asked)| {
            let is_new = |(_, bird): &(u32, u32)| !asked.plan.birds.contains(bird);
            ready.len() <= asked.plan.places && ready.iter().any(is_new)
        })
    }

    /// Puts in the birds that beaker has found since the person has changed the collage.
    fn add_new(&mut self) {
        let new = std::mem::take(&mut self.cast.new);
        let new = Vec::from_iter(new.into_iter().map(|item| self.cast.number(item)));
        if !self.choice.hands.is_empty() {
            // Beaker could propose another photo in place of one that was moved.
            let list = self.list().to_vec();
            self.choice.seats.get_or_insert(list);
        }
        if self.choice.seats.is_some() {
            self.change_birds(|choice| choice.seats.iter_mut().for_each(|all| all.extend(&new)));
        }
        let (special, list) = (self.in_use(), self.list().to_vec());
        let all = self.cast.completed(&list, &special);
        match &mut self.choice.decided.seats {
            Some(seats) => *seats = all,
            None => self.cast.offered = all,
        }
        self.takes_new = true;
    }

    /// Takes what the studio has made.
    fn hear(&mut self, ctx: &Context) {
        let mut is_broken = false;
        // While a bird is moved, the others stay where they are. egui only reports a drag some frames after the finger has
        // come down, and until then no bird may slip away from under it.
        let is_pressed = self.pressed.is_some() && ctx.input(|input| input.pointer.any_down());
        let is_busy = is_pressed || self.touch.is_some();
        // In a scene, they stay there anyway, and need the next frames.
        let live = self.live.as_ref();
        let live = live.filter(|_| !is_busy || self.kind().has_ground());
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
                (Answer::Page(number, result), bytes) => {
                    self.broken = None;
                    self.credits.take(ctx, number, result, bytes);
                }
                (Answer::Film(answer), bytes) => self.animation.take_film(answer, bytes),
                (Answer::Scene(answer), bytes) => self.scenes.take(ctx, answer, bytes),
                (told, _) if told.number().is_some_and(|number| number <= self.outdated) => {}
                (Answer::Cutout { bird, area, size }, Some(bytes)) => {
                    self.original.take_cutout(ctx, bird, area, size, &bytes);
                }
                (answer, bytes) => {
                    if let (Answer::Whole { number, piece, .. }, Some((ordered, asked))) =
                        (&answer, &mut self.ordered)
                    {
                        if let Some(piece) = piece.filter(|_| number == ordered) {
                            self.original.find(&mut asked.plan, piece);
                            asked.is_sharp |=
                                !asked.is_rough && self.original.has_all(&asked.plan, asked.view);
                        }
                    }
                    self.stage.take(ctx, self.cast.birds.len(), (answer, bytes));
                }
            }
        }
        let ordered = self.ordered.as_mut();
        let shown = ordered.filter(|(number, ..)| *number == self.stage.shown);
        if let Some((number, asked)) = shown.filter(|one| one.0 != self.shown.number) {
            let arranged = self.stage.arranged.as_ref();
            if let Some(arranged) = arranged.filter(|_| asked.plan.places > 0) {
                // From now on, the list has the same order as the picture, so that all know who has which place.
                let place = |bird: &u32| arranged.order.iter().position(|other| other == bird);
                let birds = std::mem::take(&mut asked.plan.birds).into_iter();
                let mut pairs = Vec::from_iter(birds.zip(std::mem::take(&mut asked.seats)));
                pairs.order_by_key(|(bird, _)| place(bird).unwrap_or(usize::MAX));
                (asked.plan.birds, asked.seats) = pairs.into_iter().unzip();
                let Choice { seats, decided, .. } = &mut self.choice;
                let own = seats.as_mut().or(decided.seats.as_mut());
                sort_like(own.unwrap_or(&mut self.cast.offered), &asked.seats);
            }
            self.shown = Shown {
                number: *number,
                seats: asked.seats.clone(),
                places: asked.plan.places,
                scene: None,
            };
            self.back.take_if(|(_, by)| *by == self.shown.number);
        }
        while let Some(told) = self.side.as_ref().and_then(Desk::answer) {
            match told {
                (Answer::Broken, _) => is_broken = true,
                told => self.film.take(ctx, &mut self.original, told),
            }
        }
        if is_broken {
            (self.live, self.side) = (None, None);
            (self.ordered, self.file, self.back) = (None, None, None);
            self.outdated = 0;
            self.film.forget();
            self.original.forget_studios();
            self.backdrops.forget_studios();
            self.decor.forget_studios();
            self.fonts.forget_studios();
            self.cast.forget();
            self.scenes.forget();
            self.credits.forget_studio();
            // If a GIF was too much for it, the birds can still be shown.
            if !self.animation.forget() {
                let before = self.broken.take();
                let before = before.filter(|(choice, _)| *choice == self.choice);
                let times = before.map_or(1, |(_, times)| times + 1);
                self.broken = Some((self.choice.clone(), times));
            }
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
            slack: kind.style().aiming().slack,
        };
        if let Some(at) = self
            .pin()
            .filter(|_| self.touch.is_some() || self.has_moved)
        {
            return (self.stage.point(at).map(Look::At), aiming);
        }
        let look = center.filter(|_| self.turning == Some(Knob::Turn));
        let look = look.and_then(|center| match self.choice.recipe.looks(kind) {
            Looks::Middle => Some(Look::At(center)),
            Looks::Outward => Some(Look::AwayFrom(center)),
            _ => None,
        });
        (look, aiming)
    }

    /// Shows the piece: a scene, or a collage.
    fn show(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        match self.kind().has_ground() {
            true => self.show_scene(ui, cx, canvas),
            false => self.canvas(ui, cx, canvas),
        }
        self.look_at_gif();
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
            kind.title(self.count()),
            count(self.stage.count().unwrap_or(1), "bird")
        );
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, &name));
        if self.library.is_open() {
            // It only shows what the collage will look like.
        } else if self.corrected_bird().is_some() {
            (self.touch, self.pressed) = (None, None);
            self.touch_joints(ui, &response, canvas);
        } else if !is_choosing(cx) {
            let is_on_handle = self.turn_by_handle(ui);
            self.touch(ui, &response, canvas);
            if is_on_handle {
                self.pressed = self.held;
            }
        } else if let Some(at) = response
            .interact_pointer_pos()
            .filter(|_| response.clicked())
        {
            let bird = self.stage.bird_at(&self.cast.birds, at);
            let bird = bird.filter(|bird| !self.is_decoration(*bird));
            self.chooser.goal = bird.map(|bird| self.cast.item(bird));
            self.answer(ui, Some(at));
        }
        if self.stage.is_whole() && kind.pattern().is_some() {
            self.stage.leave_birds();
        }

        let (look, aiming) = self.aim();
        let grown = match (self.turning, &self.ordered) {
            // The birds answer at once, and are arranged a moment later.
            (Some(Knob::Space), Some((number, ..))) if *number > self.stage.shown => {
                let new = self.choice.recipe.value(Knob::Space, kind, self.size).0 / 100.0;
                (1.0 - 0.35 * (new - self.stage_space(kind))).clamp(0.6, 1.5)
            }
            _ => 1.0,
        };
        let pin = self.pin();
        if matches!(self.touch, Some(Touch::Aim(_))) {
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        } else if self.is_on_pin(canvas, response.hover_pos()) {
            ui.ctx().set_cursor_icon(CursorIcon::Grab);
        }
        let seats = self.seats();
        // Beaker can have given a seat to another bird that is not on the canvas yet.
        let before = self.ordered.iter().flat_map(|(.., asked)| {
            let birds = asked.plan.birds.iter().copied();
            asked.seats.iter().copied().zip(birds)
        });
        let now = seats.iter().filter_map(|seat| Some((seat.id, seat.shown?)));
        let hand = |(seat, bird)| Some((bird, *self.choice.hands.get(&seat)?));
        let decorations = &self.choice.decorations;
        let placed = decorations.iter().map(|one| (one.number, one.number));
        let hands = before.chain(now).chain(placed);
        let hands = gather(hands.filter_map(hand));
        let held = self.held.and_then(|held| self.shown_in(held));
        self.fresh = self.fresh.take().filter(|fresh| {
            let is_there = seats.iter().any(|seat| seat.bird == fresh.bird);
            is_there && !self.stage.is_whole() && !self.stage.has_come(fresh.bird)
        });
        let turning = match self.touch {
            Some(Touch::Turn(.., size)) => held.zip(Some(size)),
            Some(Touch::Both(_, size)) => held.zip(size),
            _ => None,
        };
        let is_in_hand = matches!(self.touch, Some(Touch::Carry(..) | Touch::Both(..)));
        let corrected = self.corrected_bird();
        let has_handle = self.is_loose() && !is_in_hand && corrected.is_none();
        let side = self.grip.filter(|_| has_handle);
        let fixes = self.moves().then_some(&self.choice.fixes);
        let (live, rests) = (self.live.as_ref(), self.is_at_rest());
        let is_moving = self.scenes.tick(ui, live, rests, false, fixes);
        let shows_bones = cx.settings.shows_bones && self.moves();
        let (scenes, bones) = (&self.scenes, RefCell::new(Vec::new()));
        let bend = |bird, texture, area: [f32; 4], on_screen: &dyn Fn(Point) -> Pos2| {
            // The joints of the bird that is corrected are drawn below.
            let is_bird = decorations.iter().all(|one| one.number != bird);
            if shows_bones && is_bird && corrected != Some(bird) {
                let mut all = scenes.bones(bird);
                for end in all.iter_mut().flat_map(|bone| &mut bone.ends) {
                    let at = on_screen(end.at);
                    end.at = Point::new(at.x, at.y);
                }
                bones.borrow_mut().push(all);
            }
            scenes.bend(bird, texture, area, on_screen)
        };
        let wish = Wish {
            look,
            aiming,
            is_moving: self.touch.is_some() || self.has_moved,
            hands: &hands,
            grown,
            held: held.filter(|_| self.has_birds() && self.fresh.is_none() && corrected.is_none()),
            handle: side.map(|(_, side)| side),
            turning,
            hidden: self.fresh.as_ref().and_then(|fresh| {
                let seat = seats.iter().find(|seat| seat.bird == fresh.bird)?;
                seat.shown
            }),
            pin,
            is_transparent: self.choice.recipe.paper == Paper::Transparent,
            bend: Some(&bend),
        };
        self.stage.paint(ui, canvas, &self.cast.birds, &wish);
        if let Some(Fresh { bird, area }) = &self.fresh {
            let at = |at: Pos2| canvas.min + at.to_vec2() * canvas.size();
            let area = Rect::from_min_max(at(area.min), at(area.max));
            let side = 0.5 * (area.width() + area.height());
            let place = Rect::from_center_size(area.center(), vec2(side, side));
            choose::close_up(ui, cx, place, self.cast.item(*bird), 1.0);
        }
        self.draw_bones(ui, canvas, &bones.into_inner());
        if let Some((live, sheet)) = self.live.as_ref().zip(self.sheet()) {
            (self.scenes).order_collage(live, sheet, self.cast.joints);
        }
        if is_moving {
            ui.ctx().request_repaint_after(scene::SOON);
        }
        if let Some(bird) = corrected {
            self.show_joints(ui, canvas, bird);
        }
        self.say(ui, cx, canvas, pin, &aiming);
        if shows_bones {
            self.explain(ui, cx, canvas, &response);
        }
        if !self.stage.is_empty() {
            let area_of = |bird| self.stage.area_of(&self.cast.birds, bird);
            self.offer_to_play(ui, cx, canvas, area_of);
        }
    }

    /// How the bird of a seat is turned, by a person or as it was arranged.
    fn stance(&self, seat: u32) -> Option<Stance> {
        let hand = self.choice.hands.get(&seat);
        let own = hand.and_then(|hand| hand.stance);
        own.or_else(|| {
            let shown = self.shown_in(seat)?;
            if self.kind().has_ground() {
                let is_mirrored = self.scenes.is_mirrored(shown)?;
                let turn = 0.0;
                return Some(Stance { turn, is_mirrored });
            }
            Some(self.stage.home(shown)?.stance())
        })
    }

    /// A finger or a mouse on the handle of the held bird, which goes around the bird and turns it. Returns whether it is
    /// pressed.
    fn turn_by_handle(&mut self, ui: &Ui) -> bool {
        /// Small enough for a mouse, and large enough for a thumb.
        const TOUCH: f32 = 44.0;
        /// A bird that is so close to upright, or to lying on its side, is meant to be so, in degrees.
        const NEAR: f32 = 3.0;
        let held = self
            .held
            .filter(|_| self.is_loose() && self.fresh.is_none());
        let Some((seat, shown)) = held.and_then(|seat| Some((seat, self.shown_in(seat)?))) else {
            self.grip = None;
            return false;
        };
        let handle = |side: f32| self.stage.handle(&self.cast.birds, shown, side);
        let is_turning = matches!(self.touch, Some(Touch::Turn(..)));
        let has_room = |side: &f32| handle(*side).is_some_and(|(_, _, has_room)| has_room);
        // It stays on its side of the bird as long as there is room.
        let last = self.grip.filter(|(own, _)| *own == seat);
        let last = last.map(|(_, side)| side);
        let side = last.filter(|side| is_turning || has_room(side));
        // Above the bird, below it, or beside it.
        let side = side.or_else(|| [-90.0, 90.0, 0.0, 180.0].into_iter().find(has_room));
        let side = side.or(last).unwrap_or(-90.0);
        let (place, stance) = (handle(side), self.stance(seat));
        let Some(((_, place, _), stance)) = place.zip(stance) else {
            self.grip = None;
            return false;
        };
        self.grip = Some((seat, side));
        let area = Rect::from_center_size(place, Vec2::splat(TOUCH));
        let response = ui.interact(area, ui.scope_id().with("turn"), Sense::click_and_drag());
        let response = response.on_hover_cursor(match is_turning {
            true => CursorIcon::Grabbing,
            false => CursorIcon::Grab,
        });
        response.widget_info(|| WidgetInfo::slider(true, stance.turn.into(), "Turn the bird"));
        let ring = Rect::from_center_size(place, Vec2::splat(2.0 * stage::HANDLE + 4.0));
        widgets::focus_ring(ui, &response, ring);
        let keys = [Key::ArrowLeft, Key::ArrowUp];
        let step = widgets::steps(ui, &response, keys, [Key::ArrowRight, Key::ArrowDown]);
        if step != 0.0 {
            let turn = wrap(stance.turn + 5.0 * step);
            self.commit(|choice| choice.hand(seat).stance = Some(Stance { turn, ..stance }));
        }
        let middle = self.stage.on_screen(shown);
        let (origin, at, is_down) = ui.input(|input| {
            let pointer = &input.pointer;
            let origin = pointer.press_origin();
            (origin, pointer.interact_pos(), pointer.any_down())
        });
        let is_pressed = response.is_pointer_button_down_on();
        let Some((middle, (origin, at))) = middle.zip(origin.zip(at)).filter(|_| is_down) else {
            return is_pressed;
        };
        let angle = |at: Pos2| (at - middle).angle().to_degrees();
        if is_pressed && self.touch.is_none() {
            if let Some(size) = self.usual_size(seat, shown) {
                // From here on, so that it does not jump.
                let off = stance.turn - angle(origin);
                self.touch = Some(Touch::Turn(seat, off, size));
            }
        }
        // After a long touch, egui forgets that the finger is on the handle, so `response` is not enough.
        if let Some(Touch::Turn(_, off, _)) = self.touch {
            // Who only touches it does not want to turn the bird.
            if self.before.is_some() || at.distance(origin) > 3.0 {
                self.begin();
                let turn = wrap(off + angle(at));
                let right = 90.0 * (turn / 90.0).round();
                let is_near = (turn - right).abs() < NEAR;
                let turn = if is_near { wrap(right) } else { turn };
                if is_near && stance.turn != turn {
                    crate::buzz(8);
                }
                self.choice.hand(seat).stance = Some(Stance { turn, ..stance });
            }
        }
        is_pressed
    }

    /// How large a bird is on the stage if nobody has changed it.
    fn usual_size(&self, seat: u32, shown: u32) -> Option<f32> {
        let grown = self.choice.hands.get(&seat).map_or(1.0, |hand| hand.grown);
        Some(self.stage.place(shown)?.size / grown)
    }

    /// Two fingers on a held bird, or on one that they touch, turn it, enlarge it and move it.
    fn turn_by_fingers(&mut self, ui: &Ui, canvas: Rect, origin: Option<Pos2>) {
        let Some(fingers) = ui.input(|input| input.multi_touch()) else {
            return;
        };
        if !matches!(self.touch, Some(Touch::Both(..))) {
            let is_free = matches!(self.touch, None | Some(Touch::Carry(..)));
            let is_here = canvas.contains(fingers.center_pos) && is_free && self.can_move();
            let seat = self.held.or_else(|| self.seat_at(origin));
            let Some(seat) = seat.filter(|seat| is_here && self.place_of(*seat).is_some()) else {
                return;
            };
            let size = self.shown_in(seat);
            let size = size.and_then(|shown| self.usual_size(seat, shown));
            self.begin();
            (self.held, self.fresh) = (Some(seat), None);
            self.touch = Some(Touch::Both(seat, size));
        }
        let Some(Touch::Both(seat, _)) = self.touch else {
            return;
        };
        let stance = self.stance(seat).filter(|_| self.is_loose());
        let at = self.place_of(seat);
        let hand = self.choice.hand(seat);
        if let Some(stance) = stance {
            hand.stance = Some(Stance {
                turn: wrap(stance.turn + fingers.rotation_delta.to_degrees()),
                ..stance
            });
        }
        hand.grown = (hand.grown * fingers.zoom_delta).clamp(LEAST, MOST);
        if let Some(at) = at {
            self.carry_to(seat, fraction(canvas, at + fingers.translation_delta));
        }
    }

    /// The point of the screen from which a bird is moved: its middle, or its foot in a scene.
    fn place_of(&self, seat: u32) -> Option<Pos2> {
        let shown = self.shown_in(seat)?;
        match self.kind().has_ground() {
            true => self.scenes.foot(shown),
            false => self.stage.on_screen(shown),
        }
    }

    /// Lets a bird be at a point of the canvas.
    fn carry_to(&mut self, seat: u32, at: Point) {
        let (at, held) = match self.kind().has_ground() {
            true => {
                let Some(bird) = self.shown_in(seat) else {
                    return;
                };
                let now = self.choice.hands.get(&seat).and_then(|hand| hand.at);
                (self.scenes.hand_at(bird, at, now), self.scenes.held(bird))
            }
            false => (Some(at), None),
        };
        if let Some(at) = at {
            let hand = self.choice.hand(seat);
            (hand.at, hand.held) = (Some(inside(at)), held);
        }
    }

    /// The space between birds in the arrangement that is shown.
    fn stage_space(&self, kind: Kind) -> f32 {
        let before = self.before.as_ref();
        let before = before.map_or(&self.choice, |(choice, _)| choice);
        before.recipe.value(Knob::Space, kind, self.size).0 / 100.0
    }

    /// What a finger or a mouse does on the canvas.
    fn touch(&mut self, ui: &Ui, response: &egui::Response, canvas: Rect) {
        // A phone that closes its keyboard takes the focus from the page, and not from the field.
        let has_field = ui.ctx().text_edit_focused() && ui.input(|input| input.focused);
        if self.typed.is_some() && !has_field {
            self.typed = None;
            self.commit(|_| {});
        }
        if !self.has_birds() {
            self.touch = None;
            if response.clicked() {
                self.answer(ui, response.interact_pointer_pos());
            }
            return;
        }
        let kind = self.kind();
        let had_two = matches!(self.touch, Some(Touch::Both(..)));
        // After a long touch, egui forgets that the finger is on the canvas, so `response` is not enough.
        let (origin, at) =
            ui.input(|input| (input.pointer.press_origin(), input.pointer.interact_pos()));
        let (is_down, has_moved) = ui.input(|input| {
            (
                input.pointer.any_down(),
                input.pointer.delta() != Vec2::ZERO,
            )
        });
        if ui.input(|input| input.pointer.any_pressed()) {
            // A bird may have gone on until it is clear what the finger does.
            let is_here = response.is_pointer_button_down_on() || response.clicked();
            let seat = self.seat_at(origin.or(at));
            self.pressed = seat.filter(|_| is_here);
        }
        let is_on_pin = self.is_on_pin(canvas, origin);
        self.turn_by_fingers(ui, canvas, origin);
        if response.clicked() && !had_two {
            let seat = self.pressed;
            let pin = self
                .pin()
                .filter(|_| !is_on_pin && seat.or(self.held).is_none());
            if let Some((_, at)) = pin.zip(at) {
                self.begin();
                self.look_at(kind, fraction(canvas, at));
                self.settle();
            }
            // A second touch lets go of it.
            self.held = if seat == self.held { None } else { seat };
            self.answer(ui, at);
        } else if self.touch.is_none() {
            let (begins, is_long) = (response.drag_started(), response.long_touched());
            let seat = self.pressed.filter(|_| begins || is_long);
            match (seat, self.pin().zip(origin)) {
                // The circle lies on the birds. Beside them, it comes to the finger.
                (seat, Some((pin, origin)))
                    if (begins || is_long) && (is_on_pin || seat.is_none()) =>
                {
                    let off = pin - fraction(canvas, origin);
                    self.touch = Some(Touch::Aim(if is_on_pin { off } else { Point::default() }));
                }
                (Some(seat), _) if begins && self.can_move() || is_long => {
                    if !begins {
                        crate::buzz(10);
                    }
                    self.held = Some(seat);
                    // From here on, so that it does not jump.
                    self.touch = at.and_then(|at| self.carry(seat, canvas, at));
                    if self.touch.is_some() {
                        self.fresh = None;
                    }
                }
                _ => {}
            }
        }
        match (self.touch, at) {
            (Some(Touch::Turn(..) | Touch::Both(..)), Some(_)) if is_down => {}
            (Some(touch), Some(at)) if is_down => {
                // A bird that flies would leave the finger otherwise.
                if has_moved || self.before.is_some() {
                    self.begin();
                    let at = fraction(canvas, at);
                    match touch {
                        Touch::Aim(off) => self.look_at(kind, at + off),
                        Touch::Carry(seat, off) => self.carry_to(seat, at + off),
                        Touch::Turn(..) | Touch::Both(..) => {}
                    }
                }
            }
            (Some(_), _) => {
                self.touch = None;
                self.settle();
            }
            (None, _) => {}
        }
        if !is_down {
            self.pressed = None;
        }
    }

    /// Keeps what was moved by hand, and has the picture made.
    fn settle(&mut self) {
        self.has_moved = self.before.is_some();
        if self.has_moved {
            // What is being arranged would move all the others.
            self.outdated = self.ordered.as_ref().map_or(0, |(number, ..)| *number);
        }
        self.commit(|_| {});
    }

    fn carry(&self, seat: u32, canvas: Rect, at: Pos2) -> Option<Touch> {
        if !self.can_move() {
            return None;
        }
        let place = self.place_of(seat)?;
        let off = fraction(canvas, place) - fraction(canvas, at);
        Some(Touch::Carry(seat, off))
    }

    /// The circle that the birds look at, in fractions of the canvas.
    fn pin(&self) -> Option<Point> {
        match self.choice.recipe.looks(self.kind()) {
            Looks::At(at) if self.has_birds() => Some(at),
            _ => None,
        }
    }

    fn is_on_pin(&self, canvas: Rect, at: Option<Pos2>) -> bool {
        /// How far from its middle the circle can be taken, in points.
        const NEAR: f32 = 24.0;
        let pin = self.pin().map(|pin| on_canvas(canvas, pin));
        pin.zip(at).is_some_and(|(pin, at)| pin.distance(at) < NEAR)
    }

    fn look_at(&mut self, kind: Kind, at: Point) {
        self.choice.recipe.tune(kind).looks = Some(Looks::At(inside(at)));
    }

    /// Offers birds that have come later, and those that could not be cut out. Returns whether there are any.
    fn offer_birds(&mut self, ui: &mut Ui, cx: &Cx, canvas: Rect) -> bool {
        if self.held.is_some() {
            return false;
        }
        // All birds that are ready are in the scene.
        let late = match self.kind().has_ground() {
            true => 0,
            false => self.late(),
        };
        let new = self.cast.new.len() + late;
        if new > 0 && !cx.status.is_working() {
            let text = format!("{} not in it yet", count(new, "bird"));
            if pill(ui, canvas, &text, Some("Add")) {
                self.add_new();
            }
            return true;
        }
        let missing = self.cast.without_model(&self.seats());
        if missing > 0 {
            let text = format!("{} could not be cut out", count(missing, "bird"));
            if pill(ui, canvas, &text, Some("Try again")) {
                self.cast.try_again();
            }
        }
        missing > 0
    }

    /// What beaker does, if that is not over in a moment, or why nothing comes.
    fn what_comes(&self, cx: &Cx, [now, problem]: [&str; 2]) -> Option<String> {
        let waits = !self.needs().is_empty();
        if waits && cx.wait.share().is_none() {
            return None;
        }
        Some(match &cx.status.program {
            Some(program) => program.text(),
            None if !waits => problem.into(),
            None if cx.wait.missing.photos.left() > 0 => "Reading your photos…".into(),
            None => now.into(),
        })
    }

    /// The same in the middle of an empty canvas.
    fn say_what_comes(&self, ui: &Ui, cx: &Cx, canvas: Rect, words: [&str; 2]) {
        if let Some(text) = self.what_comes(cx, words) {
            let (middle, color) = (Align2::CENTER_CENTER, pencil());
            let painter = ui.painter();
            painter.text(canvas.center(), middle, text, sans(BODY), color);
        }
    }

    /// Whether a person changes something with the finger or the mouse, so that one picture follows the other.
    fn is_handled(&self) -> bool {
        self.turning.is_some() || self.touch.is_some() || self.is_dragging
    }

    /// At most one line over the lower edge of the canvas: a problem, something to decide, or a hint.
    fn say(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect, pin: Option<Point>, aiming: &Aiming) {
        let has_background = self.choice.recipe.has_background(self.kind());
        let decorations = self.needed();
        let stopped = self.gives_up().then(|| STOPPED.into());
        if let Some(problem) = stopped.or(self.stage.problem.clone()) {
            let problem = format!("This does not work: {problem}");
            pill(ui, canvas, &problem, None);
            return;
        }
        if self.stage.is_empty() {
            let problem = "These birds cannot be shown";
            self.say_what_comes(ui, cx, canvas, ["Arranging the birds…", problem]);
            return;
        }
        if self.library.is_open() {
            // The line about what is chosen says it.
            return;
        }
        let is_changing = self.is_handled();
        if !is_changing && !is_choosing(cx) {
            // Also while one of them is held, as a new one is.
            let text = if self.decor.is_missing(&decorations) {
                Some("The decoration did not load. Trying again…")
            } else {
                let has_any = self.is_loose() && !self.choice.decorations.is_empty();
                let is_late = has_any || self.decorates_soon;
                let is_late = is_late && self.decorations_wait();
                is_late.then_some("The decorations come when all birds have their places")
            };
            if let Some(text) = text {
                pill(ui, canvas, text, None);
                return;
            }
        }
        if is_changing || self.held.is_some() || is_choosing(cx) {
            return;
        }
        let missing = [
            (has_background && self.backdrops.is_missing(), "background"),
            (self.fonts.is_missing(), "font"),
        ];
        if let Some((_, what)) = missing.iter().find(|(is_missing, _)| *is_missing) {
            let text = format!("The {what} did not load. Trying again…");
            pill(ui, canvas, &text, None);
            return;
        }
        let kind = self.kind();
        let unknown = self.choice.recipe.unknown_letters(kind);
        if !unknown.is_empty() {
            pill(ui, canvas, &format!("No font here has {unknown}"), None);
            return;
        }
        if pin == Some(self.middle()) {
            pill(
                ui,
                canvas,
                "Drag the circle, and the birds look at it",
                None,
            );
            return;
        }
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
        if !self.offer_birds(ui, cx, canvas) {
            self.hint(ui, cx, canvas);
        }
    }

    /// The page without a bird.
    fn empty(&self, ui: &mut Ui, cx: &mut Cx, area: Rect) {
        if cx.shown.kinds.is_empty() && !cx.query.filter.is_empty() {
            return super::nothing(ui, cx);
        }
        let margin = vec2(cx.frame.margin(), 0.0);
        let inner = Rect::from_min_max(area.min + margin, area.max - margin);
        ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
            ui.shrink_clip_rect(area);
            if !cx.shown.kinds.is_empty() {
                let (title, text) = ("No birds yet", "Choose the birds for this collage.");
                let mut choose = |ui: &mut Ui| {
                    if Button::new("Choose birds")
                        .look(Tone::Main)
                        .show(ui)
                        .clicked()
                    {
                        cx.act(Action::Enter(Step::Birds));
                    }
                };
                super::note(ui, inner.width(), title, text, Some(&mut choose));
                return;
            }
            if cx.status.is_working() || cx.status.is_waiting() {
                // Whoever has just added photos wants to see that they are there.
                let text = "The collage appears here as soon as beaker has found the first birds.";
                let text = RichText::new(text).font(sans(BODY)).color(pencil());
                ui.add(egui::Label::new(text).wrap());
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

    /// Whether a bird has its place in the picture, or a person has just asked for it.
    fn is_in(&self, seat: u32) -> bool {
        self.base().seats.contains(&seat) || self.called.contains(&seat)
    }

    /// Whether a person has moved, enlarged or flipped a bird. Then nothing moves by itself any more.
    fn is_arranged(&self) -> bool {
        self.has_birds() && !self.choice.hands.is_empty()
    }

    /// How many birds were cut out after a person had arranged the others, and wait until they are asked for.
    fn late(&self) -> usize {
        let is_settled = |(number, ..): &(u64, Asked)| *number == self.stage.shown;
        let has_all = !self.is_waiting() && !self.takes_new && self.back.is_none();
        if !has_all || !self.is_arranged() || !self.ordered.as_ref().is_some_and(is_settled) {
            return 0;
        }
        self.ready()
            .iter()
            .filter(|(seat, _)| !self.is_in(*seat))
            .count()
    }

    /// Whether a bird has no picture yet.
    fn is_waiting(&self) -> bool {
        self.seats().iter().any(is_waiting)
    }

    /// Whether the collage waits until somebody has finished a word.
    pub fn waits_for_words(&self, now: f64) -> bool {
        self.typed.is_some_and(|typed| now < typed + PAUSE)
    }

    /// Whether small pictures of designs are still being made.
    pub fn has_ordered_small(&self) -> bool {
        self.film.ordered().next().is_some()
    }

    /// Whether the last picture was ordered, but is not on the screen yet.
    fn is_ordered(&self) -> bool {
        let there = |asked: &Asked| match asked.plan.print {
            Some(_) => self.stage.drawn,
            None => self.stage.shown,
        };
        let ordered = self.ordered.as_ref();
        ordered.is_some_and(|(number, asked)| *number > there(asked))
    }

    /// Whether decorations stay away because birds are still to come, except those that are on the screen.
    fn decorations_wait(&self) -> bool {
        self.is_open() && !self.stage.has_decorations()
    }

    /// Orders what is not up to date.
    fn order(&mut self, ui: &Ui, cx: &mut Cx, canvas: Rect) {
        if self.touch.is_some() {
            return;
        }
        let time = ui.input(|input| input.time);
        if let Some(rest) = self.typed.map(|typed| typed + PAUSE - time) {
            if rest > 0.0 {
                let rest = Duration::from_secs_f64(rest);
                return ui.ctx().request_repaint_after(rest);
            }
        }
        let collection = cx.collection;
        let ready = self.ready();
        let (is_open, is_saving) = (self.is_open(), is_saving(cx));
        let is_wanted = |kind: Kind| kind == self.kind() || self.film.shows(kind as u32);
        let is_wanted = Kind::ALL
            .iter()
            .any(|kind| kind.is_from_photo() && is_wanted(*kind));
        // Its photo and its cutout belong together.
        let mut its = None;
        if is_wanted {
            let known = &self.cast.birds;
            self.original.choose(&self.choice, &ready, self.size);
            its = self.original.bird().map(|bird| {
                let photo = &collection.photos[self.cast.item(bird).photo];
                (photo, &known[bird as usize])
            });
        }
        if let Some((photo, known)) = its {
            self.original.look_at(photo, known);
        }
        let kind = self.kind();
        let places = self
            .choice
            .places(kind, self.size, self.expected, self.list());
        // After a browser has stopped the studio, the picture stays until its birds are there again.
        let is_gone = |seat: &Seat| is_waiting(seat) && self.is_in(seat.id);
        let waits = self.ordered.is_none() && self.seats().iter().any(is_gone);
        if is_open && waits || !self.is_decided(kind) {
            return;
        }
        let (Some(live), Some(side)) = (&self.live, &self.side) else {
            return;
        };
        let pixels = ui.pixels_per_point();
        let view =
            [canvas.width(), canvas.height()].map(|side| ((side * pixels).round() as u32).max(16));
        // A small canvas beside the library gets the large picture, which is needed again after that.
        let large = self.ordered.as_ref().map(|(.., asked)| asked.view);
        let large = large.filter(|large| self.library.is_open() && large[0] > view[0]);
        let view = large.unwrap_or(view);
        // The studio plans a scene by itself, and only the previews are ordered here.
        let has_ground = kind.has_ground();
        let is_waiting = !has_ground
            && (self.ordered.as_ref())
                .is_some_and(|(number, ..)| *number > self.stage.shown.max(self.outdated));
        let plants = self.plants().to_vec();
        self.decor.plant(live, &plants);
        let is_branch = kind == Kind::Branch;
        if is_branch && !self.decor.plant_small(live, Place::Large) {
            return;
        }
        let shows_branch = is_branch || self.film.shows(Kind::Branch as u32);
        let has_plants = shows_branch && self.decor.plant_small(side, Place::Previews);
        let backdrop = self.backdrops.there();
        let waits = self.decorations_wait();
        let waiting = self.fonts.waiting();
        let own_color = self.backdrops.color();
        let named = |mut plan: Plan, kind: Kind| {
            // Another design can have another one.
            if backdrop != Some(plan.paper) {
                plan.without_picture();
            }
            if let Paper::Photo(_) = plan.paper {
                plan.finish.ground = own_color;
            }
            let is_there = |one: &Decorated| !waits && self.decor.has(one.what);
            plan.decorations.retain(|(one, _)| is_there(one));
            for font in &waiting {
                plan.without_font(*font);
            }
            let name = |bird: &u32| {
                let name = collection.name(self.cast.item(*bird)).1?.clone();
                // Nothing is drawn again when beaker only becomes more certain.
                let probability = 1.0;
                Some(Name {
                    probability,
                    ..name
                })
            };
            // How large a bird is in nature depends on its species.
            let has_sizes = plan.style.sizes() != Sizes::Equal;
            if kind.has_names() && plan.style.has_names || has_sizes {
                plan.names = plan.birds.iter().map(name).collect();
            }
            plan
        };
        let plan = |birds: &[(u32, u32)]| Plan {
            places,
            ..named(
                self.original.plan(&self.choice, kind, birds, self.size),
                kind,
            )
        };
        let last = self.ordered.as_ref().map(|(.., asked)| asked);
        let base = self.base().number;
        let is_in = |(seat, _): &(u32, u32)| self.is_in(*seat);
        let (mut birds, new): (Vec<_>, Vec<_>) = ready.iter().copied().partition(is_in);
        let takes_new = self.takes_new && (self.is_waiting() || !new.is_empty());
        // Nothing may slip away from a finger that comes to the handle of the held bird.
        let is_held = self.held.is_some();
        let is_same = last.is_some_and(|last| last.plan.is_like(&plan(&birds)));
        let waits = if !is_held && (takes_new || !self.is_arranged()) {
            // Without free places, they would change the picture. So they wait until all have come, and then it changes once.
            let has_places = birds.len() + new.len() <= places;
            let has_lost_one = birds.len() < self.base().seats.len();
            is_open && !birds.is_empty() && !has_places && !has_lost_one && is_same
        } else {
            // What a person has arranged stays until they ask for them, or for something that moves all birds anyway.
            self.back.is_some() || is_same
        };
        // The file is the picture that is on the screen.
        if !(waits || is_saving && !birds.is_empty()) {
            birds.clone_from(&ready);
        }
        let plan = plan(&birds);
        let is_from_photo = plan.is_from_photo;
        if is_from_photo && !self.original.is_ready() {
            let excerpt = its.and_then(|(photo, known)| self.original.read(photo, known));
            cx.actions.extend(excerpt.map(Action::Excerpt));
            return;
        }
        // The picture doesn't show how the birds move.
        let is_turning = self.turning.is_some_and(|knob| Marks::of(knob).is_none());
        let is_rough = is_turning || self.is_dragging;
        let cut = |birds: &[u32]| birds.iter().filter(|bird| self.cast.is_cut(**bird)).count();
        // Better cutouts show at once where birds can move. Other pictures are drawn anew when the last one is there.
        let before = last.filter(|last| is_open && last.plan.design == plan.design);
        let seat = |bird: &u32| birds.iter().find(|(_, one)| one == bird).map(|one| one.0);
        let asked = Asked {
            is_sharp: !is_rough && self.original.has_all(&plan, view),
            seats: plan.birds.iter().filter_map(seat).collect(),
            cut: before.map_or_else(|| cut(&plan.birds), |before| before.cut),
            plan,
            view,
            is_rough,
            fits: self.cast.fits,
            joints: if is_branch { self.cast.joints } else { 0 },
            planted: if is_branch { self.decor.planted } else { 0 },
        };
        let is_new = !has_ground && last != Some(&asked);
        let number = self.ordered.as_ref().map_or(0, |(number, ..)| *number);
        // The search for how birds interlock takes long, so another choice doesn't wait for its end. The pictures for a knob
        // that is being turned do, or there would be none.
        let replaces = |last: &Asked| !is_rough && last.plan.is_replaced_by(&asked.plan);
        let is_overtaken = is_waiting && !birds.is_empty() && last.is_some_and(replaces);
        if is_overtaken {
            self.outdated = number;
        }
        if is_new && (!is_waiting || is_overtaken) && !birds.is_empty() {
            let number = number.max(self.stage.shown) + 1;
            self.stage.is_slow = std::mem::take(&mut self.settles) && is_same;
            // Another title, or a smaller canvas above the keyboard, hardly changes a print.
            self.stage.keeps_print = last.is_some_and(|last| {
                let title = last.plan.title.clone();
                let plan = asked.plan.clone();
                last.plan == Plan { title, ..plan }
            });
            self.original.bring(live, Place::Large, is_from_photo);
            self.backdrops.bring(live, Place::Large);
            self.decor.bring(live, &self.choice.decorations);
            self.fonts.bring(live, Place::Large);
            live.order(Order::Show {
                number,
                plan: asked.plan.clone().into(),
                view,
                is_rough: asked.is_rough,
                stays: Some((base, self.is_arranged())),
            });
            self.ordered = Some((number, asked));
            self.takes_new = takes_new;
            if let Some((_, by)) = &mut self.back {
                *by = number;
            }
            return;
        }
        self.takes_new = takes_new;
        if !is_new && !is_waiting {
            self.back = None;
        }
        self.has_moved &= is_waiting;
        if is_waiting || is_rough || birds.is_empty() {
            return;
        }
        if let (true, Some((photo, _)), Some(piece)) = (is_from_photo, its, asked.plan.piece()) {
            // The file needs more pixels than the screen.
            let size = if is_saving { self.size } else { view };
            let excerpt = self.original.sharpen(photo, &piece, size);
            cx.actions.extend(excerpt.map(Action::Excerpt));
        }
        if is_wanted && !self.is_waiting() && self.choice.recipe.is_of_photo() {
            let excerpt = its.and_then(|(photo, known)| self.original.read(photo, known));
            cx.actions.extend(excerpt.map(Action::Excerpt));
            if self.original.is_ready() {
                self.original.bring(side, Place::Previews, true);
            }
        }
        self.backdrops.bring(side, Place::Previews);
        self.fonts.bring(side, Place::Previews);
        let is_ready = self.original.is_ready();
        if self.choice.decided.stars.is_empty() {
            return;
        }
        // The previews change once more when all birds are there, and those that they have come first.
        let is_there = |bird: &(u32, u32)| ready.contains(bird);
        if !is_open || self.sample.is_empty() || !self.sample.iter().all(is_there) {
            let mut all = ready.clone();
            let place = |bird: &(u32, u32)| self.sample.iter().position(|one| one == bird);
            all.order_by_key(|bird| place(bird).unwrap_or(usize::MAX));
            self.sampled = all.iter().filter(|one| self.cast.is_cut(one.1)).count();
            self.sample = all;
        }
        let list = self.list().to_vec();
        let plan = |id: u32| {
            let size = [900, 900];
            let mut choice = self.choice.clone();
            choice.recipe.title.clear();
            choice.hands.clear();
            choice.decorations.clear();
            let kind = if let (Some(dial), true) = (kind.sorts(), id >= panels::SORTS) {
                let tuning = choice.recipe.tune(kind);
                let value = (id % panels::EACH) as f32;
                tuning.dials.set(dial, Some(value));
                if kind == Kind::Ribbons {
                    tuning.copies = Some(3);
                }
                choice.recipe.print = None;
                kind
            } else if id >= panels::PRINTS {
                let technique = (id - panels::PRINTS).checked_sub(1);
                choice.recipe.print = technique.map(|k| Technique::ALL[k as usize]);
                kind
            } else {
                choice.recipe.print = None;
                Kind::ALL[id as usize]
            };
            choice.recipe.format = None;
            // The special bird is the same as in the collage.
            let most = if kind.which().is_some() {
                usize::MAX
            } else {
                FEW
            };
            let birds = match kind.is_from_photo() {
                true => birds.clone(),
                false => {
                    // Its special birds can be decided after the sample was taken, when others have come.
                    let special = choice.special(kind, size, &list);
                    let is_late = |bird: &&(u32, u32)| {
                        special.contains(&bird.0) && !self.sample.contains(bird)
                    };
                    let late = ready.iter().filter(|_| kind.which().is_some());
                    let sample = self.sample.iter().take(most);
                    sample.chain(late.filter(is_late)).copied().collect()
                }
            };
            Plan {
                places: choice.places(kind, size, self.expected.min(most), &list),
                ..named(self.original.plan(&choice, kind, &birds, size), kind)
            }
        };
        // Like the large picture, each waits for the decision about its own design.
        let waits = |kind: &Kind| self.film.shows(*kind as u32) && !self.is_decided(*kind);
        let undecided = Vec::from_iter(Kind::ALL.into_iter().filter(waits));
        let plan = |id: u32| {
            if undecided.iter().any(|kind| *kind as u32 == id) {
                return None;
            }
            let is_sort = id >= panels::SORTS;
            if is_sort && id / panels::EACH != panels::sort_id(kind, 0) / panels::EACH {
                return None;
            }
            let plan = Some(plan(id)).filter(|plan| !plan.is_from_photo || is_ready);
            let plan = plan.filter(|plan| plan.style.layout != Layout::Branch || has_plants);
            // The symmetries repeat the same piece, so it must be known first.
            plan.filter(|plan| !is_sort || !plan.is_wallpaper() || plan.choices.piece.is_some())
        };
        self.film.order(side, self.sampled, plan);
    }

    /// Without an extension.
    pub(super) fn file_name(&self, kind: Kind) -> String {
        let title = kind.title(self.count()).to_lowercase();
        title.replace([' ', ','], "-").replace("--", "-")
    }

    fn file_kinds(&self) -> (Vec<studio::Kind>, studio::Kind) {
        use studio::Kind::{Jpeg, Png, Svg};
        let recipe = &self.choice.recipe;
        let print = recipe.print_of(self.kind());
        let is_lines = matches!(print, Some(Technique::Lines | Technique::Spiral));
        let is_transparent = recipe.paper == Paper::Transparent && print.is_none();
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

    /// Whether the picture behind the birds, a decoration or a font is still to come. If it cannot be downloaded, the collage
    /// is saved without it, and the sheet for this says so.
    fn waits_for_files(&self, plan: &Plan) -> bool {
        let mut all = self.lacks(plan).into_iter();
        all.any(|(_, lacks, is_missing)| lacks && !is_missing)
    }

    /// For each kind of file, whether a picture of this plan does not have it, and whether it cannot be downloaded.
    fn lacks(&self, plan: &Plan) -> [(&'static str, bool, bool); 3] {
        let recipe = &self.choice.recipe;
        let kind = self.kind();
        let has_background = recipe.behind(kind).is_picture() && recipe.has_background(kind);
        let has_color = has_background && !plan.paper.is_picture();
        let decorations = self.needed();
        let has_fonts = plan.title == recipe.title(kind)
            && (kind != Kind::Word || plan.style.dials == recipe.tuning(kind).dials);
        let has_decorations = decorations.iter().all(|one| self.decor.has(*one));
        [
            ("background", has_color, self.backdrops.is_missing()),
            ("font", !has_fonts, self.fonts.is_missing()),
            (
                "decoration",
                !has_decorations,
                self.decor.is_missing(&decorations),
            ),
        ]
    }

    /// Whether the file shows what is on the screen.
    fn is_current(&self, file: &File) -> bool {
        self.ordered.as_ref().is_some_and(|(.., asked)| {
            let of_file = (file.cut, file.fits, file.joints, file.planted);
            let of_picture = (asked.cut, asked.fits, asked.joints, asked.planted);
            file.kind == self.file_kinds().1 && of_file == of_picture && file.plan == asked.plan
        })
    }

    /// The file of what is on the screen, once it is made, or why it can't be.
    fn made(&self) -> Option<&Result<Finished, String>> {
        let file = self.file.as_ref()?;
        let is_it = self.is_current(file) && !self.waits_for_files(&file.plan);
        file.done.as_ref().filter(|_| is_it)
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
        // For a piece of a photo, more of its pixels may be on their way.
        let has_all = self.original.has_all(&asked.plan, asked.plan.size)
            && !self.waits_for_files(&asked.plan);
        let is_current = (self.file.as_ref()).is_some_and(|file| self.is_current(file));
        if has_all && !is_current {
            let number = self.file.as_ref().map_or(0, |file| file.number) + 1;
            live.order(Order::Save {
                number,
                plan: asked.plan.clone().into(),
                kind,
            });
            self.file = Some(File {
                number,
                cut: asked.cut,
                fits: asked.fits,
                joints: asked.joints,
                planted: asked.planted,
                plan: asked.plan.clone(),
                kind,
                done: None,
            });
        }
    }
}

#[cfg(any(test, target_arch = "wasm32"))]
impl Collages {
    /// What is on the canvas, as [`crate::app::App::on_screen`] says it. Nothing until there is a picture.
    #[cfg(target_arch = "wasm32")]
    pub fn on_canvas(&self) -> Option<serde_json::Value> {
        let kind = self.kind();
        let background = match kind.has_ground() {
            true => format!("{:?}", self.scenes.scenery()?),
            false => {
                let (_, asked) = self.ordered.as_ref().filter(|_| !self.stage.is_empty())?;
                let ground = self.stage.arranged.as_ref().and_then(|own| own.ground);
                format!("{:?} {ground:?}", asked.plan.paper)
            }
        };
        Some(serde_json::json!({
            "design": kind.title(20),
            "background": background,
            "birds": if kind.has_ground() { Default::default() } else { self.places_now() },
        }))
    }

    /// The birds in the last picture, and the place of each, in fractions of the picture.
    pub fn places_now(&self) -> std::collections::BTreeMap<u32, [f32; 2]> {
        self.stage
            .arranged
            .as_ref()
            .map(|own| own.centers.clone())
            .unwrap_or_default()
    }
}

#[cfg(test)]
impl Collages {
    /// Whether beaker has looked for the feet of all birds in the picture.
    pub fn knows_feet(&self) -> bool {
        let ready = self.ready();
        !ready.is_empty() && ready.iter().all(|(_, bird)| self.cast.knows_joints(*bird))
    }

    pub fn state(&self) -> String {
        let ordered = self.ordered.as_ref().map(|(number, ..)| number);
        let is_whole = (self.stage.is_whole(), self.stage.poses().len());
        let [shown, outdated] = [self.stage.shown, self.outdated];
        let problem = &self.stage.problem;
        let waits = (self.is_waiting(), self.original.is_waiting());
        format!(
            "ordered {ordered:?}, shown {shown}, outdated {outdated}, whole {is_whole:?}, waits for birds or a \
             photo {waits:?}, {problem:?}"
        )
    }

    pub fn shown_design(&self) -> Kind {
        self.kind()
    }

    pub fn dial(&self, dial: Dial) -> f32 {
        self.knob_value(Knob::Own(dial)).0
    }

    pub fn set_dial(&mut self, dial: Dial, value: f32) {
        self.turn(Knob::Own(dial), Turned::Done(value));
    }

    pub fn item(&self, bird: u32) -> Item {
        self.cast.item(bird)
    }

    /// Whether the picture or the plan of the birds that are there is still being made. Others can come later.
    pub fn is_arranging(&self) -> bool {
        let is_scene = self.kind().has_ground();
        !self.gives_up() && (!is_scene && self.draws() || self.has_set() && self.plans())
    }

    /// Whether a picture is still being made, the large one or a small one.
    pub fn is_drawing(&self) -> bool {
        self.is_ordered() || self.has_ordered_small()
    }

    /// What beaker has decided about the picture on the screen: the design, the birds that are special in it, and the color
    /// behind them. Patterns have a color that suits their birds.
    pub fn decided_now(&self) -> Option<(Kind, Vec<Item>, Option<[u8; 3]>)> {
        let (_, asked) = self.ordered.as_ref().filter(|_| !self.is_drawing())?;
        let ground = self.stage.arranged.as_ref();
        let ground = ground.and_then(|arranged| arranged.ground);
        Some((self.kind(), self.special_of(&asked.plan), ground))
    }

    pub fn small_plans(&self) -> Vec<(u32, Plan)> {
        let plans = self.film.plans();
        plans.map(|(id, plan)| (id, plan.clone())).collect()
    }

    /// The designs of which small pictures are being made although something is not decided yet that they need.
    pub fn ordered_too_early(&self) -> Vec<Kind> {
        let kinds = self.film.ordered();
        let kinds = kinds.filter_map(|id| Kind::ALL.get(id as usize).copied());
        kinds.filter(|kind| !self.is_decided(*kind)).collect()
    }

    /// The special birds of the small pictures, and the color behind layouts.
    pub fn small_now(&self) -> std::collections::BTreeMap<u32, (Vec<Item>, Option<[u8; 3]>)> {
        let small = self.film.plans().map(|(id, plan)| {
            let is_layout = matches!(plan.design, beaker::collage::Design::Layout(_));
            let ground = match plan.paper {
                Paper::Color(color) => Some(color),
                _ => plan.finish.ground,
            };
            let ground = ground.filter(|_| is_layout);
            (id, (self.special_of(plan), ground))
        });
        small.collect()
    }

    /// The birds that the design of a plan makes special, or all that a pattern of a few birds repeats or that sit on a branch.
    fn special_of(&self, plan: &Plan) -> Vec<Item> {
        let star = plan.style.layout.clone().star().copied();
        let mut all = Vec::from_iter(star.into_iter().chain(plan.choices.stars.iter().copied()));
        if plan.style.layout == Layout::Branch {
            let is_wanted = |place: &usize| plan.wanted.contains(&plan.birds[*place]);
            all = (0..plan.birds.len()).filter(is_wanted).collect();
        } else if all.is_empty() {
            let birds = plan.birds.iter().map(|bird| self.cast.judged(*bird));
            let birds = Vec::from_iter(birds);
            all = beaker::collage::Favorites::among(&birds).of(&plan.design);
        }
        let item = |place: usize| self.cast.item(plan.birds[place]);
        all.into_iter().map(item).collect()
    }

    /// How many places in the picture no bird has yet.
    pub fn free_places(&self) -> usize {
        let asked = self.ordered.as_ref().map(|(.., asked)| &asked.plan);
        asked.map_or(0, |plan| plan.places.saturating_sub(plan.birds.len()))
    }

    /// As in the settings of somebody who has chosen it before.
    pub fn set_design(&mut self, kind: Option<Kind>) {
        self.choice.recipe.kind = kind;
    }

    pub fn set_paper(&mut self, paper: Paper) {
        self.choice.recipe.paper = paper;
    }

    /// The color behind the birds, and whether a picture covers it.
    pub fn shown_ground(&self) -> Option<(Option<[u8; 3]>, bool)> {
        let arranged = self.stage.arranged.as_ref()?;
        Some((arranged.ground, arranged.is_on_picture))
    }

    /// The piece of the photo that is repeated.
    pub fn piece(&self) -> Option<beaker::collage::pattern::kaleidoscope::Kaleidoscope> {
        self.piece_now().map(|(_, piece, _)| piece)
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

    pub fn canvas_on_screen(&self) -> Rect {
        self.stage.canvas.expect("there is a canvas")
    }

    pub fn hold(&mut self, seat: u32) {
        self.held = Some(seat);
    }

    /// Touches the bird that could be replaced by this one.
    pub fn hold_other(&mut self, item: Item) -> Item {
        let is_its = |tries: &&Vec<Item>| tries.contains(&item);
        let its = self.cast.next_tries().iter().find(is_its).cloned();
        let its = its.expect("another photo shows the same bird");
        let mut ready = self.ready().into_iter();
        let is_there = |(_, bird): &(u32, u32)| its.contains(&self.cast.item(*bird));
        let (seat, bird) = ready.find(is_there).expect("it is there");
        self.held = Some(seat);
        self.cast.item(bird)
    }

    pub fn special(&self) -> Vec<Item> {
        let seats = self.seats();
        let bird = |star: &u32| seats.iter().find(|seat| seat.id == *star);
        let birds = self.choice.stars.iter().filter_map(bird);
        birds.map(|seat| self.cast.item(seat.bird)).collect()
    }

    pub fn is_out(&self, seat: u32) -> bool {
        let seats = self.seats();
        let own = seats.iter().find(|one| one.id == seat);
        let shown = own.and_then(|seat| seat.shown);
        shown.is_none_or(|shown| self.stage.place(shown).is_none())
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
        let birds = self.ready().into_iter().map(|(_, bird)| bird);
        let at = birds.filter(|bird| Some(*bird) != other).find_map(|bird| {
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
        self.a_point_of(None)
    }

    /// Where a finger touches a decoration, and no bird in front of it.
    pub fn a_point_of_decoration(&self, what: Decoration) -> [f32; 2] {
        let mut all = self.choice.decorations.iter();
        self.a_point_of(all.find(|one| one.what == what).map(|one| one.number))
    }

    fn a_point_of(&self, shown: Option<u32>) -> [f32; 2] {
        let canvas = self.stage.canvas.expect("there is a canvas");
        let all = (0..40 * 40).map(|k| vec2((k % 40) as f32, (k / 40) as f32) / 40.0);
        let mut all = all.map(|at| canvas.min + at * canvas.size());
        let is_it = |at: &Pos2| self.stage.bird_at(&self.cast.birds, *at) == shown;
        all.find(is_it).expect("there is such a point").into()
    }

    /// Where the circle is that the birds look at.
    pub fn pin_on_screen(&self) -> Option<[f32; 2]> {
        Some(on_canvas(self.stage.canvas?, self.pin()?).into())
    }

    /// The bird on whose head the circle lies.
    pub fn bird_under_pin(&self) -> Option<usize> {
        let pin = self.stage.point(self.pin()?)?;
        let is_under = |place: &&beaker::collage::Place| {
            let head = self.cast.birds[place.bird].head;
            head.is_some_and(|(at, size)| {
                (place.frame().to_canvas(at) - pin).length() < 0.5 * size * place.size
            })
        };
        self.stage
            .poses()
            .iter()
            .find(is_under)
            .map(|place| place.bird)
    }

    pub fn birds(&self) -> usize {
        self.stage.count().unwrap_or(0)
    }

    /// The decorations that can be seen, and where.
    pub fn decorations(&self) -> Vec<(Decoration, [f32; 2])> {
        let all = self.choice.decorations.iter();
        let all = all.filter_map(|one| {
            let _ = self.stage.is_in_front(one.number)?;
            Some((one.what, self.stage.on_screen(one.number)?.into()))
        });
        all.collect()
    }

    pub fn where_birds_are(&self) -> std::collections::BTreeMap<Item, [f32; 2]> {
        let shown = self.seats().into_iter().filter_map(|seat| {
            let at = self.stage.on_screen(seat.shown?)?;
            Some((self.cast.item(seat.shown?), at.into()))
        });
        shown.collect()
    }

    /// The seats. Unlike what is shown, they do not depend on how many birds are cut out already.
    pub fn chosen(&self) -> Vec<u32> {
        self.list().to_vec()
    }

    pub fn shown_title(&self) -> &str {
        let asked = self.ordered.as_ref().map(|(.., asked)| asked);
        asked.map_or("", |asked| &asked.plan.title.text)
    }

    pub fn shown_paper(&self) -> Option<Paper> {
        let asked = self.ordered.as_ref().map(|(.., asked)| asked);
        asked.map(|asked| asked.plan.paper)
    }

    pub fn items(&self) -> Vec<Item> {
        let list = self.list().iter();
        list.map(|&seat| self.cast.item(seat)).collect()
    }

    /// As while the last bird is cut out, and after it.
    pub fn cut_out_last(&mut self, is_done: bool) {
        let last = self.ready().last().expect("there are birds").1;
        self.cast.cut_out_last(last, is_done);
    }

    /// How many times birds have got their joints.
    pub fn rounds_of_joints(&self) -> u32 {
        self.cast.joints
    }

    /// The studio says that it could not make the last picture that was ordered.
    pub fn fail_picture(&mut self, ctx: &Context) {
        let number = self.ordered.as_ref().expect("a picture was ordered").0;
        let problem = "no memory".into();
        let answer = Answer::Failed { number, problem };
        self.stage.take(ctx, self.cast.birds.len(), (answer, None));
    }

    /// Whether the photo is being read from which a piece is cut.
    pub fn reads_photo(&self) -> bool {
        self.original.is_waiting()
    }

    pub fn try_again(&mut self) {
        self.cast.try_again();
    }

    pub fn has_cut_out_all(&self) -> bool {
        self.ready().iter().all(|(_, bird)| self.cast.is_cut(*bird))
    }

    pub fn is_cutting(&self) -> bool {
        self.needs().birds.left() > 0
    }

    /// The last birds in the collage are not cut out yet. With 0, all are.
    pub fn hold_back(&mut self, birds: usize) {
        let left_out = |bird: &u32| self.stage.left_out().iter().any(|(out, _)| out == bird);
        let shown = self.ready().into_iter().map(|(_, bird)| bird);
        let mut shown = Vec::from_iter(shown.filter(|bird| !left_out(bird)));
        let held_back = shown.split_off(shown.len() - birds);
        self.cast.hold_back(held_back);
    }

    pub fn add(&mut self, bird: Item) {
        let bird = self.cast.number(bird);
        self.put_in(vec![bird]);
    }

    /// As after the model has cut out birds that were round before.
    pub fn cut_better(&mut self) {
        self.cast.fits += 1;
    }

    /// Narrower cutouts take the place of some, but not of the bird that is held.
    pub fn cut_anew(&mut self) {
        use beaker::collage::image::imageops::{crop_imm, resize, FilterType};
        let held = self.held;
        let others = self.ready().into_iter().skip(1);
        for (_, number) in others.filter(|(seat, _)| Some(*seat) != held).take(6) {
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
        self.cast.fits += 1;
    }

    /// Only discs with these diameters are left, in another arrangement.
    pub fn resize(&mut self, sides: &[u32]) {
        self.cast.offered.truncate(sides.len());
        for ((_, number), &side) in self.ready().into_iter().zip(sides) {
            let middle = side as f32 / 2.0;
            let pixels = image::RgbaImage::from_fn(side, side, |x, y| {
                let off = vec2(x as f32 + 0.5 - middle, y as f32 + 0.5 - middle);
                let is_in = off.length() < middle - 1.0;
                image::Rgba([90, 130, 170, if is_in { 255 } else { 0 }])
            });
            let cutout = Cutout {
                pixels,
                about: beaker::collage::About::default(),
                is_round: false,
            };
            self.cast.birds[number as usize] = cutout.small().expect("there is a bird");
            let live = self.live.as_mut().expect("there is a studio");
            live.add(number, &cutout);
        }
        let kind = self.kind();
        self.choice.recipe.tune(kind).seed += 1;
    }

    /// Takes the bird at this place in the list out.
    pub fn remove(&mut self, place: usize) {
        let bird = self.ready()[place].1;
        self.take_out(vec![bird]);
    }

    /// Takes the bird of this photo out if it is there and at least two others are.
    pub fn leave_out(&mut self, photo: usize) {
        let ready = self.ready();
        let is_it = |(_, bird): &&(u32, u32)| self.cast.item(*bird).photo == photo;
        let bird = ready.iter().find(is_it).map(|one| one.1);
        if ready.len() > 2 {
            self.take_out(Vec::from_iter(bird));
        }
    }

    /// The names below the birds of the picture and of its file.
    pub fn names(&self) -> Vec<String> {
        let plan = self.ordered.as_ref().map(|(.., asked)| &asked.plan);
        let birds = plan
            .into_iter()
            .flat_map(|plan| plan.birds.iter().zip(&plan.names));
        let is_there = |bird: &u32| self.stage.left_out().iter().all(|(out, _)| out != bird);
        let names = birds.filter_map(|(bird, names)| names.as_ref().filter(|_| is_there(bird)));
        names.map(|names| names.scientific.clone()).collect()
    }

    /// How many birds were moved, enlarged or flipped by hand.
    pub fn hands(&self) -> usize {
        self.choice.hands.len()
    }

    pub fn choose_format(&mut self, format: Format) {
        self.set(|recipe| recipe.format = Some(format));
    }

    /// Changes several settings at once.
    pub fn set(&mut self, change: impl FnOnce(&mut Recipe)) {
        self.commit(|choice| change(&mut choice.recipe));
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
        let usual = Choice {
            decided: self.choice.decided.clone(),
            ..Choice::default()
        };
        self.choice == usual && self.past.is_empty()
    }
}

/// A point of the canvas in fractions of its width and height.
fn fraction(canvas: Rect, at: Pos2) -> Point {
    let at = (at - canvas.min) / canvas.size();
    Point::new(at.x, at.y)
}

fn on_canvas(canvas: Rect, at: Point) -> Pos2 {
    canvas.min + vec2(at.x, at.y) * canvas.size()
}

fn inside(at: Point) -> Point {
    Point::new(at.x.clamp(0.0, 1.0), at.y.clamp(0.0, 1.0))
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
    let below = screen.bottom() - canvas.bottom();
    let center = pos2(
        canvas
            .center()
            .x
            .min(screen.right() - width / 2.0 - 8.0)
            .max(screen.left() + width / 2.0 + 8.0),
        // On a tall phone there is some room below the picture, and on a computer there can be the designs.
        screen.bottom() - 26.0 - if is_desk { below.min(170.0) } else { 0.0 },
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
    response.on_hover_cursor(CursorIcon::PointingHand).clicked()
}

/// A quieter sentence.
fn quiet(ui: &mut Ui, text: &str) {
    let text = RichText::new(text).font(sans(SMALL)).color(pencil());
    ui.add(egui::Label::new(text).wrap());
}

/// Whether somebody saves the collage, or the page with its credits.
fn is_saving(cx: &Cx) -> bool {
    matches!(cx.nav.over, Some(Over::Collage | Over::Credits))
}

/// Whether the page is open on which birds are chosen.
fn is_choosing(cx: &Cx) -> bool {
    matches!(cx.nav.steps(), [Step::Birds])
}
