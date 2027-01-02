//! Does the work of the GUI on the thread of the test, one step at a time. Nobody waits, and the clock of the computer and its load
//! decide nothing.
//!
//! Before each frame, all work is done that was asked for, in the order in which it was asked for. With a seed, chance decides how much is
//! done before each frame and by whom: answers arrive late, in bunches and in another order, as on a slow computer. The same seed gives the same
//! order again. `BEAKER_SEED=7 cargo nextest run …` gives one to all tests.

use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use egui_kittest::{Harness, HarnessBuilder};

use crate::app::{App, Folders};
use crate::nav::{Over, Place, Step};
use crate::work::hands::{Hands, Next, Wake, Work};
use crate::work::Post;

/// The small pictures of designs take longer than everything else, and few tests look at them. So they are only made if the test wants
/// that, or if there is a seed.
const ASIDE: &str = "previews";

/// Numbers that are always the same for the same seed.
#[derive(Debug, Clone)]
pub struct Dice(u64);

impl Dice {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// A number below `most`.
    pub fn below(&mut self, most: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % most
    }
}

/// The seed for all tests.
pub fn seed() -> Option<u64> {
    let seed = std::env::var("BEAKER_SEED").ok()?;
    Some(seed.parse().expect("BEAKER_SEED is a number"))
}

#[derive(Clone, Default)]
pub struct Bench(Arc<Mutex<Inner>>);

#[derive(Default)]
struct Inner {
    /// In the order in which they did their last step.
    all: VecDeque<Piece>,
    count: usize,
    dice: Option<Dice>,
    /// Who does nothing at the moment.
    held: Option<&'static str>,
    does_previews: bool,
    /// What was done, with a line for each frame.
    past: Vec<&'static str>,
}

struct Piece {
    number: usize,
    name: &'static str,
    /// Not there while it does a step.
    work: Option<Box<dyn Work>>,
    is_awake: bool,
}

impl Hands for Bench {
    fn take(&self, name: &'static str, work: Box<dyn Work>) -> Wake {
        let mut inner = self.inner();
        inner.count += 1;
        let number = inner.count;
        inner.all.push_back(Piece {
            number,
            name,
            work: Some(work),
            is_awake: true,
        });
        let bench = self.clone();
        Arc::new(move || {
            let mut inner = bench.inner();
            let mut all = inner.all.iter_mut();
            if let Some(piece) = all.find(|piece| piece.number == number) {
                piece.is_awake = true;
            }
        })
    }

    /// Tests ask where birds are and what was ordered, and they look at the pixels of files only.
    fn need_pixels(&self) -> bool {
        false
    }
}

impl Bench {
    pub fn new(seed: Option<u64>) -> Self {
        let bench = Self::default();
        bench.inner().dice = seed.map(Dice::new);
        bench
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().expect("no step of the bench itself fails")
    }

    /// Does the work for which there is time before the next frame.
    pub fn work(&self) {
        let most = self.inner().dice.as_mut().map_or(usize::MAX, |dice| {
            // Sometimes nothing happens for a while, and then everything.
            match dice.below(4) {
                0 => 0,
                1 => usize::MAX,
                _ => 1 + dice.below(6),
            }
        });
        let _ = (0..most).any(|_| !self.step());
        self.inner().past.push("|");
    }

    /// Does one step of the next work. Returns whether there was any.
    pub fn step(&self) -> bool {
        self.step_of(|_| true)
    }

    /// The same, but only those with some names count.
    pub fn step_of(&self, is_one: impl Fn(&str) -> bool) -> bool {
        let mut inner = self.inner();
        let mut awake = inner.awake();
        awake.retain(|place| is_one(inner.all[*place].name));
        if awake.is_empty() {
            return false;
        }
        let next = inner
            .dice
            .as_mut()
            .map_or(0, |dice| dice.below(awake.len()));
        let piece = &mut inner.all[awake[next]];
        piece.is_awake = false;
        let (number, name) = (piece.number, piece.name);
        let mut work = piece.work.take().expect("it is not at work");
        inner.past.push(name);
        drop(inner);
        // It can wake others, or itself.
        let next = work.step();
        let mut inner = self.inner();
        let at = inner.all.iter().position(|piece| piece.number == number);
        let piece = at.and_then(|at| inner.all.remove(at));
        if let (Some(mut piece), false) = (piece, matches!(next, Next::Done)) {
            piece.is_awake |= matches!(next, Next::Again);
            piece.work = Some(work);
            inner.all.push_back(piece);
        }
        true
    }

    /// Who has something to do, except work that the test holds back or leaves out.
    pub fn open(&self) -> Vec<&'static str> {
        let inner = self.inner();
        let awake = inner.awake().into_iter();
        awake.map(|place| inner.all[place].name).collect()
    }

    /// Whether somebody with this name is there, awake or not.
    pub fn has(&self, name: &str) -> bool {
        self.inner().all.iter().any(|piece| piece.name == name)
    }

    /// The test has something to do for those with this name.
    pub fn wake(&self, name: &str) {
        let mut inner = self.inner();
        let all = inner.all.iter_mut().filter(|piece| piece.name == name);
        all.for_each(|piece| piece.is_awake = true);
    }

    /// Those with this name do nothing until all go on.
    pub fn hold(&self, name: &'static str) {
        self.inner().held = Some(name);
    }

    pub fn go_on(&self) {
        self.inner().held = None;
    }

    pub fn is_held(&self, name: &str) -> bool {
        self.inner().held == Some(name)
    }

    /// The small pictures of designs are made, too.
    pub fn do_previews(&self) {
        self.inner().does_previews = true;
    }

    /// What was done last, to repeat it after a mistake.
    pub fn past(&self) -> String {
        let inner = self.inner();
        let past = &inner.past[inner.past.len().saturating_sub(400)..];
        let same = past.chunk_by(|a, b| a == b);
        let same = same.map(|same| match same.len() {
            1 => same[0].into(),
            count => format!("{count} {}", same[0]),
        });
        Vec::from_iter(same).join(" ")
    }

    /// Lets go of all work, which knows the bench itself.
    pub fn clear(&self) {
        let all = std::mem::take(&mut self.inner().all);
        drop(all);
    }
}

impl Inner {
    /// The places of those who have something to do.
    fn awake(&self) -> Vec<usize> {
        let does_all = self.does_previews || self.dice.is_some();
        let is_awake = |piece: &Piece| {
            let is_wanted = does_all || piece.name != ASIDE;
            piece.is_awake && is_wanted && self.held != Some(piece.name)
        };
        let all = self.all.iter().enumerate();
        all.filter(|(_, piece)| is_awake(piece))
            .map(|(place, _)| place)
            .collect()
    }
}

/// A delay after which the page wants to draw the next frame by itself. Later ones only change a text or make a cursor blink.
const SOON: Duration = Duration::from_millis(100);

/// The GUI in a window that nobody sees. The work on its bench goes on before each frame.
pub struct Gui<'a> {
    window: Harness<'a, App>,
    pub bench: Bench,
    /// After this time, somebody has asked for another frame since the last one.
    asked: Arc<Mutex<Duration>>,
}

impl<'a> Gui<'a> {
    pub fn new(
        window: HarnessBuilder<App>,
        paths: Vec<PathBuf>,
        folders: Folders,
        seed: Option<u64>,
    ) -> Self {
        let bench = Bench::new(seed);
        let window = window.build_eframe(|cc| {
            let (post, news) = Post::new(&cc.egui_ctx);
            let hands = Arc::new(bench.clone());
            App::with((Post { hands, ..post }, news), paths, folders)
        });
        let asked = Arc::new(Mutex::new(Duration::ZERO));
        let own = asked.clone();
        let ask = move |info: egui::RequestRepaintInfo| {
            let mut asked = own.lock().unwrap();
            *asked = info.delay.min(*asked);
        };
        window.ctx.set_request_repaint_callback(ask);
        Self {
            window,
            bench,
            asked,
        }
    }

    /// Lets the others work, and draws a frame.
    pub fn step(&mut self) {
        self.bench.work();
        self.draw();
    }

    pub fn run_steps(&mut self, frames: usize) {
        (0..frames).for_each(|_| self.step());
    }

    /// Draws a frame, and nobody works.
    pub fn draw(&mut self) {
        *self.asked.lock().unwrap() = Duration::MAX;
        self.window.step();
    }

    /// When the page wants to draw the next frame if nobody touches it.
    pub fn next_frame(&self) -> Duration {
        let mut screens = self.window.output().viewport_output.values();
        let own = screens
            .next()
            .map_or(Duration::MAX, |one| one.repaint_delay);
        own.min(*self.asked.lock().unwrap())
    }
}

impl<'a> Deref for Gui<'a> {
    type Target = Harness<'a, App>;

    fn deref(&self) -> &Self::Target {
        &self.window
    }
}

impl DerefMut for Gui<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.window
    }
}

impl Drop for Gui<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let past = self.bench.past();
            eprintln!("What was done, with a line for each frame: {past}");
        }
        self.bench.clear();
    }
}

/// Lets frames pass until nobody has anything to do, the page has everything that it needs, and it asks for no other frame. This is the
/// only way to wait. Birds that fly need frames all the time, so then a few are enough, in which a sheet closes, for example.
///
/// As on a screen, a frame is only drawn when somebody has asked for it.
#[track_caller]
pub fn settle(gui: &mut Gui) {
    watch(gui, |_| {});
}

/// The same, with a look at each frame.
#[track_caller]
pub fn watch(gui: &mut Gui, mut look: impl FnMut(&Gui)) {
    gui.step();
    look(gui);
    // Since when it has been like that, in frames and in seconds of the GUI.
    let mut calm = (0, 0.0);
    for _ in 0..3000 {
        gui.bench.work();
        let (open, missing, next) = (gui.bench.open(), missing(gui), gui.next_frame());
        let time = gui.ctx.input(|input| input.time);
        calm = match (open.is_empty() && missing.is_empty(), calm) {
            (false, _) => (0, 0.0),
            (true, (0, _)) => (1, time),
            (true, (frames, since)) => (frames + 1, since),
        };
        let is_still = calm.0 > 0 && next >= SOON;
        if is_still || is_moving(gui) && calm.0 > 3 && time - calm.1 > 0.3 {
            return;
        }
        if next < Duration::MAX {
            gui.draw();
            look(gui);
        } else {
            let state = gui.state().views.collages.state();
            assert!(
                !open.is_empty(),
                "nobody works and nobody asks for a frame, but {missing:?} is missing: {state}"
            );
        }
    }
    panic!(
        "no end: {:?} is open, {:?} is missing, the next frame comes after {:?}: {}",
        gui.bench.open(),
        missing(gui),
        gui.next_frame(),
        gui.state().views.collages.state(),
    );
}

/// What the page needs and doesn't have. Some tests are the analysis themselves, or cut out the birds, and then only they know what is left.
fn missing(gui: &Gui) -> Vec<&'static str> {
    let app = gui.state();
    let collages = &app.views.collages;
    let is_analyzing = app.status.is_working();
    let wants_cutouts = !app.cuts.is_empty() || !app.surveys.is_empty();
    let is_cut_by_hand = app.cutting.is_some() && !gui.bench.has("cutouts");
    let is_cut_by_hand = is_cut_by_hand || gui.bench.is_held("cutouts");
    let is_own = is_analyzing || is_cut_by_hand;
    let has_picture = match is_own {
        true => !collages.is_changing(),
        false => collages.is_done(),
    };
    let step = app.nav.steps().last();
    let is_hidden = matches!(step, Some(Step::Places | Step::Background));
    let is_page = app.nav.place == Place::Collages && !is_hidden;
    let is_scene = is_page && collages.shown_design().has_ground();
    let has_meshes = is_page && !is_scene && collages.moves();
    let has_credits = app.nav.over == Some(Over::Credits);
    let leaf = collages.leaf();
    let has_page = leaf.file.is_some() || leaf.problem.is_some();
    let all = [
        ("the analysis", app.work.is_some()),
        ("a file", app.saving.is_some()),
        ("cutouts", wants_cutouts && !is_cut_by_hand),
        ("the end of the line", !is_own && app.status.wait.is_on()),
        ("the picture", is_page && !is_scene && !has_picture),
        ("the scene", is_scene && !collages.is_scene_done()),
        ("meshes", has_meshes && !collages.can_all_move()),
        ("the film", is_page && collages.is_filming()),
        (
            "the page with the credits",
            has_credits && !is_own && !has_page,
        ),
    ];
    let all = all.into_iter().filter(|(_, is_missing)| *is_missing);
    all.map(|(name, _)| name).collect()
}

/// Whether birds fly through the picture or move in it.
fn is_moving(gui: &Gui) -> bool {
    let app = gui.state();
    app.nav.place == Place::Collages && !app.views.collages.is_at_rest()
}
