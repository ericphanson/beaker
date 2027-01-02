//! Plays visits with made-up workers on the bench. Answers arrive late and in bunches, new orders cross them, and a person does something
//! in between. Whatever the order is, the page comes to rest, nothing that was asked for is lost, and the result is the same.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use anyhow::anyhow;
use beaker::photo::Source;
use beaker::species::Rank;

use super::bench::{self, watch, Dice};
use super::steady::{cutout, flock, glance, records, source};
use super::*;
use crate::collage::animation::{self, Pace};
use crate::settings::Layer;
use crate::view::collages::Seen;
use crate::wait::{self, Missing};
use crate::work::cuts::{steps, Cuts, Step, Told};
use crate::work::hands::{Next, Work};
use crate::work::Stop;

/// What a person does, in words that do not depend on what is on the screen.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Act {
    Shuffle,
    Undo,
    Redo,
    Design(Kind),
    /// The bird of this photo.
    TakeOut(usize),
    PutIn(usize),
    /// How much the birds move.
    Pace(Pace),
    Collages,
    /// The sheet with the credits, until the next act.
    Credits,
    /// The sheet that saves the piece, if its button is not gray, also until the next act.
    Save,
    /// The browser stops the studio, which begins anew.
    Break,
    /// The page of this photo, with the outline of its bird.
    Photo(usize),
    /// So many more photos.
    Add(usize),
}

/// So many birds are in the first photo if there are few species. With those of the other photos, they are more than a phone
/// has room for.
const FLOCK: usize = 20;

/// After so many frames, a person waits until nothing is missing.
const LONG: usize = 30;

/// How the analysis and the cutters of a test behave.
struct Orders {
    /// Whether beaker doesn't know the species, so that it takes all birds of a photo.
    has_flock: bool,
    /// The model finds no outline of the bird in this photo.
    given_up: Option<usize>,
    /// How many more birds are cut out.
    most: AtomicUsize,
    /// The model for the cutouts cannot be opened.
    has_no_model: AtomicBool,
    /// How much they have told the page.
    told: AtomicUsize,
}

impl Default for Orders {
    fn default() -> Self {
        Self {
            has_flock: false,
            given_up: None,
            most: AtomicUsize::new(usize::MAX),
            has_no_model: AtomicBool::new(false),
            told: AtomicUsize::new(0),
        }
    }
}

/// What is in so many photos.
fn photos(count: usize, has_flock: bool) -> Vec<Record> {
    let mut records = records(count);
    if has_flock {
        flock(&mut records[0], FLOCK);
        let birds = records.iter_mut().flat_map(|record| &mut record.birds);
        for species in birds.flatten().filter_map(|bird| bird.species.as_mut()) {
            (species.rank, species.name) = (Rank::Bird, None);
        }
    }
    records
}

/// Knows from the start what is in the photos, and tells it one photo after the other.
struct Analysis {
    orders: Arc<Orders>,
    sources: Vec<Source>,
    records: Vec<Record>,
    /// What was known before.
    known: Vec<(usize, Record)>,
    /// `None` until it has found the photos.
    left: Option<Vec<usize>>,
    dice: Dice,
    post: Post,
    stop: Stop,
}

impl Work for Analysis {
    fn step(&mut self) -> Next {
        if self.stop.load(Ordering::Relaxed) {
            return Next::Done;
        }
        self.orders.told.fetch_add(1, Ordering::Relaxed);
        let Some(left) = &mut self.left else {
            let is_new = |photo: &usize| self.known.iter().all(|known| known.0 != *photo);
            self.left = Some((0..self.records.len()).filter(is_new).collect());
            let found = Found {
                photos: std::mem::take(&mut self.sources),
                ..Found::default()
            };
            let known = Known {
                records: std::mem::take(&mut self.known),
                ..Known::default()
            };
            let glances = (0..).zip(self.records.iter().map(glance)).collect();
            self.post.send(News::Found(Arc::new(found)));
            self.post.send(News::Known(known));
            self.post.send(News::Glanced(glances));
            return Next::Again;
        };
        if left.is_empty() {
            self.post.send(News::Ended(Ok(())));
            return Next::Done;
        }
        let photo = left.swap_remove(self.dice.below(left.len()));
        let record = self.records[photo].clone();
        self.post.send(News::Analyzed(photo, Ok(record)));
        Next::Again
    }
}

/// Cuts out made-up birds. It finds no joints, but it has looked for them.
struct Cutters {
    orders: Arc<Orders>,
    lists: Receiver<Wants>,
    cuts: Cuts,
    /// The step that has begun.
    doing: Option<(Step, Vec<Cut>)>,
    /// What is done but not sent yet.
    told: VecDeque<(u32, Told)>,
    dice: Dice,
    post: Post,
    stop: Stop,
}

impl Work for Cutters {
    fn step(&mut self) -> Next {
        if self.stop.load(Ordering::Relaxed) {
            return Next::Done;
        }
        if let Some((bird, told)) = self.told.pop_front() {
            self.post.send(News::Told(bird, told));
            self.orders.told.fetch_add(1, Ordering::Relaxed);
            return Next::Again;
        }
        for list in self.lists.try_iter() {
            self.cuts.replace(list);
        }
        // The page can want something else between the beginning and the end of a step.
        if let Some(doing) = self.doing.take() {
            let given_up = self.orders.given_up.map(|photo| source(photo).path);
            let make = |cut: &Cut, is_round| match !is_round && given_up.as_ref() == Some(&cut.path)
            {
                true => Err(anyhow!("no outline")),
                false => Ok(cutout(cut, is_round)),
            };
            self.told.extend(steps::end(&mut self.cuts, &doing, make));
            return Next::Again;
        }
        let most = self.orders.most.load(Ordering::Relaxed);
        let is_cut = self.cuts.next().is_some_and(|(step, _)| step == Step::Cut);
        if is_cut && most == 0 {
            return Next::Rest(None);
        }
        if is_cut && self.orders.has_no_model.load(Ordering::Relaxed) {
            let birds = self.cuts.at(Step::Cut);
            self.told
                .extend(self.cuts.fail(&birds, "there is no model"));
            return Next::Again;
        }
        let left = most - usize::from(is_cut);
        self.orders.most.store(left, Ordering::Relaxed);
        self.doing = steps::begin(&self.cuts, |count| self.dice.below(count));
        match self.doing {
            Some(_) => Next::Again,
            None => Next::Rest(None),
        }
    }
}

struct Visit {
    gui: Gui<'static>,
    seed: u64,
    orders: Arc<Orders>,
    count: usize,
    bars: Bars,
    /// Since the test has begun to look at the scene.
    scenes: Option<Scenes>,
}

/// What was seen of the line that says how much is there.
#[derive(Default)]
struct Bars {
    count: usize,
    share: Option<f32>,
    /// What was missing.
    left: Option<Missing>,
    /// For so many frames, the collage could not be saved, and there was no line.
    gray: usize,
}

impl Bars {
    /// The line never goes back. While nobody does anything, less and less is missing, and nothing waits without a reason.
    #[track_caller]
    fn look(&mut self, gui: &Gui) {
        let app = gui.state();
        let share = app.wait.share();
        self.count += usize::from(share.is_some() && self.share.is_none());
        assert!(
            share.is_none() || share >= self.share,
            "{share:?} after {:?}",
            self.share
        );
        self.share = share;
        let now = app.wait.missing;
        if let Some(before) = self.left.replace(now) {
            assert!(left(&now) <= left(&before), "{now:?} after {before:?}");
        }
        let collages = &app.views.collages;
        let can_save = collages.can_be_saved() || collages.items().is_empty();
        let is_gray = app.nav.place == Place::Collages && !can_save && share.is_none();
        self.gray = if is_gray { self.gray + 1 } else { 0 };
        assert!(
            self.gray < 5,
            "for half a second, nobody knows why it cannot be saved: {now:?}"
        );
    }

    /// Somebody has done something, and now other things can be missing.
    fn begin(&mut self) {
        self.left = None;
    }
}

/// How much is missing, in the order in which beaker does it. What comes later can still become more.
fn left(missing: &Missing) -> [usize; 9] {
    let parts = [missing.photos, missing.names, missing.birds, missing.bones];
    let [photos, names, birds, bones] = parts.map(wait::Part::left);
    let flags = [missing.scene, missing.pictures, missing.frames];
    let [scene, pictures, frames] = flags.map(usize::from);
    let is_analyzing = usize::from(missing.is_analyzing);
    // Nobody knows yet how many photos there are.
    let is_open = usize::from(missing.is_analyzing && missing.photos.all == 0);
    [
        is_open,
        photos,
        is_analyzing,
        names,
        birds,
        bones,
        scene,
        pictures,
        frames,
    ]
}

/// What was seen of the scenes of a visit in which nobody changes them.
#[derive(Default)]
struct Scenes {
    /// The background of the first picture.
    first: Option<Scenery>,
    /// How often a scene was compared with the one before.
    compared: usize,
    had_film: bool,
    /// As in `Orders`.
    told: usize,
}

impl Scenes {
    /// The place is the first one, and every bird that was there is still there, at the same place and as large as before.
    #[track_caller]
    fn look(&mut self, gui: &Gui, told: usize) {
        let collages = &gui.state().views.collages;
        let mut scenes = collages.scenes_now();
        let is_same_moment = |pair: &&[Seen]| pair[0].moment == pair[1].moment;
        for pair in scenes.windows(2).filter(is_same_moment) {
            self.compared += 1;
            assert_eq!(pair[0].still, pair[1].still, "the place has changed");
            for (bird, area) in &pair[0].birds {
                let now = pair[1].birds.get(bird);
                let now = now.unwrap_or_else(|| panic!("{bird} has gone"));
                // With its joints, it bends in another way.
                let least = 0.1 * area.size().length();
                let moves = [now.center() - area.center(), now.size() - area.size()];
                let is_there = moves.iter().all(|by| by.length() < least);
                assert!(is_there, "{bird} has moved from {area} to {now}");
            }
        }
        // The button for saving the animation is never active for a moment only.
        let has_film = collages.film_to_save().0.is_some();
        let is_lost = self.had_film && !has_film;
        let has_news = told != self.told;
        assert!(has_news || !is_lost, "nothing is finished any more");
        (self.had_film, self.told) = (has_film, told);
        if let Some(now) = scenes.pop() {
            assert_eq!(now.ovals, 0, "these birds are not cut out");
            let scenery = now.scenery.expect("a background of beaker");
            let first = *self.first.get_or_insert(scenery);
            assert_eq!(scenery, first, "there is another background");
        }
    }
}

/// Looks at a frame of a visit.
#[track_caller]
fn look(gui: &Gui, orders: &Orders, bars: &mut Bars, scenes: Option<&mut Scenes>) {
    bars.look(gui);
    if let Some(scenes) = scenes {
        scenes.look(gui, orders.told.load(Ordering::Relaxed));
    }
}

impl Visit {
    fn new(seed: u64, photos: usize, orders: Orders) -> Self {
        let mut gui = gui_with(Some(seed), 10.0, PHONE, Vec::new(), Folders::default());
        // The page of a photo also needs the outlines and the bones of its birds.
        let settings = &mut gui.state_mut().settings;
        settings.boxes = Some(true);
        for layer in [Layer::Outline, Layer::Bones] {
            if !settings.layers.has(layer) {
                settings.switch(layer);
            }
        }
        let mut visit = Self {
            gui,
            seed,
            orders: Arc::new(orders),
            count: 0,
            bars: Bars::default(),
            scenes: None,
        };
        visit.open(photos);
        visit.go(Place::Collages);
        visit
    }

    /// Begins with this design. The page reads the settings when it is first shown, so it is chosen after that.
    fn of(seed: u64, photos: usize, orders: Orders, kind: Kind, pace: Pace) -> Self {
        let mut visit = Self::new(seed, photos, orders);
        visit.gui.draw();
        visit.act(Act::Design(kind));
        visit.act(Act::Pace(pace));
        visit
    }

    /// Opens so many photos, as `App::open` does, but with other workers. Those that were analyzed are known already.
    fn open(&mut self, count: usize) {
        self.count = count;
        let app = self.gui.state_mut();
        let known = app.collection.photos.iter().enumerate();
        let known = known.filter(|(_, photo)| photo.is_analyzed());
        let records = photos(count, self.orders.has_flock);
        let known = Vec::from_iter(known.map(|(number, _)| (number, records[number].clone())));
        if !app.paths.is_empty() {
            app.nav.restart(app.nav.place);
            let collage = app.collage();
            app.close();
            app.last_collage = collage;
        }
        app.paths = vec!["/birds".into()];
        app.status.begin();
        let (dice, post) = (Dice::new(self.seed + 1), app.post.clone());
        let analysis = |stop| {
            Box::new(Analysis {
                orders: self.orders.clone(),
                sources: (0..count).map(source).collect(),
                records,
                known,
                left: None,
                dice: dice.clone(),
                post: post.clone(),
                stop,
            }) as Box<dyn Work>
        };
        app.work = Some(Handle::of(&post, "analysis", analysis));
        app.cutting = Some(work::Cutting::of(&post, |stop, lists| {
            Box::new(Cutters {
                orders: self.orders.clone(),
                lists,
                cuts: Cuts::default(),
                doing: None,
                told: VecDeque::new(),
                dice: dice.clone(),
                post: post.clone(),
                stop,
            })
        }));
    }

    fn go(&mut self, place: Place) {
        let ctx = self.gui.ctx.clone();
        self.gui.state_mut().apply(Action::Go(place), &ctx);
    }

    fn act(&mut self, act: Act) {
        self.bars.begin();
        let ctx = self.gui.ctx.clone();
        self.gui.state_mut().nav.over = None;
        let make = |gui: &mut Gui, make| gui.state_mut().apply(Action::Make(make), &ctx);
        match act {
            Act::Shuffle => make(&mut self.gui, Make::Shuffle),
            Act::Undo => make(&mut self.gui, Make::Undo),
            Act::Redo => make(&mut self.gui, Make::Redo),
            Act::Design(kind) => self.gui.state_mut().views.collages.choose_design(kind),
            Act::TakeOut(photo) => {
                self.gui.state_mut().views.collages.leave_out(photo);
            }
            Act::PutIn(photo) => {
                let app = self.gui.state_mut();
                let is_there = app.collection.photos.get(photo);
                if is_there.is_some_and(|photo| !photo.birds().is_empty()) {
                    app.views.collages.add(Item::bird(photo, 0));
                }
            }
            Act::Photo(photo) => {
                let app = self.gui.state_mut();
                if app.collection.photos.len() > photo {
                    let page = crate::nav::Step::Photo(Item::bird(photo, 0));
                    app.apply(Action::Visit(Place::Photos, page), &ctx);
                }
            }
            Act::Pace(pace) => make(&mut self.gui, Make::Animate(animation::Make::Pace(pace))),
            Act::Collages => self.go(Place::Collages),
            Act::Credits => {
                let show = Action::Show(crate::nav::Over::Credits);
                self.gui.state_mut().apply(show, &ctx);
            }
            Act::Save => {
                let app = self.gui.state_mut();
                if app.nav.place == Place::Collages && app.views.collages.can_be_saved() {
                    let over = app.views.collages.saving();
                    app.apply(Action::Show(over), &ctx);
                }
            }
            Act::Break => self.gui.state_mut().views.collages.break_down(),
            Act::Add(count) => self.open(self.count + count),
        }
    }

    /// Nobody does anything any more.
    #[track_caller]
    fn rest(&mut self) {
        // While birds move, they always need more frames.
        let ctx = self.gui.ctx.clone();
        let app = self.gui.state_mut();
        if app.nav.place == Place::Collages && !app.views.collages.is_paused() {
            let pause = Make::Animate(animation::Make::Play);
            app.apply(Action::Make(pause), &ctx);
            self.bars.begin();
        }
        let Self {
            gui, bars, scenes, ..
        } = self;
        let orders = &self.orders;
        watch(gui, |gui| look(gui, orders, bars, scenes.as_mut()));
    }

    /// Whatever there is time for, and a frame.
    #[track_caller]
    fn frame(&mut self) {
        self.gui.step();
        look(
            &self.gui,
            &self.orders,
            &mut self.bars,
            self.scenes.as_mut(),
        );
    }

    /// What a person sees in the end.
    fn end(&self) -> (Kind, Vec<Item>) {
        let collages = &self.gui.state().views.collages;
        let mut items = collages.items();
        items.sort();
        (collages.shown_design(), items)
    }
}

/// Plays the same acts, each after so many photos, while everything arrives as this seed says.
fn play(seed: u64, has_flock: bool, acts: &[(usize, Act)]) -> (Kind, Vec<Item>, usize) {
    let orders = Orders {
        has_flock,
        ..Orders::default()
    };
    let mut visit = Visit::new(seed, 9, orders);
    for (wait, act) in acts {
        match *wait < LONG {
            true => (0..*wait).for_each(|_| visit.frame()),
            false => visit.rest(),
        }
        visit.act(*act);
    }
    visit.act(Act::Collages);
    visit.rest();
    let (kind, items) = visit.end();
    let bars = visit.bars.count;
    // Birds that move need their joints.
    visit.act(Act::Design(Kind::Scene));
    visit.act(Act::Pace(Pace::Natural));
    visit.rest();
    assert!(visit.gui.state().views.collages.knows_feet(), "no joints");
    (kind, items, bars)
}

fn some_acts(seed: u64) -> Vec<(usize, Act)> {
    let mut dice = Dice::new(seed + 7);
    let mut random = |most| dice.below(most);
    let designs = [
        Kind::Star,
        Kind::Rosette,
        Kind::Branch,
        Kind::Guide,
        Kind::Circle,
        Kind::Scene,
    ];
    let paces = [Pace::Still, Pace::Natural, Pace::Lively];
    let (mut has_added, mut has_broken) = (false, false);
    let mut acts = Vec::new();
    for _ in 0..random(7) {
        let act = match random(16) {
            0 => Act::Shuffle,
            1 | 2 => Act::Undo,
            3 => Act::Redo,
            4 | 5 => Act::Design(designs[random(designs.len())]),
            6 => Act::TakeOut(random(9)),
            7 => Act::PutIn(random(9)),
            8 => Act::Pace(paces[random(paces.len())]),
            9 => Act::Photo(random(9)),
            12 => Act::Credits,
            13 | 14 => Act::Save,
            15 if !has_broken => {
                // After two times, beaker gives up.
                has_broken = true;
                Act::Break
            }
            10 if !has_added => {
                has_added = true;
                Act::Add(4)
            }
            _ => Act::Collages,
        };
        acts.push((random(LONG + 10), act));
    }
    acts
}

/// So many seeds, and others if `BEAKER_SEED` is another one.
fn seeds(count: u64) -> std::ops::Range<u64> {
    let first = count * bench::seed().unwrap_or(0);
    first..first + count
}

/// What a thread said when it panicked.
fn text_of(panic: Box<dyn std::any::Any + Send>) -> String {
    match panic.downcast::<String>() {
        Ok(text) => *text,
        Err(panic) => panic.downcast::<&str>().map_or("?", |text| *text).into(),
    }
}

#[test]
fn a_visit_ends_well_whatever_arrives_first() {
    let mut problems = Vec::new();
    for seed in seeds(6) {
        let acts = some_acts(seed);
        let ends = std::thread::scope(|scope| {
            let play = |order: u64| play(1000 * order + seed, seed % 2 == 1, &acts);
            let plays = [1, 2].map(|order| scope.spawn(move || play(order)));
            plays.map(|play| play.join().map_err(text_of))
        });
        for end in &ends {
            match end {
                Err(problem) => problems.push(format!("{seed} {acts:?}: {problem}")),
                Ok((.., bars)) if *bars > 1 + acts.len() => {
                    problems.push(format!("{seed} {acts:?}: {bars} bars"));
                }
                Ok(_) => {}
            }
        }
        if let [Ok((a, b, x)), Ok((c, d, y))] = &ends {
            eprintln!("{seed}: {x} and {y} bars, {} acts", acts.len());
            // Which birds are there when somebody takes one out or puts one in depends on what has arrived by then, and those that
            // come later are only offered. The same is true if somebody adds photos and changes the collage.
            let has = |is_it: fn(&Act) -> bool| acts.iter().any(|(_, act)| is_it(act));
            let has_others = has(|act| matches!(act, Act::TakeOut(_) | Act::PutIn(_)));
            let adds = has(|act| matches!(act, Act::Add(_)));
            let changes = has(|act| {
                use Act::{Add, Collages, Credits, Photo, Save};
                !matches!(act, Add(_) | Collages | Credits | Photo(_) | Save)
            });
            if (a, b) != (c, d) && !has_others && !(adds && changes) {
                problems.push(format!("{seed} {acts:?}: {a:?} {b:?} or {c:?} {d:?}"));
            }
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// Somebody looks at a photo and goes on to a scene while the worker is at any step of its work for that photo. So an answer about it
/// can be done but not sent yet. Each bird of the scene still gets its bones.
#[test]
fn an_answer_to_an_old_question_does_not_end_the_next_ones() {
    for steps in 0..4 {
        let mut visit = Visit::new(5, 4, Orders::default());
        visit.rest();
        visit.act(Act::Photo(0));
        visit.gui.draw();
        assert!(!visit.gui.state().cuts.is_empty());
        for _ in 0..steps {
            visit.gui.bench.step_of(|name| name == "cutouts");
        }
        visit.act(Act::Collages);
        visit.act(Act::Design(Kind::Scene));
        visit.gui.draw();
        visit.rest();
        assert!(
            visit.gui.state().views.collages.knows_feet(),
            "{steps} steps"
        );
    }
}

/// The first scene, while photos are analyzed and birds are cut out, in several orders.
#[test]
fn a_scene_keeps_its_place_and_its_birds_until_somebody_changes_it() {
    let mut compared = 0;
    let first = seeds(5).start;
    for seed in first.. {
        // In some orders, there is only one scene, and nothing to compare.
        if seed >= first + 5 && compared > 0 {
            break;
        }
        assert!(seed < first + 50, "no scene came after another one");
        let mut dice = Dice::new(seed + 3);
        let given_up = (seed % 2 == 0).then(|| dice.below(9));
        let orders = Orders {
            given_up,
            ..Orders::default()
        };
        let mut visit = Visit::new(seed, 9, orders);
        // The last piece was one, too.
        visit.gui.state_mut().settings.collage.kind = Some(Kind::Scene);
        visit.scenes = Some(Scenes::default());
        for _ in 0..dice.below(150) {
            visit.frame();
        }
        visit.rest();
        let collages = &visit.gui.state().views.collages;
        let count = collages.count_in_scene() + collages.left_out_of_scene().len();
        assert_eq!(count, 9 - usize::from(given_up.is_some()));
        let birds = |visit: &Visit| {
            let collages = &visit.gui.state().views.collages;
            collages.scenes_now().remove(0).birds
        };
        let scenes = visit.scenes.take().expect("it was looked at");
        compared += scenes.compared;
        assert!(scenes.had_film);
        assert_eq!(visit.bars.count, 1);
        let before = birds(&visit);
        visit.act(Act::Shuffle);
        visit.rest();
        assert_ne!(birds(&visit), before);
    }
}

/// The sheet needs the joints of the birds in the picture, and the others are still cut out.
#[test]
fn birds_are_cut_out_while_somebody_reads_the_credits() {
    let orders = Orders {
        most: AtomicUsize::new(3),
        ..Orders::default()
    };
    let mut visit = Visit::new(1, 9, orders);
    (0..200).for_each(|_| visit.frame());
    visit.act(Act::Credits);
    visit.orders.most.store(usize::MAX, Ordering::Relaxed);
    visit.gui.bench.wake("cutouts");
    (0..200).for_each(|_| visit.frame());
    let app = visit.gui.state();
    assert!(app.nav.over.is_some() && app.wait.missing.is_empty());
    assert_eq!(app.views.collages.needs().birds.left(), 0);
}

/// Somebody opens a sheet before all photos are analyzed, and it stays open. No bird joins the piece meanwhile, so nobody waits for more.
#[test]
fn an_open_sheet_waits_for_no_birds_that_cannot_join() {
    for act in [Act::Credits, Act::Save] {
        let mut visit = Visit::of(2, 9, Orders::default(), Kind::Circle, Pace::Still);
        // It finds the photos, and then the birds in the first four.
        for _ in 0..5 {
            visit.gui.bench.step_of(|name| name == "analysis");
        }
        visit.gui.bench.hold("analysis");
        while !visit.gui.state().views.collages.can_be_saved() {
            visit.frame();
        }
        visit.act(act);
        assert!(visit.gui.state().nav.over.is_some());
        visit.gui.bench.go_on();
        visit.rest();
        assert!(visit.gui.state().nav.over.is_some());
    }
}

/// Somebody adds photos while the one is read from which a flower is cut.
#[test]
fn a_photo_that_was_being_read_is_read_again_after_others_were_added() {
    let mut visit = Visit::new(6, 4, Orders::default());
    visit.rest();
    visit.act(Act::Design(Kind::Flower));
    while !visit.gui.state().views.collages.reads_photo() {
        visit.gui.draw();
    }
    visit.act(Act::Add(2));
    visit.rest();
}

/// Birds without a cutout are not missing, until somebody wants another attempt.
#[test]
fn a_model_that_cannot_be_opened_ends_the_wait_until_somebody_tries_again() {
    for kind in [Kind::Circle, Kind::Scene, Kind::Branch] {
        let orders = Orders {
            has_no_model: AtomicBool::new(true),
            ..Orders::default()
        };
        let mut visit = Visit::of(3, 9, orders, kind, Pace::Still);
        visit.rest();
        // In a collage, a round piece of the photo takes the place of a cutout.
        let can_save = visit.gui.state().views.collages.can_be_saved();
        assert_eq!(can_save, kind != Kind::Scene, "{kind:?}");
        visit.orders.has_no_model.store(false, Ordering::Relaxed);
        visit.bars.begin();
        visit.gui.state_mut().views.collages.try_again();
        visit.gui.draw();
        assert!(!visit.gui.state().wait.missing.is_empty());
        visit.rest();
        assert!(
            visit.gui.state().views.collages.has_cut_out_all(),
            "{kind:?}"
        );
    }
}

/// The sheet offers a page only if it shows the birds of the collage, with their feet on the edge.
#[test]
fn the_page_with_the_credits_is_never_that_of_other_birds() {
    let mut visit = Visit::of(4, 6, Orders::default(), Kind::Circle, Pace::Still);
    visit.rest();
    visit.act(Act::TakeOut(2));
    visit.act(Act::Credits);
    visit.rest();
    let has_page = |visit: &Visit| visit.gui.state().views.collages.leaf().file.is_some();
    assert!(has_page(&visit));
    visit.act(Act::PutIn(2));
    visit.rest();
    visit.gui.bench.hold("cutouts");
    visit.act(Act::Credits);
    for _ in 0..30 {
        visit.frame();
        assert!(!has_page(&visit));
    }
    assert_eq!(visit.gui.state().wait.missing.bones.left(), 1);
    visit.gui.bench.go_on();
    visit.rest();
    assert!(has_page(&visit));
}

/// The page before, with other words or another paper, is not offered in place of one that could not be made.
#[test]
fn a_page_that_fails_is_not_missing_and_the_next_one_is() {
    let mut visit = Visit::of(4, 4, Orders::default(), Kind::Circle, Pace::Still);
    visit.rest();
    visit.act(Act::Credits);
    visit.rest();
    let ctx = visit.gui.ctx.clone();
    let change = |visit: &mut Visit| {
        let credits = &mut visit.gui.state_mut().settings.credits;
        credits.is_white = !credits.is_white;
        visit.bars.begin();
        visit.gui.bench.hold("picture");
        visit.frame();
        assert!(visit.gui.state().wait.missing.pictures);
    };
    change(&mut visit);
    visit.gui.state_mut().views.collages.fail_page(&ctx);
    visit.frame();
    let leaf = visit.gui.state().views.collages.leaf();
    assert!(leaf.problem.is_some() && leaf.file.is_none());
    assert!(visit.gui.state().wait.missing.is_empty());
    change(&mut visit);
    visit.gui.bench.go_on();
    visit.rest();
    assert!(visit.gui.state().views.collages.leaf().file.is_some());
}

/// Nobody waits for the plan of a picture that could not be made, and the film of the one before is not offered.
#[test]
fn a_picture_that_fails_has_no_film() {
    let mut visit = Visit::of(4, 6, Orders::default(), Kind::Circle, Pace::Natural);
    visit.rest();
    let can_save = |visit: &Visit| visit.gui.state().views.collages.can_be_saved();
    assert!(can_save(&visit));
    visit.gui.bench.hold("picture");
    visit.act(Act::Shuffle);
    visit.frame();
    let ctx = visit.gui.ctx.clone();
    visit.gui.state_mut().views.collages.fail_picture(&ctx);
    visit.frame();
    assert!(visit.gui.state().wait.missing.is_empty() && !can_save(&visit));
    visit.gui.bench.go_on();
    // Until now, the problem was the reason why nothing could be saved.
    visit.bars = Bars::default();
    visit.act(Act::Shuffle);
    visit.rest();
    assert!(can_save(&visit));
}

#[test]
fn the_place_is_there_first_and_nobody_waits_for_slow_birds() {
    for seed in seeds(3) {
        let orders = Orders {
            most: AtomicUsize::new(0),
            ..Orders::default()
        };
        let mut visit = Visit::new(seed, 9, orders);
        // The last piece was one, too.
        visit.gui.state_mut().settings.collage.kind = Some(Kind::Scene);
        visit.scenes = Some(Scenes::default());
        for cut in 0..4 {
            // Ten seconds.
            (0..100).for_each(|_| visit.frame());
            let collages = &visit.gui.state().views.collages;
            assert!(!collages.scenes_now().is_empty(), "nothing is there");
            let count = collages.count_in_scene() + collages.left_out_of_scene().len();
            assert_eq!(count, collages.birds_cut_out());
            // Birds that were found in the same moment in which the analysis ended join when all are cut out. And beaker may look for
            // another photo of a bird of which a part is missing.
            let late = 9 - collages.items().len();
            assert!(
                count <= cut && count + late + 1 >= cut,
                "{count} of {cut}, {late} come late"
            );
            visit.orders.most.store(1, Ordering::Relaxed);
            visit.gui.bench.wake("cutouts");
        }
    }
}
