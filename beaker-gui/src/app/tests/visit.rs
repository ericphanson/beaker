//! Plays visits with made-up workers. Answers arrive late and in bunches, new orders cross them, and a person does something in
//! between. Whatever the order is, the page comes to rest, nothing that was asked for is lost, and the result is the same.

use std::collections::VecDeque;

use anyhow::anyhow;
use beaker::collage::joints::Joints;
use beaker::species::Rank;

use super::steady::{cutout, flock, records, source};
use super::*;
use crate::collage::animation::{self, Pace};
use crate::collage::studio::native::by_hand::{random, LEFT, SEED};
use crate::settings::Layer;
use crate::view::collages::Seen;
use crate::work::cuts::{Cuts, Step};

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
    /// The page of this photo, with the outline of its bird.
    Photo(usize),
    /// So many more photos.
    Add(usize),
}

/// So many birds are in the first photo if there are few species. With those of the other photos, they are more than a phone
/// has room for.
const FLOCK: usize = 20;

struct Visit {
    gui: Gui<'static>,
    /// Whether beaker doesn't know the species, so that it takes all birds of a photo.
    has_flock: bool,
    records: Vec<Record>,
    /// The photos that are not analyzed yet.
    left: Vec<usize>,
    has_ended: bool,
    /// Where the lists of birds arrive that are to be cut out, and what is left of the last one.
    lists: Receiver<Wants>,
    cuts: Cuts,
    /// How many more birds are cut out.
    most: usize,
    /// The model finds no outline of the bird in this photo.
    given_up: Option<usize>,
    /// The background of the first picture of a scene.
    first: Option<Scenery>,
    is_watched: bool,
    /// How often a scene was compared with the one before.
    compared: usize,
    had_film: bool,
    /// What the workers have said and the page has not heard.
    on_the_way: VecDeque<News>,
    /// How often the progress bar has begun.
    bars: usize,
    had_bar: bool,
}

impl Visit {
    fn new(photos: usize, has_flock: bool) -> Self {
        let mut gui = gui_at(10.0, PHONE, Vec::new(), Folders::default());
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
            has_flock,
            records: Vec::new(),
            left: Vec::new(),
            has_ended: false,
            lists: channel().1,
            cuts: Cuts::default(),
            most: usize::MAX,
            given_up: None,
            first: None,
            is_watched: false,
            compared: 0,
            had_film: false,
            on_the_way: VecDeque::new(),
            bars: 0,
            had_bar: false,
        };
        visit.open(photos);
        visit.go(Place::Collages);
        visit
    }

    /// Opens so many photos, as `App::open` does, but without its workers. Those that were open are known already.
    fn open(&mut self, count: usize) {
        let mut records = records(count);
        if self.has_flock {
            flock(&mut records[0], FLOCK);
            let birds = records.iter_mut().flat_map(|record| &mut record.birds);
            for species in birds.flatten().filter_map(|bird| bird.species.as_mut()) {
                (species.rank, species.name) = (Rank::Bird, None);
            }
        }
        let known = std::mem::replace(&mut self.records, records);
        let known = Vec::from_iter((0..).zip(known).filter(|(k, _)| !self.left.contains(k)));
        let app = self.gui.state_mut();
        if count > 0 && !app.paths.is_empty() {
            app.nav.restart(app.nav.place);
            let collage = app.collage();
            app.close();
            app.last_collage = collage;
        }
        (self.lists, self.cuts) = (cut_by_hand(&mut self.gui), Cuts::default());
        let app = self.gui.state_mut();
        self.on_the_way.clear();
        self.left = (0..count)
            .filter(|k| known.iter().all(|one| one.0 != *k))
            .collect();
        self.has_ended = false;
        app.paths = vec!["/birds".into()];
        app.status.begin();
        let glance = |record: &Record| Glance {
            size: Some([600, 400]),
            taken: record.taken,
        };
        let glances = (0..).zip(self.records.iter().map(glance)).collect();
        let found = Found {
            photos: (0..count).map(source).collect(),
            ..Found::default()
        };
        let known = Known {
            records: known,
            ..Known::default()
        };
        self.on_the_way.extend([
            News::Found(Arc::new(found)),
            News::Known(known),
            News::Glanced(glances),
        ]);
    }

    fn go(&mut self, place: Place) {
        let ctx = self.gui.ctx.clone();
        self.gui.state_mut().apply(Action::Go(place), &ctx);
    }

    fn act(&mut self, act: Act) {
        let ctx = self.gui.ctx.clone();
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
            Act::Add(count) => self.open(self.records.len() + count),
        }
    }

    /// The worker does one thing for a bird, if one is left. Returns whether there was one.
    fn cut(&mut self) -> bool {
        for list in self.lists.try_iter() {
            self.cuts.replace(list);
        }
        let Some((step, _)) = self.cuts.next() else {
            return false;
        };
        if step == Step::Cut {
            if self.most == 0 {
                return false;
            }
            self.most -= 1;
        }
        let mut birds = self.cuts.at(step);
        let cut = birds.swap_remove(random(birds.len()));
        let mut told = Vec::new();
        match step {
            Step::Look => {
                if cut.with_joints {
                    told.extend(self.cuts.know(&cut, None));
                }
                if !cut.has_cutout {
                    told.extend(self.cuts.put(&cut, Ok(cutout(&cut, true))));
                }
            }
            Step::Cut => {
                let given_up = self.given_up.map(|photo| source(photo).path);
                let cutout = match given_up.as_ref() == Some(&cut.path) {
                    true => Err(anyhow!("no outline")),
                    false => Ok(cutout(&cut, false)),
                };
                told.extend(self.cuts.put(&cut, cutout));
            }
            // That is about photos.
            Step::Survey => {}
            Step::Joints => {
                let birds = self.cuts.group(&cut.path);
                let joints = vec![Some(Joints::default()); birds.len()];
                told = self.cuts.join(&birds, &joints);
            }
        }
        let news = told.into_iter().map(|(bird, told)| News::told(bird, told));
        self.on_the_way.extend(news);
        true
    }

    /// The workers do one thing each, if they have anything to do.
    fn work(&mut self) {
        if random(3) == 0 && !self.left.is_empty() {
            let photo = self.left.swap_remove(random(self.left.len()));
            let record = self.records[photo].clone();
            self.on_the_way.push_back(News::Analyzed(photo, Ok(record)));
        } else if self.left.is_empty() && !self.has_ended {
            self.has_ended = true;
            self.on_the_way.push_back(News::Ended(Ok(())));
        }
        self.cut();
    }

    fn frame(&mut self) {
        for _ in 0..random(4) {
            self.work();
        }
        // Sometimes nothing arrives for a while, and then everything.
        let count = match random(4) {
            0 => 0,
            1 => self.on_the_way.len(),
            _ => random(3).min(self.on_the_way.len()),
        };
        for news in self.on_the_way.drain(..count) {
            self.gui.state().post.send(news);
        }
        LEFT.set(0);
        self.gui.step();
        let has_bar = self.gui.state().status.wait.is_on();
        self.bars += usize::from(has_bar && !self.had_bar);
        self.had_bar = has_bar;
        if self.is_watched {
            self.look(count > 0);
        }
    }

    /// Nobody has changed the scene, so its place is the first one, and every bird that was there is still there, at the same place
    /// and as large as before.
    #[track_caller]
    fn look(&mut self, has_news: bool) {
        let mut scenes = self.gui.state().views.collages.scenes_now();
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
        let has_film = self.gui.state().views.collages.film_to_save().0.is_some();
        let is_lost = self.had_film && !has_film;
        assert!(has_news || !is_lost, "nothing is finished any more");
        self.had_film = has_film;
        if let Some(now) = scenes.pop() {
            assert_eq!(now.ovals, 0, "these birds are not cut out");
            let scenery = now.scenery.expect("a background of beaker");
            let first = *self.first.get_or_insert(scenery);
            assert_eq!(scenery, first, "there is another background");
        }
    }

    fn is_at_rest(&self) -> bool {
        let app = self.gui.state();
        let collages = &app.views.collages;
        let is_idle = self.left.is_empty() && self.has_ended && app.cuts.is_empty();
        is_idle && self.on_the_way.is_empty() && collages.is_done() && LEFT.get() == 0
    }

    /// Nobody does anything any more.
    #[track_caller]
    fn rest(&mut self) {
        let ctx = self.gui.ctx.clone();
        let mut still = 0;
        for _ in 0..1500 {
            // While birds move, they always need more frames. The collage of the photos before only comes back with the news.
            let app = self.gui.state_mut();
            if app.nav.place == Place::Collages && !app.views.collages.is_paused() {
                let pause = Make::Animate(animation::Make::Play);
                app.apply(Action::Make(pause), &ctx);
            }
            self.frame();
            still = if self.is_at_rest() { still + 1 } else { 0 };
            if still > 15 {
                return;
            }
        }
        let app = self.gui.state();
        panic!(
            "no rest: {}, {} birds and {} answers are on their way, {} studios are busy, bar {}, {:?}",
            app.views.collages.state(),
            app.cuts.len(),
            self.on_the_way.len(),
            LEFT.get(),
            app.status.wait.is_on(),
            app.nav.place,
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
    SEED.set(Some(seed * 0x9E37_79B9 + 1));
    let mut visit = Visit::new(9, has_flock);
    for (wait, act) in acts {
        for _ in 0..*wait {
            visit.frame();
        }
        visit.act(*act);
    }
    visit.act(Act::Collages);
    visit.rest();
    let (kind, items) = visit.end();
    let bars = visit.bars;
    // Birds that move need their joints.
    visit.act(Act::Design(Kind::Scene));
    visit.act(Act::Pace(Pace::Natural));
    visit.rest();
    assert!(visit.gui.state().views.collages.knows_feet(), "no joints");
    (kind, items, bars)
}

fn some_acts(seed: u64) -> Vec<(usize, Act)> {
    SEED.set(Some(seed * 0x2545_F491 + 7));
    let designs = [
        Kind::Star,
        Kind::Rosette,
        Kind::Branch,
        Kind::Guide,
        Kind::Circle,
        Kind::Scene,
    ];
    let paces = [Pace::Still, Pace::Natural, Pace::Lively];
    let mut has_added = false;
    let mut acts = Vec::new();
    for _ in 0..random(7) {
        let act = match random(12) {
            0 => Act::Shuffle,
            1 | 2 => Act::Undo,
            3 => Act::Redo,
            4 | 5 => Act::Design(designs[random(designs.len())]),
            6 => Act::TakeOut(random(9)),
            7 => Act::PutIn(random(9)),
            8 => Act::Pace(paces[random(paces.len())]),
            9 => Act::Photo(random(9)),
            10 if !has_added => {
                has_added = true;
                Act::Add(4)
            }
            _ => Act::Collages,
        };
        acts.push((random(30), act));
    }
    acts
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
    let number = |name: &str, usual: u64| {
        let value = std::env::var(name).ok();
        value.and_then(|value| value.parse().ok()).unwrap_or(usual)
    };
    let (first, count) = (number("VISIT", 0), number("VISITS", 6));
    let mut problems = Vec::new();
    for seed in first..first + count {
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
            // come later are only offered.
            let changes_birds =
                |(_, act): &(usize, Act)| matches!(act, Act::TakeOut(_) | Act::PutIn(_));
            if (a, b) != (c, d) && !acts.iter().any(changes_birds) {
                problems.push(format!("{seed} {acts:?}: {a:?} {b:?} or {c:?} {d:?}"));
            }
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// Somebody looks at a photo and goes on to a scene when the last answer about that photo is on its way. Each bird of the
/// scene still gets its bones.
#[test]
fn an_answer_to_an_old_question_does_not_end_the_next_ones() {
    SEED.set(Some(5));
    let mut visit = Visit::new(4, false);
    visit.rest();
    visit.act(Act::Photo(0));
    visit.gui.step();
    assert!(!visit.gui.state().cuts.is_empty());
    while visit.cut() {}
    visit.act(Act::Collages);
    visit.act(Act::Design(Kind::Scene));
    visit.gui.step();
    let wanted = visit.gui.state().cuts.len();
    assert!(wanted > 4, "those of the photo and {wanted} of the scene");
    visit.rest();
    assert!(visit.gui.state().views.collages.knows_feet());
}

/// The first scene, while photos are analyzed and birds are cut out, in several orders.
#[test]
fn a_scene_keeps_its_place_and_its_birds_until_somebody_changes_it() {
    for seed in 0..5 {
        SEED.set(Some(seed * 0x9E37_79B9 + 3));
        let mut visit = Visit::new(9, false);
        // The last piece was one, too.
        visit.gui.state_mut().settings.collage.kind = Some(Kind::Scene);
        visit.is_watched = true;
        visit.given_up = (seed % 2 == 0).then(|| random(9));
        for _ in 0..random(150) {
            visit.frame();
        }
        visit.rest();
        let collages = &visit.gui.state().views.collages;
        let count = collages.count_in_scene() + collages.left_out_of_scene().len();
        assert_eq!(count, 9 - usize::from(visit.given_up.is_some()));
        let birds = |visit: &Visit| {
            visit
                .gui
                .state()
                .views
                .collages
                .scenes_now()
                .remove(0)
                .birds
        };
        assert!(visit.compared > 0);
        assert!(visit.had_film);
        assert_eq!(visit.bars, 1);
        let before = birds(&visit);
        visit.is_watched = false;
        visit.act(Act::Shuffle);
        visit.rest();
        assert_ne!(birds(&visit), before);
    }
}

#[test]
fn the_place_is_there_first_and_nobody_waits_for_slow_birds() {
    for seed in 0..3 {
        SEED.set(Some(seed * 0x9E37_79B9 + 3));
        let mut visit = Visit::new(9, false);
        visit.most = 0;
        // The last piece was one, too.
        visit.gui.state_mut().settings.collage.kind = Some(Kind::Scene);
        visit.is_watched = true;
        for cut in 0..4 {
            // Ten seconds.
            for _ in 0..100 {
                visit.frame();
            }
            let collages = &visit.gui.state().views.collages;
            assert!(!collages.scenes_now().is_empty(), "nothing is there");
            let count = collages.count_in_scene() + collages.left_out_of_scene().len();
            assert_eq!(count, collages.birds_cut_out());
            // Beaker may look for another photo of a bird of which a part is missing.
            assert!(count <= cut && count + 1 >= cut, "{count} of {cut}");
            visit.most = 1;
        }
    }
}
