//! Replays how photos are analyzed and birds are cut out, in several orders and at several speeds. What beaker decides by itself
//! must be the same from the first picture on.

use std::sync::OnceLock;

use beaker::collage::{made_up, Favorites};
use beaker::photo::Source;

use super::bench::watch;
use super::*;
use crate::collage::Plan;

/// What can be seen of beaker's decisions.
struct Look {
    design: Kind,
    /// The birds that are special in the large picture.
    special: Vec<Item>,
    ground: Option<[u8; 3]>,
    /// The special birds and the paper of the small pictures.
    small: BTreeMap<u32, (Vec<Item>, Option<[u8; 3]>)>,
    row: Vec<&'static str>,
}

/// Frames in a second.
const FRAMES: usize = 10;

/// How birds are cut out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Speed {
    /// So many frames pass from one to the next.
    pace: usize,
    /// Whether the one comes first that was asked for last.
    is_backwards: bool,
}

const FAST: Speed = Speed {
    pace: 1,
    is_backwards: false,
};
const USUAL: Speed = Speed {
    pace: FRAMES / 2,
    is_backwards: false,
};
/// The birds of the first photos come last, but before beaker loses its patience.
const BACKWARDS: Speed = Speed {
    pace: FRAMES / 5,
    is_backwards: true,
};
/// Nobody waits so long for the five birds among which beaker would like to choose.
const SLOW: Speed = Speed {
    pace: 3 * FRAMES,
    is_backwards: false,
};

/// Photos of different birds, one series after the other, and what has been seen of the collage since its first picture.
struct Replay {
    gui: Gui<'static>,
    records: Vec<Record>,
    speed: Speed,
    /// Frames since the last bird was cut out.
    waited: usize,
    /// The model finds no outline of the bird in this photo.
    given_up: Option<usize>,
    seen: Seen,
}

#[derive(Default)]
struct Seen {
    /// The design that somebody has chosen, if there are enough birds for it.
    design: Option<Kind>,
    first: Option<Look>,
    /// The small pictures that were there before photos were added. They stay until their design is decided again.
    old: BTreeMap<u32, Plan>,
    /// The small pictures in the frame before.
    plans: Vec<(u32, Plan)>,
    /// Where the birds are in the last picture.
    places: BTreeMap<u32, [f32; 2]>,
    /// In how many pictures a bird had another place than before. A cutout fits its place a little differently than the round piece.
    moves: usize,
}

impl Replay {
    /// So many photos of different birds, of which only the dates are known, and the page of collages.
    fn new(photos: usize, design: Option<Kind>, speed: Speed) -> Self {
        Self::of(records(photos), design, speed)
    }

    fn of(records: Vec<Record>, design: Option<Kind>, speed: Speed) -> Self {
        Self::with(bench::seed(), records, design, speed)
    }

    fn with(seed: Option<u64>, records: Vec<Record>, design: Option<Kind>, speed: Speed) -> Self {
        let gui = gui_with(seed, FRAMES as f32, PHONE, Vec::new(), Folders::default());
        gui.bench.do_previews();
        let mut replay = Self {
            gui,
            records: Vec::new(),
            speed,
            waited: 0,
            given_up: None,
            seen: Seen {
                design,
                ..Seen::default()
            },
        };
        replay.open(records);
        replay.go(Place::Collages);
        let collages = &mut replay.gui.state_mut().views.collages;
        collages.set_design(design);
        replay
    }

    /// Opens photos in which beaker is going to find this. It knows the first ones already if they were open before.
    fn open(&mut self, records: Vec<Record>) {
        let sources = (0..records.len()).map(source).collect();
        let known = std::mem::replace(&mut self.records, records);
        let glances = self.records.iter().map(glance);
        let glances = Vec::from_iter((0..).zip(glances));
        if !known.is_empty() {
            self.seen.old = self.collages().small_plans().into_iter().collect();
            let app = self.gui.state_mut();
            let collage = app.collage();
            app.close();
            app.last_collage = collage;
            self.seen.places.clear();
        }
        let _ = cut_by_hand(&mut self.gui);
        let app = self.gui.state_mut();
        app.paths = vec!["/birds".into()];
        app.status.begin();
        let found = Found {
            photos: sources,
            ..Found::default()
        };
        let known = Known {
            records: (0..).zip(known).collect(),
            ..Known::default()
        };
        let news = [
            News::Found(Arc::new(found)),
            News::Known(known),
            News::Glanced(glances),
        ];
        send(&mut self.gui, news);
    }

    fn go(&mut self, place: Place) {
        let ctx = self.gui.ctx.clone();
        self.gui.state_mut().apply(Action::Go(place), &ctx);
        self.gui.step();
    }

    /// Beaker has analyzed these photos.
    fn analyze(&mut self, photos: impl IntoIterator<Item = usize>) {
        for photo in photos {
            let record = self.records[photo].clone();
            let post = &self.gui.state().post;
            post.send(News::Analyzed(photo, Ok(record)));
        }
        self.pass(FRAMES / 2);
    }

    /// The photo is analyzed, but nobody has named the bird yet.
    fn detect(&mut self, photo: usize) {
        let mut record = self.records[photo].clone();
        for bird in record.birds.iter_mut().flatten() {
            bird.species = None;
        }
        let post = &self.gui.state().post;
        post.send(News::Analyzed(photo, Ok(record)));
        self.pass(FRAMES / 2);
    }

    /// Lets so many frames pass. After each, the collage is looked at.
    fn pass(&mut self, frames: usize) {
        for _ in 0..frames {
            self.cut();
            self.gui.step();
            self.seen.look(&self.gui);
        }
    }

    /// Round pieces of all photos are there at once, and then one cutout comes after the other. Beaker finds no joints.
    fn cut(&mut self) {
        let cuts = self.gui.state().cuts.clone();
        let post = self.gui.state().post.clone();
        for cut in cuts.iter().filter(|cut| !cut.has_round) {
            post.send(News::Told(
                cut.number,
                Told::Cutout(Ok(cutout(cut, true).into())),
            ));
        }
        self.waited += 1;
        if self.waited < self.speed.pace {
            return;
        }
        let next = match self.speed.is_backwards {
            true => cuts.last(),
            false => cuts.first(),
        };
        if let Some(cut) = next {
            self.waited = 0;
            let given_up = self.given_up.map(|photo| source(photo).path);
            let told = match cut.has_cutout {
                true => Told::Joints(None),
                false if given_up.as_ref() == Some(&cut.path) => {
                    Told::Cutout(Err(NoCutout::Bird("no outline".into())))
                }
                false => Told::Cutout(Ok(cutout(cut, false).into())),
            };
            post.send(News::Told(cut.number, told));
        }
    }

    fn collages(&self) -> &crate::view::collages::Collages {
        &self.gui.state().views.collages
    }

    /// The analysis is over. Cuts out the birds that are left, and waits until the collage stays as it is.
    #[track_caller]
    fn end(&mut self) {
        assert_eq!(self.seen.moves, 0, "birds have moved during the analysis");
        send(&mut self.gui, [News::Ended(Ok(()))]);
        self.finish();
        let moves = self.seen.moves;
        assert!(moves < 2, "birds have moved {moves} times");
    }

    #[track_caller]
    fn finish(&mut self) {
        for _ in 0..1000 {
            self.pass(1);
            if self.gui.state().cuts.is_empty() {
                // Nothing is left to cut out, so nobody misses the speed.
                watch(&mut self.gui, |gui| self.seen.look(gui));
            }
            if self.gui.state().cuts.is_empty() {
                return;
            }
        }
        panic!("beaker always wants more cutouts");
    }

    #[track_caller]
    fn first(&self) -> &Look {
        self.seen.first.as_ref().expect("there is a picture")
    }

    fn shuffle(&mut self) {
        let ctx = self.gui.ctx.clone();
        let shuffle = Action::Make(Make::Shuffle);
        self.gui.state_mut().apply(shuffle, &ctx);
        self.seen.places.clear();
        // The small pictures follow after the large one.
        for _ in 0..FRAMES {
            self.seen.first = None;
            self.pass(1);
        }
        self.finish();
    }
}

impl Seen {
    /// Everything that beaker has decided must be as in the first picture. Small pictures come later, and each is compared from the
    /// decision about its design on.
    #[track_caller]
    fn look(&mut self, gui: &Gui) {
        let app = gui.state();
        let collages = &app.views.collages;
        // No small picture is ordered before its design is decided, or it would change once more.
        let early = collages.ordered_too_early();
        assert!(early.is_empty(), "nothing is decided for {early:?}");
        if app.nav.place != Place::Collages {
            return;
        }
        let Some((design, special, ground)) = collages.decided_now() else {
            return;
        };
        let photos = app.collection.photos.len();
        if let Some(wanted) = self.design.filter(|wanted| wanted.least() <= photos) {
            assert_eq!(design, wanted);
        }
        let is_first = self.first.is_none();
        let first = self.first.get_or_insert_with(|| Look {
            design,
            special: special.clone(),
            ground,
            small: BTreeMap::new(),
            row: Vec::new(),
        });
        assert_eq!(design, first.design, "the design has changed");
        assert_eq!(
            special, first.special,
            "the special birds of {design:?} have changed"
        );
        assert_eq!(ground, first.ground, "the paper has changed");
        let plans = collages.small_plans();
        // It takes long to find out what is special in them.
        if is_first || plans != self.plans {
            let mut small = collages.small_now();
            small.retain(|id, _| {
                let is_old =
                    |(one, plan): &(u32, Plan)| one == id && self.old.get(id) == Some(plan);
                !plans.iter().any(is_old)
            });
            for (id, now) in small {
                let first = first.small.entry(id).or_insert_with(|| now.clone());
                assert_eq!(now, *first, "the small picture {id} has changed");
            }
            self.plans = plans;
        }
        let mut row = row(gui);
        let mut before = first.row.clone();
        first
            .row
            .extend(row.iter().filter(|name| !before.contains(name)));
        before.retain(|name| row.contains(name));
        row.retain(|name| before.contains(name));
        assert_eq!(row, before, "the designs have another order");
        let places = collages.places_now();
        let has_moved = |(bird, at): (&u32, &[f32; 2])| {
            let now = places.get(bird).copied();
            now.is_some_and(|now| (egui::Pos2::from(now) - egui::Pos2::from(*at)).length() > 0.05)
        };
        self.moves += usize::from(self.places.iter().any(has_moved));
        self.places = places;
    }
}

/// The names of the designs in their row, as far as it is not scrolled out of sight.
fn row(gui: &Gui) -> Vec<&'static str> {
    let of = |kind: Kind| {
        let name = kind.title(20);
        let tiles = gui.query_all_by_role_and_label(egui::Role::Button, name);
        let tile = tiles.into_iter().next()?;
        Some((tile.rect().left() as i32, name))
    };
    let mut all = Vec::from_iter(Kind::ALL.into_iter().filter_map(of));
    all.sort();
    all.into_iter().map(|(_, name)| name).collect()
}

/// What beaker knows about a photo before it has analyzed it.
pub fn glance(record: &Record) -> Glance {
    Glance {
        size: Some([600, 400]),
        taken: record.taken,
    }
}

pub fn source(photo: usize) -> Source {
    Source {
        path: format!("/birds/{photo}.jpg").into(),
        relative: format!("{photo}.jpg").into(),
    }
}

/// A photo of a bird of its own species. Each series is from another day.
fn photo(number: usize, series: usize, second: u32, blur: f32) -> Record {
    let name = (format!("Avis {series}"), format!("Bird {series}"));
    let bird = bird(Some((&name.0, &name.1)), blur, 0.0);
    let day = (2026, 1 + series as u32 / 28, 1 + series as u32 % 28);
    record(&source(number), day, second, vec![bird])
}

/// Photos of different birds, some of which are sharper than others.
pub fn records(count: usize) -> Vec<Record> {
    let photo = |number: usize| photo(number, number, 0, 5.0 + (7 * number % 30) as f32);
    (0..count).map(photo).collect()
}

/// Gives a photo so many birds of its species, of which the first one is the sharpest.
pub fn flock(record: &mut Record, count: usize) {
    let birds = record.birds.as_mut().expect("it is analyzed");
    let first = birds.remove(0);
    birds.extend((0..count).map(|k| {
        let mut bird = first.clone();
        if let Some(judged) = &mut bird.sharpness {
            judged.sharpness.blur += k as f32;
        }
        bird
    }));
}

fn bird_of(photo: usize) -> beaker::collage::Bird {
    static BIRDS: OnceLock<Vec<beaker::collage::Bird>> = OnceLock::new();
    BIRDS.get_or_init(|| made_up::birds(48))[photo].clone()
}

/// The bird in a photo, or a round piece of it.
pub fn cutout(cut: &Cut, is_round: bool) -> Cutout {
    let path = cut.path.file_stem().and_then(|name| name.to_str());
    let photo: usize = path.and_then(|name| name.parse().ok()).expect("a number");
    match is_round {
        false => Cutout::new(&bird_of((photo + 7 * cut.index) % 48), false),
        // Small and flat, as that of a duck that is far away.
        true => {
            let mut disc = Cutout::new(&made_up::disc(100.0 + photo as f32), true);
            disc.pixels = image::imageops::thumbnail(&disc.pixels, 112, 48);
            disc
        }
    }
}

/// The designs in which beaker decides something different each: those with and without places for birds that come later, with a
/// large bird, a bird in the middle, or a few birds that are repeated.
const DESIGNS: [Option<Kind>; 10] = [
    None,
    Some(Kind::Mosaic),
    Some(Kind::Star),
    Some(Kind::Rosette),
    Some(Kind::Puzzle),
    Some(Kind::Ribbons),
    Some(Kind::Counterchange),
    Some(Kind::Branch),
    Some(Kind::Class),
    Some(Kind::Guide),
];

/// Every design, with photos that come one after the other.
#[test]
fn every_design_stays_as_it_was_first() {
    for design in DESIGNS {
        let mut replay = Replay::new(12, design, USUAL);
        for photo in 0..12 {
            replay.analyze([photo]);
        }
        replay.end();
    }
}

#[test]
fn the_speed_of_the_cutouts_changes_nothing() {
    for design in [None, Some(Kind::Mosaic), Some(Kind::Rosette)] {
        let mut firsts = Vec::new();
        // The photos are analyzed together, or one after the other.
        for (speed, is_burst) in [
            (FAST, true),
            (USUAL, false),
            (BACKWARDS, true),
            (SLOW, false),
        ] {
            let mut replay = Replay::new(8, design, speed);
            match is_burst {
                true => replay.analyze(0..8),
                false => (0..8).for_each(|photo| replay.analyze([photo])),
            }
            // Once the analysis is over, beaker chooses among all birds if it has not decided yet.
            replay.pass(2 * FRAMES);
            replay.end();
            let first = replay.first();
            firsts.push((speed, first.design, first.special.clone(), first.ground));
        }
        // Nor does it change what beaker decides, unless the cutouts are so slow that nobody would wait for five.
        let own = firsts.iter().filter(|first| first.0 != SLOW);
        let mut own = own.map(|(_, design, special, ground)| (design, special, ground));
        let first = own.next().unwrap();
        assert!(own.all(|own| own == first), "{firsts:?}");
    }
}

#[test]
fn nothing_changes_with_few_or_many_birds() {
    for count in [1, 2, 3, 40] {
        for design in [None, Some(Kind::Mosaic), Some(Kind::Ribbons)] {
            let mut replay = Replay::new(count, design, USUAL);
            for photo in 0..count {
                replay.analyze([photo]);
            }
            replay.end();
            assert!(replay.seen.first.is_some());
        }
    }
}

/// The birds of the last photos are the best ones, so that beaker would choose them if it decided at the end.
#[test]
fn a_better_bird_that_comes_late_is_no_reason_for_another_picture() {
    for design in [Some(Kind::Mosaic), Some(Kind::Star), Some(Kind::Puzzle)] {
        let mut replay = Replay::new(12, design, USUAL);
        let all = Vec::from_iter((0..12).map(bird_of));
        let wanted = design.unwrap().design();
        let best = Favorites::among(&all).of(&wanted)[0];
        for photo in (0..12).filter(|photo| *photo != best).chain([best]) {
            replay.analyze([photo]);
        }
        replay.end();
        let special = |replay: &Replay| {
            let first = replay.first();
            let special = first.special.first();
            special
                .unwrap_or_else(|| panic!("{design:?} {:?}", first.design))
                .photo
        };
        assert_ne!(special(&replay), best, "{design:?}");
        // But Shuffle chooses among all.
        replay.shuffle();
        assert_eq!(special(&replay), best, "{design:?}");
    }
}

/// A photo with many birds gives all of them, and they get their places at once, also if they have no names yet.
#[test]
fn nothing_changes_while_the_birds_of_one_photo_are_cut_out() {
    // If the cutouts take long, the first picture has round pieces.
    let cases = [
        (&[2][..], USUAL),
        (&[2], SLOW),
        (&[5], SLOW),
        (&[19], USUAL),
        (&[6, 1, 1], USUAL),
    ];
    for (counts, speed) in cases {
        for design in [None, Some(Kind::Mosaic), Some(Kind::Rosette)] {
            let mut records = records(counts.len());
            let photos = records.iter_mut().zip(counts);
            photos.for_each(|(record, count)| flock(record, *count));
            let mut replay = Replay::of(records, design, speed);
            replay.detect(0);
            (0..counts.len()).for_each(|photo| replay.analyze([photo]));
            replay.end();
            let all = counts.iter().sum::<usize>();
            assert_eq!(replay.collages().items().len(), all);
            // All of them are in the picture, whatever their round pieces looked like. Patterns tell no places.
            if design.is_none() {
                assert_eq!(replay.seen.places.len(), all);
            }
        }
    }
}

/// With many species, each of them has one bird, and nobody has kept places for the others.
#[test]
fn nothing_changes_if_some_photos_of_a_trip_have_more_birds() {
    for design in [None, Some(Kind::Mosaic)] {
        let [with, without] = [8, 1].map(|count| {
            let mut records = records(12);
            for photo in [0, 3, 7] {
                flock(&mut records[photo], count);
            }
            let mut replay = Replay::of(records, design, USUAL);
            (0..12).for_each(|photo| replay.detect(photo));
            (0..12).for_each(|photo| replay.analyze([photo]));
            replay.end();
            assert_eq!(replay.collages().items().len(), 12);
            (
                replay.seen.moves,
                Vec::from_iter(replay.seen.places.values().copied()),
            )
        });
        assert!(with == without, "{} and {} moves", with.0, without.0);
    }
}

/// The names come after the birds. Until then, each series has one.
#[test]
fn nothing_changes_while_birds_get_their_names() {
    for design in [None, Some(Kind::Mosaic), Some(Kind::Guide)] {
        let mut replay = Replay::new(12, design, USUAL);
        (0..12).for_each(|photo| replay.detect(photo));
        (0..12).for_each(|photo| replay.analyze([photo]));
        replay.end();
        assert_eq!(replay.collages().items().len(), 12);
    }
}

#[test]
fn photos_without_birds_change_nothing() {
    let is_empty = |photo: usize| photo < 4 || photo % 3 == 0;
    for design in DESIGNS {
        let mut replay = Replay::new(20, design, USUAL);
        for photo in (0..20).filter(|photo| is_empty(*photo)) {
            replay.records[photo].birds = Some(Vec::new());
        }
        (0..20).for_each(|photo| replay.analyze([photo]));
        replay.end();
    }
    // There is none at all.
    let mut replay = Replay::new(3, None, USUAL);
    for photo in 0..3 {
        replay.records[photo].birds = Some(Vec::new());
        replay.analyze([photo]);
    }
    send(&mut replay.gui, [News::Ended(Ok(()))]);
    replay.pass(FRAMES);
    assert!(replay.seen.first.is_none());
}

/// Photos are analyzed one after the other, and those of a series show the same bird. It waits for the last one, because that
/// can be the best.
#[test]
fn a_bird_keeps_the_photo_with_which_it_came() {
    for design in [None, Some(Kind::Mosaic)] {
        let photo = |k: usize| photo(k, k / 3, k as u32 % 3, 30.0 - 5.0 * (k % 3) as f32);
        let mut replay = Replay::of((0..12).map(photo).collect(), design, USUAL);
        (0..12).for_each(|photo| replay.analyze([photo]));
        replay.end();
        let shown = replay.collages().items().into_iter();
        let shown = BTreeSet::from_iter(shown.map(|item| item.photo));
        assert_eq!(shown, BTreeSet::from([2, 5, 8, 11]), "{design:?}");
    }
}

/// A species comes back on another day, in a sharper photo.
#[test]
fn a_better_photo_of_a_bird_waits_until_somebody_shuffles() {
    let photo = |k: usize| photo(k, k % 6, (k / 6) as u32, 30.0 - 20.0 * (k / 6) as f32);
    let mut photos = Vec::from_iter((0..7).map(photo));
    photos[6].taken = photos[6].taken.map(|taken| taken + chrono::Days::new(200));
    let mut replay = Replay::of(photos, Some(Kind::Mosaic), USUAL);
    (0..7).for_each(|photo| replay.analyze([photo]));
    replay.end();
    let shown = |replay: &Replay| {
        let items = replay.collages().items().into_iter();
        BTreeSet::from_iter(items.map(|item| item.photo))
    };
    assert_eq!(shown(&replay), (0..6).collect());
    replay.shuffle();
    assert_eq!(shown(&replay), (1..7).collect());
}

/// Other photos that are added can change the design, but only at once. A few more change nothing.
#[test]
fn nothing_changes_when_photos_are_added() {
    for (before, all) in [(12, 15), (3, 12), (1, 6)] {
        for design in [None, Some(Kind::Mosaic), Some(Kind::Rosette)] {
            let mut replay = Replay::new(before, design, USUAL);
            (0..before).for_each(|photo| replay.analyze([photo]));
            replay.end();
            let its = replay.first().special.clone();
            let old = replay.seen.first.take();
            replay.open(records(all));
            (replay.seen.first, replay.seen.moves) = match all < 2 * before {
                true => (old, 0),
                false => (None, 0),
            };
            (before..all).for_each(|photo| replay.analyze([photo]));
            replay.end();
            if design == Some(Kind::Rosette) {
                assert_eq!(replay.first().special, its);
            }
        }
    }
}

/// The round piece of the last bird has a place already when it turns out that the bird has no outline. Nothing waits for it.
#[test]
fn the_collage_gets_done_without_a_bird_that_is_given_up() {
    for speed in [FAST, USUAL] {
        let mut replay = Replay::new(12, Some(Kind::Circle), speed);
        replay.given_up = Some(11);
        (0..12).for_each(|photo| replay.analyze([photo]));
        replay.end();
        assert_eq!(replay.seen.places.len(), 11);
    }
}

/// That page only waits for joints that beaker looks for. In a pattern, no bird has a place of its own, and on a branch, some have
/// none.
#[test]
fn every_design_gets_its_page_with_the_credits() {
    for design in [Kind::Mosaic, Kind::Branch, Kind::Circle] {
        let mut replay = Replay::new(12, Some(design), FAST);
        replay.analyze(0..12);
        replay.end();
        let ctx = replay.gui.ctx.clone();
        let credits = Action::Show(Over::Credits);
        replay.gui.state_mut().apply(credits, &ctx);
        replay.finish();
        let has_page = replay.collages().leaf().file.is_some();
        assert!(has_page, "{design:?} has no page");
    }
}

/// Nobody has seen a picture yet, or a person comes back to one.
#[test]
fn nothing_changes_while_another_page_is_open() {
    for seen in [0, 6] {
        for design in [None, Some(Kind::Mosaic), Some(Kind::Star)] {
            let mut replay = Replay::new(12, design, USUAL);
            replay.analyze(0..seen);
            replay.go(Place::Species);
            (seen..12).for_each(|photo| replay.analyze([photo]));
            replay.go(Place::Collages);
            replay.pass(FRAMES);
            replay.end();
            replay.go(Place::Species);
            replay.go(Place::Collages);
            replay.pass(FRAMES);
        }
    }
}

/// Shuffle doesn't depend on which photo was analyzed first, nor on how long the cutouts took.
#[test]
fn the_same_photos_give_the_same_collage_after_shuffle() {
    for design in [None, Some(Kind::Mosaic), Some(Kind::Ribbons)] {
        let mut all = Vec::new();
        for (speed, is_backwards) in [(FAST, false), (SLOW, true)] {
            let mut replay = Replay::new(8, design, speed);
            let mut photos = Vec::from_iter(0..8);
            if is_backwards {
                photos.reverse();
            }
            photos.into_iter().for_each(|photo| replay.analyze([photo]));
            replay.end();
            replay.shuffle();
            let first = replay.first();
            let item = |(bird, at): (&u32, &[f32; 2])| {
                let at = at.map(|side| (100.0 * side).round() as i32);
                (replay.collages().item(*bird), at)
            };
            let places = replay.seen.places.iter().map(item);
            let places = BTreeMap::from_iter(places);
            all.push((first.design, first.special.clone(), first.ground, places));
        }
        assert_eq!(all[0], all[1], "{design:?}");
    }
}

/// One bird does not wait for others, and nobody waits much longer than until five birds are cut out.
#[test]
fn the_first_picture_comes_soon() {
    let frames = |count: usize, design: Option<Kind>, speed: Speed| {
        // Pictures are there at once, so that only the patience of beaker counts.
        let mut replay = Replay::with(None, records(count), design, speed);
        replay.analyze(0..count);
        (0..1000)
            .find(|_| {
                replay.pass(1);
                replay.seen.first.is_some()
            })
            .expect("there is a picture")
    };
    for design in DESIGNS {
        assert!(frames(1, design, FAST) < 3, "{design:?}");
        assert!(frames(12, design, USUAL) < 4 * FRAMES, "{design:?}");
        let most = if design.is_none() { 5 } else { 9 };
        assert!(frames(12, design, SLOW) < most * FRAMES, "{design:?}");
        let stuck = Speed {
            pace: 1000 * FRAMES,
            ..USUAL
        };
        assert!(frames(12, design, stuck) < 9 * FRAMES, "{design:?}");
    }
}

/// A design that needs more birds than there are is the only reason for another one.
#[test]
fn a_design_for_more_birds_than_there_are_changes_once() {
    for (birds, design, then) in [
        (1, None, Kind::Rosette),
        (2, None, Kind::Page),
        (3, Some(Kind::Mosaic), Kind::Page),
    ] {
        let mut replay = Replay::new(8, design, USUAL);
        for record in &mut replay.records[birds..] {
            record.birds = Some(Vec::new());
        }
        replay.seen.design = None;
        (0..8).for_each(|photo| replay.analyze([photo]));
        let before = replay.seen.first.take().map(|first| first.design);
        // If the studio is slow, there is no picture before the end.
        assert!(before.is_none_or(|before| before == design.unwrap_or(Kind::Page)));
        replay.seen.places.clear();
        send(&mut replay.gui, [News::Ended(Ok(()))]);
        // The first frames still show the picture before.
        for _ in 0..20 * FRAMES {
            if replay.collages().shown_design() == then {
                break;
            }
            replay.seen.first = None;
            replay.pass(1);
        }
        replay.seen.first = None;
        replay.end();
        assert_eq!(replay.first().design, then);
    }
}
