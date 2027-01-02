//! What happens to the places when the last bird is there. Birds come one after the other in an order that chance decides, first as round
//! pieces and then as cutouts, and at the end, some of them leave.

use std::collections::BTreeSet;

use beaker::collage::geometry::Dice;
use beaker::collage::made_up;

use super::super::{Choice, Kind, Recipe};
use super::*;

/// Added to the number of a seat for another photo of its bird.
const OTHER: u32 = 100;
/// The farthest that anybody moves when the last bird is there, as a fraction of the diagonal. With 20 birds, neighbors are about twice as
/// far from each other.
const FAR: f32 = 0.12;

/// The last picture with free places, and the one after it.
struct Ending {
    studio: Studio,
    choice: Choice,
    /// The seats and their birds.
    seats: Vec<(u32, u32)>,
    size: [u32; 2],
    open: Arc<Known>,
    end: Arc<Known>,
    /// How many pictures before the end have moved a bird that was there already.
    jumps: usize,
}

impl Ending {
    /// Cutouts come from `pool`, which has more birds than there are seats.
    fn play(kind: Kind, count: u32, seed: u64, pool: &[Bird]) -> Self {
        let mut dice = Dice::new(seed);
        let size = [[1200, 1500], [1500, 1000]][dice.below(2)];
        let mut studio = Studio::default();
        let mut seats: Vec<(u32, u32)> = Vec::new();
        // Everybody comes twice, first as a round piece.
        let mut waiting = Vec::from_iter((0..count).chain(0..count));
        for k in (1..waiting.len()).rev() {
            waiting.swap(k, dice.below(k + 1));
        }
        let star = waiting[0];
        let choice = Choice {
            stars: vec![star],
            ..Choice::default()
        };
        let (mut shown, mut pause) = (0, 1 + dice.below(8));
        let (mut open, mut jumps) = (None::<Arc<Known>>, 0);
        let last = waiting.len() - 1;
        for (step, seat) in waiting.into_iter().enumerate() {
            match seats.iter_mut().find(|one| one.0 == seat) {
                None => {
                    studio.add(seat, made_up::disc(28.0));
                    seats.push((seat, seat));
                }
                Some((_, bird)) => {
                    // The first photo of some shows only a part of the bird.
                    let is_other = seat != star && dice.below(4) == 0;
                    *bird += if is_other { OTHER } else { 0 };
                    let cutout = (seat + 7 * (*bird / OTHER)) as usize % pool.len();
                    studio.add(*bird, pool[cutout].clone());
                }
            }
            pause -= 1;
            if pause > 0 && step < last {
                continue;
            }
            pause = 1 + dice.below(4);
            let plan = Plan {
                places: choice.places(kind, size, count as usize, &[star]),
                ..choice.plan(kind, &seats, size)
            };
            let stays = Some((shown, false));
            shown += 1;
            studio.arranged(&plan, shown, stays, &|| true).unwrap();
            let now = studio.pictures.back().unwrap().1.clone();
            jumps += usize::from(open.is_some_and(|open| has_moved(&open, &now)));
            open = Some(now);
        }
        // Beaker leaves out some more because of their flaws.
        for _ in 0..dice.below(4) {
            let gone = seats.remove(dice.below(seats.len()));
            if gone.0 == star {
                seats.push(gone);
            }
        }
        let plan = choice.plan(kind, &seats, size);
        let stays = Some((shown, false));
        studio.arranged(&plan, shown + 1, stays, &|| true).unwrap();
        let end = studio.pictures.back().unwrap().1.clone();
        Self {
            studio,
            choice,
            seats,
            size,
            open: open.unwrap(),
            end,
            jumps,
        }
    }

    /// The arrangement that the same birds would get if nobody had seen another one.
    fn anew(&self, kind: Kind) -> Arc<Known> {
        let mut studio = Studio::default();
        for (_, number) in &self.seats {
            studio.add(*number, self.studio.birds[number].bird.clone());
        }
        let plan = self.choice.plan(kind, &self.seats, self.size);
        studio.arranged(&plan, 1, None, &|| true).unwrap();
        studio.pictures.back().unwrap().1.clone()
    }

    /// The last picture with free places, the end, and a new arrangement.
    fn sheet(&self, kind: Kind) -> image::RgbImage {
        const HIGH: u32 = 420;
        let pictures = [&self.open, &self.end, &self.anew(kind)].map(|known| {
            let birds = self
                .studio
                .cutouts(&known.task.birds, &known.task.style.layout);
            let mut arrangement = known.arrangement.clone();
            arrangement
                .places
                .retain(|place| known.task.birds[place.bird] < STAND_INS);
            let picture = arrangement.picture(&birds, &Finish::default());
            let wide = HIGH * picture.width() / picture.height();
            image::imageops::thumbnail(&picture, wide, HIGH)
        });
        let wide = pictures.iter().map(|picture| picture.width() + 10).sum();
        let mut sheet = RgbaImage::new(wide, HIGH);
        let mut x = 0;
        for picture in pictures {
            image::imageops::replace(&mut sheet, &picture, x, 0);
            x += i64::from(picture.width()) + 10;
        }
        image::DynamicImage::from(sheet).into_rgb8()
    }

    fn looks(&self, known: &Known) -> Looks {
        Looks::of(&self.studio, known)
    }
}

/// Whether a bird that looks the same in both has another place or size.
fn has_moved(before: &Known, now: &Known) -> bool {
    let places = |known: &Known| {
        let Task { birds, shapes, .. } = &known.task;
        let its = known.arrangement.places.iter();
        let its = its.map(|place| {
            (
                (birds[place.bird], shapes[place.bird]),
                place.at,
                place.size,
            )
        });
        Vec::from_iter(its.filter(|one| one.0 .0 < STAND_INS))
    };
    let now = places(now);
    // In a word, a bird can have several places.
    let stays =
        |one: &((u32, u32), Point, f32)| now.contains(one) || !now.iter().any(|now| now.0 == one.0);
    !places(before).iter().all(stays)
}

/// The places in both arrangements of each bird that is in both, on a canvas with a diagonal of 1.
fn pairs(before: &Known, now: &Known) -> Vec<[Place; 2]> {
    let places = |known: &Known| {
        let [width, height] = known.arrangement.size.map(|side| side as f32);
        let times = 1.0 / width.hypot(height);
        let place = |place: Place| {
            let (at, size) = (place.at * times, place.size * times);
            (known.task.birds[place.bird], Place { at, size, ..place })
        };
        let places = known.arrangement.places.iter().copied().map(place);
        Vec::from_iter(places.filter(|one| one.0 < STAND_INS))
    };
    let now = places(now);
    // In a word, a bird can have several places.
    let pair = |(bird, before): (u32, Place)| {
        let its = now.iter().filter(|one| one.0 == bird);
        let its = its.map(|(_, now)| [before, *now]);
        its.min_by(|a, b| distance(a).total_cmp(&distance(b)))
    };
    places(before).into_iter().filter_map(pair).collect()
}

fn distance([before, now]: &[Place; 2]) -> f32 {
    (now.at - before.at).length()
}

/// What a person sees of an arrangement as a whole, in fractions of the canvas.
#[derive(Debug, Clone, Copy)]
struct Looks {
    covered: f32,
    /// Covered by more than one bird.
    twice: f32,
    /// The radius of the largest circle without a bird, as a fraction of the diagonal.
    gap: f32,
    /// The size of the usual bird, as a fraction of the diagonal.
    size: f32,
}

impl Looks {
    fn of(studio: &Studio, known: &Known) -> Self {
        const COLUMNS: usize = 120;
        let Known {
            task, arrangement, ..
        } = known;
        let [width, height] = arrangement.size.map(|side| side as f32);
        let each = width / COLUMNS as f32;
        let rows = (height / each) as usize;
        let layout = &task.style.layout;
        let birds = arrangement.places.iter().map(|place| {
            let bird = studio.birds[&task.birds[place.bird]].on(layout);
            (bird, place.frame(), place.size)
        });
        let birds = Vec::from_iter(birds);
        let (mut covered, mut twice, mut gap) = (0, 0, 0.0_f32);
        for cell in 0..COLUMNS * rows {
            let p = Point::new((cell % COLUMNS) as f32 + 0.5, (cell / COLUMNS) as f32 + 0.5) * each;
            let away = birds
                .iter()
                .map(|(bird, frame, size)| bird.outline.distance(frame.to_bird(p)) * size);
            let away = Vec::from_iter(away);
            let on = away.iter().filter(|away| **away < 0.0).count();
            covered += usize::from(on > 0);
            twice += usize::from(on > 1);
            let edge = p.x.min(p.y).min(width - p.x).min(height - p.y);
            gap = gap.max(away.into_iter().fold(edge, f32::min));
        }
        let all = (COLUMNS * rows) as f32;
        let sizes = arrangement.places.iter().map(|place| place.size);
        let diagonal = width.hypot(height);
        Self {
            covered: covered as f32 / all,
            twice: twice as f32 / all,
            gap: gap / diagonal,
            size: median(sizes).unwrap_or(0.0) / diagonal,
        }
    }
}

/// Birds to play with: made-up ones, or those of a folder with a `birds.json` in `BEAKER_BIRDS`, of which seeds below 100 take the first
/// half, for choosing numbers, and the others the second half, for the final result. Two birds have few pixels.
fn pool(seed: u64) -> Vec<Bird> {
    let mut all = match std::env::var("BEAKER_BIRDS") {
        Err(_) => made_up::birds(40),
        Ok(folder) => {
            let text = std::fs::read_to_string(format!("{folder}/birds.json")).unwrap();
            let all: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
            let bird = |about: &serde_json::Value| {
                let file = format!("{folder}/{}", about["file"].as_str()?);
                let pixels = image::open(file).ok()?.into_rgba8();
                let bird = Bird::new(pixels, serde_json::from_value(about.clone()).ok()?);
                bird.filter(|bird| bird.missing_part().is_none())
            };
            let half = all.len() / 2;
            let mut dice = Dice::new(seed);
            let first = if seed < 100 { 0 } else { half };
            let mut some = Vec::from_iter(first..first + half);
            for k in (1..half).rev() {
                some.swap(k, dice.below(k + 1));
            }
            some.into_iter()
                .filter_map(|k| bird(&all[k]))
                .take(40)
                .collect()
        }
    };
    for k in [3, 11] {
        all[k].shrink(5.0);
    }
    all
}

/// The designs that keep places for so many birds.
fn open_designs(count: usize) -> impl Iterator<Item = Kind> {
    let recipe = Recipe::default();
    let has_places = move |kind: &Kind| recipe.places(*kind, count) > 0;
    let all = Kind::ALL.into_iter().filter(has_places);
    all.filter(|kind| !kind.has_ground() && !kind.is_of_one())
}

fn number(variable: &str, default: u64) -> u64 {
    std::env::var(variable).map_or(default, |value| value.parse().unwrap())
}

/// Whatever the order in which birds come, people find each of them where they have seen it first.
#[test]
fn birds_stay_where_they_are_until_the_end() {
    // So few that a branch has room for them, too.
    const COUNT: u32 = 7;
    let (pool, seeds) = (pool(0), number("SEEDS", 1));
    for (kind, seed) in
        open_designs(COUNT as usize).flat_map(|kind| (0..seeds).map(move |seed| (kind, seed)))
    {
        let ending = Ending::play(kind, COUNT, seed, &pool);
        let Ending { open, end, .. } = &ending;
        // The first round piece is the paper of a silhouette, so everybody has to move when its bird gets a cutout.
        let most = usize::from(kind == Kind::Silhouette);
        assert!(ending.jumps <= most, "{kind:?} {seed}: {}", ending.jumps);
        for pair in pairs(open, end) {
            let [before, now] = pair;
            assert!(distance(&pair) < FAR, "{kind:?} {seed}: {pair:?}");
            assert!(now.size > 0.99 * before.size, "{kind:?} {seed}: {pair:?}");
            let pose = |place: Place| (place.turn, place.is_mirrored);
            assert_eq!(pose(before), pose(now), "{kind:?} {seed}");
        }
        let [before, after] = [open, end].map(|known| ending.looks(known).twice);
        assert!(after < before + 0.001, "{kind:?} {seed}: {before} {after}");
        // Nobody leaves who would have a place in a new arrangement.
        let count = |known: &Known| {
            let places = known.arrangement.places.iter();
            BTreeSet::from_iter(places.map(|place| place.bird)).len()
        };
        assert_eq!(count(end), count(&ending.anew(kind)), "{kind:?} {seed}");
    }
}

/// How far birds move at the end, how many pictures move one before, and what the collage looks like, compared with a new arrangement.
/// `SHEETS` is a directory for pictures of both.
///
/// `BEAKER_BIRDS=FOLDER SEEDS=24 cargo nextest run table_of_endings --run-ignored all --no-capture`
#[test]
#[ignore = "prints a table"]
fn table_of_endings() {
    let (first, count) = (number("FIRST", 0), number("SEEDS", 6));
    let mean = |values: Vec<f32>| values.iter().sum::<f32>() / values.len().max(1) as f32;
    eprintln!("| Design | Median | Largest | Before | Covered | Anew | Twice | Anew | Gap | Anew | Size | Anew |");
    for kind in open_designs(20) {
        let play = |seed: u64| {
            let ending = Ending::play(kind, 20, seed, &pool(seed));
            if let Ok(folder) = std::env::var("SHEETS") {
                let file = format!("{folder}/{kind:?}-{seed}.jpg");
                ending.sheet(kind).save(file).unwrap();
            }
            let far = pairs(&ending.open, &ending.end);
            let looks = [ending.end.clone(), ending.anew(kind)].map(|known| ending.looks(&known));
            (
                Vec::from_iter(far.iter().map(distance)),
                ending.jumps,
                looks,
            )
        };
        let all = std::thread::scope(|scope| {
            let all = (first..first + count).map(|seed| scope.spawn(move || play(seed)));
            let all = Vec::from_iter(all);
            Vec::from_iter(all.into_iter().map(|one| one.join().unwrap()))
        });
        let medians = all
            .iter()
            .filter_map(|(far, ..)| median(far.iter().copied()));
        let largest = all
            .iter()
            .flat_map(|(far, ..)| far)
            .fold(0.0, |a, b| b.max(a));
        let jumps = all.iter().map(|(_, jumps, _)| jumps).sum::<usize>();
        let pair = |value: fn(&Looks) -> f32| {
            let of = |k: usize| mean(all.iter().map(|(.., looks)| value(&looks[k])).collect());
            format!("{:.3} | {:.3}", of(0), of(1))
        };
        eprintln!(
            "| {kind:?} | {:.3} | {largest:.3} | {jumps} | {} | {} | {} | {} |",
            mean(medians.collect()),
            pair(|one| one.covered),
            pair(|one| one.twice),
            pair(|one| one.gap),
            pair(|one| one.size),
        );
    }
}
