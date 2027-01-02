//! Measures how lively scenes and collages are: how many movements begin in a second, how long a bird rests between two, and how
//! large they are. It looks at where the birds are in each frame, and not at the plan. Breaths, blinks and the way of birds
//! through the air and over the water don't count, and neither does anything slower than people notice.
//!
//! cargo run --profile fast -p beaker-animation --example pace -- BIRDS [OPTION=VALUE ...]
//!
//! BIRDS is the `birds.json` of the example `birds` of `beaker`. It prints a table. Options: `counts=3,8,12,20` for the numbers of
//! birds, `seeds=4`, `which=0,3,5` for some of the birds, `seconds=36`, `stage=sea`, `often=2`, `much=1.2`, `speed=1.5`, `from=1` for the first
//! seed, and `curves=FILE` for how fast each bird moves over time with the first seed.

#[path = "common/cutouts.rs"]
mod cutouts;

use std::collections::BTreeMap;

use anyhow::Result;
use beaker_animation::scene::{Changes, Choice, Plot, Role, Scene, Shown, Stage};
use beaker_animation::{Act, Moves, Part, Pose, Skin, Wish, SECONDS};
use beaker_collage::geometry::Point;
use beaker_collage::{Bird, Place};
use rayon::prelude::*;
use serde_json::json;

use cutouts::{read, Options};

const FRAMES: f32 = 25.0;
/// A movement that is slower than this, in units per second, isn't noticed. Half the length of a bird is about one unit.
const SLOW: f32 = 0.05;
/// Nor is one that is smaller than this, in units.
const SMALL: f32 = 0.015;
/// A shorter pause than this, in seconds, belongs to the same movement.
const PAUSE: f32 = 0.5;
/// Movements that begin within this many seconds seem to begin together.
const TOGETHER: f32 = 0.5;

/// A bird in all frames of the loop.
#[derive(Default)]
struct Track {
    /// Units per second after each frame.
    speeds: Vec<f32>,
    /// Where its points are, in units. Empty if it can't be seen.
    shapes: Vec<Vec<Point>>,
    /// `None` if it doesn't fly.
    beats: Option<Vec<bool>>,
    blinks: usize,
}

struct Movement {
    from: usize,
    to: usize,
    size: f32,
}

/// Every fourth point of the mesh that is on the bird.
fn points(bird: &Bird, skin: &Skin) -> Vec<usize> {
    let all = 0..skin.rest.len();
    let on_bird = all.filter(|k| bird.outline.distance(skin.rest[*k]) < 0.0);
    on_bird.step_by(4).collect()
}

/// Without what a bird does all the time.
fn posture(pose: Pose) -> Pose {
    Pose {
        blink: 0.0,
        breath: 0.0,
        beat: 0.0,
        ..pose
    }
}

fn farthest(a: &[Point], b: &[Point]) -> f32 {
    let apart = a.iter().zip(b).map(|(a, b)| (*a - *b).length());
    apart.fold(0.0, f32::max)
}

impl Track {
    fn new(shapes: Vec<Vec<Point>>, poses: &[Option<Pose>], flies: bool) -> Self {
        let count = shapes.len();
        let step = |k: usize| {
            let (now, next) = (&shapes[k], &shapes[(k + 1) % count]);
            match (now.len(), next.len()) {
                (0, 0) => 0.0,
                // It appears, leaves, or changes its photo.
                (a, b) if a != b => 1.0,
                _ => FRAMES * farthest(now, next),
            }
        };
        let eye = |k: usize| poses[k % count].is_some_and(|pose| pose.blink > 0.5);
        let beats = poses
            .iter()
            .map(|pose| pose.is_some_and(|pose| pose.beat > 0.0 && pose.wings != [0.0; 2]));
        Self {
            speeds: (0..count).map(step).collect(),
            beats: flies.then(|| beats.collect()),
            blinks: (0..count).filter(|k| !eye(*k) && eye(k + 1)).count(),
            shapes,
        }
    }

    fn movements(&self) -> Vec<Movement> {
        let count = self.speeds.len();
        let is_fast = |k: usize| self.speeds[k % count] > SLOW;
        let pause = (PAUSE * FRAMES) as usize;
        let is_still = |k: &usize| (*k..k + pause).all(|k| !is_fast(k));
        let Some(first) = (0..count).find(is_still) else {
            return vec![Movement {
                from: 0,
                to: count,
                size: 1.0,
            }];
        };
        let mut all = Vec::new();
        let mut k = first;
        while k < first + count {
            if !is_fast(k) {
                k += 1;
                continue;
            }
            let from = k;
            while !is_still(&k) {
                k += 1;
            }
            let start = &self.shapes[from % count];
            let far = (from..=k).map(|k| farthest(start, &self.shapes[k % count]));
            let size = far.fold(0.0, f32::max);
            let changes = (from..k).any(|k| self.speeds[k % count] == 1.0);
            if size > SMALL || changes {
                all.push(Movement {
                    from: from % count,
                    to: k,
                    size,
                });
            }
        }
        all
    }
}

fn of_scene(birds: &[Bird], skins: &[Skin], scene: &Scene) -> Vec<Track> {
    let count = (scene.seconds * FRAMES).round() as usize;
    let on_bird = Vec::from_iter(
        birds
            .iter()
            .zip(skins)
            .map(|(bird, skin)| points(bird, skin)),
    );
    let frames = Vec::from_iter((0..count).map(|k| scene.at(k as f32 / FRAMES, skins)));
    let track = |(number, actor): (usize, &beaker_animation::scene::Actor)| {
        let its = frames
            .iter()
            .map(|shown| shown.iter().find(|shown| shown.actor == number));
        let flies = actor.role == Role::Fly;
        // Who flies or swims is always on the way.
        let drifts = matches!(actor.role, Role::Fly | Role::Swim);
        let (shapes, poses): (Vec<_>, Vec<_>) = its
            .map(|shown| {
                let Some(shown) = shown else {
                    return (Vec::new(), None);
                };
                let skin = &skins[shown.bird];
                let origin = match drifts && shown.bird == actor.bird {
                    true => shown.at,
                    false => Point::default(),
                };
                let bent = skin.bent(&posture(shown.pose));
                let at = on_bird[shown.bird].iter();
                let at = at.map(|k| (shown.to_canvas(bent[*k]) - origin) / shown.size);
                (at.collect(), Some(shown.pose))
            })
            .unzip();
        Track::new(shapes, &poses, flies)
    };
    scene.actors.par_iter().enumerate().map(track).collect()
}

fn of_collage(
    birds: &[Bird],
    skins: &[Skin],
    seconds: f32,
    seed: u64,
    options: &Options,
) -> Vec<Track> {
    let count = (seconds * FRAMES).round() as usize;
    let acts = acts(skins, seconds, seed, options);
    let track = |(k, act): (usize, &Act)| {
        let at = points(&birds[k], &skins[k]);
        let poses = (0..count).map(|frame| act.pose(frame as f32 / FRAMES));
        let poses = Vec::from_iter(poses);
        let shape = |pose: &Pose| {
            let bent = skins[k].bent(&posture(*pose));
            let up = Point::new(0.0, pose.hop);
            Vec::from_iter(at.iter().map(|k| bent[*k] - up))
        };
        let shapes = poses.iter().map(shape).collect();
        let poses = Vec::from_iter(poses.iter().copied().map(Some));
        Track::new(shapes, &poses, skins[k].rig.is_flying)
    };
    acts.par_iter().enumerate().map(track).collect()
}

/// For how many seconds each bird is hidden: another one covers the middle of its head, or a quarter of it. Birds that are in
/// front of it in the air count separately.
fn hidden(birds: &[Bird], skins: &[Skin], scene: &Scene) -> Vec<[f32; 2]> {
    const STEP: f32 = 0.2;
    let some = |bird: usize| {
        let all = points(&birds[bird], &skins[bird]);
        let head = skins[bird].rig.head.map(|head| head.middle);
        let some = all.iter().step_by(8).map(|k| skins[bird].rest[*k]);
        (head, Vec::from_iter(some))
    };
    let points = Vec::from_par_iter((0..birds.len()).into_par_iter().map(some));
    let at = |k: usize| {
        let mut seconds = vec![[0.0; 2]; scene.actors.len()];
        let shown = scene.at(k as f32 * STEP, skins);
        for (number, back) in shown.iter().enumerate() {
            let covers = |front: &Shown, p: Point| {
                let (off, right, down) = (back.to_canvas(p) - front.at, front.right, front.down);
                let whole = right.x * down.y - right.y * down.x;
                let x = (off.x * down.y - off.y * down.x) / whole;
                let y = (right.x * off.y - right.y * off.x) / whole;
                birds[front.bird].outline.distance(Point::new(x, y)) < 0.0
            };
            let (head, body) = &points[back.bird];
            for front in &shown[number + 1..] {
                let count = body.iter().filter(|p| covers(front, **p)).count();
                if 4 * count > body.len() || head.is_some_and(|head| covers(front, head)) {
                    let is_flying = skins[front.bird].rig.is_flying;
                    seconds[back.actor][usize::from(is_flying)] = STEP;
                }
            }
        }
        seconds
    };
    let count = (scene.seconds / STEP) as usize;
    let all = Vec::from_par_iter((0..count).into_par_iter().map(at));
    let of = |actor: usize| [0, 1].map(|k| all.iter().map(|one| one[actor][k]).sum());
    (0..scene.actors.len()).map(of).collect()
}

/// What several pictures have in common.
#[derive(Default)]
struct Sum {
    /// From [`hidden`].
    hidden: Vec<[f32; 2]>,
    pictures: f32,
    seconds: f32,
    birds: usize,
    still: usize,
    begun: usize,
    /// Between the beginnings of two movements in the picture, in seconds.
    gaps: Vec<f32>,
    /// Between two movements of a bird.
    rests: Vec<f32>,
    sizes: Vec<f32>,
    moving: f32,
    blinks: usize,
    flying: usize,
    beating: f32,
    rows: usize,
}

impl Sum {
    fn add(&mut self, tracks: &[Track]) {
        let Some(count) = tracks.first().map(|track| track.speeds.len()) else {
            return;
        };
        let seconds = |frames: usize| frames as f32 / FRAMES;
        self.pictures += 1.0;
        self.seconds += seconds(count);
        self.birds += tracks.len();
        let mut begun = Vec::new();
        for track in tracks {
            let own = track.movements();
            self.still += usize::from(own.is_empty());
            self.blinks += track.blinks;
            for (k, movement) in own.iter().enumerate() {
                let next = own[(k + 1) % own.len()].from;
                let rest = (next + 2 * count - movement.to) % count;
                self.rests.push(seconds(rest));
                self.sizes.push(movement.size);
                let long = (movement.to + count - movement.from) % count;
                self.moving += long as f32 / count as f32;
                begun.push(movement.from);
            }
            if let Some(beats) = &track.beats {
                self.flying += 1;
                let beating = beats.iter().filter(|beats| **beats).count();
                self.beating += beating as f32 / count as f32;
                let rows = (0..count).filter(|k| !beats[*k] && beats[(k + 1) % count]);
                self.rows += rows.count();
            }
        }
        self.begun += begun.len();
        begun.sort_unstable();
        for (k, from) in begun.iter().enumerate() {
            let next = begun[(k + 1) % begun.len()] + count;
            let gap = (next - from) % count;
            self.gaps
                .push(seconds(if begun.len() == 1 { count } else { gap }));
        }
    }

    fn line(mut self, title: &str) -> String {
        let at = |values: &mut Vec<f32>, part: f32| {
            values.sort_by(f32::total_cmp);
            let last = values.len().saturating_sub(1) as f32;
            values
                .get((part * last).round() as usize)
                .copied()
                .unwrap_or(f32::NAN)
        };
        let gaps = &mut self.gaps;
        let close = gaps.iter().filter(|gap| **gap < TOGETHER).count() as f32 / gaps.len() as f32;
        let [usual, long] = [0.5, 0.9].map(|part| at(gaps, part));
        let rests = [0.1, 0.5, 0.9].map(|part| at(&mut self.rests, part));
        // A bird is about two units long.
        let sizes = [0.5, 0.9].map(|part| 50.0 * at(&mut self.sizes, part));
        let wings = match self.flying {
            0 => "-".into(),
            count => {
                let beating = 100.0 * self.beating / count as f32;
                let rows = self.rows as f32 / (self.seconds / self.pictures) / count as f32;
                format!("{beating:.0}%, {:.1} s", 1.0 / rows)
            }
        };
        let hidden = [0, 1].map(|k| {
            let all = self.hidden.iter().map(|one| one[k]);
            let sum = all.clone().sum::<f32>() / self.pictures;
            format!("{sum:.1} s, {:.0} s", all.fold(0.0, f32::max))
        });
        let hidden = hidden.join(" | ");
        format!(
            "| {title} | {:.2} | {usual:.1} / {long:.1} s | {:.0}% | {:.1} | {:.1} / {:.1} / {:.1} s | {:.0}% | {:.1} / {:.1}% | {:.1} | {wings} | {hidden} |",
            self.begun as f32 / self.seconds,
            100.0 * close,
            self.moving / self.pictures,
            rests[0],
            rests[1],
            rests[2],
            100.0 * self.still as f32 / self.birds as f32,
            sizes[0],
            sizes[1],
            self.blinks as f32 / self.seconds,
        )
    }
}

const HEAD: &str = "| | Begin per second | Gap, median / 90% | Within 0.5 s | Moving at once | Rest of a bird, 10 / 50 / 90% | Only breathe | Size, median / 90% of its length | Blinks per second | Wings beat, a row every | Birds are hidden, per picture and the longest | The same behind birds in the air |
|---|---|---|---|---|---|---|---|---|---|---|---|";

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [file, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: pace BIRDS [OPTION=VALUE ...]");
    };
    let options = Options::new(rest);
    let birds = read(file, &options)?;
    let skins = Vec::from_par_iter(birds.par_iter().map(cutouts::skin));
    let counts: String = options.get("counts", "3,8,12,20".into());
    let mut curves = BTreeMap::new();
    println!("{HEAD}");
    for (way, plot) in [
        ("At rest", Some(Plot::Rest)),
        ("On the move", Some(Plot::Roam)),
        ("Collage", None),
    ] {
        for count in counts.split(',') {
            let most = count.parse()?;
            let mut sum = Sum::default();
            let first = options.get("from", 1);
            for seed in first..first + options.get("seeds", 4) {
                let tracks = match plot {
                    Some(plot) => {
                        let scene = Scene::new(&birds, &skins, &choice(plot, most, seed, &options));
                        sum.hidden.extend(hidden(&birds, &skins, &scene));
                        of_scene(&birds, &skins, &scene)
                    }
                    None => {
                        // Other birds for each seed.
                        let from = (seed as usize * 37) % birds.len().saturating_sub(most).max(1);
                        let to = (from + most).min(birds.len());
                        let seconds = options.get("seconds", SECONDS);
                        of_collage(&birds[from..to], &skins[from..to], seconds, seed, &options)
                    }
                };
                if seed == first {
                    let speeds = tracks.iter().map(|track| &track.speeds);
                    curves.insert(format!("{way}, {count}"), json!(Vec::from_iter(speeds)));
                }
                sum.add(&tracks);
            }
            println!("{}", sum.line(&format!("{way}, {count} birds")));
        }
    }
    if let Some(file) = options.find("curves") {
        std::fs::write(file, serde_json::to_vec(&curves)?)?;
    }
    Ok(())
}

fn choice(plot: Plot, most: usize, seed: u64, options: &Options) -> Choice {
    let mut all = Stage::sceneries();
    let stage = all.find(|one| options.find("stage") == Some(one.name()));
    Choice {
        keys: Vec::new(),
        changes: Changes::default(),
        stage: stage.map(Stage::of),
        size: [840, 560],
        seconds: options.get("seconds", SECONDS),
        seed,
        lively: cutouts::lively(options),
        wind: 1.0,
        wishes: BTreeMap::new(),
        places: BTreeMap::new(),
        journeys: BTreeMap::new(),
        deeds: BTreeMap::new(),
        part: None,
        plot,
        light: 1.0,
        most,
        squeeze: true,
        there: Vec::new(),
        plants: Vec::new(),
        shots: Vec::new(),
        wanted: Vec::new(),
    }
}

fn acts(skins: &[Skin], seconds: f32, seed: u64, options: &Options) -> Vec<Act> {
    let parts = skins.iter().enumerate().map(|(k, skin)| Part {
        key: k as u32,
        skin,
        place: Place::new(k, Point::new((k % 5) as f32, (k / 5) as f32) * 4.0, 1.0),
        wish: Wish::default(),
    });
    let parts = Vec::from_iter(parts);
    Act::all(
        &parts,
        Moves::default(),
        cutouts::lively(options),
        seconds,
        seed,
    )
}
