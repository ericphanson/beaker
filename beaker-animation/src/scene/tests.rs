use std::sync::Arc;

use beaker_collage::bough::{self, Planted};
use beaker_collage::decor::Decoration;
use beaker_collage::geometry::Dice;
use beaker_collage::image::RgbImage;
use beaker_collage::pose::Pose::{self as Seen, Flying, InVegetation, InWater, OnGround};
use beaker_collage::reason::{sentences, Source};
use beaker_collage::text::missing;
use beaker_collage::traits::{Flight, Gait, Life, Traits};
use beaker_collage::{made_up, Names, Place, Scenery, Sizes};

use super::air::{finer, Air};
use super::explain::{shared, Tag, Tags};
use super::frame::{between, read, write};
use super::paint::{skin, Layer, Look};
use super::route::Route;
use super::*;
use crate::pace::{Side, SECONDS};
use crate::state::{Goes, State};

#[path = "../../tests/common/mod.rs"]
#[allow(dead_code)]
mod common;
mod flock;
mod leave;
mod play;

/// The time between two frames of a film.
const FRAME: f32 = 0.04;

const MIXED: [Seen; 10] = [
    Flying, OnGround, InWater, Flying, OnGround, InWater, InWater, OnGround, Flying, OnGround,
];

const CRANE: Traits = Traits {
    mass: 5000.0,
    wing: 580.0,
    company: 0.6,
    life: Life::Wader,
    gait: Gait::Walks,
    flight: Flight::Soars,
    is_nocturnal: false,
    diet: None,
    foraging: None,
    habitat: None,
    migration: None,
};
const SPARROW: Traits = Traits {
    mass: 28.0,
    wing: 78.0,
    life: Life::Ground,
    gait: Gait::Hops,
    flight: Flight::Bounds,
    ..CRANE
};

/// Drawn birds that do these things in their photos.
fn birds(poses: &[Seen]) -> (Vec<Bird>, Vec<Skin>) {
    let mut birds = made_up::birds(poses.len());
    for (bird, pose) in birds.iter_mut().zip(poses) {
        bird.about.pose = Some(*pose);
    }
    let skins = birds.iter().map(skin).collect();
    (birds, skins)
}

/// Takes away the legs of a bird in water, so that it swims.
fn swims(bird: &mut Bird) {
    let body = skin(bird).rig;
    let line = bird.middle.y + (body.body.y + body.girth) * bird.unit;
    let (width, pixels) = (bird.pixels.width(), &*bird.pixels);
    let above = image::imageops::crop_imm(pixels, 0, 0, width, line as u32);
    *bird = Bird::new(above.to_image(), bird.about.clone()).unwrap();
}

fn swimmers(count: usize) -> (Vec<Bird>, Vec<Skin>) {
    let (mut birds, _) = birds(&vec![InWater; count]);
    birds.iter_mut().for_each(swims);
    let skins = birds.iter().map(skin).collect();
    (birds, skins)
}

fn magpie() -> Names {
    Names {
        english: None,
        scientific: "Pica pica".into(),
        family: None,
        traits: None,
    }
}

fn choice(seed: u64, plot: Plot) -> Choice {
    Choice {
        keys: Vec::new(),
        places: BTreeMap::new(),
        journeys: BTreeMap::new(),
        deeds: BTreeMap::new(),
        part: None,
        stage: None,
        size: [840, 560],
        seconds: SECONDS,
        seed,
        lively: Lively::default(),
        wind: 1.0,
        wishes: BTreeMap::new(),
        plot,
        light: 1.0,
        most: 20,
        expected: 0,
        coming: Vec::new(),
        squeeze: false,
        sizes: Sizes::Natural,
        there: Vec::new(),
        wanted: Vec::new(),
        plants: Vec::new(),
        shots: Vec::new(),
    }
}

/// Scenes of all kinds.
fn scenes() -> Vec<(Vec<Skin>, Scene)> {
    let sets = [
        &MIXED[..],
        &[Flying; 7],
        &[InWater; 6],
        &[OnGround; 5],
        &[InVegetation; 8],
        &[OnGround],
        &[Flying],
    ];
    let mut scenes = Vec::new();
    for (number, set) in (0..).zip(sets) {
        let (birds, skins) = birds(set);
        for plot in [Plot::Natural, Plot::Roam, Plot::Rest] {
            let scene = Scene::new(&birds, &skins, &choice(number, plot));
            scenes.push((skins.clone(), scene));
        }
    }
    scenes
}

/// A bird in all frames, and then in the first one again.
fn track(scene: &Scene, skins: &[Skin], actor: usize) -> Vec<Option<Shown>> {
    let count = (scene.seconds / FRAME).round() as usize;
    let at = |k: usize| {
        let shown = scene.at(k as f32 * FRAME, skins);
        shown.into_iter().find(|shown| shown.actor == actor)
    };
    (0..=count).map(at).collect()
}

#[test]
fn birds_move_without_jumps_and_the_loop_closes() {
    for (skins, scene) in scenes() {
        let [width, height] = scene.size.map(|side| side as f32);
        for (number, actor) in scene.actors.iter().enumerate() {
            for (k, pair) in track(&scene, &skins, number).windows(2).enumerate() {
                let (role, seconds) = (actor.role, k as f32 * FRAME);
                match pair {
                    [Some(a), Some(b)] => {
                        let far = (a.base - b.base).length() / a.size.min(b.size);
                        assert!(far < 0.45, "{role:?} jumps by {far} at {seconds}");
                    }
                    // Birds appear and disappear outside of the picture, or far away.
                    [Some(shown), None] | [None, Some(shown)] => {
                        let (at, reach) = (shown.at, 0.4 * shown.size);
                        let is_in = (-reach..width + reach).contains(&at.x)
                            && (-reach..height + reach).contains(&at.y);
                        assert!(!is_in || shown.size < 25.0, "{role:?}: {at:?} at {seconds}");
                    }
                    _ => {}
                }
            }
        }
    }
}

/// What people said three times about the first films: the birds are too still.
/// The script counts the steps and moves the place of a bird, and the body puts its feet on the ground. They only fit together if a
/// foot is in the same place from the moment at which it comes down until the bird lifts it again.
#[test]
fn feet_never_slide_on_the_ground() {
    let (wader, _) = common::wader();
    let birds = [wader.clone(), wader, common::flier()];
    let skins = Vec::from_iter(birds.iter().map(skin));
    let mut walked = 0.0;
    for seed in 0..6 {
        let scene = Scene::new(&birds, &skins, &choice(seed, Plot::Roam));
        // Where each foot has come down, and where the bird was then.
        let mut down = BTreeMap::new();
        for k in 0..(scene.seconds / FRAME) as usize {
            let time = k as f32 * FRAME;
            let states = scene.states(time);
            for shown in scene.show(&states, time, &skins) {
                let state = states[shown.actor].as_ref().expect("it can be seen");
                // It hops while it turns around.
                let is_up = shown.pose.hop > 0.0 || shown.ground.is_some_and(|(_, up)| up > 0.0);
                let walks = matches!(state.goes, Goes::Walks { .. }) && state.facing.abs() == 1.0;
                for leg in 0..skins[shown.bird].rig.legs.len() {
                    let key = (shown.actor, leg);
                    if is_up || !walks || shown.pose.lift[leg] > 0.0 {
                        down.remove(&key);
                        continue;
                    }
                    let foot = skins[shown.bird].foot(leg, &shown.pose).unwrap();
                    let foot = shown.to_canvas(foot);
                    let (first, at) = *down.entry(key).or_insert((foot, state.at));
                    let off = (foot - first).length() / shown.size;
                    assert!(off < 0.01, "{seed} {key:?}: {off} at {time}, {state:?}");
                    walked += (state.at - at).length();
                }
            }
        }
    }
    assert!(walked > 0.0);
}

/// States are plain numbers, so another program can also write them.
#[test]
fn states_survive_as_json() {
    for (_, scene) in scenes() {
        for k in 0..12 {
            let states = scene.states(scene.seconds * k as f32 / 12.0);
            let json = serde_json::to_string(&states).unwrap();
            let read = serde_json::from_str::<Vec<Option<State>>>(&json).unwrap();
            assert_eq!(read, states);
        }
    }
}

/// Only the camera knows how many pixels the canvas has.
#[test]
fn birds_do_the_same_on_a_larger_canvas() {
    for (seed, set) in (0..).zip([
        &MIXED[..],
        &[OnGround; 5],
        &[InWater; 6],
        &[InVegetation; 8],
    ]) {
        let (birds, skins) = birds(set);
        for plot in [Plot::Natural, Plot::Roam, Plot::Rest] {
            // All photos are sharp enough for both sizes.
            let [small, large] = [1, 2].map(|times| {
                let size = [210, 140].map(|side| times * side);
                let choice = Choice {
                    size,
                    ..choice(seed, plot)
                };
                Scene::new(&birds, &skins, &choice)
            });
            let time = 0.4 * small.seconds;
            assert_eq!(small.states(time), large.states(time), "{seed} {plot:?}");
            for (one, other) in small.at(time, &skins).iter().zip(&large.at(time, &skins)) {
                assert_eq!(one.actor, other.actor);
                assert!((one.at * 2.0 - other.at).length() < 0.01);
                assert!((2.0 * one.size - other.size).abs() < 0.01);
            }
        }
    }
}

#[test]
fn swimmers_and_walkers_get_somewhere_and_nobody_goes_through_somebody_else() {
    let sets = [birds(&MIXED), swimmers(6), birds(&[OnGround; 5])];
    let all = (0..6).flat_map(|seed| sets.iter().map(move |set| (seed, set)));
    for (seed, (birds, skins)) in all {
        let scene = Scene::new(birds, skins, &choice(seed, Plot::Natural));
        let tracks = (0..scene.actors.len()).map(|actor| track(&scene, skins, actor));
        let tracks = Vec::from_iter(tracks);
        for (actor, track) in scene.actors.iter().zip(&tracks) {
            if !matches!(actor.role, Role::Swim | Role::Walk) {
                continue;
            }
            assert_eq!(actor.way, Way::Wander, "{}", actor.verb);
            let at = Vec::from_iter(track.iter().flatten().map(|shown| shown.base.x));
            let far = at.iter().copied().fold(f32::MIN, f32::max)
                - at.iter().copied().fold(f32::MAX, f32::min);
            // A bird is about two units long.
            let long = far / (2.0 * scene.usual(actor));
            assert!(
                long > 1.0,
                "seed {seed}: {} only {long} lengths",
                actor.verb
            );
        }
        let on_it = |shown: &&Shown| shown.water.is_some() || shown.ground.is_some();
        let area = |shown: &Shown| {
            let bounds = Rect::around(birds[shown.bird].outline.extremes.iter().copied());
            shown.bounds(bounds.size() / 2.0, bounds.center())
        };
        for (k, one) in tracks.iter().enumerate() {
            for other in &tracks[..k] {
                let both = one.iter().zip(other).filter(|(a, b)| {
                    let both = a.as_ref().filter(on_it).zip(b.as_ref().filter(on_it));
                    both.is_some_and(|(a, b)| {
                        let (a_area, b_area) = (area(a), area(b));
                        let high = a_area.size().y.min(b_area.size().y);
                        let is_level = (a.depth - b.depth).abs() < 0.05 * high;
                        is_level && shared(&a_area, &b_area) > 0.15
                    })
                });
                assert_eq!(both.count(), 0, "seed {seed}: two birds in one place");
            }
        }
    }
}

/// The plot only chooses what birds do by themselves.
#[test]
fn a_wish_counts_more_than_the_plot() {
    let (birds, skins) = swimmers(3);
    for plot in [Plot::Natural, Plot::Roam, Plot::Rest] {
        let wish = |way| Wish {
            way: Some(way),
            ..Wish::default()
        };
        let choice = Choice {
            wishes: [(0, wish(Way::Drift)), (1, wish(Way::Wander))].into(),
            ..choice(1, plot)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        let way = |bird| {
            scene
                .actors
                .iter()
                .find(|one| one.bird == bird)
                .unwrap()
                .way
        };
        let usual = match plot {
            Plot::Natural => Way::Wander,
            Plot::Roam => Way::Swim,
            Plot::Rest => Way::Drift,
        };
        assert_eq!([0, 1, 2].map(way), [Way::Drift, Way::Wander, usual]);
    }
}

/// A film can have any length, and everything in it can be faster and more frequent.
#[test]
fn no_pose_jumps_in_scenes_of_any_length() {
    const STEP: f32 = 0.01;
    let lively = [
        Lively::default(),
        Lively {
            often: 8.0,
            much: 1.5,
            speed: 1.0,
        },
    ];
    let sets = [&MIXED[..], &[OnGround, InWater, OnGround, Flying]];
    for (number, seconds) in [2.0, 3.0, 5.0, 11.0, SECONDS].into_iter().enumerate() {
        for (k, set) in sets.iter().enumerate() {
            let (birds, skins) = birds(set);
            for plot in [Plot::Roam, Plot::Rest] {
                let choice = Choice {
                    seconds,
                    lively: lively[(number + k) % 2],
                    ..choice((7 * number + k) as u64, plot)
                };
                let scene = Scene::new(&birds, &skins, &choice);
                let mut last = scene.at(0.0, &skins);
                for step in 1..=(seconds / STEP).round() as usize + 1 {
                    let time = step as f32 * STEP;
                    let shown = scene.at(time, &skins);
                    for now in &shown {
                        let same = |last: &&Shown| (last.actor, last.bird) == (now.actor, now.bird);
                        let Some(last) = last.iter().find(same) else {
                            continue;
                        };
                        let role = scene.actors[now.actor].role;
                        let off = now.pose.off(&last.pose);
                        assert!(
                            off < 1.0,
                            "{role:?}, {plot:?}: {off} at {time} of {seconds} s"
                        );
                        let far = (now.base - last.base).length() / now.size;
                        // One that darts away is blurred.
                        let is_blurred = now.blur.length().max(last.blur.length()) > 0.0;
                        let most = if is_blurred { 1.0 } else { 0.15 };
                        assert!(
                            far < most,
                            "{role:?}, {plot:?}: {far} at {time} of {seconds} s"
                        );
                    }
                    last = shown;
                }
            }
        }
    }
}

#[test]
fn only_birds_in_the_air_leave_the_picture() {
    for (skins, scene) in scenes() {
        let [width, height] = scene.size.map(|side| side as f32);
        for k in 0..60 {
            let shown = scene.at(k as f32 * SECONDS / 60.0, &skins);
            let is_low = |shown: &&Shown| scene.actors[shown.actor].role != Role::Fly;
            let low = Vec::from_iter(shown.iter().filter(is_low));
            let count = (scene.actors.iter()).filter(|actor| actor.role != Role::Fly);
            assert_eq!(low.len(), count.count());
            for shown in low {
                let role = scene.actors[shown.actor].role;
                let at = shown.base;
                assert!((0.0..=width).contains(&at.x), "{role:?} at {at:?}");
                assert!((0.0..=height).contains(&at.y), "{role:?} at {at:?}");
                let is_in_water = matches!(role, Role::Swim | Role::Wade);
                assert_eq!(shown.water.is_some(), is_in_water);
            }
        }
    }
}

#[test]
fn what_is_farther_down_is_in_front() {
    for (skins, scene) in scenes() {
        let shown = scene.at(3.0, &skins);
        assert!(shown.is_sorted_by(|a, b| a.depth <= b.depth));
        let is_low =
            |shown: &&Shown| !matches!(scene.actors[shown.actor].role, Role::Fly | Role::Perch);
        let low = Vec::from_iter(shown.iter().filter(is_low));
        for pair in low.windows(2) {
            // A bird that steps or hops is a little above its place.
            assert!(pair[0].base.y <= pair[1].base.y + 0.2 * pair[1].size);
        }
    }
}

#[test]
fn birds_rarely_cover_each_other() {
    const MOMENTS: usize = 40;
    for (skins, scene) in scenes() {
        let (mut covered, mut seen) = (0, 0);
        for k in 0..MOMENTS {
            let shown = scene.at(k as f32 * SECONDS / MOMENTS as f32, &skins);
            seen += shown.len();
            for (n, a) in shown.iter().enumerate() {
                // About half of a body is behind another one.
                let is_near = |b: &Shown| (a.at - b.at).length() < 0.7 * a.size.min(b.size);
                covered += usize::from(shown[n + 1..].iter().any(is_near));
            }
        }
        let share = covered as f32 / seen as f32;
        // Those that go far pass each other.
        let goes = scene.actors.iter().any(|actor| actor.way == Way::Wander);
        let most = if goes { 0.12 } else { 0.08 };
        assert!(share < most, "{share} of {} birds", scene.actors.len());
    }
}

/// The boxes around all birds at a moment.
fn areas(scene: &Scene, birds: &[Bird], skins: &[Skin], seconds: f32) -> Vec<Rect> {
    let area = |shown: Shown| {
        let bounds = Place::new(0, Point::default(), 1.0).bounds(&birds[shown.bird]);
        shown.bounds(bounds.size() / 2.0, bounds.center())
    };
    scene.at(seconds, skins).into_iter().map(area).collect()
}

#[test]
fn birds_on_wires_have_room_also_when_they_turn_around() {
    for (count, wires) in [(4, 1..=2), (7, 2..=3), (12, 2..=4)] {
        let (birds, skins) = birds(&vec![InVegetation; count]);
        for seed in 0..6 {
            let choice = Choice {
                stage: Some(Stage::of(Scenery::Sky)),
                ..choice(seed, Plot::Rest)
            };
            let scene = Scene::new(&birds, &skins, &choice);
            assert!(
                wires.contains(&scene.perches.len()),
                "{}",
                scene.perches.len()
            );
            for k in 0..24 {
                let areas = areas(&scene, &birds, &skins, k as f32 * SECONDS / 24.0);
                assert_eq!(areas.len(), count);
                for (n, a) in areas.iter().enumerate() {
                    assert!(a.top >= 0.0 && a.bottom <= 560.0, "{a:?}");
                    // A bird that looks around can lean toward another one.
                    let a = a.grown(-4.0);
                    let covers = |b: &Rect| {
                        a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
                    };
                    assert!(!areas[n + 1..].iter().any(covers), "{count} birds: {a:?}");
                }
            }
        }
    }
}

#[test]
fn a_few_birds_are_large() {
    let sets = [
        &[InVegetation][..],
        &[Flying],
        &[OnGround],
        &[InWater; 2],
        &[InVegetation, OnGround, Flying],
    ];
    for set in sets {
        let (birds, skins) = birds(set);
        for seed in 0..4 {
            let scene = Scene::new(&birds, &skins, &choice(seed, Plot::Roam));
            let areas = (0..24).flat_map(|k| areas(&scene, &birds, &skins, k as f32 * 0.5));
            let sides = areas.map(|area| area.size().x.max(area.size().y));
            let largest = sides.fold(0.0, f32::max);
            assert!(largest > 150.0, "{set:?}: {largest}");
        }
    }
}

#[test]
fn feet_that_are_hidden_need_something_in_front() {
    let (birds, mut skins) = birds(&[OnGround; 3]);
    skins[0].rig.legs.clear();
    let scene = Scene::new(&birds, &skins, &choice(1, Plot::Roam));
    assert!(scene.stage.cover.is_some() && scene.left_out.is_empty());
    assert!(scene.reasons[0].known.contains("hidden feet"));
    let choice = Choice {
        stage: Some(Stage::of(Scenery::Woods)),
        ..choice(1, Plot::Roam)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    assert_eq!(scene.actors.len(), 2);
    assert!(scene.left_out[0].1.known.contains("Hidden feet"));
}

#[test]
fn birds_with_hidden_feet_never_float_above_the_grass() {
    let (birds, mut skins) = birds(&[OnGround; 4]);
    for skin in &mut skins {
        skin.rig.legs.clear();
    }
    for seed in 0..8 {
        let scene = Scene::new(&birds, &skins, &choice(seed, Plot::Roam));
        let ridge = &scene.stage.cover.as_ref().unwrap().ridge;
        for area in areas(&scene, &birds, &skins, 2.0) {
            let across = area.center().x / scene.size[0] as f32;
            let across = scene.part.left + scene.part.size().x * across;
            let ridge = ridge[(across * (ridge.len() - 1) as f32).round() as usize];
            let ridge = (ridge - scene.part.top) / scene.part.size().y * scene.size[1] as f32;
            let above = (ridge - area.top) / area.size().y;
            assert!((0.1..0.8).contains(&above), "{seed}: {above}");
        }
    }
}

#[test]
fn birds_on_wires_are_in_front_of_the_grass() {
    let (birds, mut skins) = birds(&[OnGround, InVegetation, InVegetation, Flying]);
    skins[0].rig.legs.clear();
    for plot in [Plot::Roam, Plot::Rest] {
        let scene = Scene::new(&birds, &skins, &choice(1, plot));
        let layers = scene.layers(3.0, &skins, None);
        let at = |look: Look| layers.iter().position(|layer| layer.look == look);
        let front = at(Look::Front).unwrap();
        assert!(at(Look::Bird(0)).unwrap() < front);
        assert!(at(Look::Bird(1)).unwrap() > front && at(Look::Bird(2)).unwrap() > front);
        assert!(at(Look::Bird(3)).is_none_or(|flying| flying < front));
    }
}

#[test]
fn only_birds_that_are_clearly_blurred_get_smaller() {
    let (mut birds, skins) = birds(&[InVegetation]);
    let mut size = |detail: Option<f32>| {
        birds[0].about.detail = detail;
        let choice = Choice {
            size: [1000, 700],
            ..choice(1, Plot::Rest)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        let actor = &scene.actors[0];
        let is_told = actor
            .reasons
            .iter()
            .any(|why| why.known.contains("Blurred"));
        (actor.body.size, is_told)
    };
    let [unknown, blurred, uncertain] = [None, Some(2.0), Some(4.0)].map(&mut size);
    assert!(blurred.0 < 0.9 * unknown.0 && blurred.1);
    assert_eq!((uncertain, unknown.1), (unknown, false));
}

#[test]
fn the_same_seed_gives_the_same_scene() {
    let (birds, skins) = birds(&MIXED);
    let at = |seed| {
        let scene = Scene::new(&birds, &skins, &choice(seed, Plot::Roam));
        format!("{:?}", scene.at(4.2, &skins))
    };
    assert_eq!(at(3), at(3));
    assert_ne!(at(3), at(4));
}

/// Somebody who turns a knob for the motion wants to see the same birds in the same places.
#[test]
fn how_lively_birds_are_does_not_change_their_places() {
    let (mut birds, skins) = birds(&[&MIXED[..], &[InVegetation; 4]].concat());
    birds[3].about.names = Some(Names {
        traits: Some(Traits {
            flight: Flight::Hovers,
            ..SPARROW
        }),
        ..magpie()
    });
    let places = |choice: &Choice| {
        let scene = Scene::new(&birds, &skins, choice);
        let shown = scene.at(0.0, &skins).into_iter();
        let place = |shown: Shown| {
            let actor = &scene.actors[shown.actor];
            let at = match (&actor.script.route, choice.plot) {
                // It sways around this point.
                (Route::Hover(hover), _) => scene.camera().to_canvas(hover.at),
                // It comes back after it has hopped to the side.
                (Route::Sit(_), _) | (_, Plot::Rest) => {
                    let aside = actor.script.idle.aside(scene.begin) * shown.size;
                    shown.base - aside
                }
                // The others can be anywhere on their ways.
                _ => return None,
            };
            Some((actor.bird, (at, shown.size)))
        };
        BTreeMap::from_iter(shown.filter_map(place))
    };
    for (seed, plot) in (0..6).flat_map(|seed| [(seed, Plot::Rest), (seed, Plot::Roam)]) {
        let usual = choice(seed, plot);
        let before = places(&usual);
        assert!(before.len() >= 5, "{plot:?}: {before:?}");
        let change = |change: &dyn Fn(&mut Choice)| {
            let mut choice = usual.clone();
            change(&mut choice);
            choice
        };
        let wish = |often, much| {
            change(&|choice| {
                let wish = Wish {
                    often,
                    much,
                    ..Wish::default()
                };
                choice.wishes.insert(1, wish);
            })
        };
        for other in [
            change(&|choice| choice.lively.often = 2.5),
            change(&|choice| choice.lively.much = 0.5),
            change(&|choice| choice.lively.speed = 0.5),
            wish(3.0, 1.0),
            wish(0.0, 1.0),
            wish(1.0, 0.3),
        ] {
            let after = places(&other);
            assert!(after.keys().eq(before.keys()));
            for (bird, (at, size)) in after {
                let far = (at - before[&bird].0).length() / size;
                let (lively, wishes) = (other.lively, &other.wishes);
                assert!(
                    far < 0.5,
                    "{plot:?} {seed} {bird} {lively:?} {wishes:?}: {far}"
                );
            }
        }
    }
}

#[test]
fn birds_do_what_their_photos_show() {
    let (birds, skins) = birds(&MIXED);
    let scene = Scene::new(&birds, &skins, &choice(1, Plot::Roam));
    assert!(scene.left_out.is_empty());
    assert_eq!(scene.actors.len(), MIXED.len());
    for actor in &scene.actors {
        let is_right = match MIXED[actor.bird] {
            Flying => actor.role == Role::Fly,
            InWater => matches!(actor.role, Role::Swim | Role::Wade),
            _ => actor.role == Role::Walk,
        };
        assert!(is_right, "{:?}", actor.role);
    }
    let (birds, skins) = self::birds(&[InVegetation; 3]);
    let scene = Scene::new(&birds, &skins, &choice(1, Plot::Roam));
    assert!(!scene.perches.is_empty());
    assert!(scene.actors.iter().all(|actor| actor.role == Role::Perch));
}

#[test]
fn every_stage_takes_all_birds_that_have_a_place_there() {
    let (birds, skins) = birds(&[Flying, OnGround, InWater]);
    for scenery in Stage::sceneries() {
        let stage = Some(Stage::of(scenery));
        let choice = Choice {
            stage,
            ..choice(1, Plot::Roam)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        // A bird from the ground can also stand on a bridge, but not on a fence if its species isn't known.
        let is_broad = |perch: &Perch| perch.kind.is_broad();
        let has_place = [
            true,
            scene.stage.ground.is_some() || scene.stage.perches.iter().any(is_broad),
            scene.stage.water.is_some(),
        ];
        for (bird, has_place) in has_place.into_iter().enumerate() {
            let is_there = scene.actors.iter().any(|actor| actor.bird == bird);
            assert_eq!(is_there, has_place, "{scenery:?}, {bird}");
            let why = scene.left_out.iter().find(|(left, _)| *left == bird);
            assert_eq!(why.is_some(), !has_place);
        }
    }
}

#[test]
fn a_bird_only_leaves_if_another_photo_shows_it_in_the_air() {
    let (mut birds, skins) = birds(&[OnGround, OnGround, Flying, OnGround]);
    let mut name = |bird: usize, name: &str| {
        birds[bird].about.names = Some(Names {
            english: None,
            scientific: name.into(),
            family: None,
            traits: None,
        });
        Scene::new(&birds, &skins, &choice(2, Plot::Rest))
    };
    name(0, "Grus grus");
    name(1, "Pica pica");
    let scene = name(2, "Ciconia ciconia");
    assert!(scene
        .actors
        .iter()
        .all(|actor| actor.script.trips.is_empty()));

    let scene = name(2, "Pica pica");
    // The bird in the air is another picture of one that is there already.
    assert_eq!(scene.actors.len(), 3);
    let gone = scene
        .actors
        .iter()
        .position(|actor| !actor.script.trips.is_empty());
    let gone = gone.expect("a bird leaves");
    assert_eq!(scene.actors[gone].bird, 1);
    let track = track(&scene, &skins, gone);
    let is_in_the_air = |shown: &Option<Shown>| shown.is_some_and(|shown| shown.bird == 2);
    assert!(track.iter().any(is_in_the_air) && track.iter().any(Option::is_none));
    let tags = Tags::new(&scene, &skins, |_| Point::new(90.0, 20.0));
    for (k, shown) in track.iter().enumerate() {
        let verb = match shown {
            Some(shown) if shown.bird == 2 => "→ flies away",
            _ => "→ stands",
        };
        let tags = tags.at(k as f32 * FRAME);
        let mut tags = tags.iter().filter(|tag| tag.actor == gone);
        // Its text changes up to a moment earlier or later than its picture.
        let is_right = tags.all(|tag| tag.lines[1].ends_with(verb));
        let near = [k.saturating_sub(4), (k + 4).min(track.len() - 1)];
        let changes = is_in_the_air(&track[near[0]]) != is_in_the_air(&track[near[1]]);
        assert!(is_right || changes, "{k}");
    }
    // It comes back to its place.
    let [first, last] = [0, track.len() - 1].map(|k| track[k].unwrap());
    assert_eq!((first.bird, last.bird), (1, 1));
    assert!((first.base - last.base).length() < 0.01 * first.size);
}

#[test]
fn a_bird_that_flies_away_leaves_the_picture_and_never_jumps() {
    for pose in [OnGround, InWater] {
        for count in [3, 11] {
            let mut poses = vec![pose; count];
            poses.push(Flying);
            let (mut birds, skins) = birds(&poses);
            for bird in &mut birds {
                bird.about.names = Some(magpie());
            }
            for size in [[840, 560], [640, 800], [450, 800], [800, 267]] {
                for seed in 0..6 {
                    let choice = Choice {
                        size,
                        ..choice(seed, Plot::Rest)
                    };
                    let scene = Scene::new(&birds, &skins, &choice);
                    let case = format!("{count} {pose:?} {size:?} {seed}");
                    let mut gone = scene
                        .actors
                        .iter()
                        .filter(|actor| !actor.script.trips.is_empty());
                    let actor = gone.next().expect(&case);
                    let trip = &actor.script.trips[0];
                    let [width, height] = size.map(|side| side as f32);
                    let at = |time: f32| {
                        let shown = actor.at(time, &scene.camera(), &skins[actor.bird]);
                        shown.filter(|shown| !shown.is_outside(scene.canvas()))
                    };
                    let is_in =
                        |at: Point| (0.0..width).contains(&at.x) && (0.0..height).contains(&at.y);
                    let count = (SECONDS / FRAME) as usize;
                    let times = (0..=count).map(|k| k as f32 * FRAME);
                    let track = Vec::from_iter(times.map(at));
                    for pair in track.windows(2) {
                        if let [Some(shown), None] | [None, Some(shown)] = pair {
                            assert!(!is_in(shown.at), "{case}: disappears at {:?}", shown.at);
                        }
                    }
                    assert!(at(trip.farthest()).is_none(), "{case}");
                    for time in trip.takes() {
                        let [a, b] = [-0.001, 0.001].map(|by| at(time + by).unwrap());
                        let far = (a.at - b.at).length() / a.size;
                        assert!(far < 0.01, "{case}: jumps by {far} at {time}");
                    }
                }
            }
        }
    }
}

/// For how many seconds the head of each bird is behind another one.
fn hidden_heads(scene: &Scene, birds: &[Bird], skins: &[Skin]) -> Vec<f32> {
    const STEP: f32 = 0.2;
    let mut seconds = vec![0.0; scene.actors.len()];
    for k in 0..(scene.seconds / STEP) as usize {
        let shown = scene.at(k as f32 * STEP, skins);
        for (number, back) in shown.iter().enumerate() {
            let Some(head) = skins[back.bird].rig.head else {
                continue;
            };
            let head = back.to_canvas(head.middle);
            let covers = |front: &Shown| {
                let (off, right, down) = (head - front.at, front.right, front.down);
                let whole = right.x * down.y - right.y * down.x;
                let x = (off.x * down.y - off.y * down.x) / whole;
                let y = (right.x * off.y - right.y * off.x) / whole;
                birds[front.bird].outline.distance(Point::new(x, y)) < 0.0
            };
            if shown[number + 1..].iter().any(covers) {
                seconds[back.actor] += STEP;
            }
        }
    }
    seconds
}

#[test]
fn nobody_swims_behind_another_bird_for_long() {
    let (mut birds, _) = birds(&[InWater, InWater, OnGround, OnGround, InWater]);
    birds[..2].iter_mut().for_each(swims);
    let skins = Vec::from_iter(birds.iter().map(skin));
    for scenery in [Scenery::Sea, Scenery::Waves] {
        for seed in 0..12 {
            let choice = Choice {
                stage: Some(Stage::of(scenery)),
                ..choice(seed, Plot::Roam)
            };
            let scene = Scene::new(&birds, &skins, &choice);
            let roles = scene.actors.iter().map(|actor| actor.role);
            assert_eq!(roles.clone().filter(|role| *role == Role::Swim).count(), 2);
            for (role, hidden) in roles.zip(hidden_heads(&scene, &birds, &skins)) {
                let is_right = role != Role::Swim || hidden < 2.0;
                assert!(is_right, "{scenery:?} {seed}: {hidden} s");
            }
        }
    }
}

#[test]
fn a_bird_flies_away_above_the_others() {
    let mut poses = vec![InVegetation; 8];
    poses.push(Flying);
    let (mut birds, skins) = birds(&poses);
    for bird in &mut birds {
        bird.about.names = Some(magpie());
    }
    for seed in 0..12 {
        let scene = Scene::new(&birds, &skins, &choice(seed, Plot::Rest));
        let leaves = scene
            .actors
            .iter()
            .position(|actor| !actor.script.trips.is_empty());
        let shown = scene.at(0.0, &skins);
        let y = |shown: &&Shown| shown.base.y;
        let [highest, own] = [
            shown
                .iter()
                .map(|shown| shown.base.y)
                .fold(f32::MAX, f32::min),
            shown
                .iter()
                .find(|shown| Some(shown.actor) == leaves)
                .as_ref()
                .map_or(0.0, y),
        ];
        assert!(
            own < highest + 40.0,
            "{seed}: at {own}, and another one at {highest}"
        );
        let hidden = hidden_heads(&scene, &birds, &skins)
            .into_iter()
            .sum::<f32>();
        assert!(hidden < 0.5, "{seed}: {hidden} s");
    }
}

#[test]
fn heads_of_circling_birds_stay_in_the_picture() {
    for count in [1, 2, 3, 5, 9] {
        let (birds, skins) = birds(&vec![Flying; count]);
        for size in [[640, 800], [450, 800], [800, 800], [840, 560], [800, 267]] {
            for seed in 0..12 {
                let choice = Choice {
                    size,
                    ..choice(seed, Plot::Roam)
                };
                let scene = Scene::new(&birds, &skins, &choice);
                let [width, height] = size.map(|side| side as f32);
                let circles = |actor: &Actor| matches!(actor.script.route, Route::Circle(_));
                for actor in scene.actors.iter().filter(|actor| circles(actor)) {
                    let skin = &skins[actor.bird];
                    let head = skin.rig.head.unwrap();
                    for k in 0..120 {
                        let shown = actor.at(k as f32 * 0.1, &scene.camera(), skin).unwrap();
                        let at = shown.to_canvas(head.middle);
                        // Three quarters of it are in the picture at least.
                        let far = 0.5 * head.radius * shown.size;
                        let is_in = (far..width - far).contains(&at.x)
                            && (far..height - far).contains(&at.y);
                        assert!(
                            is_in,
                            "{count} birds, {size:?}, {seed}: a head is at {at:?}"
                        );
                    }
                }
            }
        }
    }
}

/// How far the point in the middle is from the smooth curve that fits best to all of them, a polynomial of the third degree.
fn off_path(path: &[Point]) -> f32 {
    let reach = (path.len() / 2) as f32;
    let at = |k: usize| (k as f32 - reach) / reach;
    // The odd terms are zero in the middle.
    let sum = |power: i32| (0..path.len()).map(|k| at(k).powi(power)).sum::<f32>();
    let (all, squares, fourth) = (sum(0), sum(2), sum(4));
    let weight = |k: usize| (fourth - squares * at(k) * at(k)) / (all * fourth - squares * squares);
    let points = path.iter().enumerate();
    let smooth = points.fold(Point::default(), |sum, (k, p)| sum + *p * weight(k));
    (path[path.len() / 2] - smooth).length()
}

#[test]
fn a_bird_is_never_quite_still_unless_somebody_wants_that() {
    let (birds, skins) = birds(&[OnGround, OnGround, InVegetation, InWater]);
    for seed in 0..4 {
        let usual = choice(seed, Plot::Rest);
        let still = Choice {
            lively: Lively {
                much: 0.0,
                ..usual.lively
            },
            ..usual.clone()
        };
        let [usual, still] = [usual, still].map(|choice| Scene::new(&birds, &skins, &choice));
        for (number, actor) in usual.actors.iter().enumerate() {
            let skin = &skins[actor.bird];
            let track = Vec::from_iter(track(&usual, &skins, number).into_iter().flatten());
            let bent = Vec::from_iter(track.iter().map(|shown| skin.bent(&shown.pose)));
            let feet = Vec::from_iter((skin.rig.legs.iter()).map(|leg| {
                let away = |k: &usize| (skin.rest[*k] - leg.foot).length();
                let all = 0..skin.rest.len();
                all.min_by(|a, b| away(a).total_cmp(&away(b))).unwrap()
            }));
            // How far a part of it goes within a second. If a bird is 200 pixels long, this is more than half a pixel.
            for some in bent.windows((1.0 / FRAME) as usize) {
                let far = |k: usize| {
                    let ways = some.iter().map(|now| (now[k] - some[0][k]).length());
                    ways.fold(0.0, f32::max)
                };
                let most = (0..skin.rest.len()).map(far).fold(0.0, f32::max);
                assert!(most > 0.003, "{:?}: {most}", actor.role);
            }
            for (shown, bent) in track.iter().zip(&bent) {
                let pose = &shown.pose;
                // Not while it hops or takes a step.
                if pose.hop == 0.0 && pose.swing == [0.0; 2] && pose.lift == [0.0; 2] {
                    for &foot in &feet {
                        let off = (bent[foot] - skin.rest[foot]).length();
                        assert!(off < 0.01, "a foot slides by {off}");
                    }
                }
            }
        }
        for (number, actor) in still.actors.iter().enumerate() {
            for shown in track(&still, &skins, number).into_iter().flatten() {
                let pose = Pose {
                    swing: [0.0; 2],
                    lift: [0.0; 2],
                    ..shown.pose
                };
                assert_eq!(pose, Pose::default(), "{:?}", actor.role);
            }
        }
    }
}

#[test]
fn heads_are_still_in_flight_and_on_the_water() {
    /// Half a second before and after the moment.
    const REACH: usize = 12;
    for (skins, scene) in scenes() {
        for (number, actor) in scene.actors.iter().enumerate() {
            let skin = &skins[actor.bird];
            let (Role::Fly | Role::Swim, Some(head)) = (actor.role, skin.rig.head) else {
                continue;
            };
            let away = |k: &usize| (skin.rest[*k] - head.middle).length();
            let nearest = (0..skin.rest.len()).min_by(|a, b| away(a).total_cmp(&away(b)));
            let nearest = nearest.unwrap();
            let long = 2.0 * actor.body.half.x.max(actor.body.half.y);
            for part in track(&scene, &skins, number).windows(2 * REACH + 1) {
                let Some(shown) = part.iter().copied().collect::<Option<Vec<_>>>() else {
                    continue;
                };
                // A bird that turns around changes its picture on purpose.
                let width = |shown: &Shown| shown.right.length() / shown.size;
                let is_whole = |shown: &Shown| width(shown) > 0.98;
                if !shown.iter().all(is_whole) {
                    continue;
                }
                // It also looks somewhere on purpose, and closes its eyes.
                let path = shown.iter().map(|shown| {
                    let mut pose = shown.pose;
                    (pose.nod, pose.turn) = (0.0, 0.0);
                    (pose.reach, pose.blink) = (0.0, 0.0);
                    shown.to_canvas(skin.bent(&pose)[nearest])
                });
                let off = off_path(&Vec::from_iter(path)) / (long * shown[REACH].size);
                assert!(off < 0.005, "{:?}: {off} of its length", actor.role);
            }
        }
    }
}

#[test]
fn a_role_changes_together_with_its_reason() {
    let (mut birds, skins) = birds(&[OnGround]);
    let mut role = |pose: Option<Seen>, sure: Option<f32>| {
        (birds[0].about.pose, birds[0].about.pose_sure) = (pose, sure);
        let (role, reasons) = Role::of(&birds[0], &skins[0].rig);
        (role, reasons[0].known.clone(), reasons[0].sure)
    };
    let known = [
        (OnGround, Role::Walk, "On the ground"),
        (Flying, Role::Fly, "Flying"),
        (InVegetation, Role::Perch, "In a tree or bush"),
    ];
    for (pose, expected, why) in known {
        assert_eq!(
            role(Some(pose), Some(0.9)),
            (expected, why.into(), Some(0.9))
        );
    }
    let (in_water, why, _) = role(Some(InWater), None);
    assert!(matches!(in_water, Role::Swim | Role::Wade));
    assert_eq!(why, "In the water");
    // The detector doesn't know it, and nothing else may be claimed.
    let (_, why, sure) = role(None, None);
    assert!(why == "Visible legs" && sure.is_none(), "{why}");
}

#[test]
fn everything_has_a_reason() {
    let (mut birds, skins) = birds(&MIXED);
    let reasons = |birds: &[Bird], plot| {
        let scene = Scene::new(birds, &skins, &choice(1, plot));
        for actor in &scene.actors {
            let (_, role) = Role::of(&birds[actor.bird], &skins[actor.bird].rig);
            assert_eq!(actor.reasons[0].known, role[0].known);
            for why in &actor.reasons {
                let text = why.text.as_ref();
                assert!(text.is_none_or(|text| text.starts_with(&why.so) && text.ends_with('.')));
            }
            // People read the first ones.
            let read = sentences(&actor.reasons);
            assert!(
                (1..=3).contains(&read.len()) && actor.reasons[0].sentence().unwrap() == read[0]
            );
            let from = |source: Source| actor.reasons.iter().any(|why| why.from == source);
            // Its size, its place, and what is random about it.
            assert!([Source::Species, Source::Chance].into_iter().all(from));
            assert!(!actor.verb.is_empty() && actor.tag().contains(&role[0].known));
            // The font has an arrow.
            assert!(missing(&actor.tag()).is_empty());
        }
        for (bird, why) in &scene.left_out {
            let text = why.text.as_ref();
            let says_why = text.is_some_and(|text| text.starts_with("Not in the scene, because "));
            // The GUI writes it below a small picture.
            assert!(says_why && why.known.len() < 27, "{bird}: {why:?}");
        }
        assert!(!scene.reasons.is_empty());
        assert_eq!(scene.actors.len() + scene.left_out.len(), birds.len());
        let first = scene.actors.iter().find(|actor| actor.bird == 0);
        first.map(|actor| format!("{:?}", actor.reasons))
    };
    let before = reasons(&birds, Plot::Roam).unwrap();
    reasons(&birds, Plot::Rest);
    birds[0].about.names = Some(Names {
        english: None,
        scientific: "Grus grus".into(),
        family: Some("Gruidae".into()),
        traits: Some(CRANE),
    });
    let after = reasons(&birds, Plot::Roam).unwrap();
    assert!(before.contains("Unknown species") && !after.contains("Unknown species"));
    assert!(after.contains("Grus grus: soars"));
}

#[test]
fn tags_follow_their_birds_calmly_and_keep_off_heads() {
    for (skins, scene) in scenes() {
        let size = |lines: &[String]| {
            let longest = lines.iter().map(String::len).max().unwrap_or(0);
            Point::new(7.0 * longest as f32, 22.0 * lines.len() as f32)
        };
        let tags = Tags::new(&scene, &skins, size);
        let whole = Rect::around([Point::default(), Point::new(840.0, 560.0)]);
        let note = scene.note(size).map(|(_, area)| area);
        let at = |k: usize| tags.at(k as f32 * FRAME);
        let count = (scene.seconds / FRAME).round() as usize;
        let (mut covered, mut seen) = (0, 0);
        for k in 0..count {
            let [before, now, after] = [k, k + 1, k + 2].map(at);
            let shown = scene.at((k + 1) as f32 * FRAME, &skins);
            for tag in now.iter().filter(|tag| tag.opacity > 0.3) {
                assert!(tag.area.corners().into_iter().all(|p| whole.contains(p)));
                assert!(note.is_none_or(|note| !note.contains(tag.area.center())));
                let same = |tags: &[Tag]| {
                    let mut tags = tags.iter();
                    tags.find(|other| other.actor == tag.actor)
                        .map(|tag| tag.area.center())
                };
                if let (Some(before), Some(after)) = (same(&before), same(&after)) {
                    let jolt = before + after - tag.area.center() * 2.0;
                    assert!(jolt.length() < 2.5, "{jolt:?} at {k}");
                }
                assert!(shown.iter().any(|shown| shown.actor == tag.actor));
            }
            // Of all birds, not only of its own one.
            for bird in &shown {
                let Some(head) = skins[bird.bird].rig.head else {
                    continue;
                };
                let head = bird.to_canvas(head.middle);
                let clear = now.iter().filter(|tag| tag.opacity > 0.5);
                seen += 1;
                covered += usize::from(clear.into_iter().any(|tag| tag.area.contains(head)));
            }
        }
        assert!(covered * 50 <= seen, "{covered} of {seen}");
    }
}

#[test]
fn a_few_birds_have_their_names_on_their_tags() {
    for (count, lines) in [(3, 2), (9, 1)] {
        let (mut birds, skins) = birds(&vec![InWater; count]);
        for bird in &mut birds {
            bird.about.names = Some(Names {
                english: Some("Tufted Duck".into()),
                ..Names::default()
            });
        }
        let scene = Scene::new(&birds, &skins, &choice(1, Plot::Roam));
        let tags = Tags::new(&scene, &skins, |_| Point::new(90.0, 20.0)).at(0.0);
        assert!(!tags.is_empty() && tags.iter().all(|tag| tag.lines.len() == lines));
        assert_eq!(tags[0].lines[0] == "Tufted Duck", lines == 2);
    }
}

#[test]
fn routes_show_where_birds_go() {
    let (birds, skins) = birds(&MIXED);
    let scene = Scene::new(&birds, &skins, &choice(1, Plot::Roam));
    let routes = scene.routes(&skins);
    assert_eq!(routes.len(), scene.actors.len());
    for (actor, route) in scene.actors.iter().zip(&routes) {
        if actor.role == Role::Fly {
            assert!(route.len() > 10);
        }
    }
    assert!(scene.words().iter().any(|word| word.text == "Water"));
    // A bird on a wire doesn't go anywhere.
    let (birds, skins) = self::birds(&[InVegetation; 3]);
    let scene = Scene::new(&birds, &skins, &choice(1, Plot::Rest));
    assert!(scene.routes(&skins).iter().all(Vec::is_empty));
}

#[test]
fn many_birds_are_too_many() {
    let (mut birds, skins) = birds(&[OnGround; 30]);
    for (k, bird) in birds.iter_mut().enumerate() {
        // Most of them are of one species.
        let name = if k < 20 {
            "Common Crane".into()
        } else {
            format!("Bird {k}")
        };
        bird.about.names = Some(Names {
            english: Some(name),
            ..Names::default()
        });
    }
    let choice = Choice {
        most: 8,
        ..choice(1, Plot::Roam)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    assert_eq!((scene.actors.len(), scene.left_out.len()), (8, 22));
    let cranes = scene.actors.iter().filter(|actor| actor.bird < 20);
    assert!((1..4).contains(&cranes.count()));
    // Another number gives others.
    let other = Scene::new(&birds, &skins, &Choice { seed: 2, ..choice });
    let of = |scene: &Scene| Vec::from_iter(scene.left_out.iter().map(|(bird, _)| *bird));
    assert!(of(&scene) != of(&other));
}

#[test]
fn others_take_the_places_of_birds_that_dont_fit_into_a_chosen_picture() {
    let poses = Vec::from_iter((0..20).map(|k| if k % 2 == 0 { OnGround } else { InWater }));
    let (birds, skins) = birds(&poses);
    // No ground at all, and a strip that is too narrow.
    for (ground, known) in [
        (None, "No ground in this scene"),
        (Some([0.97, 1.0]), "Too little ground in this scene"),
    ] {
        let stage = Stage {
            water: Some([0.5, 0.97]),
            ground,
            ..Stage::of(Scenery::Sea)
        };
        let choice = Choice {
            stage: Some(stage),
            most: 8,
            ..choice(1, Plot::Roam)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        assert!(scene.actors.iter().all(|actor| actor.role != Role::Walk));
        assert_eq!((scene.actors.len(), scene.left_out.len()), (8, 12));
        let why = (scene.left_out.iter()).filter(|(_, why)| why.known == known);
        assert_eq!(why.count(), 10);
    }
}

/// Wires are in front of the sky if it has room for birds, and otherwise above the water and the ground.
#[test]
fn every_photo_has_room_for_wires() {
    let (birds, skins) = birds(&[vec![InVegetation; 8], vec![OnGround; 4]].concat());
    let high = |sky: f32, ground: Option<[f32; 2]>, seed: u64| {
        let stage = Stage::by_hand(Some(sky), None, ground, 1.5, Vec::new());
        let choice = Choice {
            stage: Some(stage),
            ..choice(seed, Plot::Roam)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        let sits = |actor: &&Actor| actor.role == Role::Perch;
        assert_eq!(scene.actors.iter().filter(sits).count(), 8);
        let on_canvas = |y: f32| (y - scene.part.top) / scene.part.size().y * 560.0;
        let ends = [
            on_canvas(sky),
            ground.map_or(560.0, |[far, _]| on_canvas(far)),
        ];
        for wire in &scene.perches {
            let ends = [wire.line.first(), wire.line.last()];
            assert_eq!(ends.map(|end| end.unwrap().x), [0.0, 840.0]);
        }
        let points = scene.perches.iter().flat_map(|wire| &wire.line);
        (points.map(|at| at.y).fold(0.0, f32::max), ends)
    };
    for seed in 0..4 {
        for ground in [Some([0.7, 1.0]), None] {
            let (low, [sky, _]) = high(0.5, ground, seed);
            assert!(low < sky, "{low} is below the sky, which ends at {sky}");
            for little in [0.0, 0.05] {
                let (low, [_, ground]) = high(little, ground, seed);
                assert!(low < ground, "{low} is in front of the ground at {ground}");
            }
        }
    }
}

#[test]
fn heads_are_in_the_picture_if_the_ground_begins_at_its_top() {
    let upper = Some([0.0, 0.5]);
    for (pose, water, ground) in [(OnGround, None, upper), (InWater, upper, None)] {
        let (birds, skins) = birds(&[pose; 4]);
        let stage = Stage {
            scenery: None,
            water,
            ground,
            horizon: None,
            ..Stage::of(Scenery::Dunes)
        };
        for (seed, plot) in (0..8).flat_map(|seed| [(seed, Plot::Roam), (seed, Plot::Rest)]) {
            let choice = Choice {
                stage: Some(stage.clone()),
                ..choice(seed, plot)
            };
            let scene = Scene::new(&birds, &skins, &choice);
            let areas = areas(&scene, &birds, &skins, 0.0);
            assert_eq!(areas.len(), 4);
            let top = areas.iter().map(|area| area.top).fold(f32::MAX, f32::min);
            assert!(top >= 0.0, "{pose:?}, {seed}: {top}");
        }
    }
}

#[test]
fn a_series_has_one_photo_in_a_scene() {
    let poses = [
        OnGround, Flying, OnGround, InWater, OnGround, OnGround, OnGround,
    ];
    let (birds, skins) = birds(&poses);
    // Four photos are of one series, and the first one has two birds.
    let photos = [(0, 0), (1, 0), (0, 0), (2, 0), (3, 0), (4, 1), (5, 2)];
    let shots = photos.map(|(photo, series)| Shot { photo, series });
    let scene = |stage: Option<Stage>, plot: Plot| {
        let choice = Choice {
            stage,
            shots: shots.to_vec(),
            ..choice(1, plot)
        };
        Scene::new(&birds, &skins, &choice)
    };
    let of = |scene: &Scene| {
        let of = scene.actors.iter().map(|actor| shots[actor.bird]);
        let photos = of.filter(|shot| shot.series == 0).map(|shot| shot.photo);
        let mut photos = Vec::from_iter(photos);
        photos.dedup();
        photos
    };
    for plot in [Plot::Roam, Plot::Rest] {
        let any = scene(None, plot);
        assert_eq!(of(&any).len(), 1);
        assert!(any.actors.len() + any.left_out.len() >= birds.len() - 1);
        let sea = Stage {
            ground: None,
            ..Stage::of(Scenery::Sea)
        };
        let sea = scene(Some(sea), plot);
        // The photos that have no place there don't keep the others away.
        let shown = of(&sea);
        assert!(shown == [1] || shown == [2], "{shown:?}");
    }
}

#[test]
fn a_bird_is_not_in_front_of_its_own_photo() {
    let (birds, skins) = birds(&[Flying; 3]);
    let choice = Choice {
        there: vec![1],
        ..choice(1, Plot::Roam)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    assert!(scene.actors.len() == 2 && scene.actors.iter().all(|actor| actor.bird != 1));
    let (bird, why) = &scene.left_out[0];
    assert_eq!((*bird, &*why.known), (1, "In the background already"));
}

#[test]
fn birds_that_somebody_has_chosen_come_first() {
    let (mut birds, skins) = birds(&[OnGround, OnGround, OnGround, InWater, OnGround, OnGround]);
    // The first one is cut off, and the third one is the less clear photo of a series.
    birds[0].is_cut[0] = true;
    let shots = [0, 1, 1, 2, 3, 4].into_iter().enumerate();
    let choice = |wanted: &[usize], seed: u64| Choice {
        stage: Some(Stage::of(Scenery::Woods)),
        most: 3,
        wanted: wanted.to_vec(),
        shots: shots
            .clone()
            .map(|(photo, series)| Shot { photo, series })
            .collect(),
        ..choice(seed, Plot::Rest)
    };
    for seed in 0..8 {
        let scene = Scene::new(&birds, &skins, &choice(&[0, 2, 3], seed));
        let shown = Vec::from_iter(scene.actors.iter().map(|actor| actor.bird));
        // There is no water.
        assert!(
            shown.contains(&0) && shown.contains(&2) && !shown.contains(&3),
            "{shown:?}"
        );
        let cut = scene.actors.iter().find(|actor| actor.bird == 0).unwrap();
        let why = &sentences(&cut.reasons)[1];
        assert!(why.rest.ends_with("because you chose it."), "{why:?}");
    }
    let is_there = |bird: usize| {
        let scene = Scene::new(&birds, &skins, &choice(&[], 0));
        scene.actors.iter().any(|actor| actor.bird == bird)
    };
    assert!(!is_there(0) && !is_there(2));
}

#[test]
fn birds_with_a_missing_part_are_left_out_if_there_are_others() {
    let (mut birds, skins) = birds(&[OnGround; 4]);
    birds[0].is_cut[0] = true;
    birds[1].head = None;
    birds[2].about.others = 3;
    let choice = choice(1, Plot::Roam);
    let scene = Scene::new(&birds, &skins, &choice);
    let why = Vec::from_iter(scene.left_out.iter().map(|(_, why)| why.known.as_str()));
    assert_eq!(why, ["Cut off", "Hidden head", "Overlaps another bird"]);
    let scene = Scene::new(&birds[..1], &skins[..1], &choice);
    let flaw = scene.actors[0].flaw.as_deref();
    assert_eq!(flaw, Some("Cut off"));
    let why = sentences(&scene.actors[0].reasons);
    assert_eq!(why[1].bold, "Cut off");
}

#[test]
fn birds_without_the_end_of_a_tail_are_there_if_there_are_few_others() {
    let (mut birds, skins) = birds(&[OnGround; 5]);
    birds[0].has_lost_part = true;
    birds[1].is_cut[0] = true;
    let choice = choice(1, Plot::Roam);
    let shown = |number: usize| {
        let scene = Scene::new(&birds[..number], &skins[..number], &choice);
        let mut shown =
            Vec::from_iter((scene.actors.iter()).map(|its| (its.bird, its.flaw.clone())));
        shown.sort();
        shown
    };
    let lost = (0, Some("Partly hidden".to_string()));
    // Nobody else, one bird that lacks more, two others, and three.
    assert_eq!(shown(1), std::slice::from_ref(&lost));
    assert_eq!(shown(2), std::slice::from_ref(&lost));
    assert_eq!(shown(4), [lost, (2, None), (3, None)]);
    assert_eq!(shown(5), [(2, None), (3, None), (4, None)]);
}

#[test]
fn birds_with_open_wings_do_not_sit_if_there_are_others() {
    let (mut birds, skins) = birds(&[InVegetation, InVegetation, OnGround]);
    for bird in [0, 2] {
        let joints = birds[bird].about.joints.get_or_insert_default();
        joints.wings[0][0].seen = -0.5;
    }
    let scene = Scene::new(&birds, &skins, &choice(1, Plot::Roam));
    let why = Vec::from_iter((scene.left_out.iter()).map(|(bird, why)| (*bird, &*why.known)));
    assert_eq!(why, [(0, "Open wings")]);
}

#[test]
fn a_scene_becomes_a_gif() {
    let (birds, skins) = birds(&[Flying, InWater, OnGround]);
    let choice = Choice {
        size: [300, 200],
        seconds: 1.0,
        ..choice(1, Plot::Roam)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    let (scene, skins) = (Arc::new(scene), Arc::from(skins));
    let picture = || {
        let file = scene.stage.scenery.unwrap().file();
        image::load_from_memory(file).unwrap().into_rgb8()
    };
    let reel = || {
        Reel::new(
            Arc::clone(&scene),
            &birds,
            Arc::clone(&skins),
            picture(),
            &[],
            None,
            20.0,
        )
    };
    let (plain, mut reel) = (reel(), reel().explained());
    assert!(plain.frame(0) != reel.frame(0));
    let mut shares = Vec::new();
    let gif = loop {
        match reel.step().unwrap() {
            crate::scene::Made::Share(share) => shares.push(share),
            crate::scene::Made::All(gif) => break gif,
        }
    };
    assert!(shares.is_sorted() && shares.last() == Some(&1.0));
    let mut file = gif::DecodeOptions::new().read_info(&gif[..]).unwrap();
    let mut time = 0;
    while let Some(frame) = file.read_next_frame().unwrap() {
        time += frame.delay;
    }
    assert_eq!((file.width(), file.height(), time), (300, 200, 100));
}

#[test]
fn the_birds_of_a_stage_come_from_its_photo() {
    let (mut birds, _) = birds(&[InWater; 2]);
    // In widths of a photo that is twice as wide as high.
    let part = |left: f32, top: f32| Rect {
        left,
        top,
        right: left + 0.1,
        bottom: top + 0.1,
    };
    birds[0].about.part = Some(part(0.2, 0.3));
    birds[1].about.part = Some(part(0.6, 0.3));
    let stage = Stage {
        ratio: 2.0,
        // The second one is roughly where somebody drew a box, and nothing is where the other one is.
        birds: vec![[0.0, 0.0, 0.05, 0.05], [0.61, 0.58, 0.72, 0.8]],
        ..Stage::of(Scenery::Dusk)
    };
    let (stage, cutouts) = stage.with_own(&birds);
    let is_there = Vec::from_iter(cutouts.iter().map(Option::is_some));
    assert_eq!(is_there, [false, true, true]);
    assert_eq!((stage.birds.len(), stage.traits.len()), (3, 3));
    assert!((stage.birds[1][1] - 0.6).abs() < 1e-4 && (stage.birds[2][0] - 0.2).abs() < 1e-4);
}

#[test]
fn a_species_has_its_own_size_and_gait() {
    let (mut birds, skins) = birds(&[OnGround; 3]);
    let traits = [Some(CRANE), Some(SPARROW), None];
    for (bird, traits) in birds.iter_mut().zip(traits) {
        bird.about.names = Some(Names {
            english: None,
            scientific: "Some bird".into(),
            family: None,
            traits,
        });
    }
    // Most birds only stand, so these two have to move more often.
    let wish = Wish {
        often: 5.0,
        ..Wish::default()
    };
    let choice = Choice {
        wishes: [(0, wish), (1, wish)].into(),
        ..choice(1, Plot::Roam)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    let of = |bird: usize| {
        scene
            .actors
            .iter()
            .find(|actor| actor.bird == bird)
            .unwrap()
    };
    assert_eq!([0, 1].map(|bird| of(bird).verb), ["Walks", "Hops"]);
    let [crane, sparrow, unknown] = [0, 1, 2].map(|bird| of(bird).body.size);
    assert!(crane > 1.7 * sparrow, "{crane} and {sparrow}");
    assert!((sparrow..=crane).contains(&unknown));
}

#[test]
fn a_pair_does_the_same_as_in_its_photo_and_is_larger_than_one_bird() {
    const DUCK: Traits = Traits {
        mass: 1000.0,
        life: Life::Swimmer,
        ..CRANE
    };
    let poses = [InWater, InWater, InWater, OnGround, OnGround];
    let (mut birds, skins) = birds(&poses);
    for (k, bird) in birds.iter_mut().enumerate() {
        bird.about.names = Some(Names {
            scientific: format!("Species {k}"),
            traits: Some(DUCK),
            ..magpie()
        });
    }
    for pair in [0, 3] {
        birds[pair].about.others = 1;
    }
    let choice = Choice {
        stage: Some(Stage::of(Scenery::Waves)),
        ..choice(1, Plot::Roam)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    assert!(scene.left_out.is_empty(), "{:?}", scene.left_out);
    let of = |bird: usize| {
        let mut all = scene.actors.iter();
        all.find(|actor| actor.bird == bird).unwrap()
    };
    assert_eq!((of(0).role, of(3).role), (Role::Swim, Role::Walk));
    assert!(of(0).ways.contains(&Way::Swim));
    assert_eq!((&of(3).ways[..], of(3).verb), (&[Way::Stay][..], "Stands"));
    for (pair, one) in [(0, 1), (3, 4)] {
        let ratio = of(pair).body.size / of(one).body.size;
        assert!((1.15..1.35).contains(&ratio), "{pair}: {ratio}");
        // That isn't because of its species.
        let text = format!("{:?}", of(pair).reasons);
        assert!(!text.contains("Larger than"), "{text}");
    }
}

#[test]
fn most_birds_can_be_seen_when_a_scene_begins() {
    for (skins, scene) in scenes() {
        let canvas = Rect::around([Point::default(), Point::new(840.0, 560.0)]);
        let seen = |time: f32| {
            let shown = scene.at(time, &skins).into_iter();
            shown.filter(|shown| canvas.contains(shown.base)).count()
        };
        let most = (0..48).map(|k| seen(k as f32 * SECONDS / 48.0)).max();
        assert!(seen(0.0) + 1 >= most.unwrap(), "{} of {most:?}", seen(0.0));
    }
}

#[test]
fn frames_survive_as_bytes_and_have_others_between_them() {
    for (skins, scene) in scenes() {
        let tags = Tags::new(&scene, &skins, |_| Point::new(90.0, 20.0));
        let frame = |time: f32| scene.frame(time, &skins, None, Some(&tags));
        let (first, next) = (frame(3.0), frame(3.0 + FRAME));
        let is_same = |a: &[Layer], b: &[Layer]| {
            let parts =
                |layer: &Layer| (layer.look, layer.opacity.clone(), layer.triangles.clone());
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| parts(a) == parts(b) && a.points == b.points)
        };
        assert!(is_same(&first, &read(&write(&first)).unwrap()));
        assert!(is_same(&first, &between(&first, &next, 0.0)));
        // Nothing is farther from both frames than they are from each other.
        for (a, half) in first.iter().zip(between(&first, &next, 0.5)) {
            let same = next
                .iter()
                .filter(|b| (b.look, b.points.len()) == (a.look, a.points.len()));
            let is_between = |b: &Layer| {
                let points = a.points.iter().zip(&b.points).zip(&half.points);
                points
                    .clone()
                    .all(|((a, b), half)| ((*a + *b) / 2.0 - *half).length() < 0.01)
            };
            assert!(half.points == a.points || same.clone().any(is_between));
        }
        // Each bird that can be seen has its bones, and no text is missing.
        let texts = tags.texts();
        let is_there = |layer: &Layer| match layer.look {
            Look::Tag(text) => !texts[text].is_empty() && layer.points.len() == 2,
            Look::Bones(bird) => layer.points.len() == 2 * skins[bird].rig.bones().len(),
            _ => true,
        };
        assert!(first.iter().all(is_there));
    }
    assert!(read(&[1, 0, 0, 0, 7]).is_none());
}

#[test]
fn somebody_can_choose_what_a_bird_does_and_on_which_side() {
    let sets = [&MIXED[..], &[Flying; 7], &[InVegetation; 8], &[OnGround]];
    for (seed, set) in (0..).zip(sets) {
        let (mut birds, skins) = birds(set);
        // One of the birds in the air can hover.
        birds[0].about.names = Some(Names {
            traits: Some(Traits {
                flight: Flight::Hovers,
                ..SPARROW
            }),
            ..magpie()
        });
        for plot in [Plot::Roam, Plot::Rest] {
            let usual = Scene::new(&birds, &skins, &choice(seed, plot));
            for actor in &usual.actors {
                assert!(actor.ways.contains(&actor.way), "{:?}", actor.ways);
                for &way in &actor.ways {
                    for side in [Side::Left, Side::Right] {
                        let wish = Wish {
                            way: Some(way),
                            side: Some(side),
                            ..Wish::default()
                        };
                        let choice = Choice {
                            wishes: [(actor.bird, wish)].into(),
                            ..choice(seed, plot)
                        };
                        let scene = Scene::new(&birds, &skins, &choice);
                        let mut actors = scene.actors.iter();
                        let now = actors.position(|one| one.bird == actor.bird).unwrap();
                        assert_eq!(scene.actors[now].way, way);
                        let chosen = |so: &Reason| so.from == Source::Person;
                        let reasons = scene.actors[now].reasons.iter().filter(|why| chosen(why));
                        let all = usize::from(way.has_side()) + usize::from(actor.ways.len() > 1);
                        assert_eq!(reasons.count(), all);
                        if way.has_side() {
                            let shown = scene.at(0.0, &skins).into_iter();
                            let mut shown = shown.filter(|shown| shown.actor == now);
                            let is_left = shown.next().unwrap().at.x < 420.0;
                            assert_eq!(is_left, side == Side::Left, "{way:?} in {plot:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_way_that_contradicts_the_photo_changes_nothing() {
    let (birds, skins) = birds(&MIXED);
    for plot in [Plot::Roam, Plot::Rest] {
        let usual = Scene::new(&birds, &skins, &choice(3, plot));
        for actor in &usual.actors {
            let wish = Wish {
                way: Some(match actor.role {
                    Role::Fly => Way::Swim,
                    _ => Way::Circle,
                }),
                ..Wish::default()
            };
            let choice = Choice {
                wishes: [(actor.bird, wish)].into(),
                ..choice(3, plot)
            };
            let scene = Scene::new(&birds, &skins, &choice);
            let verbs = |scene: &Scene| Vec::from_iter(scene.actors.iter().map(|one| one.verb));
            assert_eq!(verbs(&scene), verbs(&usual));
        }
    }
}

/// Birds that sit in front of a picture with something to sit on, with the plot where they rest.
fn on(scenery: Scenery, poses: &[Seen], seed: u64) -> (Vec<Bird>, Vec<Skin>, Scene) {
    let (birds, skins) = birds(poses);
    let choice = Choice {
        stage: Some(Stage::of(scenery)),
        size: [1200, 800],
        ..choice(seed, Plot::Rest)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    (birds, skins, scene)
}

#[test]
fn birds_sit_on_what_is_in_the_picture() {
    for scenery in [Scenery::River] {
        for (count, seed) in [1, 3, 6, 12]
            .into_iter()
            .flat_map(|n| (0..6).map(move |k| (n, k)))
        {
            let (birds, skins, scene) = on(scenery, &vec![InVegetation; count], seed);
            let [perch] = &scene.perches[..] else {
                panic!("{scenery:?}: {:?}", scene.perches)
            };
            assert!(!perch.is_drawn && scene.actors.len() == count);
            for shown in scene.at(0.0, &skins) {
                // The feet are a little below the line, never above it.
                let at = shown.base;
                let line = perch
                    .line
                    .windows(2)
                    .find(|ends| (ends[0].x..=ends[1].x).contains(&at.x));
                let [from, to] = line.expect("it is above the perch")[..] else {
                    unreachable!()
                };
                let y = from.y + (to.y - from.y) * (at.x - from.x) / (to.x - from.x);
                let below = (at.y - y) / shown.size;
                assert!((0.0..0.2).contains(&below), "{scenery:?}: {below}");
            }
            for k in 0..12 {
                let areas = areas(&scene, &birds, &skins, k as f32 * SECONDS / 12.0);
                for (n, a) in areas.iter().enumerate() {
                    assert!(a.top >= 0.0 && a.bottom <= 800.0, "{a:?}");
                    let a = a.grown(-4.0);
                    let covers = |b: &Rect| a.left < b.right && b.left < a.right;
                    assert!(!areas[n + 1..].iter().any(covers), "{count} birds: {a:?}");
                }
            }
        }
    }
}

/// Birds and plants in front of the sky. The lake has ground as well, and birds that don't sit are there.
fn among(
    plants: &[Decoration],
    poses: &[Seen],
    plot: Plot,
    seed: u64,
) -> (Vec<Skin>, Scene, Vec<Planted>) {
    let (birds, skins) = birds(poses);
    let canvas = Point::new(840.0, 560.0);
    let choice = Choice {
        plants: bough::stand(plants, canvas, seed),
        ..choice(seed, plot)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    (skins, scene, choice.plants)
}

#[test]
fn birds_sit_on_plants_and_in_front_of_them() {
    let all = Decoration::ALL
        .iter()
        .filter(|plant| plant.origin().bough.is_some());
    let all = Vec::from_iter(all.copied());
    let poses = [InVegetation, OnGround, InVegetation, InWater];
    for (k, plant) in all.iter().enumerate() {
        let (skins, scene, planted) = among(&[*plant], &poses, Plot::Rest, k as u64);
        let [only] = &scene.plants[..] else {
            panic!("{}", plant.name())
        };
        assert_eq!(only.planted, planted[0]);
        let sits = |actor: &&Actor| actor.role == Role::Perch;
        let sitting = Vec::from_iter(scene.actors.iter().filter(sits));
        assert!(sitting.len() >= 2, "{}", plant.name());
        for actor in sitting {
            let perch = &scene.perches[actor.perch.expect("there is a plant")];
            let name = perch.name.as_deref().unwrap();
            let begin = format!("{}/", plant.name());
            assert!(name.starts_with(&begin) && !perch.is_drawn, "{name}");
            let shown = actor.at(0.0, &scene.camera(), &skins[actor.bird]).unwrap();
            let near = (0..=100).map(|k| perch.at(perch.length() * k as f32 / 100.0));
            let off = near.map(|at| (at - shown.base).length());
            let off = off.fold(f32::MAX, f32::min) / shown.size;
            // The joints of the feet can be a little beside the point on which the bird sits.
            assert!(off < 0.3, "{name}: {off}");
        }
        let looks = scene.layers(0.0, &skins, None).into_iter();
        let looks = Vec::from_iter(looks.map(|layer| layer.look));
        let before = looks.iter().position(|look| *look == Look::Plant(0));
        let (behind, front) = looks.split_at(before.expect("the plant is drawn"));
        for actor in &scene.actors {
            let (is_there, side) = match actor.role {
                Role::Perch => ("in front", front),
                _ => ("behind", behind),
            };
            let bird = Look::Bird(actor.bird);
            assert!(side.contains(&bird), "{} isn't {is_there}", actor.bird);
        }
    }
    // No plant is there without a bird.
    let (_, scene, _) = among(&[Decoration::Log], &[Flying, InWater], Plot::Rest, 1);
    assert!(scene.plants.is_empty() && !scene.actors.is_empty());
    let two = [Decoration::Log, Decoration::Larch];
    let (_, scene, planted) = among(&two, &[InVegetation], Plot::Rest, 1);
    let plants = Vec::from_iter(scene.plants.iter().map(|plant| plant.planted));
    assert_eq!(plants, planted[..1]);
    let of_others = |perch: &Perch| !perch.name.as_deref().unwrap_or("log/").starts_with("log/");
    assert!(!scene.perches.iter().any(of_others));
    // Birds in the air don't stay behind a plant.
    let poses = [InVegetation, Flying, Flying];
    let (_, scene, _) = among(&[Decoration::Larch], &poses, Plot::Roam, 1);
    let ways = Vec::from_iter(scene.actors.iter().map(|actor| actor.way));
    assert_eq!(ways, [Way::Sit, Way::Pass, Way::Pass]);
}

#[test]
fn plants_are_not_crowded() {
    let sitting = |scene: &Scene| {
        let sits = |actor: &&Actor| actor.role == Role::Perch;
        scene.actors.iter().filter(sits).count()
    };
    for seed in 0..6 {
        let (_, scene, planted) = among(
            &[Decoration::Ardisia],
            &[InVegetation; 12],
            Plot::Rest,
            seed,
        );
        let room = bough::room(&planted);
        assert_eq!(sitting(&scene), room);
        assert_eq!(scene.left_out.len(), 12 - room);
        // Birds that belong on the ground are there as well before the scene is empty.
        let (birds, skins) = birds(&[OnGround; 3]);
        let choice = Choice {
            stage: None,
            plants: planted,
            ..choice(seed, Plot::Rest)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        assert!(!scene.actors.is_empty(), "{seed}");
    }
}

#[test]
fn birds_sit_in_uneven_groups() {
    let (mut close, mut alone, mut lopsided) = (0, 0, 0);
    for seed in 0..20 {
        let (birds, skins, scene) = on(Scenery::River, &[InVegetation; 6], seed);
        let mut areas = areas(&scene, &birds, &skins, 0.0);
        areas.sort_by(|a, b| a.left.total_cmp(&b.left));
        let wide = areas.iter().map(|area| area.size().x).sum::<f32>() / 6.0;
        let gaps = Vec::from_iter(areas.windows(2).map(|two| two[1].left - two[0].right));
        close += usize::from(gaps.iter().any(|gap| *gap < 0.5 * wide));
        alone += usize::from(gaps.iter().any(|gap| *gap > 1.3 * wide));
        let ends = [areas[0].left, 1200.0 - areas[5].right];
        lopsided += usize::from((ends[0] - ends[1]).abs() > 150.0);
    }
    assert!(close >= 10 && alone >= 6, "{close} close, {alone} alone");
    assert!((4..=16).contains(&lopsided), "{lopsided}");
}

#[test]
fn birds_from_the_ground_are_also_above_it() {
    // There is no ground in front of the bridge.
    let (_, _, scene) = on(Scenery::River, &[OnGround, InVegetation], 1);
    assert!(scene.left_out.is_empty());
    assert!(scene.actors.iter().all(|actor| actor.role == Role::Perch));
    let why = Vec::from_iter(scene.actors[0].reasons.iter().filter_map(Reason::sentence));
    let why = why
        .iter()
        .map(|sentence| format!("{}{}", sentence.bold, sentence.rest));
    let why = why.collect::<Vec<_>>().join(" ");
    assert!(
        why.contains("because the background has no ground"),
        "{why}"
    );
}

/// Birds of one species for each group of poses.
fn groups_of(groups: &[(Traits, &[Seen])]) -> (Vec<Bird>, Vec<Skin>) {
    let poses = groups.iter().flat_map(|(_, poses)| poses.iter().copied());
    let (mut birds, skins) = birds(&Vec::from_iter(poses));
    let species = groups
        .iter()
        .flat_map(|(traits, poses)| poses.iter().map(move |_| *traits));
    for (k, (bird, traits)) in birds.iter_mut().zip(species).enumerate() {
        bird.about.names = Some(Names {
            scientific: format!("Species {k}"),
            traits: Some(traits),
            ..magpie()
        });
    }
    (birds, skins)
}

/// A scene in front of a photo of a place, with birds of one species for each group of poses.
fn in_place(scenery: Scenery, groups: &[(Traits, &[Seen])], light: f32) -> (Vec<Skin>, Scene) {
    let (birds, skins) = groups_of(groups);
    let choice = Choice {
        stage: Some(Stage::of(scenery)),
        size: [1200, 800],
        light,
        ..choice(3, Plot::Rest)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    (skins, scene)
}

#[test]
fn birds_in_a_place_have_their_true_size() {
    const CROW: Traits = Traits {
        mass: 500.0,
        life: Life::Ground,
        ..CRANE
    };
    let groups: [(Traits, &[Seen]); 2] = [(CRANE, &[OnGround; 3]), (CROW, &[OnGround; 3])];
    // Nobody stands on the ground of the others.
    use Scenery::{Benches, Common, Desert, Farm, Glade, Ice, Marsh, Park};
    for scenery in [Park, Farm, Common, Marsh, Glade, Benches, Ice, Desert] {
        let (skins, scene) = in_place(scenery, &groups, 1.0);
        let horizon = scene.stage.horizon.unwrap();
        let horizon = (horizon - scene.part.top) / scene.part.size().y * 800.0;
        // The size divided by the distance below the horizon is the same wherever a bird stands.
        let times = |shown: &Shown| shown.size / (shown.base.y - horizon);
        let shown = scene.at(0.0, &skins);
        let (cranes, crows): (Vec<_>, Vec<_>) = shown.iter().partition(|one| one.bird < 3);
        // There isn't always room for all of them.
        assert_eq!(shown.len() + scene.left_out.len(), 6, "{scenery:?}");
        for (_, why) in &scene.left_out {
            assert_eq!(why.known, "No room on the ground", "{scenery:?}");
        }
        assert!(!cranes.is_empty() && !crows.is_empty(), "{scenery:?}");
        let mean = |all: &[&Shown]| {
            let all = Vec::from_iter(all.iter().map(|one| times(one)));
            all.iter().sum::<f32>() / all.len() as f32
        };
        for (all, mean) in [(&cranes, mean(&cranes)), (&crows, mean(&crows))] {
            for one in all {
                let off = (times(one) / mean - 1.0).abs();
                assert!(off < 0.05, "{scenery:?}: {off}");
            }
        }
        // Ten times the mass is 2.15 times the length.
        let ratio = mean(&cranes) / mean(&crows);
        assert!((ratio / 2.154 - 1.0).abs() < 0.05, "{scenery:?}: {ratio}");
    }
}

#[test]
fn changing_sizes_in_a_scene_keeps_the_birds_and_their_routes() {
    let (birds, skins) = groups_of(&[(CRANE, &[OnGround; 2]), (SPARROW, &[OnGround; 2])]);
    let mut choice = Choice {
        sizes: Sizes::Equal,
        ..choice(3, Plot::Rest)
    };
    let first = Scene::new(&birds, &skins, &choice);
    let sizes = |scene: &Scene| {
        BTreeMap::from_iter(scene.actors.iter().map(|one| (one.bird, one.body.size)))
    };
    let mut scene = first.clone();
    for mode in Sizes::ALL {
        choice.sizes = mode;
        scene = scene.fill(&birds, &skins, &choice);
        assert_eq!(
            sizes(&scene),
            sizes(&Scene::new(&birds, &skins, &choice)),
            "{mode:?}"
        );
    }
    choice.sizes = Sizes::Equal;
    let back = scene.fill(&birds, &skins, &choice);
    let picture = |scene: &Scene| format!("{:?}", scene.at(0.0, &skins));
    assert_eq!(picture(&first), picture(&back));
}

#[test]
fn changing_sizes_leaves_individually_sized_birds_alone() {
    let (birds, skins) = groups_of(&[(CRANE, &[OnGround; 2]), (SPARROW, &[OnGround; 2])]);
    let mut choice = choice(3, Plot::Rest);
    choice.places.entry(0).or_default().scale = Some(0.8);
    choice.places.entry(2).or_default().height = Some(0.1);
    let first = Scene::new(&birds, &skins, &choice);
    choice.sizes = Sizes::True;
    let after = first.fill(&birds, &skins, &choice);
    for bird in choice.places.keys() {
        let size = first.largest(*bird).unwrap();
        assert_eq!(after.largest(*bird), Some(size));
    }
}

#[test]
fn species_are_equally_large_or_differ_as_in_nature() {
    let (birds, skins) = groups_of(&[(CRANE, &[OnGround; 2]), (SPARROW, &[OnGround; 2])]);
    let nature = CRANE.size(false) / SPARROW.size(false);
    let mut has = [false; 2];
    let sceneries = Stage::sceneries().filter(|one| Stage::of(*one).ground.is_some());
    for scenery in sceneries {
        let shown = Sizes::ALL.map(|sizes| {
            let choice = Choice {
                stage: Some(Stage::of(scenery)),
                size: [1200, 800],
                sizes,
                ..choice(3, Plot::Rest)
            };
            let scene = Scene::new(&birds, &skins, &choice);
            // In meters, if the scale is known, and otherwise in pixels.
            let size = |one: &Shown| match (scene.stage.eye, scene.zones.horizon) {
                (Some(eye), Some(horizon)) => one.size * eye / (one.base.y - horizon),
                _ => one.size,
            };
            let largest = |is_crane: bool| {
                let all = scene.at(0.0, &skins).into_iter();
                let these = all.filter(|one| (one.bird < 2) == is_crane);
                these.map(|one| size(&one)).fold(0.0, f32::max)
            };
            [largest(true), largest(false)]
        });
        if shown.iter().flatten().any(|size| *size == 0.0) {
            continue; // No room
        }
        let [equal, natural, real] = shown.map(|[crane, sparrow]| crane / sparrow);
        let is_known = Stage::of(scenery).eye.is_some();
        has[usize::from(is_known)] = true;
        if is_known {
            assert!((equal - 1.0).abs() < 0.05, "{scenery:?}: {equal}");
            let meters = CRANE.size(false) / 100.0;
            let off = (shown[2][0] / meters - 1.0).abs();
            assert!(off < 0.05, "{scenery:?}: {off}");
            assert!((real / nature - 1.0).abs() < 0.05, "{scenery:?}: {real}");
        } else {
            // Birds in front are larger.
            let is_right = equal < 1.5 && equal < natural && 1.3 * natural < real;
            assert!(is_right, "{scenery:?}: {equal}, {natural}, {real}");
        }
    }
    assert_eq!(has, [true; 2]);
}

#[test]
fn birds_far_away_never_make_those_in_front_larger() {
    const IN_FRONT: usize = 2;
    // The lamps of the quay are far behind the birds on the ground.
    let (birds, skins) = groups_of(&[
        (CRANE, &[OnGround; IN_FRONT]),
        (SPARROW, &[InVegetation; 3]),
    ]);
    let all = Choice {
        stage: Some(Stage::of(Scenery::Quay)),
        size: [1200, 800],
        keys: (0..birds.len() as u32).collect(),
        ..choice(3, Plot::Rest)
    };
    let only = |some: std::ops::Range<usize>| {
        let choice = Choice {
            keys: all.keys[some.clone()].to_vec(),
            ..all.clone()
        };
        Scene::new(&birds[some.clone()], &skins[some], &choice)
    };
    // How many birds there are, and the size of the largest one on the ground, divided by the length of a meter there.
    let largest = |scene: &Scene| {
        let shown = scene.at(0.0, &skins);
        let (on_ground, on_lamps): (Vec<&Shown>, Vec<_>) =
            shown.iter().partition(|one| one.bird < IN_FRONT);
        let horizon = scene.zones.horizon.unwrap();
        let sizes = on_ground
            .iter()
            .map(|one| one.size / (one.base.y - horizon));
        ([on_ground.len(), on_lamps.len()], sizes.fold(0.0, f32::max))
    };
    let ([count, _], alone) = largest(&only(0..IN_FRONT));
    assert_eq!(count, IN_FRONT);
    let together = Scene::new(&birds, &skins, &all);
    // Here, those on the lamps were there first.
    let later = only(IN_FRONT..birds.len()).fill(&birds, &skins, &all);
    for scene in [together, later] {
        let ([on_ground, on_lamps], size) = largest(&scene);
        assert!(on_ground == IN_FRONT && on_lamps > 0);
        assert!(size < 1.01 * alone, "{size}, {alone}");
    }
}

#[test]
fn small_birds_on_a_bench_never_make_giants_of_those_on_the_ground() {
    let has_both = |scenery: &Scenery| {
        let stage = Stage::of(*scenery);
        stage.eye.is_some() && stage.ground.is_some() && !stage.perches.is_empty()
    };
    // The size of a crane on the ground, divided by the length of a meter there, and how many birds sit.
    let crane = |scenery: Scenery, sparrows: &[Seen]| {
        let groups: [(Traits, &[Seen]); 2] = [(CRANE, &[OnGround]), (SPARROW, sparrows)];
        let (skins, scene) = in_place(scenery, &groups, 1.0);
        let sit = scene
            .actors
            .iter()
            .filter(|actor| actor.role == Role::Perch);
        let shown = scene.at(0.0, &skins);
        let crane = shown.iter().find(|one| one.bird == 0).unwrap();
        let below = crane.base.y - scene.zones.horizon.unwrap();
        (crane.size / below, sit.count())
    };
    let mut beside = 0;
    for scenery in Stage::sceneries().filter(has_both) {
        let (alone, _) = crane(scenery, &[]);
        let (size, sit) = crane(scenery, &[InVegetation; 4]);
        assert!(size < 2.0 * alone, "{scenery:?}: {size}, {alone}");
        beside += sit;
    }
    assert!(beside > 0);
}

#[test]
fn if_all_birds_on_the_ground_are_small_one_of_them_is_near() {
    let is_measured = |stage: &Stage| stage.eye.is_some() && stage.ground.is_some();
    let stages = Vec::from_iter(Stage::sceneries().map(Stage::of).filter(is_measured));
    let mut dice = Dice::new(7);
    for seed in 0..60 {
        let count = 1 + dice.below(8);
        let (birds, skins) = groups_of(&[(SPARROW, &vec![OnGround; count])]);
        let all = Choice {
            stage: Some(stages[dice.below(stages.len())].clone()),
            size: [dice.between(300.0, 1600.0), dice.between(300.0, 1000.0)]
                .map(|side| side as u32),
            keys: (0..count as u32).collect(),
            ..choice(seed, [Plot::Natural, Plot::Rest][dice.below(2)])
        };
        // All at once, or some of them later.
        let first = 1 + dice.below(count);
        let some = Choice {
            keys: all.keys[..first].to_vec(),
            ..all.clone()
        };
        let scene = Scene::new(&birds[..first], &skins[..first], &some);
        let scene = scene.fill(&birds, &skins, &all);
        let [far, near] = scene.zones.ground.unwrap();
        let shown = scene.at(0.0, &skins);
        let nearest = shown.iter().map(|one| one.base.y).fold(0.0, f32::max);
        let part = (nearest - far) / (near - far);
        assert!(
            part > 2.0 / 3.0,
            "{:?}, {:?}, {count} birds: {part}",
            all.stage,
            all.size
        );
    }
}

#[test]
fn only_as_many_birds_are_there_as_have_room_at_their_true_size() {
    use Scenery::{Forest, Harbor, Railing, Tower, Window};
    const MAGPIE: Traits = Traits {
        mass: 220.0,
        life: Life::Ground,
        ..CRANE
    };
    const COUNT: usize = 12;
    for scenery in [Window, Railing, Tower, Harbor, Forest] {
        let (mut birds, skins) = birds(&[InVegetation; COUNT]);
        let names = Names {
            traits: Some(MAGPIE),
            ..magpie()
        };
        let names = Some(names);
        birds
            .iter_mut()
            .for_each(|bird| bird.about.names = names.clone());
        let usual = Choice {
            stage: Some(Stage::of(scenery)),
            size: [1200, 800],
            ..choice(3, Plot::Rest)
        };
        // How large the smallest one is, compared with a magpie there.
        let smallest = |scene: &Scene| {
            let shown = scene.at(0.0, &skins).into_iter();
            let times = shown.map(|one| {
                let perch = &scene.perches[scene.actors[one.actor].perch.unwrap()];
                let meter = perch.meter_at(perch.nearest(one.base)).unwrap();
                one.size / (meter * MAGPIE.size(false) / 100.0)
            });
            times.fold(f32::MAX, f32::min)
        };
        let scene = Scene::new(&birds, &skins, &usual);
        let count = scene.actors.len();
        assert!(
            (1..COUNT).contains(&count) || scenery == Tower,
            "{scenery:?}: {count}"
        );
        assert!(smallest(&scene) > 0.79, "{scenery:?}: {}", smallest(&scene));
        assert_eq!(count + scene.left_out.len(), COUNT, "{scenery:?}");

        // Somebody wants all of them.
        let all = [
            Choice {
                squeeze: true,
                ..usual.clone()
            },
            Choice {
                wanted: (0..COUNT).collect(),
                ..usual
            },
        ];
        for choice in all {
            let scene = Scene::new(&birds, &skins, &choice);
            // A post has only room for one.
            let most = if scenery == Harbor { 6 } else { COUNT };
            assert_eq!(scene.actors.len(), most, "{scenery:?}");
            assert_eq!(scene.left_out.len(), COUNT - most, "{scenery:?}");
        }
    }
}

#[test]
fn birds_on_a_wire_are_as_large_as_those_on_the_ground() {
    for count in [1, 4, 9] {
        let mut poses = vec![OnGround; count];
        poses.push(InVegetation);
        let (_, skins, scene) = on(Scenery::Sea, &poses, 3);
        let shown = scene.at(0.0, &skins);
        let (wire, ground): (Vec<&Shown>, Vec<_>) = shown.iter().partition(|one| one.bird == count);
        assert_eq!((wire.len(), ground.len()), (1, count));
        for one in ground {
            let ratio = wire[0].size / one.size;
            assert!((0.8..1.4).contains(&ratio), "{count}: {ratio}");
        }
    }
}

/// One half of the picture is as dark as the birds, and the other half is light.
#[test]
fn birds_are_where_one_can_see_them() {
    const DARK: u8 = 40;
    for (number, pose) in (0..).zip([InVegetation, OnGround, InWater]) {
        let (mut birds, skins) = birds(&[pose]);
        birds[0].color = [f32::from(DARK); 3];
        for (seed, is_left) in (0..8).map(|k| (10 * number + k / 2, k % 2 == 0)) {
            let value = |k: usize| match k % 2 {
                0 if (k / 2 % 20 < 10) == is_left => DARK,
                0 => 200,
                _ => 10,
            };
            let choice = Choice {
                stage: Some(Stage {
                    tones: Tones::from_values((0..800).map(value)),
                    ..Stage::by_hand(Some(0.5), Some([0.6, 0.9]), Some([0.6, 0.9]), 1.5, vec![])
                }),
                ..choice(seed, Plot::Rest)
            };
            let empty = Choice {
                coming: vec![0],
                ..choice.clone()
            };
            let comes_later = Scene::new(&birds, &skins, &empty).fill(&birds, &skins, &choice);
            for scene in [Scene::new(&birds, &skins, &choice), comes_later] {
                let (middle, area) = (420.0, areas(&scene, &birds, &skins, 0.0)[0]);
                let light = if is_left {
                    area.right - middle
                } else {
                    middle - area.left
                };
                assert!(
                    light > 0.0,
                    "{pose:?} is in front of the dark half: {area:?}"
                );
            }
        }
    }
}

/// A point of the background on the canvas.
fn on_canvas(scene: &Scene, [x, y]: [f32; 2]) -> Point {
    let whole = scene.part.size();
    Point::new(
        (x - scene.part.left) / whole.x * scene.size[0] as f32,
        (y - scene.part.top) / whole.y * scene.size[1] as f32,
    )
}

fn put(x: f32, y: f32) -> Where {
    Where {
        at: Some(At::Point([x, y])),
        ..Where::default()
    }
}

/// A wall or a sky, without any place for birds.
fn nowhere(sky: f32) -> Stage {
    Stage {
        water: None,
        ground: None,
        horizon: None,
        eye: None,
        cover: None,
        perches: Vec::new(),
        birds: Vec::new(),
        scenery: None,
        sky,
        ..Stage::of(Scenery::Farm)
    }
}

#[test]
fn a_bird_can_be_anywhere() {
    let does = [OnGround, InVegetation, InWater, Flying];
    let (birds, skins) = birds(&does);
    let photo = Stage::of(Scenery::Park);
    for (stage, is_wall) in [
        (nowhere(0.0), true),
        (nowhere(1.0), false),
        (Stage::of(Scenery::Farm), false),
        (photo, false),
    ] {
        for plot in [Plot::Roam, Plot::Rest] {
            let places = [[0.3, 0.2], [0.5, 0.15], [0.7, 0.25], [0.5, 0.3]];
            let chosen = Choice {
                stage: Some(stage.clone()),
                places: (0..).zip(places.map(|[x, y]| put(x, y))).collect(),
                ..choice(1, plot)
            };
            let scene = Scene::new(&birds, &skins, &chosen);
            assert!(scene.left_out.is_empty(), "{:?}", scene.left_out);
            assert_eq!(scene.actors.len(), 4);
            assert!(!scene.perches.iter().any(|perch| perch.is_drawn));
            let middle = on_canvas(&scene, places[3]);
            let flies = scene.actors.iter().find(|actor| actor.bird == 3).unwrap();
            assert!((scene.middle_of(flies).unwrap() - middle).length() < 0.1);
            for time in [0.0, 13.0] {
                for shown in scene.at(time, &skins) {
                    let actor = &scene.actors[shown.actor];
                    assert!(actor.reasons[0]
                        .text
                        .as_ref()
                        .unwrap()
                        .contains("put it there"));
                    if shown.bird == 3 {
                        continue;
                    }
                    let at = on_canvas(&scene, places[shown.bird]);
                    // Beside a fence, it sits on that.
                    let most = actor.perch.map_or(0.1, |_| 0.03 * scene.size[1] as f32);
                    assert!((shown.base - at).length() < most);
                    assert!(shown.ground.is_none() && shown.water.is_none());
                    // Never a speck.
                    assert!(shown.size > 25.0, "{plot:?} {is_wall}: {}", shown.size);
                }
            }
        }
    }
    // On the ground, it has a shadow, and only there.
    let farm = Stage::of(Scenery::Farm);
    let [far, _] = farm.ground.unwrap();
    for (y, on, is_there) in [
        (far + 0.05, None, true),
        (far - 0.1, None, false),
        (farm.horizon.unwrap() - 0.1, Some("ground"), false),
    ] {
        let place = Where {
            on: on.map(String::from),
            ..put(0.5, y)
        };
        assert_eq!(place.mistake(Some(&farm)), None);
        let chosen = Choice {
            stage: Some(farm.clone()),
            places: BTreeMap::from([(1, place)]),
            ..choice(1, Plot::Rest)
        };
        let scene = Scene::new(&birds, &skins, &chosen);
        let shown = scene.at(0.0, &skins);
        let shown = shown.iter().find(|shown| shown.bird == 1).unwrap();
        assert_eq!(shown.ground.is_some(), is_there, "{y}");
    }
}

/// Otherwise it would jump when somebody lets go of it.
#[test]
fn a_bird_in_the_air_goes_on_as_before_around_another_place() {
    let (birds, skins) = birds(&[Flying; 7]);
    let mut choice = choice(1, Plot::Roam);
    let before = Scene::new(&birds, &skins, &choice);
    let mut circling = before.actors.iter().filter(|one| one.way == Way::Circle);
    let own = circling.next().expect("some of them circle");
    let to = [0.45, 0.25];
    choice.places = BTreeMap::from([(own.bird, put(to[0], to[1]))]);
    let after = before.fill(&birds, &skins, &choice);
    let by = on_canvas(&after, to) - before.middle_of(own).unwrap();
    for time in [0.0, 7.0, 20.0] {
        let at = |scene: &Scene| {
            let shown = scene.at(time, &skins);
            shown.iter().find(|one| one.bird == own.bird).unwrap().base
        };
        assert!((at(&after) - at(&before) - by).length() < 0.1);
    }
}

/// Nobody hits a branch exactly with a finger.
#[test]
fn a_bird_put_beside_a_perch_sits_on_it() {
    let (birds, skins) = birds(&[InVegetation, OnGround]);
    let with_perches = Stage::sceneries().map(Stage::of);
    let mut with_perches = with_perches
        .filter(|stage| !stage.perches.is_empty())
        .peekable();
    assert!(with_perches.peek().is_some());
    for stage in with_perches {
        let perch = &stage.perches[0];
        let on_it = perch.at(0.5 * perch.length());
        for (bird, far, sits) in [(0, 0.005, true), (1, 0.005, true), (0, 0.2, false)] {
            let at = Point::new(on_it.x, on_it.y - far);
            let chosen = Choice {
                stage: Some(stage.clone()),
                places: BTreeMap::from([(bird, put(at.x, at.y))]),
                ..choice(1, Plot::Rest)
            };
            let scene = Scene::new(&birds, &skins, &chosen);
            let actor = scene.actors.iter().find(|actor| actor.bird == bird);
            let actor = actor.expect("somebody has put it there");
            let is_on_ground = stage.surface(at) == Some("ground");
            if bird == 0 || !is_on_ground {
                assert_eq!(actor.perch.is_some(), sits, "{:?}, {bird}", stage.scenery);
            }
            let shown = scene.at(0.0, &skins);
            let shown = shown.iter().find(|shown| shown.bird == bird).unwrap();
            let off = (shown.base - on_canvas(&scene, [at.x, at.y])).length();
            assert!(off < 0.03 * scene.size[1] as f32, "{off}");
        }
    }
}

/// A hand that carries a bird holds it at some point of its body, and this point stays under the finger when the bird gets there.
#[test]
fn a_bird_is_held_at_the_same_point_on_any_ground() {
    let does = [InVegetation, OnGround, InWater];
    let (birds, skins) = birds(&does);
    // This point, and how far the middle of the bird is from it on the canvas, in its own units.
    let held = |scene: &Scene, bird: usize| {
        let shown = scene.at(0.0, &skins);
        let shown = shown.into_iter().find(|shown| shown.bird == bird)?;
        let base = scene.actors[shown.actor].body.base;
        Some((base, (shown.at - shown.base).length() / shown.size))
    };
    let mut count = 0;
    for stage in Stage::sceneries().map(Stage::of) {
        let plain = Choice {
            stage: Some(stage.clone()),
            ..choice(1, Plot::Rest)
        };
        let before = Scene::new(&birds, &skins, &plain);
        for bird in 0..birds.len() {
            let Some((base, was)) = held(&before, bird) else {
                continue;
            };
            for [x, y] in [[0.3, 0.15], [0.5, 0.6], [0.7, 0.9]] {
                let place = Where {
                    held: Some(base),
                    ..put(x, y)
                };
                let chosen = Choice {
                    places: BTreeMap::from([(bird, place)]),
                    ..plain.clone()
                };
                let scene = Scene::new(&birds, &skins, &chosen);
                let (now, off) = held(&scene, bird).expect("somebody has put it there");
                let mut actors = scene.actors.iter();
                if actors.any(|one| one.bird == bird && one.perch.is_some()) {
                    continue;
                }
                assert_eq!(now, base, "{:?}, {bird}", stage.scenery);
                assert!((off - was).abs() < 0.02, "{was} {off}");
                count += 1;
            }
        }
    }
    assert!(count > 20, "{count}");
}

#[test]
fn the_height_of_a_bird_depends_on_nothing_else() {
    let does = [
        OnGround,
        InVegetation,
        InWater,
        Flying,
        OnGround,
        OnGround,
        OnGround,
    ];
    let (birds, skins) = birds(&does);
    let farm = Stage::of(Scenery::Farm);
    let heights = [0.1, 0.25];
    for (bird, place) in [
        (0, Where::default()),
        (0, put(0.5, 0.95)),
        (1, put(0.5, 0.2)),
        (3, put(0.5, 0.3)),
    ] {
        for stage in [&farm, &Stage::of(Scenery::Park), &Stage::of(Scenery::River)] {
            for count in [4, 7] {
                for height in heights {
                    let place = Where {
                        height: Some(height),
                        scale: Some(3.0),
                        ..place.clone()
                    };
                    let chosen = Choice {
                        stage: Some(stage.clone()),
                        places: BTreeMap::from([(bird, place)]),
                        wanted: vec![bird],
                        ..choice(2, Plot::Rest)
                    };
                    let scene = Scene::new(&birds[..count], &skins[..count], &chosen);
                    let Some(k) = scene.actors.iter().position(|one| one.bird == bird) else {
                        // There is no ground in front of the bridge.
                        assert!(bird == 0);
                        continue;
                    };
                    let shown = scene.at(0.0, &skins);
                    let shown = shown.iter().find(|shown| shown.actor == k).unwrap();
                    let now = scene.place(shown).height.unwrap();
                    assert!(
                        (now / height - 1.0).abs() < 1e-3,
                        "{bird}: {now}, not {height}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_scene_tells_where_its_birds_are() {
    let (birds, skins) = birds(&[OnGround, InVegetation, InWater, Flying]);
    for plot in [Plot::Roam, Plot::Rest] {
        let usual = Choice {
            stage: Some(Stage::of(Scenery::Farm)),
            ..choice(3, plot)
        };
        let scene = Scene::new(&birds, &skins, &usual);
        for shown in scene.at(5.0, &skins) {
            let actor = &scene.actors[shown.actor];
            if shown.bird != actor.bird {
                continue;
            }
            let choice = Choice {
                places: BTreeMap::from([(actor.bird, scene.place(&shown))]),
                wishes: BTreeMap::from([(
                    actor.bird,
                    Wish {
                        way: Some(actor.way),
                        ..Wish::default()
                    },
                )]),
                part: Some(scene.part),
                ..usual.clone()
            };
            let after = Scene::new(&birds, &skins, &choice);
            let all = after.at(5.0, &skins);
            let it = all.iter().find(|one| one.bird == shown.bird);
            let Some(it) = it.filter(|_| actor.role != Role::Fly) else {
                let same = after
                    .actors
                    .iter()
                    .find(|one| one.bird == shown.bird)
                    .unwrap();
                let off = after.middle_of(same).unwrap() - scene.middle_of(actor).unwrap();
                assert!(off.length() < 0.1);
                continue;
            };
            let off = (it.base - shown.base).length() / shown.size;
            assert!(off < 0.5, "{plot:?} {}: {off}", shown.bird);
            assert!((it.size / shown.size - 1.0).abs() < 1e-3);
            assert_eq!(it.right.x > 0.0, shown.right.x > 0.0);
        }
    }
}

#[test]
fn birds_are_where_somebody_wants_them() {
    let wanted = |on: &str, at: Option<At>, faces: Option<Side>| Where {
        on: Some(on.into()),
        at,
        faces,
        ..Where::default()
    };
    let places = BTreeMap::from([
        (0, wanted("ridge", Some(At::Along(0.5)), Some(Side::Left))),
        (
            1,
            wanted("ground", Some(At::Point([0.6, 0.8])), Some(Side::Right)),
        ),
        (2, wanted("ridge", None, Some(Side::Left))),
        (3, wanted("ground", Some(At::Point([0.3, 0.9])), None)),
    ]);
    let stage = Stage::of(Scenery::Farm);
    for place in places.values() {
        assert_eq!(place.mistake(Some(&stage)), None);
    }
    let (birds, skins) = birds(&[OnGround, InVegetation, OnGround, Flying, OnGround, OnGround]);
    for (seed, size) in (0..12).zip([[1200, 800], [560, 840]].into_iter().cycle()) {
        for plot in [Plot::Roam, Plot::Rest] {
            let choice = Choice {
                stage: Some(stage.clone()),
                places: places.clone(),
                size,
                ..choice(seed, plot)
            };
            let scene = Scene::new(&birds, &skins, &choice);
            let of = |bird: usize| scene.actors.iter().find(|actor| actor.bird == bird);
            // A bird that flies in the photo can't stand there, so it flies.
            let middle = scene.middle_of(of(3).unwrap()).unwrap();
            assert!((middle - on_canvas(&scene, [0.3, 0.9])).length() < 0.1);
            for time in [0.0, 11.0, 29.0] {
                let shown = scene.at(time, &skins);
                for bird in [0, 1] {
                    let shown = shown.iter().find(|shown| shown.bird == bird).unwrap();
                    let at = places[&bird].point(&stage).unwrap();
                    let at = on_canvas(&scene, [at.x, at.y]);
                    let off = (shown.base - at).length() / size[1] as f32;
                    assert!(off < 0.01, "bird {bird} of {seed}: {off}");
                }
            }
            let side = |bird: usize| match &of(bird).unwrap().script.route {
                Route::Sit(sit) => (sit.goes_right, sit.turns.len()),
                other => panic!("{other:?}"),
            };
            assert_eq!([0, 1, 2].map(side), [(false, 0), (true, 0), (false, 0)]);
            let on = of(2).unwrap().perch.unwrap();
            assert_eq!(scene.perches[on].called(), "ridge");
        }
    }
}

#[test]
fn birds_leave_and_come_when_somebody_wants_it() {
    let (birds, skins) = birds(&[OnGround, OnGround, InWater, Flying]);
    let journey = |away: &[[f32; 2]]| Journey {
        flying: Some(3),
        away: away.to_vec(),
    };
    let journeys = BTreeMap::from([
        (0, journey(&[[5.0, 12.0], [20.0, 28.0]])),
        // It comes in the next loop.
        (1, journey(&[[31.0, SECONDS + 4.0]])),
    ]);
    for (seed, size) in (0..8).zip([[1200, 800], [560, 840]].into_iter().cycle()) {
        for (plot, speed) in [(Plot::Roam, 1.0), (Plot::Rest, 1.0), (Plot::Rest, 1.5)] {
            let usual = choice(seed, plot);
            let choice = Choice {
                journeys: journeys.clone(),
                size,
                lively: Lively {
                    speed,
                    ..usual.lively
                },
                ..usual
            };
            let scene = Scene::new(&birds, &skins, &choice);
            let shown = |time: f32, bird: usize| {
                let mut all = scene.at(time.rem_euclid(SECONDS), &skins).into_iter();
                all.find(|shown| scene.actors[shown.actor].bird == bird)
            };
            for (&bird, journey) in &journeys {
                let case = format!("{bird} {seed} {plot:?} {speed}");
                let home = shown(journey.away[0][0] - 3.0, bird).expect(&case);
                for [leaves, lands] in &journey.away {
                    for time in [leaves - 0.1, lands + 0.1] {
                        assert_eq!(shown(time, bird).expect(&case).bird, bird, "{case}");
                    }
                    for time in [leaves + 0.1, lands - 0.1] {
                        assert_eq!(shown(time, bird).expect(&case).bird, 3, "{case}");
                    }
                    let middle = (leaves + lands) / 2.0;
                    assert!(shown(middle, bird).is_none(), "{case}");
                    // It lands where it was.
                    let now = shown(lands + 2.0, bird).expect(&case);
                    let off = (now.base - home.base).length() / home.size;
                    assert!(off < 0.3, "{case}: {off}");
                }
            }
            // Nobody else leaves, and the bird in the air is no other one.
            for one in &scene.actors {
                assert_eq!(
                    !one.script.trips.is_empty(),
                    journeys.contains_key(&one.bird)
                );
                assert_ne!(one.bird, 3);
            }
        }
    }
}

#[test]
fn birds_do_small_things_when_somebody_wants_it() {
    let (birds, skins) = birds(&[OnGround, OnGround, InWater, Flying]);
    let deed = |time: f32, does: Does, long: Option<f32>, to: Option<To>| Deed {
        time,
        does,
        long,
        to,
    };
    let does = vec![
        deed(4.0, Does::Look, Some(4.0), Some(To::Look(Toward::Down))),
        deed(9.0, Does::Tail, None, None),
        deed(20.0, Does::Look, None, Some(To::Look(Toward::Up))),
        // It ends when the next one begins.
        deed(30.0, Does::Preen, Some(20.0), None),
        deed(33.0, Does::Peck, None, None),
    ];
    for (seed, speed) in (0..8).zip([1.0, 1.5].into_iter().cycle()) {
        let usual = choice(seed, Plot::Rest);
        let usual = Choice {
            lively: Lively {
                speed,
                ..usual.lively
            },
            ..usual
        };
        let told = Choice {
            deeds: BTreeMap::from([(0, does.clone()), (3, does.clone())]),
            ..usual.clone()
        };
        let scenes = [&usual, &told].map(|choice| Scene::new(&birds, &skins, choice));
        let pose = |scene: &Scene, time: f32| {
            let mut all = scene.at(time, &skins).into_iter();
            let shown = all.find(|shown| scene.actors[shown.actor].bird == 0);
            shown.expect("it stays").pose
        };
        let told = &scenes[1];
        // It also nods by up to 2.5 degrees by chance, and sways in the wind by up to 3.
        let poses = [6.0, 9.2, 21.5, 32.0, 33.9].map(|time| pose(told, time));
        let found = [
            poses[0].nod,
            poses[1].tail,
            poses[2].nod,
            poses[3].nod,
            poses[4].lean,
        ];
        let [down, tail, up, preens, pecks] = found;
        let is_right = (9.0..14.5).contains(&down) && tail > 3.0 && up < -3.0;
        assert!(is_right && preens > 7.5 && pecks > 3.0, "{seed}: {found:?}");
        // In between, it goes on as it wants, and it knows what it can't do.
        for actor in &told.actors {
            let cannot = if actor.bird == 3 { does.len() } else { 0 };
            assert_eq!(actor.cannot.len(), cannot);
        }
        let places = scenes.each_ref().map(|scene| {
            let all = scene.at(0.0, &skins).into_iter();
            Vec::from_iter(all.map(|shown| (shown.bird, shown.at)))
        });
        assert_eq!(places[0], places[1]);
    }
}

#[test]
fn a_bird_hops_along_what_it_sits_on() {
    let (birds, skins) = birds(&[OnGround, OnGround, OnGround, Flying]);
    let stage = Stage::of(Scenery::Farm);
    let place = |at: f32| Where {
        on: Some("ridge".into()),
        at: Some(At::Along(at)),
        ..Where::default()
    };
    let hop = |time: f32, to: Option<f32>| Deed {
        time,
        does: Does::Hop,
        long: None,
        to: to.map(To::Hop),
    };
    let choice = Choice {
        places: (0..).zip([0.3, 0.5, 0.7].map(place)).collect(),
        deeds: BTreeMap::from([
            (
                0,
                vec![hop(6.0, Some(0.35)), hop(12.0, Some(0.25)), hop(20.0, None)],
            ),
            // Nobody has said how it comes back.
            (1, vec![hop(4.0, Some(0.55))]),
            (2, vec![hop(4.0, Some(0.75))]),
        ]),
        journeys: BTreeMap::from([(
            2,
            Journey {
                flying: Some(3),
                away: vec![[14.0, 24.0]],
            },
        )]),
        stage: Some(stage),
        ..choice(1, Plot::Rest)
    };
    let scene = Scene::new(&birds, &skins, &choice);
    let base = |bird: usize, time: f32| {
        let shown = scene.at(time, &skins).into_iter();
        let mut its = shown.filter(|shown| scene.actors[shown.actor].bird == bird);
        its.next().expect("it is there").base
    };
    let perch = scene.perches.iter().find(|perch| perch.called() == "ridge");
    let perch = perch.unwrap();
    for (bird, time, at) in [
        (0, 0.0, 0.3),
        (0, 11.0, 0.35),
        (0, 19.0, 0.25),
        (0, 30.0, 0.3),
        (1, 3.9, 0.5),
        (1, 10.0, 0.55),
        (1, 35.9, 0.5),
        (2, 12.0, 0.75),
        (2, 27.0, 0.7),
    ] {
        let wanted = place(at).point(&scene.stage).unwrap();
        let [x, y] = [
            (wanted.x - scene.part.left) / scene.part.size().x * scene.size[0] as f32,
            (wanted.y - scene.part.top) / scene.part.size().y * scene.size[1] as f32,
        ];
        let base = base(bird, time);
        let off = (base - Point::new(x, y)).length();
        assert!(off < 4.0, "{bird} at {time}: {base:?}, not {x} {y}");
        let line = perch.at(perch.nearest(base));
        assert!((base - line).length() < 2.0, "{bird} at {time}: {base:?}");
    }
    assert!(scene.actors.iter().all(|actor| actor.cannot.is_empty()));
}

#[test]
fn a_chosen_part_is_shown() {
    let (birds, skins) = birds(&[OnGround, Flying]);
    let part = Rect::around([Point::new(0.4, 0.1), Point::new(0.7, 0.8)]);
    for size in [[1200, 800], [560, 840], [300, 1200]] {
        let choice = Choice {
            stage: Some(Stage::of(Scenery::Park)),
            part: Some(part),
            size,
            ..choice(1, Plot::Rest)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        let (shown, ratio) = (scene.part.size(), size[0] as f32 / size[1] as f32);
        let off = shown.x * scene.stage.ratio / shown.y / ratio - 1.0;
        assert!(off.abs() < 1e-3, "{size:?} is stretched");
        let has = |x: f32, y: f32| scene.part.contains(Point::new(x, y));
        if size[0] > 300 {
            assert!(has(0.401, 0.101) && has(0.699, 0.799), "{:?}", scene.part);
        }
    }
}

#[test]
fn a_wrong_place_is_an_error_that_helps() {
    let farm = Stage::of(Scenery::Farm);
    let mistake = |on: Option<&str>, at: Option<At>, stage: Option<&Stage>| {
        let on = on.map(String::from);
        Where {
            on,
            at,
            ..Where::default()
        }
        .mistake(stage)
    };
    let [along, point] = [At::Along(0.4), At::Point([0.4, 0.8])].map(Some);
    for (on, at, stage, wanted) in [
        (Some("ridge"), along, Some(&farm), None),
        (Some("ground"), point, Some(&farm), None),
        (Some("ground"), None, None, None),
        (None, None, None, None),
        // Anywhere in the picture, also where there is nothing of the kind.
        (None, point, Some(&farm), None),
        (Some("water"), point, Some(&farm), None),
        (
            Some("ground"),
            Some(At::Point([0.4, 0.2])),
            Some(&farm),
            None,
        ),
        (None, along, Some(&farm), Some("needs \"on\"")),
        (None, point, None, Some("needs a \"background\"")),
        (
            None,
            Some(At::Point([0.4, 1.2])),
            Some(&farm),
            Some("from 0 to 1"),
        ),
        (Some("ridge"), None, None, Some("needs a \"background\"")),
        (
            Some("bough"),
            None,
            Some(&farm),
            Some("only \"ridge\", \"ground\""),
        ),
        (Some("water"), None, Some(&farm), Some("only \"ridge\"")),
        (
            Some("ridge"),
            point,
            Some(&farm),
            Some("a number from 0 to 1"),
        ),
        (Some("ground"), along, Some(&farm), Some("a point [x, y]")),
    ] {
        let why = mistake(on, at, stage);
        let is_right = match (wanted, &why) {
            (None, None) => true,
            (Some(wanted), Some(why)) => why.contains(wanted),
            _ => false,
        };
        assert!(is_right, "{on:?} {at:?}: {why:?} instead of {wanted:?}");
    }
}

#[test]
fn a_thin_twig_holds_only_small_birds() {
    let groups: [(Traits, &[Seen]); 2] = [(SPARROW, &[InVegetation; 2]), (CRANE, &[InVegetation])];
    for scenery in [Scenery::Common, Scenery::Glade] {
        let (_, scene) = in_place(scenery, &groups, 1.0);
        let role = |bird: usize| scene.actors.iter().find(|one| one.bird == bird).unwrap();
        assert!(role(0).role == Role::Perch && role(1).role == Role::Perch);
        assert_eq!(role(2).role, Role::Walk);
        let why = &role(2).reasons;
        assert!(
            why.iter().any(|one| one.known.contains("Too heavy")),
            "{why:?}"
        );
    }
}

#[test]
fn birds_fly_above_the_horizon_of_a_place() {
    let groups: [(Traits, &[Seen]); 2] = [(CRANE, &[Flying; 2]), (SPARROW, &[OnGround; 2])];
    // The camera of the forest was high above the valley, so birds can be lower than it.
    let places = Scenery::ALL.iter().filter(|scenery| scenery.is_ours());
    for &scenery in places.filter(|scenery| **scenery != Scenery::Forest) {
        let (skins, scene) = in_place(scenery, &groups, 1.0);
        let Some(horizon) = scene.stage.horizon else {
            continue; // A wall
        };
        let horizon = (horizon - scene.part.top) / scene.part.size().y * 800.0;
        for k in 0..36 {
            for shown in scene.at(k as f32, &skins) {
                let is_low = shown.at.y > horizon + 0.5 * shown.size;
                assert!(shown.bird > 1 || !is_low, "{scenery:?}: {:?}", shown.at);
            }
        }
    }
}

/// Scenes of many kinds with six birds, for which there are others that could be there.
fn with_others() -> Vec<(Vec<Bird>, Vec<Skin>, Choice)> {
    let sets = [
        &[MIXED, MIXED].concat()[..],
        &[InVegetation; 10],
        &[InWater; 10],
        &[OnGround; 10],
    ]
    .map(birds);
    let mut all = Vec::new();
    for seed in 0..6 {
        for (birds, skins) in &sets {
            for plot in [Plot::Roam, Plot::Rest] {
                let choice = Choice {
                    most: 6,
                    ..choice(seed, plot)
                };
                all.push((birds.clone(), skins.clone(), choice));
            }
        }
    }
    all
}

#[test]
fn a_scene_does_not_depend_on_the_order_of_the_list() {
    for (birds, skins, choice) in with_others() {
        // Numbers in no order, as they come from the names of files
        let keys =
            Vec::from_iter((0..birds.len() as u32).map(|k| (k + 1).wrapping_mul(0x9e37_79b9)));
        let last = birds.len() - 1;
        let turned = |k: usize| last - k;
        let backward = (
            Vec::from_iter(birds.iter().rev().cloned()),
            Vec::from_iter(skins.iter().rev().cloned()),
            Vec::from_iter(keys.iter().rev().copied()),
        );
        let scene = |birds: &[Bird], skins: &[Skin], keys: &[u32]| {
            let choice = Choice {
                keys: keys.to_vec(),
                ..choice.clone()
            };
            Scene::new(birds, skins, &choice)
        };
        let before = scene(&birds, &skins, &keys);
        let mut after = scene(&backward.0, &backward.1, &backward.2);
        for actor in &mut after.actors {
            actor.bird = turned(actor.bird);
            if let Some(flight) = &mut actor.body.flight {
                flight.bird = turned(flight.bird);
            }
        }
        assert_eq!(
            format!("{:?}", before.actors),
            format!("{:?}", after.actors)
        );
        assert_eq!(format!("{:?}", before.wind), format!("{:?}", after.wind));
    }
}

/// A bird of a list that changes, with all that somebody wants of it.
#[derive(Clone)]
struct Listed {
    key: u32,
    bird: Bird,
    skin: Skin,
    wish: Wish,
    place: Option<Where>,
    deeds: Vec<Deed>,
    is_wanted: bool,
}

const LISTS: usize = 12;
/// Scenes of many kinds with six birds, for which there are others that could be there.
fn lists() -> Vec<(Vec<Listed>, Choice)> {
    let sets = [
        birds(&[MIXED, MIXED].concat()),
        birds(&[InVegetation; 10]),
        birds(&[OnGround; 10]),
        birds(&[Flying; 10]),
        swimmers(10),
    ];
    let mut all = Vec::new();
    for (seed, (birds, skins)) in (0..).zip(sets.iter().cycle().take(LISTS)) {
        let list = birds.iter().zip(skins).enumerate();
        let list = list.map(|(k, (bird, skin))| Listed {
            key: k as u32,
            bird: bird.clone(),
            skin: skin.clone(),
            wish: Wish::default(),
            place: None,
            deeds: Vec::new(),
            is_wanted: false,
        });
        let list = Vec::from_iter(list);
        for plot in [Plot::Natural, Plot::Roam, Plot::Rest] {
            let mut choice = Choice {
                most: 6,
                ..choice(seed, plot)
            };
            if seed % 3 == 1 {
                let pictures = Vec::from_iter(Stage::sceneries());
                choice.stage = Some(Stage::of(pictures[all.len() % pictures.len()]));
            }
            if seed % 5 == 1 {
                let larch = [Decoration::Larch];
                choice.plants = bough::stand(&larch, Point::new(840.0, 560.0), seed);
            }
            all.push((list.clone(), choice));
        }
    }
    all
}

/// What a scene of this list needs.
fn asked(list: &[Listed], choice: &Choice) -> (Vec<Bird>, Vec<Skin>, Choice) {
    let all = || list.iter().enumerate();
    let choice = Choice {
        keys: list.iter().map(|one| one.key).collect(),
        wishes: all().map(|(k, one)| (k, one.wish)).collect(),
        places: (all().filter_map(|(k, one)| Some((k, one.place.clone()?)))).collect(),
        deeds: all().map(|(k, one)| (k, one.deeds.clone())).collect(),
        wanted: (all().filter(|(_, one)| one.is_wanted).map(|(k, _)| k)).collect(),
        ..choice.clone()
    };
    let birds = list.iter().map(|one| one.bird.clone()).collect();
    (
        birds,
        list.iter().map(|one| one.skin.clone()).collect(),
        choice,
    )
}

/// The scene of a list, as it goes on from another one.
fn scene_of(list: &[Listed], choice: &Choice, before: Option<&Scene>) -> Scene {
    let (birds, skins, choice) = asked(list, choice);
    match before {
        Some(before) => before.fill(&birds, &skins, &choice),
        None => Scene::new(&birds, &skins, &choice),
    }
}

/// Everything about each bird of a scene, by its key.
fn all_about(scene: &Scene, list: &[Listed]) -> BTreeMap<u32, String> {
    let all = scene.actors.iter().map(|actor| {
        let mut own = actor.clone();
        own.bird = 0;
        if let Some(flight) = &mut own.body.flight {
            flight.bird = list[flight.bird].key as usize;
        }
        (list[actor.bird].key, format!("{own:?}"))
    });
    all.collect()
}

fn assert_same(before: &str, after: &str, told: &str) {
    let same = before.bytes().zip(after.bytes());
    let same = same.take_while(|(a, b)| a == b).count();
    let near = |text: &str| {
        let text = text.as_bytes();
        let part = &text[same.saturating_sub(120)..(same + 120).min(text.len())];
        String::from_utf8_lossy(part).into_owned()
    };
    assert!(before == after, "{told}\n{}\n{}", near(before), near(after));
}

#[test]
fn a_change_of_one_bird_changes_nothing_about_the_others() {
    let others = birds(&MIXED);
    for (number, (mut list, mut choice)) in lists().into_iter().enumerate() {
        let mut dice = Dice::new(number as u64);
        let mut scene = scene_of(&list, &choice, None);
        for step in 0..12 {
            if scene.actors.is_empty() {
                break;
            }
            let before = all_about(&scene, &list);
            let same = scene_of(&list, &choice, Some(&scene));
            assert_eq!(before, all_about(&same, &list), "{number}: nothing changes");
            assert_eq!(
                format!("{:?}", scene.left_out),
                format!("{:?}", same.left_out)
            );

            // Mostly one that is there
            let there = scene.actors[dice.below(scene.actors.len())].bird;
            let k = [there, there, there, dice.below(list.len())][dice.below(4)];
            let (old, most) = (list[k].clone(), choice.most);
            let one = &mut list[k];
            let place = &mut one.place;
            let what = dice.below(11);
            match what {
                0 => one.wish.often = [0.0, 2.5][dice.below(2)],
                1 => one.wish.much = dice.between(0.0, 2.0),
                2 => one.wish.side = [None, Some(Side::Left), Some(Side::Right)][dice.below(3)],
                3 => {
                    let ways = scene.actors.iter().find(|actor| actor.bird == k);
                    let ways = ways.map_or(Vec::new(), |actor| actor.ways.clone());
                    one.wish.way = (!ways.is_empty()).then(|| ways[dice.below(ways.len())]);
                }
                4 => place.get_or_insert_default().scale = Some(dice.between(0.5, 1.8)),
                5 => {
                    let at = [dice.between(0.3, 0.7), dice.between(0.3, 0.9)];
                    place.get_or_insert_default().at = Some(At::Point(at));
                }
                6 => one.deeds.push(Deed {
                    time: dice.between(1.0, 30.0),
                    does: Does::Look,
                    long: None,
                    to: None,
                }),
                7 | 8 => {
                    let other = dice.below(others.0.len());
                    (one.bird, one.skin) = (others.0[other].clone(), others.1[other].clone());
                    if what == 8 {
                        one.key = 100 + step;
                        one.is_wanted = true;
                        list.push(old.clone());
                    }
                }
                9 => _ = list.remove(k),
                _ => choice.most = scene.actors.len().saturating_sub(1).max(1),
            }
            let told = format!(
                "scene {number}, step {step}, change {what} of bird {}",
                old.key
            );
            let next = scene_of(&list, &choice, Some(&scene));
            let after = all_about(&next, &list);
            for (key, about) in &before {
                match after.get(key) {
                    _ if *key == old.key && what != 8 => {}
                    Some(now) => assert_same(about, now, &format!("{told}: bird {key}")),
                    // One of them leaves if there can be fewer.
                    None => assert_eq!(what, 10, "{told}: bird {key} has left"),
                }
            }
            let placed = list.iter().filter_map(|one| one.place.as_ref()?.at);
            let is_right = choice.most == most || after.len() <= choice.most.max(placed.count());
            assert!(is_right, "{told}: {}", after.len());
            if what == 8 {
                let why = next.left_out.iter();
                let mut why = why.filter(|(bird, _)| *bird == k);
                let is_full = why.any(|(_, why)| why.known == "Scene is full");
                assert!(!is_full, "{told}: somebody wants it");
            }
            let can_come = |key: u32| what == 8 || key == old.key;
            let new = after.keys().filter(|key| !before.contains_key(key));
            let new = Vec::from_iter(new);
            assert!(new.len() <= 1, "{told}: {new:?} have come");
            assert!(
                new.iter().all(|key| can_come(**key)),
                "{told}: {new:?} has come"
            );
            assert_eq!(
                format!("{:?}", scene.wind),
                format!("{:?}", next.wind),
                "{told}"
            );
            if let (0 | 1 | 4, Some(k)) = (what, list.iter().position(|one| one.key == old.key)) {
                let at = |scene: &Scene| {
                    let actor = scene.actors.iter().find(|actor| actor.bird == k)?;
                    Some(scene.camera().to_canvas(actor.script.route.start()))
                };
                if let Some(before) = at(&scene) {
                    let now = at(&next).expect("it stays there");
                    // A larger one may not reach out of the picture.
                    let most = if what == 4 { 60.0 } else { 1.0 };
                    assert!((now - before).length() < most, "{told}: {before:?} {now:?}");
                }
            }
            scene = next;
        }
    }
}

/// After any number of changes to one bird, and whatever happened to the others meanwhile.
#[test]
fn a_bird_can_be_as_beaker_had_it_again() {
    for (number, (mut list, mut choice)) in lists().into_iter().enumerate() {
        let mut dice = Dice::new(number as u64);
        let first = scene_of(&list, &choice, None);
        let Some(actor) = first.actors.get(number % 3) else {
            continue;
        };
        let (k, ways) = (actor.bird, actor.ways.clone());
        let had = all_about(&first, &list);
        let mut scene = first.clone();
        for _ in 0..1 + dice.below(4) {
            let one = &mut list[k];
            let place = one.place.get_or_insert_default();
            match dice.below(5) {
                0 => place.scale = Some(dice.between(0.5, 1.8)),
                1 => place.faces = Some([Side::Left, Side::Right][dice.below(2)]),
                2 | 3 => {
                    let at = [dice.between(0.1, 0.9), dice.between(0.1, 0.9)];
                    place.at = Some(At::Point(at));
                }
                _ => one.wish.way = Some(ways[dice.below(ways.len())]),
            }
            scene = scene_of(&list, &choice, Some(&scene));
        }
        (list[k].place, list[k].wish) = (None, Wish::default());
        let again = all_about(&scene_of(&list, &choice, Some(&scene)), &list);
        for (key, about) in &had {
            assert_same(about, &again[key], &format!("scene {number}: bird {key}"));
        }
        assert_eq!(had.len(), again.len(), "{number}");

        // It is also there again if everything moves in another way since then.
        choice.lively.speed = 0.7;
        let start = |scene: &Scene| {
            let mut its = scene.actors.iter().filter(|actor| actor.bird == k);
            its.next().map(|actor| actor.script.route.start())
        };
        let calm = scene_of(&list, &choice, Some(&first));
        let last = scene_of(&list, &choice, Some(&scene));
        assert_eq!(start(&calm), start(&last), "{number}");
    }
}

#[test]
fn new_places_are_for_the_birds_that_are_there() {
    for (number, (mut list, choice)) in lists().into_iter().enumerate() {
        let scene = scene_of(&list, &choice, None);
        let Some(first) = scene.actors.first() else {
            continue;
        };
        list.remove(first.bird);
        let scene = scene_of(&list, &choice, Some(&scene));
        let (birds, skins, choice) = asked(&list, &choice);
        let again = scene.rearrange(&birds, &skins, &choice);
        let who = |scene: &Scene| Vec::from_iter(all_about(scene, &list).into_keys());
        assert_eq!(who(&scene), who(&again), "{number}");
        // They are the best ones already.
        let more = again.rearrange(&birds, &skins, &choice);
        assert_eq!(
            all_about(&again, &list),
            all_about(&more, &list),
            "{number}"
        );
    }
}

#[test]
fn the_place_stays_until_somebody_wants_another_one() {
    let mut others = 0;
    let lists = lists().into_iter().enumerate();
    for (number, (list, choice)) in lists.filter(|(_, (_, one))| one.plot == Plot::Natural) {
        let first = scene_of(&list[..3], &choice, None);
        let place = first.stage.scenery;
        if first.actors.is_empty() {
            continue;
        }
        let same = scene_of(&list[..3], &choice, None);
        assert_eq!(same.stage, first.stage, "{number}");
        // More birds come, somebody turns a phone, or wants quiet birds, or the best places for them.
        let all = scene_of(&list, &choice, Some(&first));
        let turned = Choice {
            size: [400, 700],
            ..choice.clone()
        };
        let quiet = Choice {
            plot: Plot::Rest,
            ..choice.clone()
        };
        for asked in [&turned, &quiet] {
            let next = scene_of(&list, asked, Some(&all));
            assert_eq!(next.stage.scenery, place, "{number}, {:?}", asked.size);
        }
        let (birds, skins, asked) = asked(&list, &choice);
        let best = all.rearrange(&birds, &skins, &asked);
        assert_eq!(best.stage.scenery, place, "{number}");
        // Another seed can bring another place, unless somebody has chosen this one.
        for seed in 20..22 {
            let other = Choice {
                seed,
                ..choice.clone()
            };
            let other = scene_of(&list, &other, Some(&all)).stage.scenery;
            assert!(other == place || choice.stage.is_none(), "{number}");
            others += usize::from(other != place);
        }
    }
    assert!(others > 0);
}

#[test]
fn the_first_birds_leave_room_for_the_others() {
    let largest = |scene: &Scene| {
        let all = scene.actors.iter().map(|actor| actor.body.size);
        all.fold(0.0, f32::max)
    };
    let count = |scene: &Scene| scene.actors.len();
    for (number, (list, choice)) in lists().into_iter().enumerate() {
        let (few, usual) = (&list[..3], scene_of(&list[..3], &choice, None));
        let expected = Choice {
            expected: list.len(),
            ..choice.clone()
        };
        let scene = scene_of(few, &expected, None);
        if scene.actors.is_empty() {
            continue;
        }
        assert!(largest(&scene) <= largest(&usual), "{number}");
        let all = scene_of(&list, &choice, Some(&scene));
        assert!(all.has_places_of(&scene), "{number}");
        let new = scene_of(&list, &choice, None);
        // Water can be chosen for the first ones, and the others have no place there.
        assert!(count(&all) >= count(&scene), "{number}");
        if all.stage.scenery == new.stage.scenery {
            assert!(2 * count(&all) > count(&new), "{number}");
        }
    }
}

/// As on the first visit of somebody whose photos are still being analyzed.
#[test]
fn the_place_is_there_before_the_birds_and_stays_when_they_come() {
    for (number, (list, choice)) in lists().into_iter().enumerate() {
        let open = Choice {
            expected: list.len(),
            ..choice.clone()
        };
        let found = Choice {
            coming: (0..5).collect(),
            ..open.clone()
        };
        let place = scene_of(&list[..5], &found, None);
        assert!(place.actors.is_empty() && place.left_out.is_empty());
        let about = |scene: &Scene| format!("{:?} {:?} {:?}", scene.stage, scene.part, scene.wind);
        let mut dice = Dice::new(number as u64);
        let (mut left, mut there, mut scene) = (list, Vec::new(), place.clone());
        while !left.is_empty() {
            // One or two at a time, in any order, and the last ones when nobody else is expected.
            for _ in 0..=dice.below(2).min(left.len() - 1) {
                there.push(left.swap_remove(dice.below(left.len())));
            }
            let choice = if left.is_empty() { &choice } else { &open };
            let next = scene_of(&there, choice, Some(&scene));
            assert_eq!(about(&next), about(&place), "{number}");
            assert!(next.has_places_of(&scene), "{number}");
            let (before, after) = (all_about(&scene, &there), all_about(&next, &there));
            for (key, about) in &before {
                let now = after.get(key).expect("nobody leaves");
                assert_same(about, now, &format!("scene {number}: bird {key}"));
            }
            scene = next;
        }
        let new = scene_of(&there, &choice, None);
        if scene.stage.scenery == new.stage.scenery {
            let [all, new] = [&scene, &new].map(|scene| scene.actors.len());
            assert!(2 * all >= new, "scene {number}: {all} of {new} have places");
        }
    }
}

/// Birds are cut out in any order. If some photos show birds in the air, one of them is in the scene, also if it comes last.
#[test]
fn somebody_flies_whenever_birds_in_the_air_come() {
    let poses = [[OnGround; 14].as_slice(), &[Flying; 3]].concat();
    let (birds, skins) = birds(&poses);
    for seed in 0..8 {
        for plot in [Plot::Natural, Plot::Roam] {
            let all = Choice {
                most: 12,
                ..choice(seed, plot)
            };
            let mut dice = Dice::new(seed);
            let mut order = Vec::from_iter(0..birds.len());
            // Half of the time, those in the air are the last ones.
            if seed % 2 == 0 {
                (1..order.len()).for_each(|k| order.swap(k, dice.below(k + 1)));
            }
            let scene_of = |count: usize, choice: Choice, before: Option<&Scene>| {
                let there = &order[..count];
                let birds = Vec::from_iter(there.iter().map(|k| birds[*k].clone()));
                let skins = Vec::from_iter(there.iter().map(|k| skins[*k].clone()));
                let choice = Choice {
                    keys: there.iter().map(|k| *k as u32).collect(),
                    ..choice
                };
                match before {
                    Some(before) => before.fill(&birds, &skins, &choice),
                    None => Scene::new(&birds, &skins, &choice),
                }
            };
            let open = Choice {
                expected: birds.len(),
                ..all.clone()
            };
            let found = Choice {
                coming: (0..5).collect(),
                ..open.clone()
            };
            let mut scene = scene_of(5, found, None);
            for count in 1..=order.len() {
                let is_last = count == order.len();
                let choice = if is_last { &all } else { &open };
                let next = scene_of(count, choice.clone(), Some(&scene));
                assert!(next.has_places_of(&scene), "{seed} {plot:?}");
                assert!(next.actors.len() <= all.most);
                scene = next;
            }
            let flying = scene.actors.iter().filter(|one| one.role == Role::Fly);
            assert!(flying.count() > 0, "{seed} {plot:?}: nobody flies");
            assert_eq!(scene.actors.len(), all.most, "{seed} {plot:?}");
        }
    }
}

/// The joints and the species are found last. Without them, some photos seem to show something else.
#[test]
fn what_is_found_later_about_a_bird_moves_nobody() {
    let (birds, _) = birds(&MIXED);
    for (number, plot) in [Plot::Natural, Plot::Roam, Plot::Rest]
        .into_iter()
        .enumerate()
    {
        let listed = |knows: bool| {
            let all = birds.iter().enumerate().map(|(k, bird)| {
                let mut bird = bird.clone();
                // The poses of some are unclear.
                bird.about.pose = bird.about.pose.filter(|_| k % 3 > 0);
                if knows {
                    // The detector finds no legs, although the outline seemed to have some.
                    bird.about.joints = Some(Default::default());
                    bird.about.names = Some(Names {
                        traits: Some([CRANE, SPARROW][k % 2]),
                        ..magpie()
                    });
                }
                Listed {
                    key: k as u32,
                    skin: skin(&bird),
                    bird,
                    wish: Wish::default(),
                    place: None,
                    deeds: Vec::new(),
                    is_wanted: false,
                }
            });
            Vec::from_iter(all)
        };
        let choice = choice(number as u64, plot);
        let (before, after) = (listed(false), listed(true));
        let role = |one: &Listed| habit::Role::of(&one.bird, &one.skin.rig).0;
        assert!(before.iter().zip(&after).any(|(a, b)| role(a) != role(b)));
        let scene = scene_of(&before, &choice, None);
        let next = scene_of(&after, &choice, Some(&scene));
        let skins = |list: &[Listed]| Vec::from_iter(list.iter().map(|one| one.skin.clone()));
        for (k, actor) in scene.actors.iter().enumerate() {
            let same = next.actors.iter().position(|now| now.bird == actor.bird);
            let same = same.expect("nobody leaves");
            let old = track(&scene, &skins(&before), k);
            let now = track(&next, &skins(&after), same);
            for (old, now) in old.iter().zip(&now) {
                assert_eq!(old.is_some(), now.is_some());
                let (Some(old), Some(now)) = (old, now) else {
                    continue;
                };
                assert!((now.size / old.size - 1.0).abs() < 0.02);
                let far = (now.at - old.at).length();
                assert!(far < 0.03 * 560.0, "{far}: {actor:?}");
            }
        }
    }
}

#[test]
fn livelier_birds_stay_in_their_places_also_if_one_was_taken_out() {
    for (number, (mut list, choice)) in lists().into_iter().enumerate() {
        let before = scene_of(&list, &choice, None);
        let Some(first) = before.actors.first() else {
            continue;
        };
        list.remove(first.bird);
        let before = scene_of(&list, &choice, Some(&before));
        let usual = Lively::default();
        for (lively, seconds) in [
            (
                Lively {
                    often: 2.5,
                    ..usual
                },
                SECONDS,
            ),
            (
                Lively {
                    often: 0.0,
                    ..usual
                },
                SECONDS,
            ),
            (
                Lively {
                    speed: 2.0,
                    ..usual
                },
                SECONDS,
            ),
            (usual, 12.0),
        ] {
            let choice = Choice {
                lively,
                seconds,
                ..choice.clone()
            };
            let after = scene_of(&list, &choice, Some(&before));
            assert_eq!(before.actors.len(), after.actors.len(), "{number}");
            for actor in &before.actors {
                let now = after.actors.iter().find(|now| now.bird == actor.bird);
                let now = now.expect("nobody leaves");
                let far = (now.script.route.start() - actor.script.route.start()).length();
                assert!(far < 1e-3, "scene {number}: {actor:?} {now:?}");
                let ratio = now.body.size / actor.body.size;
                assert!((ratio - 1.0).abs() < 1e-3, "scene {number}: {ratio}");
            }
        }
    }
}

fn wind_map(scenery: Scenery) -> RgbImage {
    let map = image::load_from_memory(scenery.origin().wind);
    map.unwrap().into_rgb8()
}

/// Birds in front of one of beaker's pictures, and what the wind moves in it.
fn windy(scenery: Scenery, choice: Choice) -> (Scene, Vec<Skin>, Option<Air>) {
    let (birds, skins) = birds(&[OnGround, Flying]);
    let stage = Some(Stage::of(scenery));
    let scene = Scene::new(&birds, &skins, &Choice { stage, ..choice });
    let air = Air::new(&scene, &wind_map(scenery));
    (scene, skins, air)
}

/// If more of it moved, it would look as if the ground below the grass moved, too.
#[test]
fn only_single_tufts_of_grass_move() {
    // Where the grass begins and where it ends, in parts of the height of the picture.
    for (scenery, from, to) in [
        (Scenery::Dunes, 0.6, 0.78),
        (Scenery::Marsh, 0.56, 0.87),
        (Scenery::Farm, 0.49, 0.67),
    ] {
        let map = wind_map(scenery);
        let sways = |x: u32, y: u32| {
            let [right, down, how] = map.get_pixel(x, y).0;
            how == 0 && right.abs_diff(128).max(down.abs_diff(128)) > 8
        };
        let (mut lowest, mut tufts) = (0.0, 0);
        for y in 0..map.height() {
            let part = y as f32 / map.height() as f32;
            if part < from {
                continue;
            }
            let row = Vec::from_iter((0..map.width()).map(|x| sways(x, y)));
            let runs = row.chunk_by(|a, b| a == b).filter(|run| run[0]);
            let widths = Vec::from_iter(runs.map(<[bool]>::len));
            // The widest tuft takes a ninth of the picture.
            assert!(
                widths.iter().all(|width| *width < 18),
                "{scenery:?}, {y}: {widths:?}"
            );
            tufts = tufts.max(widths.len());
            if !widths.is_empty() {
                lowest = part;
            }
        }
        assert!(tufts >= 6, "{scenery:?}: {tufts}");
        assert!(lowest < to, "{scenery:?}: {lowest}");
    }
}

#[test]
fn a_moving_picture_has_no_gaps_and_no_folds_and_ends_as_it_began() {
    let sizes = [[840, 560], [560, 840], [300, 1200], [1200, 300]];
    let places = Stage::sceneries();
    let places = places.filter(|scenery| Air::can_move(&wind_map(*scenery)));
    for (number, scenery) in places.enumerate() {
        // What is shown of a picture on a wide or a narrow canvas can have nothing that moves, but on one of them, it does.
        let mut moves = 0.0;
        // A strong wind is the harder test, so it blows on each canvas.
        let strong = (0..).zip(sizes).map(|(seed, size)| (seed, size, 3.0));
        let usual = (number as u64, sizes[number % 4], 1.0);
        for (seed, size, wind) in strong.chain([usual]) {
            let case = format!("{scenery:?} {size:?} {wind}, seed {seed}");
            let seconds = if wind > 1.0 { 30.0 } else { SECONDS };
            let choice = Choice {
                size,
                seconds,
                wind,
                ..choice(seed, Plot::Roam)
            };
            let (scene, _, air) = windy(scenery, choice);
            let Some(air) = air else {
                continue;
            };
            let at = |time: f32| air.layer(&scene, time).points;
            let [width, height] = size.map(|side| side as f32);
            let high = height / scene.part.size().y;
            let rest = air
                .uv
                .iter()
                .map(|uv| Point::new(uv.x * width, uv.y * height));
            let rest = Vec::from_iter(rest);
            let area = |points: &[Point], triangle: &[u32; 3]| {
                let [a, b, c] = triangle.map(|k| points[k as usize]);
                let (b, c) = (b - a, c - a);
                b.x * c.y - b.y * c.x
            };
            let far = |a: &[Point], b: &[Point]| {
                let off = a.iter().zip(b).map(|(a, b)| (*a - *b).length());
                off.fold(0.0, f32::max)
            };
            assert!(far(&at(0.0), &at(seconds)) < 0.05, "{case}");
            let (mut most, mut last) = (0.0, at(0.0));
            for k in 1..=(seconds * 5.0) as usize {
                let now = at(k as f32 / 5.0);
                // In the fifth of a second since the last time, in heights of the whole picture.
                let step = far(&now, &last) / high;
                assert!(
                    step < if wind > 1.0 { 0.02 } else { 0.009 },
                    "{case}: {step}"
                );
                most = f32::max(most, far(&now, &rest) / high);
                for triangle in &air.triangles {
                    // Below 0, it would be folded.
                    let share = area(&now, triangle) / area(&rest, triangle);
                    assert!(share > 0.1, "{case}: {share}");
                }
                for (at, uv) in now.iter().zip(&air.uv) {
                    let is_kept =
                        |at: f32, uv: f32, side: f32| uv.fract() != 0.0 || at == uv * side;
                    assert!(
                        is_kept(at.x, uv.x, width) && is_kept(at.y, uv.y, height),
                        "{case}"
                    );
                }
                last = now;
            }
            assert!(most < 0.05, "{case}: {most}");
            moves = f32::max(moves, most);
        }
        assert!(moves > 0.002, "{scenery:?}: {moves}");
    }
}

#[test]
fn birds_on_a_twig_go_with_it() {
    let groups: [(Traits, &[Seen]); 2] = [(SPARROW, &[InVegetation; 2]), (CRANE, &[OnGround; 2])];
    let (skins, scene) = in_place(Scenery::Common, &groups, 1.0);
    let air = Air::new(&scene, &wind_map(Scenery::Common)).unwrap();
    let size = Point::new(scene.size[0] as f32, scene.size[1] as f32);
    let rest = air
        .uv
        .iter()
        .map(|uv| Point::new(uv.x * size.x, uv.y * size.y));
    let rest = Vec::from_iter(rest);
    let mut most = 0.0;
    for time in (0..72).map(|k| 0.5 * k as f32) {
        let picture = air.layer(&scene, time).points;
        let both = scene.at(time, &skins).into_iter();
        for (still, now) in both.zip(scene.seen(time, &skins, Some(&air))) {
            let by = now.base - still.base;
            if scene.actors[now.actor].perch.is_none() {
                assert_eq!(by, Point::default());
                continue;
            }
            // The picture goes the same way there, between the three points of the mesh around it.
            let around = air.triangles.iter().find_map(|triangle| {
                let [a, b, c] = triangle.map(|k| rest[k as usize]);
                let cross = |p: Point, q: Point| p.x * q.y - p.y * q.x;
                let (b, c, to) = (b - a, c - a, still.base - a);
                let shares = [cross(to, c), cross(b, to)].map(|part| part / cross(b, c));
                let shares = [1.0 - shares[0] - shares[1], shares[0], shares[1]];
                let is_inside = shares.iter().all(|share| *share >= -1e-3);
                is_inside.then_some((triangle, shares))
            });
            let (triangle, shares) = around.expect("the mesh covers the canvas");
            let moved = triangle.iter().zip(shares).map(|(k, share)| {
                let k = *k as usize;
                (picture[k] - rest[k]) * share
            });
            let off = (moved.fold(Point::default(), |all, one| all + one) - by).length();
            assert!(off < 0.1, "at {time}: {off}");
            most = f32::max(most, by.length());
        }
    }
    assert!(most > 2.0, "{most}");
}

#[test]
fn birds_on_a_plant_in_front_stay_when_the_grass_behind_it_moves() {
    let choice = Choice {
        plants: bough::stand(&[Decoration::Log], Point::new(840.0, 560.0), 1),
        ..choice(1, Plot::Rest)
    };
    let (scene, skins, air) = windy(Scenery::Grasses, choice);
    assert!(scene.actors.iter().any(|actor| actor.holds_on.is_some()) && air.is_some());
    let without = scene.at(3.0, &skins);
    for (with, without) in scene.seen(3.0, &skins, air.as_ref()).iter().zip(without) {
        assert_eq!((with.at, with.base), (without.at, without.base));
    }
}

#[test]
fn a_frame_begins_with_the_picture_if_that_moves() {
    let (scene, skins, air) = windy(Scenery::Grasses, choice(1, Plot::Rest));
    let frame = scene.frame(3.0, &skins, air.as_ref(), None);
    assert_eq!(frame[0].look, Look::Stage);
    let sent = read(&write(&frame)).unwrap();
    assert_eq!(sent[0].look, Look::Stage);
    assert_eq!(sent[0].points, frame[0].points);
}

#[test]
fn a_moving_picture_is_finer_but_not_finer_than_its_file() {
    let (mut scene, ..) = windy(Scenery::Grasses, choice(1, Plot::Rest));
    scene.part = Rect::around([Point::default(), Point::new(1.0, 1.0)]);
    assert_eq!(finer(&scene, [2400, 1600], [840, 560]), [1260, 840]);
    assert_eq!(finer(&scene, [1050, 700], [840, 560]), [1050, 700]);
    assert_eq!(finer(&scene, [600, 400], [840, 560]), [840, 560]);
}

#[test]
fn a_file_shows_the_moving_picture() {
    for scenery in [Scenery::Grasses, Scenery::Clouds] {
        let size = [300, 200];
        let (mut scene, skins, air) = windy(
            scenery,
            Choice {
                size,
                ..choice(1, Plot::Rest)
            },
        );
        scene.actors.clear();
        let (scene, skins) = (Arc::new(scene), Arc::from(skins));
        let reel = |air: Option<Air>| {
            let picture = image::load_from_memory(scenery.file()).unwrap().into_rgb8();
            let (scene, skins) = (Arc::clone(&scene), Arc::clone(&skins));
            Reel::new(scene, &[], skins, picture, &[], air, 20.0)
        };
        let still = reel(None).frame(0);
        let reel = reel(air);
        let frames = Vec::from_iter((0..12).map(|k| reel.frame(k)));
        // The wind goes on every 0.16 seconds, and a frame takes 0.05 seconds.
        let changes = (1..12).filter(|k| frames[*k] != frames[k - 1]);
        assert_eq!(Vec::from_iter(changes), [4, 7, 10], "{scenery:?}");
        assert!(frames[0].pixels().all(|pixel| pixel.0[3] == 255));
        // It is the same picture.
        let off = frames[7].iter().zip(still.iter());
        let off = off.map(|(a, b)| f32::from(a.abs_diff(*b))).sum::<f32>();
        assert!(off / (4.0 * 300.0 * 200.0) < 6.0, "{off}");
    }
}

/// How many birds are on the canvas as a whole.
fn whole(scene: &Scene, birds: &[Bird], skins: &[Skin], seconds: f32) -> usize {
    let [width, height] = scene.size.map(|side| side as f32);
    let areas = areas(scene, birds, skins, seconds).into_iter();
    let is_whole = |area: &Rect| {
        area.left > -1.0
            && area.top > -1.0
            && area.right < width + 1.0
            && area.bottom < height + 1.0
    };
    areas.filter(is_whole).count()
}

#[test]
fn a_picture_shows_as_many_whole_birds_as_possible_with_open_wings() {
    let sets = [
        &MIXED[..],
        &[Flying; 4],
        &[Flying, OnGround, InVegetation],
        &[InWater, Flying, InWater, OnGround],
    ];
    let (mut beats, mut flying) = (Vec::new(), 0);
    for (seed, set) in (0..).zip(sets) {
        let (birds, skins) = birds(set);
        let scene = Scene::new(&birds, &skins, &choice(seed, Plot::Natural));
        let best = scene.best(&birds, &skins);
        let here = whole(&scene, &birds, &skins, best);
        let moments = (0..90).map(|k| k as f32 * SECONDS / 90.0);
        let most = moments
            .map(|time| whole(&scene, &birds, &skins, time))
            .max();
        assert!(here + 1 >= most.unwrap(), "{here} of {most:?} at {best}");
        let shown = scene.at(best, &skins).into_iter();
        let shown = shown.filter(|one| scene.actors[one.actor].role == Role::Fly);
        for Pose { beat, wings, .. } in shown.map(|one| one.pose) {
            flying += 1;
            beats.push(beat * wings[0].abs().max(wings[1].abs()));
        }
    }
    // While the wings beat, they are nearly as in the photo for a third of the time.
    let open = beats.iter().filter(|beat| **beat < 0.4).count();
    assert!(flying > 4 && open + 1 >= flying, "{beats:?}");
}

#[test]
fn a_picture_has_the_proportions_of_its_canvas_and_any_size() {
    use super::canvas;
    assert_eq!(canvas([3000, 2000]), [840, 560]);
    assert_eq!(canvas([840, 560]), [840, 560]);
    let [width, height] = canvas([1000, 4000]);
    assert!((4.0 - height as f32 / width as f32).abs() < 0.02);

    let (birds, skins) = birds(&MIXED);
    let choice = Choice {
        size: canvas([300, 200]),
        stage: Some(Stage::of(Scenery::Dunes)),
        ..choice(2, Plot::Natural)
    };
    let scene = Arc::new(Scene::new(&birds, &skins, &choice));
    let skins: Arc<[Skin]> = skins.into();
    let time = scene.best(&birds, &skins);
    let file = image::load_from_memory(Scenery::Dunes.file()).unwrap();
    let file = file.thumbnail(900, 600).into_rgb8();
    let picture = |size: [u32; 2]| {
        let (scene, skins) = (Arc::clone(&scene), Arc::clone(&skins));
        Painter::new(scene, &birds, skins, file.clone(), &[], None, size).picture(time)
    };
    let [small, large] = [[300, 200], [600, 400]].map(picture);
    assert_eq!(large.dimensions(), (600, 400));
    let large = image::imageops::thumbnail(&large, 300, 200);
    let off = small.iter().zip(large.iter());
    let off = off.map(|(a, b)| f32::from(a.abs_diff(*b))).sum::<f32>();
    assert!(off / (4.0 * 300.0 * 200.0) < 4.0, "{off}");

    // Birds are not enlarged much, so the picture is smaller than it should be if they have few pixels.
    let size = scene.fitted(time, &birds, &skins, [30_000, 20_000]);
    assert!(size[0] < 30_000, "{size:?}");
    assert!((1.5 - size[0] as f32 / size[1] as f32).abs() < 0.01);
    let times = scene.times(size).x;
    for shown in scene.at(time, &skins) {
        assert!(shown.size * times <= 2.01 * birds[shown.bird].unit);
    }
}
