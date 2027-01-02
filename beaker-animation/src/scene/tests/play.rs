//! Scenes in which people do something.

use beaker_collage::traits::Offer;
use beaker_world::kit::{self, FEEDER, GARDEN};
use beaker_world::{Input, STEPS};

use super::super::able::Able;
use super::super::habit::Habit;
use super::*;
use crate::state::{Begun, Gesture};

/// In every other picture, a bird flies away and comes back.
fn lively(seed: u64) -> Lively {
    Lively {
        often: if seed % 2 == 1 { 3.0 } else { 1.0 },
        ..Lively::default()
    }
}

/// Birds on a sheet of paper in some rows, turned a little. Every other photo is mirrored.
fn on_paper(birds: &[Bird], skins: &[Skin], seed: u64) -> Scene {
    let mut dice = Dice::new(seed);
    let home = |k: usize| {
        let at = Point::new(
            (k % 4) as f32 * 220.0 + 130.0,
            (k / 4) as f32 * 200.0 + 130.0,
        );
        Home {
            key: k as u32,
            place: Place {
                turn: dice.between(-40.0, 40.0),
                is_mirrored: k % 2 == 1,
                ..Place::new(k, at, dice.between(40.0, 70.0))
            },
            wish: Wish::default(),
        }
    };
    let homes = Vec::from_iter((0..birds.len()).map(home));
    let paper = Paper {
        lively: lively(seed),
        ..Paper::new([900, 600], SECONDS, seed)
    };
    Scene::on_paper(birds, skins, &homes, paper)
}

/// Scenes and collages.
fn all() -> Vec<(Vec<Skin>, Scene)> {
    let mut all = scenes();
    for seed in 0..10 {
        let (mut birds, _) = birds(&MIXED[..1 + seed as usize]);
        birds.push(common::wader().0);
        let skins = Vec::from_iter(birds.iter().map(skin));
        let scene = on_paper(&birds, &skins, seed);
        all.push((skins, scene));
    }
    for seed in [1, 3, 5] {
        let (birds, skins) = birds(&MIXED);
        let choice = Choice {
            lively: lively(seed),
            ..choice(seed, Plot::Rest)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        all.push((skins, scene));
    }
    let darts = |(_, scene): &&(_, Scene)| scene.actors.iter().any(|one| one.script.darts());
    assert!(all.iter().filter(darts).count() > 3);
    all
}

/// Drawing only depends on the states and on the time.
#[test]
fn without_inputs_a_scene_stays_the_same() {
    for (skins, scene) in all() {
        let played = scene.clone().with_inputs(&skins, Vec::new());
        // Also between the steps of the world, and a bit after the end
        for k in 0..=(scene.seconds / FRAME) as usize + 1 {
            let time = k as f32 * FRAME;
            assert_eq!(scene.states(time), played.states(time), "at {time}");
        }
    }
}

/// The rules of the world are true in real scenes as well.
#[test]
fn random_games_in_scenes() {
    for (number, (skins, scene)) in (0..).zip(all()) {
        let mut dice = Dice::new(number);
        let mut record = scene.record(&skins, Vec::new());
        let keys = Vec::from_iter(record.birds.iter().map(|bird| bird.key));
        record.seed = number as u32;
        let floor = record.floor.clone();
        let inside = |dice: &mut Dice, rect: Rect| {
            let x = dice.between(rect.left, rect.right);
            Point::new(x, dice.between(rect.top, rect.bottom))
        };
        record.inputs = kit::inputs(&mut dice, &floor, &keys, inside);
        if let Err(found) = GARDEN.check(number, &record, &scene) {
            panic!("{found}");
        }
    }
}

/// Each scene and each collage can have visitors, and the rules of the feeder are true there as well.
#[test]
fn visitors_come_eat_and_leave_in_every_scene() {
    let food = |food| Input::Put {
        food,
        at: None,
        count: 6,
    };
    let inputs = vec![
        (0, Input::Open),
        (0, food(Offer::Seeds)),
        (0, food(Offer::Fruit)),
        (18 * STEPS, Input::Close),
    ];
    let mut eaten = 0;
    for (number, (skins, scene)) in (0..).zip(all()) {
        let record = scene.record(&skins, inputs.clone());
        if let Err(found) = FEEDER.check(number, &record, &scene) {
            panic!("{found}");
        }
        let scene = scene.with_inputs(&skins, inputs.clone());
        for time in [0.0, scene.seconds - FRAME] {
            // Birds that fly in their photos can't be visitors.
            let shown = scene.at(time, &skins).len();
            let fly = scene.actors.iter().filter(|actor| actor.role == Role::Fly);
            assert!(shown <= fly.count(), "{number} at {time}");
        }
        let birds = &scene.world(scene.seconds).unwrap().birds;
        eaten += birds.iter().map(|actor| actor.eaten).sum::<u32>();
    }
    assert!(eaten > 20, "{eaten}");
}

/// Birds stand on the ground, whatever they do there, and from wherever the photo shows them.
#[test]
fn no_bird_goes_into_the_ground() {
    /// Of its height.
    const DEEP: f32 = 0.22;
    let (birds, mut skins) = birds(&[OnGround; 12]);
    // Their heads are between where the picture shows them and above their feet, as if they looked more and more toward us.
    for (k, skin) in skins.iter_mut().enumerate() {
        let (body, toward) = (skin.rig.body, k as f32 / 11.0);
        let head = skin.rig.head.as_mut().unwrap();
        head.middle.x += toward * (body.x - head.middle.x);
        head.facing += toward * (90.0 - head.facing);
    }
    let gestures = [
        Gesture::Look {
            nod: 12.0,
            turn: 16.0,
            reach: 0.03,
        },
        Gesture::Glance {
            nod: -9.0,
            turn: 10.0,
        },
        Gesture::Preen,
        Gesture::Peck(3.0),
        Gesture::Eat(3.0),
        Gesture::Flick,
        Gesture::Hop,
        Gesture::HopAside,
        Gesture::Lean(5.0),
        Gesture::Blink,
    ];
    let scene = Scene::new(&birds, &skins, &choice(1, Plot::Rest));
    assert!(!scene.actors.is_empty());
    for actor in &scene.actors {
        let skin = &skins[actor.bird];
        for view in [
            View::Front,
            View::Side { goes_right: true },
            View::Side { goes_right: false },
        ] {
            let can = Able::of(
                skin,
                view,
                Role::Walk,
                actor.body.base,
                &Habit::of(&birds[actor.bird]),
            );
            let body = Body {
                view,
                can,
                ..actor.body.clone()
            };
            for (gesture, part) in gestures
                .iter()
                .flat_map(|one| (0..30).map(move |k| (one, k)))
            {
                let begun = Begun {
                    gesture: *gesture,
                    since: part as f32 / 10.0,
                    long: 3.0,
                    ease: [0.4; 2],
                };
                let state = State {
                    begun: vec![begun],
                    ..State::new(Point::new(0.5, 0.5), 1.0)
                };
                let shown = body.show(actor.bird, &state, &scene.camera(), skin);
                let deep = skin.sinks(&shown.pose, body.base.y);
                assert!(
                    deep < DEEP,
                    "{} {view:?} {gesture:?}: {deep} of its height",
                    actor.bird
                );
            }
        }
    }
}

/// The world moves the places of birds, and their bodies put the feet on the ground.
#[test]
fn feet_never_slide_on_the_way_to_food() {
    let (wader, _) = common::wader();
    let birds = [wader.clone(), wader, common::flier()];
    let skins = Vec::from_iter(birds.iter().map(skin));
    /// Shorter than the time between two frames, so that even quick movements are small.
    const STEP: f32 = 0.01;
    let mut eaten = [0, 0];
    for seed in 0..12 {
        let is_paper = seed % 2 == 1;
        let scene = match is_paper {
            true => on_paper(&birds, &skins, seed),
            false => Scene::new(&birds, &skins, &choice(seed, Plot::Rest)),
        };
        let mut dice = Dice::new(seed);
        let area = scene.floor.areas[0].rect.grown(-0.05);
        let mut food = |step: u32| {
            let x = dice.between(area.left, area.right);
            (
                step,
                Input::Food(Point::new(x, dice.between(area.top, area.bottom))),
            )
        };
        let inputs = vec![food(10), food(60), food(90)];
        let scene = scene.with_inputs(&skins, inputs);
        let birds = &scene.world(scene.seconds).unwrap().birds;
        eaten[usize::from(is_paper)] += birds.iter().map(|actor| actor.eaten).sum::<u32>();
        let mut last = scene.at(0.0, &skins);
        let mut down = BTreeMap::new();
        for k in 0..(scene.seconds / STEP) as usize {
            let time = k as f32 * STEP;
            let states = scene.states(time);
            let shown = scene.show(&states, time, &skins);
            for now in &shown {
                // One that has just come back was outside.
                let Some(before) = last.iter().find(|before| before.actor == now.actor) else {
                    continue;
                };
                let off = now.pose.off(&before.pose);
                assert!(
                    off < 1.0,
                    "{seed}: the pose jumps by {off} at {time}: {:?} {:?}",
                    scene.states(time - STEP)[now.actor],
                    states[now.actor]
                );
                let far = (now.base - before.base).length() / now.size;
                let is_blurred = now.blur.length().max(before.blur.length()) > 0.0;
                assert!(
                    far < 0.15 || is_blurred,
                    "{seed}: jumps by {far} at {time}: {now:?} {before:?}"
                );
                let state = states[now.actor].as_ref().unwrap();
                // Legs that can't be moved are off the ground while the bird moves.
                let is_up = state.up > 0.0 || now.ground.is_some_and(|(_, up)| up > 0.0);
                let walks = matches!(state.goes, Goes::Walks { .. }) && !is_paper;
                for leg in 0..skins[now.bird].rig.legs.len() {
                    let key = (now.actor, leg);
                    let is_up = is_up || now.pose.lift[leg] > 0.0 || now.pose.hop > 0.0;
                    if is_up || !walks || state.facing.abs() != 1.0 {
                        down.remove(&key);
                        continue;
                    }
                    let foot = skins[now.bird].foot(leg, &now.pose).unwrap();
                    let foot = now.to_canvas(foot);
                    let first = *down.entry(key).or_insert(foot);
                    let off = (foot - first).length() / now.size;
                    assert!(off < 0.03, "{seed} {key:?}: {off} at {time}, {state:?}");
                }
            }
            last = shown;
        }
    }
    assert!(eaten.iter().all(|eaten| *eaten > 2), "{eaten:?}");
}
