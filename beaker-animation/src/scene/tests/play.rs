//! Scenes in which people do something.

use beaker_collage::traits::Offer;
use beaker_world::kit::{self, FEEDER, GARDEN};
use beaker_world::{Doing, Floor, Input, Script, Travel, STEPS};

use super::super::able::Able;
use super::super::habit::Habit;
use super::*;
use crate::state::{Begun, Gesture};

const PLOTS: [Plot; 3] = [Plot::Natural, Plot::Roam, Plot::Rest];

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
        for plot in PLOTS {
            let choice = Choice {
                lively: lively(seed),
                ..choice(seed, plot)
            };
            let scene = Scene::new(&birds, &skins, &choice);
            all.push((skins.clone(), scene));
        }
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

/// Scenes of all plots and collages, from quiet to as lively as possible and with short and long loops. Some birds have to do something
/// half of the time, and some fly away.
fn plans() -> Vec<(Vec<Skin>, Scene)> {
    let sets = [birds(&MIXED), birds(&[OnGround; 6]), swimmers(6)];
    let mut all = Vec::new();
    for seed in 0..64 {
        let mut dice = Dice::new(seed);
        let (birds, skins) = &sets[seed as usize % 3];
        let lively = Lively {
            often: [0.0, 1.0, 3.0, 10.0][dice.below(4)],
            ..Lively::default()
        };
        let seconds = [20.0, 36.0, 90.0][dice.below(3)];
        if seed % 4 == 3 {
            let scene = on_paper(birds, skins, seed);
            all.push((skins.clone(), scene));
            continue;
        }
        let busy = |k: usize| {
            let does = [Does::Preen, Does::Peck, Does::Look][k % 3];
            let to = (does == Does::Look).then_some(To::Look(Toward::Down));
            let deed = |part: f32| Deed {
                time: part * seconds,
                does,
                long: Some(0.15 * seconds),
                to,
            };
            (k, [0.1, 0.4, 0.7].map(deed).to_vec())
        };
        let own = |k: usize| {
            let wish = Wish {
                way: [None, Some(Way::Leave)][dice.below(2)],
                ..Wish::default()
            };
            (k, wish)
        };
        let choice = Choice {
            lively,
            seconds,
            wishes: (0..birds.len()).step_by(4).map(own).collect(),
            deeds: (1..birds.len()).step_by(2).map(busy).collect(),
            ..choice(seed, PLOTS[dice.below(PLOTS.len())])
        };
        let scene = Scene::new(birds, skins, &choice);
        all.push((skins.clone(), scene));
    }
    all
}

/// The rules of the world are true in real scenes as well.
#[test]
fn random_games_in_scenes() {
    for (number, (skins, scene)) in (0..).zip(plans()) {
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

/// So many steps a bird needs at most to cross the floor.
fn crosses(bird: &beaker_world::Bird, floor: &Floor) -> u32 {
    let speed = match bird.travel {
        Travel::Walks { step, rate, .. } => step * rate,
        Travel::Swims { speed } => speed,
        Travel::Flies | Travel::Stays => return 0,
    };
    let areas = floor.areas.iter().map(|area| area.rect);
    let seconds = areas.map(|rect| {
        // It is the slowest where it is the smallest, and when it goes up or down.
        let unit = bird.unit(floor, Point::new(0.0, rect.top));
        (rect.size().x + 2.0 * rect.size().y) / (speed * unit)
    });
    (seconds.fold(0.0, f32::max) * STEPS as f32) as u32
}

/// Whatever a plan says, each bird follows it again after it has eaten. Usually, it goes back and waits for its plan for less than a
/// loop. If others were in its way, it needs a second loop, and in a third one, the plan ends what it had begun before.
#[test]
fn every_bird_finds_back_to_its_way() {
    let mut came = 0;
    for (number, (skins, scene)) in plans().into_iter().enumerate() {
        let mut dice = Dice::new(number as u64);
        let mut record = scene.record(&skins, Vec::new());
        let rect = scene.floor.rect;
        for second in 0..8 {
            let x = dice.between(rect.left, rect.right);
            let at = Point::new(x, dice.between(rect.top, rect.bottom));
            record.inputs.push((second * STEPS, Input::Food(at)));
        }
        let long = (scene.long() * STEPS as f32) as u32;
        let end = record.end() + long + 30 * STEPS;
        let mut world = record.world(&scene);
        // The step at which each bird that isn't back yet has eaten
        let mut ate = BTreeMap::new();
        while world.step < end || !ate.is_empty() {
            world.step(&record.at(world.step), &scene);
            for actor in &world.birds {
                let (key, step) = (actor.bird.key, world.step);
                if let Doing::Eat { .. } = actor.doing {
                    ate.insert(key, step);
                } else if actor.doing == Doing::Script {
                    came += u32::from(ate.remove(&key).is_some());
                    assert_eq!(actor.state, scene.state(key, step), "{number}: bird {key}");
                }
                let since = ate.get(&key).map_or(0, |ate| step - ate);
                let most = 3 * long + 4 * crosses(&actor.bird, &scene.floor) + 10 * STEPS;
                assert!(
                    since < most,
                    "{number}: {since} steps after it has eaten, in a loop of {long}: {actor:?}"
                );
            }
        }
    }
    assert!(came > 100, "{came}");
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
    let scenes = (0..6).flat_map(|seed| PLOTS.map(|plot| (seed * 2, Some(plot))));
    let paper = (0..6).map(|seed| (seed * 2 + 1, None));
    for (seed, plot) in scenes.chain(paper) {
        let is_paper = plot.is_none();
        let scene = match plot {
            None => on_paper(&birds, &skins, seed),
            Some(plot) => {
                let often = if plot == Plot::Rest { 1.0 } else { 3.0 };
                let choice = Choice {
                    lively: Lively {
                        often,
                        ..Lively::default()
                    },
                    ..choice(seed, plot)
                };
                Scene::new(&birds, &skins, &choice)
            }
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
                    assert!(
                        off < 0.03,
                        "{plot:?} {seed} {key:?}: {off} at {time}, {state:?}"
                    );
                }
            }
            last = shown;
        }
    }
    assert!(eaten.iter().all(|eaten| *eaten > 2), "{eaten:?}");
}

#[test]
fn live_frames_match_a_replay_even_when_the_birds_eat_across_the_end_of_the_loop() {
    let birds = [common::wader().0, common::wader().0];
    let skins = Vec::from_iter(birds.iter().map(skin));
    let scene = on_paper(&birds, &skins, 2);
    let start = scene.seconds - 1.0;
    let mut game = Game::new(&scene, &skins, start);
    let first = Input::Handful(Point::new(0.5, 0.4));
    let second = Input::Food(Point::new(0.8, 0.6));
    game.input(start, first);
    game.at(start + 2.0);
    let time = start + 0.5;
    let before = game.at(time).states(time);
    game.input(time, second);
    assert_eq!(before, game.at(time).states(time));

    // Record a longer film of the same scripts so the comparison covers the return journey too.
    let mut film = scene.clone();
    film.seconds *= 4.0;
    let film = film.with_inputs(&skins, game.record().inputs.clone());
    let mut left = false;
    for frame in 0..((film.seconds - start) * STEPS as f32) as u32 {
        let time = start + frame as f32 / STEPS as f32;
        let live = game.at(time);
        assert_eq!(live.world(time), film.world(time), "at {time}");
        assert_eq!(live.states(time), film.states(time), "at {time}");
        left |= live
            .world(time)
            .unwrap()
            .birds
            .iter()
            .any(|a| a.doing.goes());
        if game.shown(time) {
            assert!(left);
            assert_eq!(film.states(time), scene.states(time));
            return;
        }
    }
    panic!("the birds never finished eating and returned to their scripts");
}
