//! Birds that fly away and come back, although no photo shows them in flight.

use beaker_collage::pose::Pose::OnStructure;

use super::*;
use crate::pace::Way;

const LIVELY: Lively = Lively {
    often: 3.0,
    much: 1.0,
    speed: 1.0,
};

/// With so many seconds between them, a fast bird moves by less than its size.
const STEP: f32 = 1.0 / 120.0;

/// Birds in two rows on paper, the one in the middle of the first row larger than the others.
fn homes(birds: &[Bird]) -> Vec<Home> {
    let home = |k: usize| {
        let at = Point::new(
            (k % 5) as f32 * 190.0 + 120.0,
            (k / 5) as f32 * 260.0 + 160.0,
        );
        let place = Place {
            turn: (k % 3) as f32 * 9.0 - 9.0,
            is_mirrored: k % 2 == 1,
            ..Place::new(k, at, if k == 2 { 110.0 } else { 50.0 })
        };
        let wish = Wish::default();
        let key = k as u32;
        Home { key, place, wish }
    };
    (0..birds.len()).map(home).collect()
}

fn on_paper(birds: &[Bird], skins: &[Skin], homes: &[Home], lively: Lively, seed: u64) -> Scene {
    let paper = Paper {
        lively,
        ..Paper::new([1000, 560], 24.0, seed)
    };
    Scene::on_paper(birds, skins, homes, paper)
}

/// Each picture with a bird that beaker lets fly away, and the same one without that.
fn pairs() -> Vec<(Vec<Skin>, Scene, Scene)> {
    let mut all = Vec::new();
    let sets = [
        &[OnGround, InWater, OnGround, InWater, OnGround, InWater][..],
        &[OnGround; 5],
        &[OnStructure, OnStructure, OnGround, OnStructure],
    ];
    for (seed, set) in (0..9).zip(sets.into_iter().cycle()) {
        let (birds, skins) = birds(set);
        let choice = Choice {
            lively: LIVELY,
            seconds: 24.0,
            ..choice(
                seed,
                [Plot::Natural, Plot::Rest, Plot::Roam][seed as usize % 3],
            )
        };
        let with = Scene::new(&birds, &skins, &choice);
        // What the others do is a part of the plan before anybody flies away.
        let without = plan::plan(&birds, &skins, &choice, None, &[]);
        all.push((skins, with, without));
    }
    for seed in 0..6 {
        let (birds, skins) = birds(&[
            OnGround,
            InWater,
            InVegetation,
            OnStructure,
            InWater,
            OnGround,
        ]);
        let homes = homes(&birds);
        let with = on_paper(&birds, &skins, &homes, LIVELY, seed);
        let mut without = with.clone();
        for actor in &mut without.actors {
            actor.never_leaves();
        }
        all.push((skins, with, without));
    }
    all
}

/// The bird that leaves, and the only one.
fn leaver(scene: &Scene) -> &Actor {
    let mut all = scene.actors.iter().filter(|actor| actor.script.darts());
    let leaver = all.next().expect("a bird leaves");
    assert!(all.next().is_none());
    leaver
}

fn watches(actor: &Actor) -> bool {
    let mut reasons = actor.reasons.iter();
    reasons.any(|why| why.known == "Another bird flies away")
}

#[test]
fn one_bird_leaves_a_lively_picture_and_comes_back_to_its_place() {
    for (skins, scene, _) in pairs() {
        let canvas = scene.canvas();
        let bird = leaver(&scene);
        assert_eq!((bird.way, bird.ways[0]), (Way::Leave, Way::Leave));
        let [trip] = &bird.script.trips[..] else {
            panic!("it leaves once");
        };
        let at = |scene: &Scene, time: f32| {
            let time = (time - scene.begin).rem_euclid(scene.long());
            let shown = scene.at(time / scene.speed, &skins).into_iter();
            shown
                .into_iter()
                .find(|shown| scene.actors[shown.actor].bird == bird.bird)
        };
        // It is the same bird in the same place, as large, and turned to the same side.
        let [begins, ends] = trip.takes();
        let before = at(&scene, begins).expect("it is there");
        let mut stays = scene.clone();
        (stays.actors.iter_mut()).for_each(Actor::never_leaves);
        for time in [begins - 0.01, ends + 0.01] {
            let [a, b] = [&scene, &stays].map(|scene| at(scene, time).expect("it is there"));
            assert!((a.base - b.base).length() < 1e-3 * a.size, "{a:?} {b:?}");
            assert!((a.right - b.right).length() < 0.05 * a.size, "{a:?} {b:?}");
            assert!(a.pose.off(&b.pose) < 1.0, "{a:?} {b:?}");
        }
        // It is there when the film begins, and the loop closes.
        let ends_of_film = [scene.begin, scene.begin - 0.001];
        let [first, last] = ends_of_film.map(|time| at(&scene, time).unwrap());
        assert!((first.base - last.base).length() < 0.1 * first.size);
        assert!(first.pose.off(&last.pose) < 1.0);

        let (mut in_the_air, mut away) = ([0; 2], 0);
        let mut last = Some((before, Some(Point::default())));
        for k in 1..((ends - begins) / STEP) as usize {
            let now = at(&scene, begins + k as f32 * STEP);
            let Some(now) = now.filter(|now| !now.is_outside(canvas)) else {
                away += 1;
                last = None;
                continue;
            };
            in_the_air[usize::from(away > 0)] +=
                usize::from((now.base - before.base).length() > 0.1 * before.size);
            let goes = last.map(|(last, went)| {
                // It never jumps, and it is blurred whenever it is fast.
                let goes = (now.at - last.at) / now.size;
                let jump = went.map_or(0.0, |went| (goes - went).length());
                assert!(jump < 0.2, "{jump}");
                assert!(goes.length() < 0.1 || now.blur.length() > 0.0);
                assert!(now.pose.off(&last.pose) < 1.0);
                goes
            });
            last = Some((now, goes));
        }
        // People see it in the air for at most half a second each time, and it is away for a while.
        assert!(
            in_the_air.iter().all(|count| *count as f32 * STEP <= 0.5),
            "{in_the_air:?}"
        );
        assert!(away as f32 * STEP > 4.0, "{away}");
    }
}

#[test]
fn nobody_else_moves_when_a_bird_flies_away() {
    let mut watching = 0;
    for (skins, scene, without) in pairs() {
        let bird = leaver(&scene).bird;
        assert_eq!(scene.actors.len(), without.actors.len());
        let count = scene.actors.iter().filter(|actor| watches(actor)).count();
        assert!((1..=2).contains(&count), "{count}");
        watching += count;
        for k in 0..(scene.seconds / 0.1) as usize {
            let [with, without] = [&scene, &without].map(|scene| scene.at(k as f32 * 0.1, &skins));
            for (a, b) in with
                .iter()
                .flat_map(|a| without.iter().map(move |b| (a, b)))
            {
                if a.bird != b.bird || a.bird == bird {
                    continue;
                }
                let same = (a.at, a.base, a.size, a.depth) == (b.at, b.base, b.size, b.depth);
                let is_same = same && a.pose == b.pose;
                assert!(
                    is_same || watches(&scene.actors[a.actor]),
                    "{k}: {a:?} {b:?}"
                );
                // Who looks after it turns its head, but stays where it is.
                assert!(
                    (a.base - b.base).length() < 0.25 * a.size,
                    "{k}: {a:?} {b:?}"
                );
            }
        }
    }
    assert!(watching > 0);
}

#[test]
fn a_small_bird_near_the_edge_leaves_and_never_the_only_one() {
    let (birds, skins) = birds(&[OnGround; 10]);
    let all = homes(&birds);
    let of = |seed: u64| leaver(&on_paper(&birds, &skins, &all, LIVELY, seed)).bird;
    let who = Vec::from_iter((0..30).map(of));
    assert!(!who.contains(&2), "the large one: {who:?}");
    assert!(who.iter().any(|bird| *bird != who[0]), "always the same");
    let is_near_the_edge = |bird: &&usize| matches!(*bird % 5, 0 | 4);
    let count = who.iter().filter(is_near_the_edge).count();
    assert!(count > who.len() / 2, "{who:?}");

    let stay = |scene: &Scene| scene.actors.iter().all(|actor| !actor.script.darts());
    for seed in 0..5 {
        // Nobody would be left.
        assert!(stay(&on_paper(
            &birds[..1],
            &skins[..1],
            &all[..1],
            LIVELY,
            seed
        )));
        // Most pictures are calm.
        assert!(stay(&on_paper(
            &birds,
            &skins,
            &all,
            Lively::default(),
            seed
        )));
        let usual = choice(seed, Plot::Natural);
        assert!(stay(&Scene::new(&birds, &skins, &usual)));
        let alone = Choice {
            lively: LIVELY,
            ..usual
        };
        assert!(stay(&Scene::new(&birds[..1], &skins[..1], &alone)));
    }
}

/// Also those that beaker wouldn't choose, in any picture.
#[test]
fn whoever_shall_leave_does_so() {
    let (birds, skins) = birds(&[OnGround, InWater, InVegetation, OnStructure, OnGround]);
    let usual = Choice {
        seconds: 20.0,
        ..choice(3, Plot::Natural)
    };
    let scene = Scene::new(&birds, &skins, &usual);
    for actor in &scene.actors {
        assert!(actor.ways.contains(&Way::Leave), "{:?}", actor.ways);
        let wish = Wish {
            way: Some(Way::Leave),
            ..Wish::default()
        };
        let chosen = Choice {
            wishes: [(actor.bird, wish)].into(),
            ..usual.clone()
        };
        let scene = Scene::new(&birds, &skins, &chosen);
        assert_eq!(leaver(&scene).bird, actor.bird);
        // A plan also says when.
        let away = vec![[3.0, 9.0], [12.0, 17.0]];
        let journey = Journey {
            flying: None,
            away: away.clone(),
        };
        let planned = Choice {
            journeys: [(actor.bird, journey)].into(),
            ..usual.clone()
        };
        let scene = Scene::new(&birds, &skins, &planned);
        let bird = leaver(&scene);
        assert_eq!((bird.bird, bird.script.trips.len()), (actor.bird, 2));
        let events = Vec::from_iter(scene.events().into_iter().map(|(time, _)| time));
        let times = away.as_flattened();
        assert_eq!(events.len(), times.len());
        assert!(
            events.iter().zip(times).all(|(a, b)| (a - b).abs() < 0.01),
            "{events:?}"
        );

        let mut homes = homes(&birds);
        homes[actor.bird].wish = wish;
        for lively in [LIVELY, Lively::default()] {
            let scene = on_paper(&birds, &skins, &homes, lively, 1);
            assert_eq!(leaver(&scene).bird, actor.bird);
        }
    }
}

#[test]
fn a_photo_in_flight_is_used_if_there_is_one() {
    let (mut birds, skins) = birds(&[OnGround, OnGround, Flying, OnGround]);
    for bird in &mut birds[1..3] {
        bird.about.names = Some(magpie());
    }
    for seed in 0..5 {
        let choice = Choice {
            lively: LIVELY,
            ..choice(seed, Plot::Rest)
        };
        let scene = Scene::new(&birds, &skins, &choice);
        let leaves = scene
            .actors
            .iter()
            .filter(|one| !one.script.trips.is_empty());
        let leaves = Vec::from_iter(leaves.map(|one| (one.bird, one.in_flight().is_some())));
        assert_eq!(leaves, [(1, true)]);
    }
}

#[test]
fn the_same_bird_leaves_when_another_one_changes() {
    let (birds, skins) = birds(&[OnGround, InWater, OnGround, InWater, OnGround, OnGround]);
    for seed in 0..6 {
        let usual = Choice {
            lively: LIVELY,
            seconds: 20.0,
            ..choice(seed, Plot::Rest)
        };
        let scene = Scene::new(&birds, &skins, &usual);
        let bird = leaver(&scene).bird;
        for other in (0..birds.len()).filter(|other| *other != bird) {
            let wish = Wish {
                much: 0.5,
                side: Some(Side::Left),
                ..Wish::default()
            };
            let choice = Choice {
                wishes: [(other, wish)].into(),
                ..usual.clone()
            };
            let now = scene.fill(&birds, &skins, &choice);
            assert_eq!(leaver(&now).bird, bird);
            let times = |scene: &Scene| leaver(scene).script.trips[0].takes();
            assert_eq!(times(&now), times(&scene));
        }
        // Until somebody wants it to stay.
        let wish = Wish {
            way: Some(Way::Drift),
            ..Wish::default()
        };
        let way = leaver(&scene).ways.iter().find(|way| **way != Way::Leave);
        let wish = Wish {
            way: way.copied(),
            ..wish
        };
        let choice = Choice {
            wishes: [(bird, wish)].into(),
            ..usual
        };
        let now = scene.fill(&birds, &skins, &choice);
        assert!(leaver(&now).bird != bird);
    }
}
