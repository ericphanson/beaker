//! Where the joints of a bird are.

mod common;

use beaker_animation::{Fix, Joint, Limb, Rig};
use beaker_collage::geometry::Point;
use beaker_collage::joints::{Joints, Mark};
use beaker_collage::traits::{Flight, Gait, Life, Traits};
use beaker_collage::Source;
use beaker_collage::{made_up, About, Bird, Names};
use common::{flier, mark, wader, with_joints};

#[test]
fn joints_are_where_they_were_drawn() {
    for bird in made_up::birds(16) {
        let rig = Rig::of(&bird);
        let (head, size) = bird.head.unwrap();
        let found = rig.head.unwrap();
        assert!((found.middle - head).length() < 0.3 * size);
        assert!((found.neck - rig.body).length() < (found.middle - rig.body).length());
        // The tail points away from the head, and the legs point down.
        if let Some(tail) = rig.tail {
            assert!((tail.to - rig.body).dot(found.middle - rig.body) < 0.0);
        }
        assert!(rig.legs.iter().all(|leg| leg.foot.y > leg.hip.y));
    }
}

#[test]
fn joints_that_cannot_be_right_are_not_used() {
    let (bird, joints) = wader();
    let rig = |change: fn(&mut Joints)| {
        let bird = with_joints(&bird, |own| {
            *own = joints;
            change(own);
        });
        Rig::of(&bird)
    };
    assert_eq!(rig(|_| {}).legs.len(), 2);
    let is_apart = |rig: Rig| match &rig.legs[..] {
        [one, other] => (one.foot - other.foot).length() > 0.2,
        _ => false,
    };
    // Both legs in one place. The outline shows where the other one is only if its foot was seen, too.
    assert_eq!(rig(|own| own.legs[1] = own.legs[0]).legs.len(), 1);
    // The foot is known, and the place where the leg begins is not.
    assert!(is_apart(rig(|own| own.legs[1][0].seen = -1.0)));
    assert_eq!(rig(|own| own.legs[1][2].seen = -1.0).legs.len(), 1);
    assert_eq!(rig(|own| own.legs[1][2].at.y = 700.0).legs.len(), 1);
    let ankles = rig(|own| own.legs[1][1].at.x = 40.0).legs;
    let ankles = Vec::from_iter(ankles.iter().map(|leg| leg.ankle.is_some()));
    assert_eq!(ankles, [true, false]);
    assert_eq!(rig(|own| own.tail.sure = 0.5).tail, None);
    // The neck is always somewhere.
    assert!(rig(|own| own.neck.sure = 0.2).head.is_some());
}

#[test]
fn one_certain_wing_is_enough_to_believe_in_the_other() {
    let bird = flier();
    let known = bird.about.joints.unwrap();
    // How many tips of wings are exactly where the detector has found them.
    let count = |sure: [f32; 2]| {
        let bird = with_joints(&bird, |joints| {
            *joints = known;
            for (wing, sure) in joints.wings.iter_mut().zip(sure) {
                wing[1].sure = sure;
            }
        });
        let found = known.wings.map(|[.., tip]| bird.to_units(tip.at));
        let rig = Rig::of(&bird);
        let is_found = |tip: Point| found.iter().any(|at| (*at - tip).length() < 1e-4);
        rig.wings.iter().filter(|wing| is_found(wing.tip)).count()
    };
    assert_eq!(count([0.9, 0.4]), 2);
    assert_eq!(count([0.4, 0.9]), 2);
    assert_eq!(count([0.9, 0.3]), 1);
    assert_eq!(count([0.4, 0.4]), 0);
}

#[test]
fn legs_in_the_air_have_bones_and_stay_still() {
    let wings = flier().about.joints.unwrap();
    let legs = |seen: f32, is_flying: bool| {
        let mut bird = with_joints(&flier(), |joints| {
            *joints = wings;
            // They point backward, and the detector isn't sure that they can be seen.
            let neck = wings.neck.at;
            joints.legs[0] = [(0.0, 25.0), (15.0, 40.0), (38.0, 43.0)].map(|(x, y)| Mark {
                seen,
                ..mark(neck.x + x, neck.y + y)
            });
        });
        if !is_flying {
            bird.about.pose = Some(beaker_collage::pose::Pose::OnGround);
            bird.about.joints.as_mut().unwrap().wings = Default::default();
        }
        let rig = Rig::of(&bird);
        let bones = rig.bones();
        let count = bones.iter().filter(|bone| bone.limb == Limb::Leg(0));
        (rig.legs.len(), count.count())
    };
    assert_eq!(legs(-1.0, true), (0, 1));
    assert_eq!(legs(-1.5, true), (0, 0));
    assert_eq!(legs(-1.0, false), (0, 0));
}

#[test]
fn heavy_birds_beat_their_wings_more_slowly() {
    let of = |mass: Option<f32>| {
        let bird = flier();
        let traits = mass.map(|mass| Traits {
            mass,
            wing: 300.0,
            company: 0.0,
            life: Life::Mixed,
            gait: Gait::Walks,
            flight: Flight::Flaps,
            is_nocturnal: false,
            diet: None,
            foraging: None,
            habitat: None,
            migration: None,
        });
        let about = About {
            names: Some(Names {
                traits,
                ..Names::default()
            }),
            ..bird.about.clone()
        };
        let rig = Rig::of(&Bird::new(bird.pixels.as_ref().clone(), about).unwrap());
        let (rate, reason) = rig.pace();
        assert_eq!(rate, rig.beats());
        (rate, reason.from, reason.known)
    };
    let [wren, crow, swan] = [9.0, 500.0, 9000.0].map(|mass| of(Some(mass)));
    assert!(wren.0 > crow.0 + 0.3 && crow.0 > swan.0 + 0.1);
    assert_eq!(
        [wren.2, crow.2, swan.2],
        [
            "Small bird, 9 g",
            "Medium-sized bird, 500 g",
            "Large bird, 9.0 kg"
        ]
    );
    assert_eq!([wren.1, swan.1], [Source::Species; 2]);
    // Otherwise the wings in the photo decide.
    assert_eq!(of(None).1, Source::Photo);
}

#[test]
fn joints_stay_on_a_smaller_picture() {
    let mut bird = flier();
    let tip = |bird: &Bird| bird.to_units(bird.about.joints.unwrap().wings[1][2].at);
    let before = tip(&bird);
    assert!(
        (before.x
            - bird
                .outline
                .extremes
                .iter()
                .map(|p| p.x)
                .fold(0.0, f32::max))
        .abs()
            < 0.1
    );
    bird.shrink(2.0);
    assert!((tip(&bird) - before).length() < 0.02);
}

#[test]
fn bones_say_who_has_found_them() {
    let (bird, joints) = wader();
    // The detector has found them, but not what a person has moved or what was only guessed.
    let source = |bird: &Bird, fix: &Fix, joint| Rig::corrected(bird, fix).source(joint);
    let mut fix = Fix::default();
    assert_eq!(source(&bird, &fix, Joint::Foot(0)), Source::Photo);
    fix.set(Joint::Foot(0), bird.to_units(joints.legs[0][2].at));
    assert_eq!(source(&bird, &fix, Joint::Foot(0)), Source::Person);
    let mut about = bird.about.clone();
    about.joints = None;
    let bird = Bird::new(bird.pixels.as_ref().clone(), about).unwrap();
    let guessed = Rig::of(&bird).bones();
    let ends = guessed.iter().flat_map(|bone| bone.ends);
    let ends = ends.filter(|end| end.joint != Joint::Head);
    assert!(ends.into_iter().all(|end| end.from == Source::Outline));
}
