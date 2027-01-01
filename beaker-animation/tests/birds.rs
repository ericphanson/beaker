//! Birds that are drawn instead of photographed, because their joints are known.

use beaker_animation::draw::Puppet;
use beaker_animation::gif::{Colors, Film};
use beaker_animation::{Act, Bone, Fix, Joint, Limb, Moves, Pose, Rig, Skin, Source, Takeoff};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::joints::{Joints, Mark};
use beaker_collage::traits::{Flight, Gait, Life, Traits};
use beaker_collage::{made_up, About, Bird, Finish, Names, Part, Place};

fn skin(bird: &Bird) -> Skin {
    let bounds = Place::new(0, Point::default(), 1.0).bounds(bird);
    Skin::new(bird, Rig::of(bird), &bounds.grown(0.1))
}

/// Where a point of the bird goes.
fn moved(skin: &Skin, from: Point, pose: &Pose) -> Point {
    let away = |k: &usize| (skin.rest[*k] - from).length();
    let nearest = (0..skin.rest.len()).min_by(|a, b| away(a).total_cmp(&away(b)));
    let nearest = nearest.unwrap();
    skin.bent(pose)[nearest] - skin.rest[nearest]
}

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
fn without_a_pose_a_bird_is_as_in_its_photo() {
    for bird in made_up::birds(8) {
        let skin = skin(&bird);
        let bent = skin.bent(&Pose::default());
        let off = bent.iter().zip(&skin.rest).map(|(a, b)| (*a - *b).length());
        assert!(off.fold(0.0, f32::max) < 1e-4);
    }
}

#[test]
fn the_head_moves_and_the_feet_stay() {
    let mut legs = 0;
    for bird in made_up::birds(16) {
        let skin = skin(&bird);
        let bill = bird
            .about
            .bill
            .map(|bill| bird.to_units(bill.area.center()));
        if let Some(bill) = bill.filter(|_| !bird.looks_at_us()) {
            let nod = Pose {
                nod: 12.0,
                ..Pose::default()
            };
            assert!(moved(&skin, bill, &nod).length() > 0.05);
            assert!(moved(&skin, skin.rig.body, &nod).length() < 0.03);
        }
        let crouch = Pose {
            crouch: 0.1,
            ..Pose::default()
        };
        for leg in &skin.rig.legs {
            legs += 1;
            assert!(moved(&skin, leg.foot, &crouch).length() < 0.03);
        }
        assert!(moved(&skin, skin.rig.body, &crouch).y > 0.09);
    }
    assert!(legs > 8);
}

#[test]
fn a_piece_that_is_apart_keeps_its_shape() {
    for bird in made_up::birds(8) {
        // A foot below the bird, without the leg in between.
        let (width, height) = bird.pixels.dimensions();
        let (left, top) = (width / 3, height + height / 10);
        let (wide, high) = (width / 3, height / 6);
        let mut pixels = RgbaImage::new(width, top + high);
        for (x, y, pixel) in bird.pixels.enumerate_pixels() {
            pixels.put_pixel(x, y, *pixel);
        }
        for (x, y) in (0..wide).flat_map(|x| (0..high).map(move |y| (x, y))) {
            pixels.put_pixel(left + x, top + y, Rgba([90, 70, 60, 255]));
        }
        let bird = Bird::new(pixels, bird.about.clone()).unwrap();
        let skin = skin(&bird);
        let corner = |x: u32, y: u32| bird.to_units(Point::new(x as f32, y as f32));
        let (from, to) = (corner(left, top), corner(left + wide, top + high));
        let is_foot = |p: &Point| (from.x..to.x).contains(&p.x) && (from.y..to.y).contains(&p.y);
        let foot = Vec::from_iter((0..skin.rest.len()).filter(|&k| is_foot(&skin.rest[k])));
        assert!(foot.len() > 8);
        let bent = skin.bent(&Pose {
            nod: 12.0,
            tail: 14.0,
            crouch: 0.07,
            lean: 4.0,
            ..Pose::default()
        });
        for (&a, &b) in foot.iter().zip(&foot[1..]) {
            let before = (skin.rest[a] - skin.rest[b]).length();
            let after = (bent[a] - bent[b]).length();
            assert!((after - before).abs() <= 0.02 * before, "{before} {after}");
        }
    }
}

/// A pelican at rest has its bill on its breast, so the head is right beside the body.
#[test]
fn a_bill_on_the_breast_does_not_tear_the_picture() {
    let is_in = |x: f32, y: f32| {
        let body = ((x - 200.0) / 70.0).powi(2) + ((y - 290.0) / 100.0).powi(2) < 1.0;
        let head = (x - 200.0).powi(2) + (y - 130.0).powi(2) < 45.0 * 45.0;
        let neck = (180.0..210.0).contains(&x) && (130.0..290.0).contains(&y);
        let bill = (228.0..243.0).contains(&x) && (130.0..300.0).contains(&y);
        body || head || neck || bill
    };
    let color = |x, y| Rgba([90, 80, 70, if is_in(x as f32, y as f32) { 255 } else { 0 }]);
    let part = |left, top, right, bottom| Part {
        area: Rect {
            left,
            top,
            right,
            bottom,
        },
        confidence: 0.9,
    };
    let about = About {
        head: Some(part(155.0, 85.0, 245.0, 300.0)),
        eyes: vec![part(205.0, 115.0, 215.0, 125.0)],
        bill: Some(part(228.0, 140.0, 243.0, 300.0)),
        head_angle: Some(80.0),
        body_angle: Some(270.0),
        ..About::default()
    };
    let bird = Bird::new(RgbaImage::from_fn(400, 420, color), about).unwrap();
    let skin = skin(&bird);
    for nod in [-16.0, 18.0] {
        let bent = skin.bent(&Pose {
            nod,
            ..Pose::default()
        });
        let edges = skin
            .triangles
            .iter()
            .flat_map(|[a, b, c]| [[a, b], [b, c], [c, a]]);
        let edges = edges.map(|edge| edge.map(|k| *k as usize));
        let is_in = |edge: &[usize; 2]| {
            edge.iter()
                .all(|k| bird.outline.distance(skin.rest[*k]) < 0.0)
        };
        let apart = edges
            .filter(is_in)
            .map(|[a, b]| (bent[a] - bent[b]).length() - (skin.rest[a] - skin.rest[b]).length());
        let apart = apart.fold(0.0, f32::max);
        assert!(
            (0.01..0.06).contains(&apart),
            "{apart} units with {nod} degrees"
        );
    }
}

#[test]
fn a_loop_ends_as_it_began_and_never_folds_a_bird() {
    let birds = [made_up::birds(12), vec![wader().0, flier()]].concat();
    for (seed, bird) in birds.iter().enumerate() {
        let skin = skin(bird);
        let moves = Moves {
            hop: 1.0,
            ..Moves::default()
        };
        let act = Act::new(&skin.rig, moves, 5.0, seed as u64);
        let (first, last) = (act.pose(0.0), act.pose(4.9999));
        assert!((first.nod - last.nod).abs() < 0.01 && (first.breath - last.breath).abs() < 1e-3);
        assert_eq!(
            first,
            Act::new(&skin.rig, moves, 5.0, seed as u64).pose(0.0)
        );
        // Between the head and the back, there may be folds in the air.
        let is_on_bird = |k: &u32| bird.outline.distance(skin.rest[*k as usize]) < 0.0;
        let on_bird = skin.triangles.iter().filter(|t| t.iter().all(is_on_bird));
        let on_bird = Vec::from_iter(on_bird);
        for frame in 0..50 {
            let mut pose = act.pose(frame as f32 / 10.0);
            // A closed eye is nearly flat.
            pose.blink = 0.0;
            let at = skin.bent(&pose);
            for triangle in &on_bird {
                let [a, b, c] = triangle.map(|k| at[k as usize]);
                let (u, v) = (b - a, c - a);
                assert!(
                    u.x * v.y - u.y * v.x > 0.0,
                    "bird {seed}, frame {frame}: {pose:?}"
                );
            }
        }
    }
}

#[test]
fn birds_that_idle_do_not_move_alike() {
    const BIRDS: usize = 12;
    let rig = Rig::of(&wader().0);
    let acts = (0..BIRDS as u64).map(|seed| Act::new(&rig, Moves::default(), 6.0, seed));
    let acts = Vec::from_iter(acts);
    let poses = |time: f32| Vec::from_iter(acts.iter().map(|act| act.pose(time)));
    let mut turns = [0; BIRDS];
    for frame in 0..149 {
        let time = frame as f32 / 25.0;
        let (now, next) = (poses(time), poses(time + 0.04));
        let is_turning = |k: &usize| (now[*k].turn - next[*k].turn).abs() > 1.0;
        let turning = Vec::from_iter((0..BIRDS).filter(is_turning));
        assert!(turning.len() <= BIRDS / 2, "{turning:?} turn at {time}");
        turning.iter().for_each(|k| turns[*k] += 1);
        let leans = now.iter().map(|pose| pose.lean).fold(0.0, f32::max);
        assert!(leans < 6.0);
    }
    // Each of them looks around, and some do so more often than others.
    let [least, most] = [turns.iter().min(), turns.iter().max()];
    assert!(
        least > Some(&0) && 2 * most.unwrap() >= 3 * least.unwrap(),
        "{turns:?}"
    );
}

#[test]
fn a_gif_shows_the_frames() {
    let bird = &made_up::birds(1)[0];
    let place = Place::new(0, Point::new(100.0, 100.0), 60.0);
    let puppet = Puppet::new(bird, Rig::of(bird), place, 60.0, &Finish::default());
    let frame = |nod: f32| {
        let mut canvas = RgbaImage::from_pixel(200, 200, Rgba([210, 225, 235, 255]));
        puppet.draw(
            &mut canvas,
            &Pose {
                nod,
                ..Pose::default()
            },
        );
        canvas
    };
    let frames = [frame(0.0), frame(10.0), frame(10.0), frame(-10.0)];
    let mut film = Film::new(Vec::new(), [200, 200], 5, Colors::of(&frames)).unwrap();
    for frame in &frames {
        film.add(frame).unwrap();
    }
    let bytes = film.finish().unwrap();

    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = options.read_info(&bytes[..]).unwrap();
    let mut shown = RgbaImage::new(200, 200);
    let mut delays = Vec::new();
    let expected = [&frames[0], &frames[1], &frames[3]];
    while let Some(part) = decoder.read_next_frame().unwrap() {
        for (k, pixel) in part.buffer.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (
                k as u32 % u32::from(part.width),
                k as u32 / u32::from(part.width),
            );
            if pixel[3] > 0 {
                let color = Rgba([pixel[0], pixel[1], pixel[2], 255]);
                shown.put_pixel(u32::from(part.left) + x, u32::from(part.top) + y, color);
            }
        }
        let off = shown.pixels().zip(expected[delays.len()].pixels());
        let off = off.map(|(a, b)| {
            (0..3)
                .map(|k| u32::from(a.0[k].abs_diff(b.0[k])))
                .sum::<u32>()
        });
        assert!(off.sum::<u32>() / (200 * 200 * 3) < 5);
        delays.push(part.delay);
    }
    // Two equal frames become one that is shown for longer.
    assert_eq!(delays, [5, 10, 5]);
}

#[test]
fn a_skin_is_the_same_after_it_was_sent() {
    for bird in [&made_up::birds(1)[0], &wader().0, &flier()] {
        let skin = skin(bird);
        let text = serde_json::to_string(&skin).unwrap();
        assert!(text.len() < 5000, "{} bytes", text.len());
        let lists = skin.lists();
        let sent: Skin = serde_json::from_str(&text).unwrap();
        assert!(sent.clone().with_lists(&lists[..lists.len() / 9]).is_none());
        let sent = sent.with_lists(&lists).unwrap();
        let pose = Pose {
            nod: 9.0,
            blink: 0.5,
            lean: 2.0,
            crouch: 0.05,
            wings: [0.8, 0.4],
            beat: 0.9,
            ..Pose::default()
        };
        assert_eq!(sent.bent(&pose), skin.bent(&pose));
        assert_eq!(sent.triangles, skin.triangles);
    }
}

#[test]
fn bones_move_with_the_picture() {
    let (bird, joints) = wader();
    let skin = skin(&bird);
    let still = skin.bones(&Pose::default());
    let limbs = |bones: &[Bone]| Vec::from_iter(bones.iter().map(|bone| bone.limb));
    assert_eq!(still, skin.rig.bones());
    assert!(limbs(&still).contains(&Limb::Neck) && limbs(&still).contains(&Limb::Leg(1)));
    let pose = Pose {
        swing: [20.0, -20.0],
        ..Pose::default()
    };
    let moved = skin.bones(&pose);
    assert_eq!(limbs(&moved), limbs(&still));
    for (before, after) in still.iter().zip(&moved) {
        let [from, to] = [0, 1].map(|k| (after.ends[k].at - before.ends[k].at).length());
        match before.limb {
            Limb::Leg(k) => {
                let foot = skin.foot(k, &pose).unwrap();
                let end = after.ends[1];
                assert!(end.joint != Joint::Foot(k) || (end.at - foot).length() < 0.03);
            }
            Limb::Tail => assert!(from.max(to) < 0.05),
            _ => {}
        }
    }
    // The head turns around the neck.
    let other = self::skin(&made_up::birds(1)[0]);
    let nod = Pose {
        nod: 15.0,
        ..Pose::default()
    };
    let neck = |pose: &Pose| {
        let bones = other.bones(pose);
        let neck = bones.iter().find(|bone| bone.limb == Limb::Neck);
        neck.unwrap().ends.map(|end| end.at)
    };
    let (before, after) = (neck(&Pose::default()), neck(&nod));
    let [neck, head] = [0, 1].map(|k| (after[k] - before[k]).length());
    assert!(neck < 0.05 && head > 0.05, "{neck} {head}");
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

#[test]
fn a_corrected_joint_is_where_it_was_put() {
    let mut feet = 0;
    for bird in made_up::birds(12) {
        let found = Rig::of(&bird);
        assert_eq!(Rig::corrected(&bird, &Fix::default()), found);
        for (joint, at) in found.joints() {
            let to = match joint {
                Joint::TailTip => found.body + (at - found.body) * 1.1,
                _ => at + Point::new(0.05, 0.02),
            };
            let mut fix = Fix::default();
            fix.set(joint, Point::default());
            fix.set(joint, to);
            let rig = Rig::corrected(&bird, &fix);
            let now = rig.joints().into_iter().find(|(own, _)| *own == joint);
            assert_eq!(now, Some((joint, to)));
            assert_eq!(
                (rig.head.is_some(), rig.body),
                (found.head.is_some(), found.body)
            );
            if matches!(joint, Joint::Foot(_)) {
                feet += 1;
                // The mesh holds the foot where it is now.
                let bounds = Place::new(0, Point::default(), 1.0).bounds(&bird);
                let skin = Skin::new(&bird, rig, &bounds.grown(0.1));
                let crouch = Pose {
                    crouch: 0.1,
                    ..Pose::default()
                };
                assert!(moved(&skin, to, &crouch).length() < 0.05);
            }
        }
        // A tail in the body is none, and a bird in the air has neither tail nor legs that move.
        let mut fix = Fix::default();
        fix.set(Joint::TailTip, found.body);
        assert_eq!(Rig::corrected(&bird, &fix).tail, None);
        fix.is_flying = Some(true);
        let joints = Rig::corrected(&bird, &fix).joints();
        assert!(joints
            .iter()
            .all(|(one, _)| matches!(one, Joint::Neck | Joint::Body)));
    }
    assert!(feet > 6);
}

fn mark(x: f32, y: f32) -> Mark {
    Mark {
        at: Point::new(x, y),
        seen: 1.0,
        sure: 0.9,
    }
}

/// The bird with joints at these places of its picture.
fn with_joints(bird: &Bird, change: impl Fn(&mut Joints)) -> Bird {
    let mut bird = bird.clone();
    let mut joints = Joints::default();
    change(&mut joints);
    bird.about.joints = Some(joints);
    bird
}

/// A wader on two long legs.
fn wader() -> (Bird, Joints) {
    wader_on([180.0, 230.0])
}

/// The same with its feet at these places.
fn wader_on(feet: [f32; 2]) -> (Bird, Joints) {
    let leg = |k: usize, y: f32| {
        let hip = [180.0, 230.0][k];
        hip + (feet[k] - hip) * (y - 180.0) / 165.0
    };
    let is_in = |x: f32, y: f32| {
        let body = ((x - 200.0) / 110.0).powi(2) + ((y - 120.0) / 60.0).powi(2) < 1.0;
        let head = (x - 320.0).powi(2) + (y - 60.0).powi(2) < 30.0 * 30.0;
        let tail = (40.0..110.0).contains(&x) && (110.0..135.0).contains(&y);
        let legs = [0, 1].map(|k| (x - leg(k, y)).abs() < 7.0 && (120.0..350.0).contains(&y));
        body || head || tail || legs.contains(&true)
    };
    let color = |x, y| Rgba([90, 80, 70, if is_in(x as f32, y as f32) { 255 } else { 0 }]);
    let part = |left, top, right, bottom| Part {
        area: Rect {
            left,
            top,
            right,
            bottom,
        },
        confidence: 0.9,
    };
    let about = About {
        head: Some(part(290.0, 30.0, 350.0, 90.0)),
        eyes: vec![part(323.0, 50.0, 331.0, 58.0)],
        head_angle: Some(0.0),
        body_angle: Some(-10.0),
        joints: Some(Joints {
            bill: mark(350.0, 60.0),
            neck: mark(290.0, 90.0),
            tail_base: mark(105.0, 122.0),
            tail: mark(42.0, 122.0),
            legs: [0, 1].map(|k| [180.0, 260.0, 345.0].map(|y| mark(leg(k, y), y))),
            wings: Default::default(),
        }),
        ..About::default()
    };
    let bird = Bird::new(RgbaImage::from_fn(400, 360, color), about).unwrap();
    let joints = bird.about.joints.unwrap();
    (bird, joints)
}

#[test]
fn legs_bend_at_the_ankles() {
    let (bird, joints) = wader();
    let skin = skin(&bird);
    let rig = &skin.rig;
    assert_eq!(rig.head.unwrap().neck, bird.to_units(joints.neck.at));
    assert_eq!(rig.tail.unwrap().to, bird.to_units(joints.tail.at));
    assert_eq!(rig.legs.len(), 2);
    let crouch = Pose {
        crouch: 0.07,
        ..Pose::default()
    };
    for leg in &rig.legs {
        let ankle = moved(&skin, leg.ankle.unwrap(), &crouch);
        assert!(ankle.x < -0.05, "backward: {ankle:?}");
        assert!(moved(&skin, leg.foot, &crouch).length() < 0.03);
        assert!((moved(&skin, leg.hip, &crouch).y - 0.07).abs() < 0.02);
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
fn a_foot_that_carries_the_bird_stays_on_the_ground() {
    let (bird, joints) = wader();
    let skin = |change: fn(&mut Joints)| {
        let bird = with_joints(&bird, |own| {
            *own = joints;
            change(own);
        });
        skin(&bird)
    };
    let walker = skin(|_| {});
    let at = |turns: f32| {
        let (pose, by) = walker.walk(turns).expect("it has two legs");
        let feet = [0, 1].map(|leg| walker.foot(leg, &pose).unwrap() + by);
        // The vertices are where `foot` says.
        let bent = walker.bent(&pose);
        for (leg, foot) in feet.iter().enumerate() {
            let rest = walker.rig.legs[leg].foot;
            let is_near = |k: &usize| (walker.rest[*k] - rest).length() < 0.04;
            let near = (0..bent.len()).filter(is_near);
            let away = near.map(|k| (bent[k] - walker.rest[k] + rest + by - *foot).length());
            assert!(away.fold(f32::INFINITY, f32::min) < 0.03, "{turns} {leg}");
        }
        (feet, by)
    };
    for half in 0..4 {
        let carrying = half % 2;
        let ([start, end], middle) = (
            [0.01, 0.49].map(|part| at(half as f32 / 2.0 + part)),
            at(half as f32 / 2.0 + 0.25),
        );
        for (feet, _) in [&end, &middle] {
            assert!(
                (feet[carrying] - start.0[carrying]).length() < 1e-3,
                "{half}"
            );
        }
        // The other one goes forward, and is higher on the way.
        let others = [&start, &middle, &end].map(|(feet, _)| feet[1 - carrying]);
        assert!(others[0].x + 0.2 < others[2].x);
        assert!(others[1].y + 0.05 < others[0].y.min(others[2].y));
        assert!(start.1.x + 0.1 < end.1.x);
    }
    let one_leg = skin(|own| own.legs[1][2].seen = -1.0);
    assert!(one_leg.walk(0.0).is_none());
    assert_eq!(one_leg.stride(), 0.0);
    let known = [&walker, &one_leg].map(|skin| skin.walks.known.as_str());
    assert_eq!(known, ["Both legs are visible", "Only one leg found"]);
}

#[test]
fn legs_that_touch_can_pass_each_other() {
    // The feet touch, or one leg is in front of the other.
    for feet in [[200.0, 212.0], [225.0, 185.0]] {
        let (bird, _) = wader_on(feet);
        let skin = skin(&bird);
        assert_eq!(skin.walks.known, "Both legs are visible", "{feet:?}");
        assert!(skin.stride() > 0.9);
        let sides = |at: &[Point], [a, b, c]: [u32; 3]| {
            [(a, b), (b, c), (c, a)].map(|(k, next)| (at[k as usize] - at[next as usize]).length())
        };
        // Nothing is stretched between them.
        for turns in [0.0, 0.25, 0.5, 0.75] {
            let (pose, _) = skin.walk(turns).unwrap();
            let bent = skin.bent(&pose);
            for triangle in &skin.triangles {
                for (now, rest) in sides(&bent, *triangle)
                    .iter()
                    .zip(sides(&skin.rest, *triangle))
                {
                    assert!(*now < 2.5 * rest + 0.01, "{feet:?} {turns} {now} {rest}");
                }
            }
        }
        // Without a pose, the whole bird is there.
        let is_covered = |at: Point| {
            skin.triangles.iter().any(|triangle| {
                let [a, b, c] = triangle.map(|k| skin.rest[k as usize] - at);
                let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
                let turns = [cross(a, b), cross(b, c), cross(c, a)];
                turns.iter().all(|turn| *turn >= -1e-6) || turns.iter().all(|turn| *turn <= 1e-6)
            })
        };
        let pixels = bird.pixels.enumerate_pixels().step_by(7);
        for (x, y, _) in pixels.filter(|(_, _, pixel)| pixel.0[3] > 0) {
            let at = bird.to_units(Point::new(x as f32 + 0.5, y as f32 + 0.5));
            assert!(is_covered(at), "{feet:?} {x} {y}");
        }
    }
}

#[test]
fn a_bird_can_glide_between_two_beats() {
    let bird = flier();
    let skin = skin(&bird);
    let farthest = |strength: f32| {
        let mut pose = Pose::default();
        pose.flap(0.25, strength);
        let bent = skin.bent(&pose);
        let moved = bent.iter().zip(&skin.rest).map(|(a, b)| (*a - *b).length());
        moved.fold(0.0, f32::max)
    };
    assert_eq!(farthest(0.0), 0.0);
    assert!(farthest(0.5) > 0.05);
    assert!(farthest(1.0) > 1.5 * farthest(0.5));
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
fn wings_beat_a_few_times_and_then_hold_still() {
    let rig = Rig::of(&flier());
    let still = |act: &Act| {
        let frames = (0..150).map(|frame| act.pose(act.seconds * frame as f32 / 150.0));
        frames.filter(|pose| pose.wings == [0.0; 2]).count() as f32 / 150.0
    };
    for seed in 0..4 {
        let act = Act::new(&rig, Moves::default(), 6.0, seed);
        assert!((0.1..0.6).contains(&still(&act)), "{}", still(&act));
        let [first, last] = [0.0, 5.9999].map(|time| act.pose(time).wings);
        assert!((first[0] - last[0]).abs() < 0.01 && (first[1] - last[1]).abs() < 0.01);
    }
    // There is no time for a glide in a short loop.
    let short = Act::new(&rig, Moves::default(), 1.5, 1);
    assert_eq!(still(&short), 0.0);
}

#[test]
fn what_somebody_switches_off_is_the_reason() {
    let skin = skin(&flier());
    let act = |moves| {
        let act = Act::new(&skin.rig, moves, 6.0, 1);
        let beats = (0..60).any(|k| act.pose(0.1 * k as f32).beat > 0.0);
        let has = |from| act.reasons.iter().any(|reason| reason.from == from);
        (beats, has(Source::Person))
    };
    assert_eq!(act(Moves::default()), (true, false));
    let off = Moves {
        wings: 0.0,
        ..Moves::default()
    };
    assert_eq!(act(off), (false, true));
}

#[test]
fn what_is_known_about_a_bird_changes_its_motion_and_the_reason() {
    type Change = fn(&mut About);
    let person = Fix {
        is_flying: Some(false),
        ..Fix::default()
    };
    let none = Fix::default();
    let changes: [(&str, &Fix, Change, bool, bool); 5] = [
        ("Flying", &none, |_| {}, true, true),
        ("Spread wings", &none, |about| about.pose = None, true, true),
        // Its wings would pull along the other bird.
        (
            "Overlaps another bird",
            &none,
            |about| about.others = 1,
            true,
            false,
        ),
        (
            "In water",
            &none,
            |about| {
                about.pose = Some(beaker_collage::pose::Pose::InWater);
                about.joints = None;
            },
            false,
            false,
        ),
        ("Sitting", &person, |_| {}, false, false),
    ];
    let bird = flier();
    let all = changes.map(|(known, ..)| known);
    for (known, fix, change, flies, beats) in changes {
        let mut about = bird.about.clone();
        change(&mut about);
        let bird = Bird::new(bird.pixels.as_ref().clone(), about).unwrap();
        let area = Place::new(0, Point::default(), 1.0).bounds(&bird);
        let skin = Skin::new(&bird, Rig::corrected(&bird, fix), &area.grown(0.1));
        let act = Act::new(&skin.rig, Moves::default(), 6.0, 1);
        let reasons = Vec::from_iter(skin.reasons().into_iter().chain(act.reasons.clone()));
        let is_there = |known: &str| reasons.iter().any(|reason| reason.known == known);
        assert!(is_there(known), "{known}: {reasons:?}");
        assert_eq!(
            is_there("Flying") || is_there("Spread wings"),
            flies,
            "{known}"
        );
        for other in all.into_iter().skip(2).filter(|other| *other != known) {
            assert!(!is_there(other), "{known}: {reasons:?}");
        }
        let says_so = reasons
            .iter()
            .any(|reason| reason.so.starts_with("Beats its wings"));
        let wings = Pose {
            wings: [1.0; 2],
            beat: 1.0,
            ..Pose::default()
        };
        let moves = (0..60).any(|k| act.pose(0.1 * k as f32).beat > 0.0);
        assert_eq!(
            (says_so, moves && skin.bent(&wings) != skin.rest),
            (beats, beats),
            "{known}"
        );
        assert_eq!(skin.rig.is_flying, flies, "{known}");
    }
}

/// A bird that flies away from the camera, with wings to both sides.
fn flier() -> Bird {
    let is_in = |x: f32, y: f32| {
        let body = ((x - 300.0) / 40.0).powi(2) + ((y - 150.0) / 45.0).powi(2) < 1.0;
        let wings = (y - 140.0).abs() < 22.0 * (1.0 - ((x - 300.0) / 290.0).powi(4));
        body || wings
    };
    let color = |x, y| Rgba([90, 80, 70, if is_in(x as f32, y as f32) { 255 } else { 0 }]);
    let part = Part {
        area: Rect {
            left: 280.0,
            top: 100.0,
            right: 320.0,
            bottom: 140.0,
        },
        confidence: 0.9,
    };
    let wing = |side: f32| [40.0, 150.0, 280.0].map(|x| mark(300.0 + side * x, 140.0));
    let about = About {
        head: Some(part),
        body_angle: Some(-90.0),
        pose: Some(beaker_collage::pose::Pose::Flying),
        joints: Some(Joints {
            neck: mark(300.0, 135.0),
            tail_base: mark(300.0, 170.0),
            tail: mark(300.0, 192.0),
            wings: [wing(-1.0), wing(1.0)],
            ..Joints::default()
        }),
        ..About::default()
    };
    Bird::new(RgbaImage::from_fn(600, 260, color), about).unwrap()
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
fn both_wings_beat_and_the_body_stays() {
    let bird = flier();
    let known = bird.about.joints.unwrap();
    // The outline shows where the other wing is.
    let one = with_joints(&bird, |own| {
        *own = known;
        own.wings[1][1].sure = 0.1;
    });
    let none = with_joints(&one, |own| {
        *own = one.about.joints.unwrap();
        own.wings[0][2].sure = 0.1;
    });
    for bird in [&bird, &one, &none] {
        let skin = skin(bird);
        assert!(skin.rig.is_flying && skin.rig.flaps && skin.rig.wings.len() == 2);
        for (wave, is_up) in [(1.0, true), (-1.0, false)] {
            let pose = Pose {
                wings: [wave; 2],
                beat: 1.0,
                ..Pose::default()
            };
            for wing in &skin.rig.wings {
                let tip = moved(&skin, wing.tip, &pose);
                assert!(tip.y.abs() > 0.3 && (tip.y < 0.0) == is_up, "{tip:?}");
                let wrist = moved(&skin, wing.wrist, &pose);
                assert!((wrist.y < 0.0) == is_up && wrist.length() < 0.7 * tip.length());
            }
            assert!(moved(&skin, skin.rig.body, &pose).length() < 0.03);
        }
    }
    // Wings that are hidden do not beat.
    let hidden = with_joints(&bird, |own| {
        *own = known;
        for wing in &mut own.wings {
            wing[0].seen = -3.0;
        }
    });
    let rig = Rig::of(&hidden);
    assert!(rig.is_flying && !rig.flaps);
    let act = Act::new(&rig, Moves::default(), 4.0, 1);
    assert!((0..40).all(|k| act.pose(k as f32 / 10.0).beat == 0.0));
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

/// An owl has a large head right on its body, so the middle of the body can be exactly at the edge of the head.
#[test]
fn a_nod_moves_only_the_head_if_it_lies_on_the_body() {
    let part = |left, top, right, bottom| Part {
        area: Rect {
            left,
            top,
            right,
            bottom,
        },
        confidence: 0.9,
    };
    let about = About {
        head: Some(part(138.0, 23.0, 262.0, 147.0)),
        eyes: vec![part(228.0, 78.0, 240.0, 90.0)],
        head_angle: Some(0.0),
        body_angle: Some(-90.0),
        ..About::default()
    };
    for middle in [110.0, 118.0, 126.0, 134.0, 142.0, 150.0] {
        let is_in = |x: f32, y: f32| {
            let body = ((x - 200.0) / 70.0).powi(2) + ((y - middle) / 130.0).powi(2) < 1.0;
            let head = (x - 200.0).powi(2) + (y - 85.0).powi(2) < 62.0 * 62.0;
            let tail = (185.0..215.0).contains(&x) && (200.0..300.0).contains(&y);
            (body || head || tail) && y > 23.0
        };
        let color = |x, y| Rgba([90, 80, 70, if is_in(x as f32, y as f32) { 255 } else { 0 }]);
        let bird = Bird::new(RgbaImage::from_fn(400, 310, color), about.clone()).unwrap();
        let skin = skin(&bird);
        let nod = Pose {
            nod: 12.0,
            ..Pose::default()
        };
        let at = |x, y| bird.to_units(Point::new(x, y));
        assert!(moved(&skin, at(250.0, 85.0), &nod).length() > 0.04);
        let tail = moved(&skin, at(200.0, 295.0), &nod).length();
        assert!(tail < 0.02, "body at {middle}: {tail}");
    }
}

/// The flier from below, turned so that it flies to the left.
fn leftward() -> Bird {
    let bird = flier();
    let (width, _) = bird.pixels.dimensions();
    let turned = |p: Point| Point::new(p.y, width as f32 - p.x);
    let mut about = bird.about.clone();
    about.body_angle = Some(180.0);
    about.joints = about.joints.map(|joints| joints.moved(turned));
    about.head = about.head.map(|mut head| {
        let corners = head.area.corners().map(turned);
        head.area = Rect::around(corners);
        head
    });
    let pixels = beaker_collage::image::imageops::rotate270(&*bird.pixels);
    Bird::new(pixels, about).unwrap()
}

#[test]
fn both_photos_fit_when_a_bird_leaves_the_ground() {
    let (sitting, flying) = (skin(&wader().0), skin(&leftward()));
    assert!(sitting.rig.faces_right && !flying.rig.faces_right);
    assert!(Takeoff::new(&flying, &flying).is_none() && Takeoff::new(&sitting, &sitting).is_none());
    let takeoff = Takeoff::new(&sitting, &flying).unwrap();
    // This one flies up in the picture, so it would slide.
    assert!(
        !Takeoff::new(&sitting, &skin(&flier()))
            .unwrap()
            .is_from_side
    );
    let idle = Pose {
        nod: 5.0,
        ..Pose::default()
    };
    for is_mirrored in [false, true] {
        let seat = Place {
            is_mirrored,
            ..Place::new(3, Point::new(400.0, 500.0), 80.0)
        };
        let right = if is_mirrored { -1.0 } else { 1.0 };
        let early = takeoff.at(-takeoff.begins(), &seat, &idle);
        assert!(!early.is_flying && early.pose == idle && early.place == seat);
        // The feet stay on the ground until the legs have pushed.
        for time in [-0.3, -0.2, -0.1] {
            let moment = takeoff.at(time, &seat, &idle);
            assert!(!moment.is_flying && moment.place.at == seat.at);
            assert!(moved(&sitting, sitting.rig.legs[0].foot, &moment.pose).length() < 0.03);
        }
        // Then the bird goes up and forward without a jump, and gets faster.
        let neck = |time: f32, is_landing: bool| {
            let moment = match is_landing {
                true => takeoff.landing(time, &seat, &idle),
                false => takeoff.at(time, &seat, &idle),
            };
            assert_eq!(moment.is_flying, (time > 0.0) != is_landing);
            let rig = if moment.is_flying {
                &flying.rig
            } else {
                &sitting.rig
            };
            let (neck, tail) = (rig.head.unwrap().neck, rig.tail.unwrap().from);
            let back = [neck, tail].map(|p| moment.place.frame().to_canvas(p));
            assert!((back[0].x - back[1].x) * right > 0.0, "it flies forward");
            (back[0] * 0.7 + back[1] * 0.3, moment)
        };
        let ((before, _), (after, first)) = (neck(-0.001, false), neck(0.001, false));
        assert!((after - before).length() < 2.0, "{before:?} {after:?}");
        let (one, _) = neck(0.5, false);
        let (two, _) = neck(0.51, false);
        assert!(one.y < after.y && (one.x - after.x) * right > 80.0);
        assert!((two.x - one.x) * right > 0.011 * first.velocity.x.abs());
        // It comes back from behind, and goes down.
        let ((before, _), (after, _)) = (neck(-0.001, true), neck(0.001, true));
        assert!((after - before).length() < 2.0, "{before:?} {after:?}");
        let (one, last) = neck(-0.5, true);
        assert!(one.y < before.y && (before.x - one.x) * right > 80.0);
        assert!(last.velocity.x * right > 0.0 && last.velocity.y > 0.0);
        let late = takeoff.landing(takeoff.begins(), &seat, &idle);
        assert!(late.pose == idle && late.place == seat);
    }
}

#[test]
fn legs_are_straight_at_the_end_of_a_push() {
    let (bird, joints) = wader();
    let bird = with_joints(&bird, |own| {
        *own = joints;
        for leg in &mut own.legs {
            leg[1].at.x -= 20.0;
        }
    });
    let skin = skin(&bird);
    let stretch = skin.stretch();
    assert!(stretch > 0.02);
    let pose = Pose {
        crouch: -stretch,
        ..Pose::default()
    };
    for leg in &skin.rig.legs {
        assert!(moved(&skin, leg.foot, &pose).length() < 0.03);
    }
    assert!((moved(&skin, skin.rig.body, &pose).y + stretch).abs() < 0.01);
}

/// How far each point of a path is from the middle between the ones before and after it.
fn bends(path: &[Point]) -> f32 {
    let off = path
        .windows(3)
        .map(|p| (p[1] - (p[0] + p[2]) / 2.0).length());
    off.fold(0.0, f32::max)
}

/// A head that shakes and wings that jump are the first things one sees in a film.
#[test]
fn the_head_flies_smoothly_and_the_wings_beat_evenly() {
    const FRAMES: f32 = 25.0;
    let (sitting, flying) = (skin(&wader().0), skin(&leftward()));
    let takeoff = Takeoff::new(&sitting, &flying).unwrap();
    let seat = Place::new(0, Point::default(), 80.0);
    let act = Act::new(&flying.rig, Moves::default(), 6.0, 1);
    // About twice as long as a unit.
    let length = 2.0 * seat.size * takeoff.size;
    let wing = flying.rig.wings[0];
    let in_scene = |time: f32| {
        let moment = takeoff.at(time, &seat, &Pose::default());
        (moment.place, moment.pose)
    };
    let in_place = |time: f32| {
        (
            Place {
                size: seat.size * takeoff.size,
                ..seat
            },
            act.pose(time),
        )
    };
    let ways: [&dyn Fn(f32) -> (Place, Pose); 2] = [&in_scene, &in_place];
    for (way, frames) in ways.into_iter().zip([50, 150]) {
        let path = |from: Point| {
            let at = |frame: i32| {
                let (place, mut pose) = way(frame as f32 / FRAMES);
                // It may look around, which is not what this is about.
                (pose.nod, pose.turn, pose.reach) = (0.0, 0.0, 0.0);
                place.frame().to_canvas(from + moved(&flying, from, &pose))
            };
            Vec::from_iter((0..frames).map(at))
        };
        let head = path(flying.rig.head.unwrap().middle);
        assert!(bends(&head) < 0.005 * length, "{}", bends(&head) / length);
        // The tip of a wing, as seen from its shoulder.
        let (tip, shoulder) = (path(wing.tip), path(wing.shoulder));
        let tip = Vec::from_iter(tip.iter().zip(&shoulder).map(|(a, b)| *a - *b));
        let whole = Rect::around(tip.iter().copied()).size();
        let whole = whole.x.max(whole.y);
        assert!(whole > 0.3 * length, "the wing moves by {whole}");
        let step = tip.windows(2).map(|p| (p[1] - p[0]).length());
        let step = step.fold(0.0, f32::max);
        // An even beat of ten frames makes steps of 31% and bends by 10% of its way.
        assert!(
            step < 0.33 * whole && bends(&tip) < 0.11 * whole,
            "{step} of {whole}"
        );
    }
}
