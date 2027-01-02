//! Birds that are drawn instead of photographed, because their joints are known.

mod common;

use std::sync::Arc;

use beaker_animation::gif::{Colors, Film};
use beaker_animation::scene::{Home, Made, Paper, Reel};
use beaker_animation::{
    Ascent, Bone, Fix, Joint, Limb, Lively, Moment, Moves, Pose, Rig, Scene, Skin, Source, Takeoff,
    Way, Wish, SECONDS, USUAL,
};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{Rgb, RgbImage, Rgba, RgbaImage};
use beaker_collage::joints::Joints;
use beaker_collage::{made_up, About, Bird, Finish, Part, Place};
use common::{flier, wader, with_joints};

fn skin(bird: &Bird) -> Skin {
    let bounds = Place::new(0, Point::default(), 1.0).bounds(bird);
    Skin::new(bird, Rig::of(bird), &bounds.grown(0.1))
}

/// Birds that move in their places.
struct Collage {
    scene: Scene,
    skins: Vec<Skin>,
}

impl Collage {
    /// One bird.
    fn of(bird: &Bird, skin: &Skin, moves: Moves, seconds: f32, seed: u64) -> Self {
        let paper = Paper {
            moves,
            ..Paper::new([200, 200], seconds, seed)
        };
        let home = Home {
            key: 0,
            place: Place::new(0, Point::new(100.0, 100.0), 50.0),
            wish: Wish::default(),
        };
        let skins = vec![skin.clone()];
        let scene = Scene::on_paper(std::slice::from_ref(bird), &skins, &[home], paper);
        Self { scene, skins }
    }

    /// What all of them look like at a moment.
    fn poses(&self, time: f32) -> Vec<Pose> {
        let shown = self.scene.at(time, &self.skins).into_iter();
        shown.map(|shown| shown.pose).collect()
    }

    fn pose(&self, time: f32) -> Pose {
        self.poses(time)[0]
    }

    /// 25 in a second, until the loop is over.
    fn frames(&self) -> Vec<Vec<Pose>> {
        let count = (self.scene.seconds * 25.0) as usize;
        (0..=count).map(|k| self.poses(k as f32 / 25.0)).collect()
    }
}

/// Where a point of the bird goes.
fn moved(skin: &Skin, from: Point, pose: &Pose) -> Point {
    let away = |k: &usize| (skin.rest[*k] - from).length();
    let nearest = (0..skin.rest.len()).min_by(|a, b| away(a).total_cmp(&away(b)));
    let nearest = nearest.unwrap();
    skin.bent(pose)[nearest] - skin.rest[nearest]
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
            assert!((after / before - 1.0).abs() < 0.02, "{before} {after}");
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
        let of = || Collage::of(bird, &skin, moves, 5.0, seed as u64);
        let act = of();
        let (first, last) = (act.pose(0.0), act.pose(4.9999));
        assert!((first.nod - last.nod).abs() < 0.01 && (first.breath - last.breath).abs() < 1e-3);
        assert_eq!(first, of().pose(0.0));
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

/// When each of these [`waders`] begins to move its head, its tail or its wings after it has been still, in frames. The small
/// movements that never stop don't count: they are what the same birds do if nothing else may happen.
fn begins(count: usize, lively: Lively, wish: Wish, seconds: f32, seed: u64) -> Vec<Vec<usize>> {
    let quiet = Lively {
        often: 0.0,
        ..lively
    };
    let [now, always] =
        [lively, quiet].map(|lively| waders(count, lively, wish, seconds, seed).frames());
    let of = |bird: usize| {
        let doing = |frame: usize| {
            let (now, always) = (now[frame][bird], always[frame][bird]);
            let off = [
                now.turn - always.turn,
                now.nod - always.nod,
                now.tail - always.tail,
            ];
            (off, now.beat)
        };
        let is_moving = |frame: &usize| {
            let ((now, beat), (next, _)) = (doing(*frame), doing(frame + 1));
            (0..3).any(|k| (now[k] - next[k]).abs() > 0.1) || beat > 0.01
        };
        let (mut begins, mut last) = (Vec::new(), None);
        for frame in (0..now.len() - 1).filter(is_moving) {
            if last.is_none_or(|last| frame > last + 12) {
                begins.push(frame);
            }
            last = Some(frame);
        }
        begins
    };
    (0..count).map(of).collect()
}

/// Whether each bird only does what it always does: small turns of the head, and a tail that goes up and down a little.
fn are_quiet(all: &Collage) -> Vec<bool> {
    let frames = all.frames();
    let is_quiet = |pose: &Pose| {
        let head = pose.nod.abs() <= 2.6 && pose.turn.abs() <= 4.6;
        head && pose.tail.abs() <= 1.2 && pose.beat == 0.0 && pose.hop == 0.0
    };
    let birds = 0..all.skins.len();
    let birds = birds.map(|bird| frames.iter().all(|poses| is_quiet(&poses[bird])));
    birds.collect()
}

/// So many waders in a row, and what they do. The first one does everything as often as `wish` says.
fn waders(count: usize, lively: Lively, wish: Wish, seconds: f32, seed: u64) -> Collage {
    let (bird, _) = wader();
    let skins = vec![skin(&bird); count];
    // This is about what they do in their places.
    let stays = Wish {
        way: Some(Way::Stay),
        ..Wish::default()
    };
    let home = |k: usize| Home {
        key: k as u32,
        place: Place::new(k, Point::new(4.0 * k as f32, 50.0), 1.0),
        wish: match k {
            0 => Wish {
                way: stays.way,
                ..wish
            },
            _ => stays,
        },
    };
    let homes = Vec::from_iter((0..count).map(home));
    let paper = Paper {
        lively,
        ..Paper::new([100, 100], seconds, seed)
    };
    Collage {
        scene: Scene::on_paper(&vec![bird; count], &skins, &homes, paper),
        skins,
    }
}

#[test]
fn many_birds_are_as_calm_as_a_few() {
    let count = |birds: usize| {
        let begins =
            (0..8).map(|seed| begins(birds, Lively::default(), Wish::default(), SECONDS, seed));
        let begins = begins.map(|begins| begins.concat().len());
        begins.sum::<usize>() as f32 / 8.0
    };
    let [few, many] = [count(4), count(20)];
    assert!((few..1.6 * few).contains(&many), "{few} and {many}");
    // Something happens every second or two.
    assert!((0.9..2.0).contains(&(SECONDS / many)), "{many}");
}

#[test]
fn birds_rarely_move_at_once() {
    let (mut together, mut all) = (0, 0);
    for seed in 0..20 {
        let begins = begins(12, Lively::default(), Wish::default(), SECONDS, seed);
        let mut begins = begins.concat();
        begins.sort();
        together += (begins.windows(2))
            .filter(|pair| pair[1] - pair[0] < 12)
            .count();
        all += begins.len();
    }
    // If each had a pace of its own, this would be 38%.
    assert!(10 * together <= 3 * all, "{together} of {all}");
}

#[test]
fn a_bird_can_move_more_often_than_the_others() {
    let count = |often: f32| {
        let wish = Wish {
            often,
            ..Wish::default()
        };
        let mut counts = [0; 2];
        for seed in 0..8 {
            for (k, own) in begins(8, Lively::default(), wish, SECONDS, seed)
                .iter()
                .enumerate()
            {
                counts[k.min(1)] += own.len();
            }
        }
        counts
    };
    let [usual, wished] = [1.0, 5.0].map(count);
    assert!(wished[0] > 2 * usual[0], "{wished:?} instead of {usual:?}");
    let others = wished[1] as f32 / usual[1] as f32;
    assert!(
        (0.75..1.25).contains(&others),
        "{wished:?} instead of {usual:?}"
    );
    let never = Wish {
        often: 0.0,
        ..Wish::default()
    };
    for seed in 0..8 {
        let are_quiet = are_quiet(&waders(8, Lively::default(), never, SECONDS, seed));
        assert!(are_quiet[0], "seed {seed}");
        assert!(are_quiet.contains(&false), "seed {seed}");
    }
}

#[test]
fn a_picture_can_be_livelier() {
    let count = |often: f32| {
        let lively = Lively {
            often,
            ..Lively::default()
        };
        let all = (0..4).map(|seed| begins(8, lively, Wish::default(), SECONDS, seed).concat());
        all.map(|all| all.len()).sum::<usize>()
    };
    let none = Lively {
        often: 0.0,
        ..Lively::default()
    };
    let none = waders(8, none, Wish::default(), SECONDS, 0);
    assert!(!are_quiet(&none).contains(&false));
    let [usual, more, most] = [1.0, 3.0, 10.0].map(count);
    assert!(
        more > 2 * usual && 2 * most > 5 * usual && most > more,
        "{usual}, {more} and {most}"
    );
    // Twice as fast is the same in half of the time.
    let fast = Lively {
        speed: 2.0,
        ..Lively::default()
    };
    let all = |lively, seconds| waders(2, lively, Wish::default(), seconds, 3);
    let (slow, fast) = (all(Lively::default(), 20.0), all(fast, 10.0));
    assert!((0..100).all(|k| slow.poses(0.2 * k as f32) == fast.poses(0.1 * k as f32)));
}

#[test]
fn a_gif_shows_the_frames() {
    let frame = |left: u32| {
        RgbaImage::from_fn(200, 200, |x, y| match (x, y) {
            _ if x.wrapping_sub(left) < 80 && (60..140).contains(&y) => {
                Rgba([x as u8, 90, 40, 255])
            }
            _ => Rgba([210, 225, 235, 255]),
        })
    };
    let frames = [frame(50), frame(60), frame(60), frame(40)];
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
fn a_collage_keeps_the_rare_colors_of_its_birds() {
    let (red, blue) = (Rgba([190, 25, 30, 255]), Rgba([70, 120, 215, 255]));
    let cutout = RgbaImage::from_fn(120, 80, |x, y| {
        let off = Point::new((x as f32 - 60.0) / 60.0, (y as f32 - 40.0) / 40.0);
        match (x, y) {
            _ if off.length() > 1.0 => Rgba([0; 4]),
            (20..32, 34..46) => red,
            (80..92, 34..46) => blue,
            _ => Rgba([50, 48, 45, 255]),
        }
    });
    let bird = Bird::new(cutout, About::default()).unwrap();
    // A painting has thousands of colors, but no bright ones.
    let below = RgbImage::from_fn(480, 320, |x, y| {
        let grain = (x * 7 + y * 13) % 31;
        let [x, y] = [x / 4, y / 3].map(|part| part as u8);
        Rgb([90 + x + grain as u8, 110 + y, 130 + (x ^ y) / 2])
    });
    let place = Place::new(0, Point::new(240.0, 160.0), 0.8 * bird.unit);
    let paper = Paper {
        finish: Finish::PLAIN,
        ..Paper::new([480, 320], 1.0, 0)
    };
    let skins: Arc<[Skin]> = Arc::new([paper.skin(&bird, Rig::of(&bird), &place)]);
    let home = Home {
        key: 0,
        place,
        wish: Wish::default(),
    };
    let birds = [bird];
    let scene = Arc::new(Scene::on_paper(&birds, &skins, &[home], paper));
    let mut reel = Reel::new(scene, &birds, skins, below, &[], None, 10.0);
    let frame = reel.frame(0);
    let gif = loop {
        if let Made::All(gif) = reel.step().unwrap() {
            break gif;
        }
    };
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = options.read_info(&gif[..]).unwrap();
    let shown = decoder.read_next_frame().unwrap().unwrap();
    // The pattern changes the color from pixel to pixel, so this compares their mean.
    let off = [red, blue].map(|color| {
        let pixels = frame.pixels().zip(shown.buffer.as_chunks::<4>().0);
        let its = pixels.filter(|(pixel, _)| **pixel == color);
        let its = Vec::from_iter(its.map(|(_, shown)| shown));
        assert!(its.len() > 20, "{}", its.len());
        [0, 1, 2].map(|k| {
            let sum = its.iter().map(|shown| f32::from(shown[k])).sum::<f32>();
            (sum / its.len() as f32 - f32::from(color.0[k])).abs()
        })
    });
    assert!(off.iter().flatten().all(|off| *off < 12.0), "{off:?}");
}

#[test]
fn bones_move_with_the_picture() {
    let (bird, _) = wader();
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
        let (pose, by) = walker.walk(turns, USUAL).expect("it has two legs");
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
    assert!(one_leg.walk(0.0, USUAL).is_none());
    assert_eq!(one_leg.stride(), 0.0);
    let known = [&walker, &one_leg].map(|skin| skin.walks.known.as_str());
    assert_eq!(known, ["Two legs that are apart", "Only one leg found"]);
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
fn wings_beat_a_few_times_and_then_hold_still() {
    let bird = flier();
    let skin = skin(&bird);
    for seed in 0..4 {
        let act = Collage::of(&bird, &skin, Moves::default(), SECONDS, seed);
        let poses = (0..900).map(|k| act.pose(k as f32 * SECONDS / 900.0));
        let still = poses.filter(|pose| pose.wings == [0.0; 2]).count();
        assert!((450..870).contains(&still), "{still} of 900 frames");
    }
}

#[test]
fn what_somebody_switches_off_is_the_reason() {
    let bird = flier();
    let skin = skin(&bird);
    let act = |moves| {
        let act = Collage::of(&bird, &skin, moves, SECONDS, 1);
        let beats = (0..360).any(|k| act.pose(0.1 * k as f32).beat > 0.0);
        let mut reasons = act.scene.actors[0].reasons.iter();
        let mut has = |from| reasons.any(|reason| reason.from == from);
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
            "In the water",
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
        let act = Collage::of(&bird, &skin, Moves::default(), SECONDS, 1);
        let reasons = &act.scene.actors[0].reasons;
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
        let moves = (0..360).any(|k| act.pose(0.1 * k as f32).beat > 0.0);
        assert_eq!(
            (says_so, moves && skin.bent(&wings) != skin.rest),
            (beats, beats),
            "{known}"
        );
        assert_eq!(skin.rig.is_flying, flies, "{known}");
    }
}

/// A bird that flies away from the camera, with wings to both sides.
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
    let skin = skin(&hidden);
    assert!(skin.rig.is_flying && !skin.rig.flaps);
    let act = Collage::of(&hidden, &skin, Moves::default(), 4.0, 1);
    assert!((0..40).all(|k| act.pose(k as f32 / 10.0).beat == 0.0));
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

/// A bird that leaves this place, or that lands there. It looks to the right in its photo.
fn on_its_way(takeoff: &Takeoff, time: f32, is_landing: bool, seat: &Place, idle: &Pose) -> Moment {
    let ascent = Ascent::default();
    let way = ascent.at(if is_landing { -time } else { time });
    // It comes back from behind.
    let forward = if seat.is_mirrored != is_landing {
        -1.0
    } else {
        1.0
    };
    let seat = Place {
        at: seat.at + Point::new(forward * way.x, -way.y) * seat.size,
        ..*seat
    };
    match is_landing {
        true => takeoff.landing(time, ascent.climb, &seat, idle),
        false => takeoff.at(time, ascent.climb, &seat, idle),
    }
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
    let begins = takeoff.begins();
    for is_mirrored in [false, true] {
        let seat = Place {
            is_mirrored,
            ..Place::new(3, Point::new(400.0, 500.0), 80.0)
        };
        let right = if is_mirrored { -1.0 } else { 1.0 };
        let moment = |time, is_landing| on_its_way(&takeoff, time, is_landing, &seat, &idle);
        let early = moment(-begins, false);
        assert!(!early.is_flying && early.pose == idle && early.place == seat);
        // The feet stay on the ground until the legs have pushed.
        for time in [-0.3, -0.2, -0.1] {
            let moment = moment(time, false);
            assert!(!moment.is_flying && moment.place.at == seat.at);
            assert!(moved(&sitting, sitting.rig.legs[0].foot, &moment.pose).length() < 0.03);
        }
        // Then the bird goes up and forward without a jump, and gets faster.
        let neck = |time: f32, is_landing: bool| {
            let moment = moment(time, is_landing);
            assert_eq!(moment.is_flying, (time > 0.0) != is_landing);
            let rig = if moment.is_flying {
                &flying.rig
            } else {
                &sitting.rig
            };
            let (neck, tail) = (rig.head.unwrap().neck, rig.tail.unwrap().from);
            let back = [neck, tail].map(|p| moment.place.frame().to_canvas(p));
            assert!((back[0].x - back[1].x) * right > 0.0, "it flies forward");
            back[0] * 0.7 + back[1] * 0.3
        };
        let (before, after) = (neck(-0.001, false), neck(0.001, false));
        assert!((after - before).length() < 2.0, "{before:?} {after:?}");
        let (one, two) = (neck(0.5, false), neck(0.51, false));
        assert!(one.y < after.y && (one.x - after.x) * right > 80.0);
        assert!((two.x - one.x) * right > 1.1 * (neck(0.011, false).x - after.x) * right);
        // It comes back from behind, and goes down.
        let (before, after) = (neck(-0.001, true), neck(0.001, true));
        assert!((after - before).length() < 2.0, "{before:?} {after:?}");
        let (one, two) = (neck(-0.51, true), neck(-0.5, true));
        assert!(one.y < before.y && (before.x - one.x) * right > 80.0);
        assert!((two.x - one.x) * right > 0.0 && two.y > one.y);
        let late = moment(begins, true);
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
    let (bird, sitting) = (leftward(), skin(&wader().0));
    let flying = skin(&bird);
    let takeoff = Takeoff::new(&sitting, &flying).unwrap();
    let seat = Place::new(0, Point::default(), 80.0);
    let moves = Moves {
        nod: 0.0,
        look: 0.0,
        ..Moves::default()
    };
    let act = Collage::of(&bird, &flying, moves, 6.0, 1);
    // About twice as long as a unit.
    let length = 2.0 * seat.size * takeoff.size;
    let wing = flying.rig.wings[0];
    let in_scene = |time: f32| {
        let moment = on_its_way(&takeoff, time, false, &seat, &Pose::default());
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
