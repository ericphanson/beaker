//! A collage whose birds move. It is a scene in which each bird has a place already and stays there, turned and mirrored as its
//! design wants it, on paper instead of a stage. Birds look around and hold still in between, blink, flick their tails, breathe,
//! shift their weight, and sometimes hop. Those in the air beat their wings once to three times, and hold them as in the photo
//! after that. One after the other does so, as in every scene.

use beaker_collage::bough::Planted;
use beaker_collage::draw::Finish;
use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::RgbaImage;
use beaker_collage::reason::{Reason, Source};
use beaker_collage::{foot, Bird, Place};
use beaker_world::Floor;

use super::able::Able;
use super::body::{pitch, Body};
use super::habit::Habit;
use super::paint::upright;
use super::route::{side, Route};
use super::script::Script;
use super::{Actor, Light, Plant, Role, Scene, Stage, Tones, View, Zones};
use crate::dice::{distinct, For, Own, PICTURE};
use crate::draw::FINER;
use crate::idle::{deal, Can, Idle, Member, SLOWLY};
use crate::live::ALL;
use crate::manner::{Manner, Moves};
use crate::pace::{Lively, Moments, Way, Wish, GAP_IN_COLLAGE};
use crate::rig::{beats, Joint, Rig, WINGS_STILL};
use crate::skin::{Pose, Skin};
use crate::state::{Camera, On, State};
use crate::sway::Swaying;
use crate::wind::Wind;

/// How much of their usual beat the wings can make if the head of a neighbor is near.
const ROOM: [f32; 3] = [1.0, 0.75, 0.5];
/// A bird in the air turns its head less than others.
const IN_THE_AIR: f32 = 0.6;
/// A bird sits on a twig if its feet are at most this far from it, in units. Somebody can also have put it elsewhere.
const NEAR: f32 = 0.35;
/// The usual strength of the wind, compared with other scenes. A plant is as large as the whole collage, and at 1, its outer leaves
/// went 30 pixels to and fro on a canvas that is 960 pixels wide.
const GENTLE: f32 = 0.6;

/// The place of a bird in a collage.
#[derive(Debug, Clone, Copy)]
pub struct Home {
    /// The [key](crate::key) of the bird.
    pub key: u32,
    pub place: Place,
    pub wish: Wish,
}

/// What a collage has besides its birds.
#[derive(Debug, Clone)]
pub struct Paper {
    pub size: [u32; 2],
    pub seconds: f32,
    pub seed: u64,
    pub moves: Moves,
    pub lively: Lively,
    /// As in [`Choice::wind`](super::Choice::wind).
    pub wind: f32,
    /// Plants behind the birds. Those that sit on them move with them.
    pub plants: Vec<Planted>,
    pub finish: Finish,
    /// The size of a typical bird on the canvas, as in [`Sticker::new`](beaker_collage::draw::Sticker::new).
    pub typical: f32,
    /// What is drawn above the birds.
    pub above: Option<RgbaImage>,
}

impl Paper {
    /// Nothing but paper, on which everything moves as usual.
    pub fn new(size: [u32; 2], seconds: f32, seed: u64) -> Self {
        Self {
            size,
            seconds,
            seed,
            moves: Moves::default(),
            lively: Lively::default(),
            wind: 1.0,
            plants: Vec::new(),
            finish: Finish::default(),
            typical: 1.0,
            above: None,
        }
    }

    /// The length of the loop for the birds.
    fn long(&self) -> f32 {
        self.seconds * self.lively.possible().speed
    }

    /// The mesh of a bird in this place, with room for its border and its shadow.
    pub fn skin(&self, bird: &Bird, rig: Rig, place: &Place) -> Skin {
        let (size, typical) = (FINER * place.size, FINER * self.typical);
        let (picture, corner) = upright(bird, size, typical, &self.finish);
        let whole = Point::new(picture.width() as f32, picture.height() as f32);
        let area = Rect::around([corner, corner + whole].map(|corner| corner / size));
        Skin::new(bird, rig, &area)
    }
}

impl Scene {
    /// A collage whose birds move in their places. `birds`, `skins` and `homes` belong together, from back to front. So a bird with
    /// several places is there several times, each time with its own [`Paper::skin`]. The same seed always gives the same loop.
    pub fn on_paper(birds: &[Bird], skins: &[Skin], homes: &[Home], paper: Paper) -> Self {
        let long = paper.long();
        let [width, height] = paper.size.map(|side| side as f32);
        let camera = Camera::new(height);
        let mut dice = Dice::new(paper.seed.wrapping_mul(0x2f0b_4c47).wrapping_add(5));
        let wind = Wind::new(long, GENTLE * paper.wind, &[], &[], &mut dice);
        let plants = paper.plants.iter();
        let swaying = plants.map(|one| Swaying::new(one, &wind, width, long, dice.seed()));
        let swaying = Vec::from_iter(swaying);
        let twigs = Vec::from_iter(paper.plants.iter().map(Planted::perches));
        let holds_on = |feet: Point, near: f32| {
            let twigs = twigs.iter().enumerate();
            let twigs = twigs.flat_map(|(plant, its)| its.iter().map(move |twig| (plant, twig)));
            let points = twigs.map(|(plant, twig)| (plant, twig.at(twig.nearest(feet))));
            let far = |at: Point| (at - feet).length();
            let (plant, at) = points.min_by(|a, b| far(a.1).total_cmp(&far(b.1)))?;
            (far(at) < near).then(|| (plant, swaying[plant].hold(at)))
        };
        let keys = Vec::from_iter(homes.iter().map(|home| home.key));
        let keys = distinct(&keys, homes.len());
        let bodies = birds.iter().zip(skins).map(|(bird, skin)| {
            let (view, _) = View::of(bird, &skin.rig);
            let can = Able::of(skin, view, Role::Perch, foot(bird), &Habit::of(bird));
            (view, can)
        });
        let bodies = Vec::from_iter(bodies);
        let actor = |(k, (idle, manner, reasons)): (usize, Does)| {
            let (bird, skin, place) = (&birds[k], &skins[k], &homes[k].place);
            let (base, habit) = (foot(bird), Habit::of(bird));
            let (view, can) = bodies[k];
            let goes_right = !matches!(view, View::Side { goes_right: false });
            let feet = place.frame().to_canvas(base);
            let size = place.size / height;
            let half = Place::new(0, Point::default(), 1.0).bounds(bird).size() / 2.0;
            let holds_on = (!bird.is_decoration).then(|| holds_on(feet, NEAR * place.size));
            Actor {
                bird: k,
                key: keys[k],
                name: habit.name().map(Into::into),
                is_species: habit.is_species(),
                lightness: 0.0,
                role: Role::Perch,
                way: Way::Stay,
                ways: match bird.is_decoration {
                    true => Vec::new(),
                    false => [Way::Stay]
                        .into_iter()
                        .chain(can.leaves.then_some(Way::Leave))
                        .collect(),
                },
                verb: "Stays",
                flaw: None,
                reasons,
                why_size: None,
                script: Script {
                    long,
                    size,
                    on: On::Paper,
                    route: Route::Stays(State {
                        facing: side(goes_right != place.is_mirrored),
                        turn: place.turn,
                        ..State::new(camera.to_place(feet), 1.0)
                    }),
                    flap: None,
                    idle,
                    trips: Vec::new(),
                },
                body: Body {
                    size,
                    view,
                    can,
                    pitch: pitch(skin.rig.axis, goes_right),
                    half,
                    hull: 0.62 * half.x,
                    base,
                    gait: habit.gait(),
                    stands: None,
                    manner,
                    floats: None,
                    can_beat: skin.can_beat(),
                    flight: None,
                    has_shadow: false,
                },
                cannot: Vec::new(),
                traits: bird.about.names.as_ref().and_then(|names| names.traits),
                can_go: habit.goes_over_paper(&can, bird, &skin.rig),
                is_hidden: false,
                perch: None,
                holds_on: holds_on.flatten(),
            }
        };
        let does = idles(birds, skins, &bodies, homes, &paper);
        let plant = |planted: &Planted| Plant {
            planted: *planted,
            twigs: 0..0,
        };
        let scene = Self {
            size: paper.size,
            seconds: paper.seconds,
            seed: paper.seed,
            speed: paper.lively.possible().speed,
            begin: 0.0,
            stage: Stage::by_hand(None, None, None, width / height, Vec::new()),
            suiting: Vec::new(),
            light: Light::default(),
            tones: Tones::default(),
            part: ALL,
            perches: Vec::new(),
            actors: does.into_iter().enumerate().map(actor).collect(),
            plants: paper.plants.iter().map(plant).collect(),
            swaying,
            wind,
            own: Vec::new(),
            // Everything is behind what is drawn above the birds.
            cover: paper.above.as_ref().map(|_| f32::INFINITY),
            zones: Zones::default(),
            reasons: Vec::new(),
            left_out: Vec::new(),
            steps: false,
            paper: Some(paper),
            plan: None,
            floor: Floor::paper(width / height),
            play: None,
        };
        scene.with_trips_on_paper(birds, skins, homes)
    }
}

/// What a bird does in its place, how it moves, and why.
type Does = (Idle, Manner, Vec<Reason>);

/// The same for all birds. Something begins every few seconds in the whole picture, no matter how
/// many birds there are.
fn idles(
    birds: &[Bird],
    skins: &[Skin],
    bodies: &[(View, Able)],
    homes: &[Home],
    paper: &Paper,
) -> Vec<Does> {
    let long = paper.long();
    let Lively { often, much, .. } = paper.lively.possible();
    // Flowers and the moon stand still.
    let moving = Vec::from_iter((0..birds.len()).filter(|k| !birds[*k].is_decoration));
    let keys = Vec::from_iter(moving.iter().map(|k| homes[*k].key));
    let whole = Rect::around(moving.iter().map(|k| homes[*k].place.at)).size();
    let longer = whole.x.max(whole.y).max(1.0);
    let (mut heads, mut manners) = (Vec::new(), Vec::new());
    let member = |(k, key): (&usize, u32)| {
        let (skin, Home { place, wish, .. }) = (&skins[*k], homes[*k]);
        let (rig, wish) = (&skin.rig, paper.lively.allow(wish));
        let room = match rig.flaps {
            true => room(skin, &place, &heads),
            false => 0.0,
        };
        heads.extend(rig.head.map(|head| {
            let at = place.frame().to_canvas(head.middle);
            (at, head.radius * place.size)
        }));
        let mut moves = paper.moves.times(much * wish.much);
        moves.wings *= room;
        if rig.is_flying {
            moves.nod *= IN_THE_AIR;
            moves.look *= IN_THE_AIR;
        }
        let (_, body) = bodies[*k];
        let can = Can {
            look: body.looks && moves.nod.max(moves.look) > 0.0,
            looks_at_us: body.looks_at_us,
            preen: body.preens && !rig.is_flying && moves.nod > 0.0,
            flick: body.flicks && !rig.is_flying && moves.tail > 0.0,
            hop: !rig.is_flying && !rig.is_cut && moves.hop > 0.0,
            beat: (rig.flaps && moves.wings > 0.0).then(|| rig.beats()),
            stays: true,
            ..Can::default()
        };
        let mut reasons = [skin.reasons(), why(rig, paper.moves, &can, room)].concat();
        // People read the first ones.
        reasons.sort_by_key(|why| why.text.is_none());
        let own = Own::new(paper.seed, key);
        let (idle, mut manner) = Idle::new(long, moves, &mut own.dice(For::Body));
        manner.is_cut = rig.is_cut;
        manners.push((manner, reasons));
        Member {
            own,
            dice: own.dice(For::Does),
            can,
            at: place.at / longer,
            wish,
            busy: Vec::new(),
            idle,
            stands: Vec::new(),
            notices: Vec::new(),
            slope: 0.0,
            room: [0.0; 2],
        }
    };
    let members = moving.iter().zip(distinct(&keys, keys.len())).map(member);
    let mut members = Vec::from_iter(members);
    let wishes = Vec::from_iter(members.iter().map(|member| member.wish));
    let picture = Own::new(paper.seed, PICTURE);
    let mut dice = picture.dice(For::Moments);
    let moments = Moments::new(long, often / GAP_IN_COLLAGE, &wishes, Vec::new(), &mut dice);
    deal(&mut members, moments, picture);
    let mut members = members.into_iter().zip(manners);
    let all = birds.iter().map(|bird| {
        if bird.is_decoration {
            let (idle, manner) = Idle::new(long, Moves::all(0.0), &mut Dice::new(0));
            return (idle, manner, Vec::new());
        }
        let (member, (manner, reasons)) = members.next().expect("each bird is one of them");
        (member.idle, manner, reasons)
    });
    all.collect()
}

/// How much of their usual beat the wings of a bird can make in its place without covering one of these heads, or 0. Each of them is
/// a circle on the canvas.
fn room(skin: &Skin, place: &Place, heads: &[(Point, f32)]) -> f32 {
    let frame = place.frame();
    let is_wing = |k: &usize| {
        let mut shares = skin.weights[*k].wings.iter().flatten();
        shares.any(|share| *share > 0.0)
    };
    let wings = Vec::from_iter((0..skin.rest.len()).filter(is_wing));
    let over = |points: &[Point]| {
        let covers = |&(at, radius): &(Point, f32)| {
            let covers = |k: &&usize| (frame.to_canvas(points[**k]) - at).length() < radius;
            wings.iter().filter(covers).count()
        };
        Vec::from_iter(heads.iter().map(covers))
    };
    let before = over(&skin.rest);
    let has_room = |much: &f32| {
        (0..8).all(|k| {
            let mut pose = Pose::default();
            pose.flap(k as f32 / 8.0, *much);
            let after = over(&skin.bent(&pose)).into_iter();
            after.zip(&before).all(|(after, before)| after <= *before)
        })
    };
    if heads.is_empty() {
        return 1.0;
    }
    ROOM.into_iter().find(has_room).unwrap_or(0.0)
}

fn why(rig: &Rig, moves: Moves, can: &Can, room: f32) -> Vec<Reason> {
    let mut reasons = Vec::new();
    if can.look && can.looks_at_us {
        let so = "Turns its head to both sides";
        let reason = Reason::new("Looks at the camera", Source::Photo, so);
        reasons.push(reason.because("it looks at the camera in your photo"));
    }
    if rig.is_cut {
        let known = "Cut off by the edge of the photo";
        let reason = Reason::new(known, Source::Photo, "Keeps its body still");
        reasons.push(reason.because("the edge of your photo cuts it off"));
    }
    if can.flick {
        let from = rig.source(Joint::TailTip);
        reasons.push(Reason::new("Tail visible", from, "Flicks its tail"));
    }
    if rig.flaps && moves.wings == 0.0 {
        let known = "Motion of wings switched off";
        let reason = Reason::new(known, Source::Person, WINGS_STILL);
        reasons.push(reason.because("you switched off the wing beats"));
    }
    if rig.flaps && moves.wings > 0.0 && room < 1.0 {
        let so = match room > 0.0 {
            true => "Beats its wings only a little",
            false => WINGS_STILL,
        };
        let known = "The head of another bird beside it";
        let reason = Reason::new(known, Source::Outline, so);
        reasons.push(reason.because("they would cover the head of another bird"));
    }
    if can.beat.is_some() {
        let (rate, reason) = rig.pace();
        reasons.push(match &reason.text {
            Some(_) => reason,
            None => reason.so(beats(SLOWLY * rate)),
        });
    }
    reasons
}

#[cfg(test)]
mod tests {
    use beaker_collage::bough::stand;
    use beaker_collage::pose::Pose as Seen;
    use beaker_collage::{made_up, Decoration};

    use super::*;
    use crate::scene::paint::skin;

    const STEP: f32 = 0.01;

    /// A GIF can have any length, and everything in it can be faster and more frequent.
    #[test]
    fn no_pose_jumps_in_a_loop_of_any_length() {
        let mut birds = made_up::birds(8);
        for bird in birds.iter_mut().skip(3).step_by(4) {
            bird.about.pose = Some(Seen::Flying);
        }
        let skins = Vec::from_iter(birds.iter().map(skin));
        let home = |k: usize| Home {
            key: k as u32,
            place: Place::new(k, Point::new(120.0 * k as f32, 100.0), 50.0),
            wish: Wish::default(),
        };
        let homes = Vec::from_iter((0..birds.len()).map(home));
        for seed in 0..24 {
            let seconds = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 12.0, 20.0][seed as usize % 8];
            let mut paper = Paper::new([1000, 200], seconds, seed);
            paper.moves.hop = 1.0;
            paper.lively = Lively {
                often: [1.0, 3.0, 10.0][seed as usize % 3],
                much: 1.0 + 0.1 * (seed % 5) as f32,
                speed: [1.0, 0.5, 1.3, 1.0][seed as usize % 4],
            };
            let scene = Scene::on_paper(&birds, &skins, &homes, paper);
            let mut last = scene.at(0.0, &skins);
            for step in 1..=(seconds / STEP).round() as usize + 1 {
                let now = scene.at(step as f32 * STEP, &skins);
                for now in &now {
                    // One that has just come back was outside.
                    let Some(last) = last.iter().find(|last| last.actor == now.actor) else {
                        continue;
                    };
                    let off = now.pose.off(&last.pose);
                    assert!(
                        off < 1.0,
                        "{off} in step {step} of {seconds} s, seed {seed}: {last:?} {now:?}"
                    );
                }
                last = now;
            }
        }
    }

    #[test]
    fn birds_move_with_the_twig_at_their_feet() {
        let bird = &made_up::birds(1)[0];
        let (foot, skins) = (foot(bird), [skin(bird)]);
        for plant in [Decoration::Larch, Decoration::Ardisia, Decoration::Apple] {
            let planted = stand(&[plant], Point::new(900.0, 600.0), 1);
            let at = |feet: Point| {
                let home = Home {
                    key: 0,
                    place: Place::new(0, feet - foot * 60.0, 60.0),
                    wish: Wish::default(),
                };
                let mut paper = Paper::new([900, 600], 12.0, 0);
                paper.plants = planted.clone();
                Scene::on_paper(std::slice::from_ref(bird), &skins, &[home], paper)
            };
            assert!(at(Point::new(-100.0, -100.0)).actors[0].holds_on.is_none());
            let rest = at(Point::default()).swaying[0].rest();
            for twig in planted[0].perches() {
                let on = twig.line[twig.line.len() / 2];
                let scene = at(on - Point::new(0.0, 5.0));
                let far = |k: &usize| (rest[*k] - on).length();
                let near = (0..rest.len()).min_by(|a, b| far(a).total_cmp(&far(b)));
                let near = near.unwrap();
                for moment in 0..48 {
                    let time = moment as f32 / 4.0;
                    let goes = scene.swaying[0].points(&scene.bent(0, time))[near] - rest[near];
                    let [now, usual] = [
                        scene.seen(time, &skins, None)[0].base,
                        scene.at(time, &skins)[0].base,
                    ];
                    let off = (now - usual - goes).length();
                    assert!(off < 3.0, "{plant}: {off} beside {}", goes.length());
                }
            }
        }
    }
}
