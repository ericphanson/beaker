//! Who does what in a scene, and where. Each route is the best of some random ones, so that birds rarely cover each other.

use std::collections::BTreeMap;

use beaker_collage::geometry::{median, Dice, Point, Rect};
use beaker_collage::pose::Habitat;
use beaker_collage::setting::Wire;
use beaker_collage::traits::{Flight, Gait, Traits};
use beaker_collage::{Bird, Flaw};

use super::explain::shared;
use super::habit::{has_open_wings, hidden_feet, Habit, Role, View};
use super::route::{
    pitch, Approach, Body, Circle, Flap, Float, Ground, Hover, Pass, Route, Sit, Swim,
};
use super::stage::{Needs, Stage};
use super::trip::Trip;
use super::{Actor, Choice, Plot, Scene, Zones};
use crate::act::Moves;
use crate::idle::{deal, Can, Idle, Member};
use crate::pace::{share, Moments, Wish};
use crate::reason::{Reason, Source};
use crate::skin::{Pose, Skin};
use crate::takeoff::Takeoff;

/// The mean time between two moments at which something begins, in seconds.
const GAP: f32 = 2.4;
/// How many moments of the loop are compared, and how many routes for each bird.
const MOMENTS: usize = 64;
const TRIES: usize = 40;
/// The size of a single bird, in units of the shorter side of the canvas, and how much smaller it gets with more birds.
const LARGEST: f32 = 0.36;
const SMALLER: f32 = 0.46;
/// No bird is wider or higher than this part of the canvas, or of the air if it flies.
const WIDEST: f32 = 0.5;
const HIGHEST: f32 = 0.62;
/// The smallest and the largest bird have at least and at most this size, compared with the one in the middle.
const DIFFERENT: [f32; 2] = [0.45, 1.8];
/// Birds are at least this large compared with the usual size, even if those in the picture are smaller.
const SPECK: f32 = 0.5;
/// The widths of all birds on the ground or on the water may add up to this part of the room that they have.
const MOST_COVERED: f32 = 0.85;
/// So many birds sit on a wire, and the next one sits on another wire.
const TOGETHER: usize = 6;
/// Wires need sky that is at least as high as this part of the canvas.
const LOWEST_SKY: f32 = 0.2;
/// The boxes around birds that circle may cover this part of the sky.
const FULL_SKY: f32 = 0.16;
/// How far the feet are below the middle of the body if nothing is known about them, in units of its girth.
const BELOW: f32 = 1.2;
/// A bird is clearly blurred up to this detail, as in the output of `beaker detect`.
const BLURRED: f32 = 3.0;
/// What birds that wade do on the water.
const SHALLOW: &str = "Stays near the edge, where it is shallow";
const LEFT_OUT: &str = "Left out";
/// Birds without the end of their tail or a foot, or of which beaker doesn't know what they do, are only there if there are fewer
/// others than this.
const FEW: usize = 3;

/// Somebody flies past about this often, in seconds, or several together, one after the other.
const PASSES: f32 = 17.0;
const AFTER: [f32; 2] = [0.5, 1.4];
/// The time before and after something that everybody looks at, in which nothing else begins, in seconds.
const QUIET: [f32; 2] = [2.0, 3.5];
/// Which part of the moments belongs to birds that walk somewhere, and to those that turn around.
const WALKS: f32 = 0.35;
const TURNS: f32 = 0.15;
/// How long a bird that has gone somewhere stays there, and one that has turned around.
const AWAY: [f32; 2] = [4.0, 15.0];

/// What is known about a bird before it has a route.
#[derive(Clone)]
struct Player<'a> {
    bird: usize,
    role: Role,
    habit: Habit,
    view: View,
    why_view: Reason,
    skin: &'a Skin,
    /// The box around it, in units.
    bounds: Rect,
    /// Where its feet probably are, even if they can't be seen, in units.
    feet: Vec<Point>,
    size: f32,
    /// What is wrong with it, if it is there anyway.
    flaw: Option<String>,
    /// Why it has this role, this view and this size.
    reasons: Vec<Reason>,
}

/// What birds do on a route, in one or two words, and the reasons for the route.
#[derive(Clone)]
struct Why {
    verb: &'static str,
    reasons: Vec<Reason>,
}

impl Why {
    fn new(verb: &'static str) -> Self {
        let reasons = Vec::new();
        Self { verb, reasons }
    }

    fn with(mut self, reason: Reason) -> Self {
        self.reasons.push(reason);
        self
    }
}

/// Where a bird is at some moments of the loop.
type Track = Vec<Option<Rect>>;

struct Planner<'a> {
    choice: &'a Choice,
    canvas: Point,
    /// Birds in the air are above this height, because others may swim or walk below it. In front of a hill or trees, they look
    /// as good as in front of the sky.
    air: f32,
    /// Nothing swims or walks above this height, apart from the heads of large birds.
    clear: f32,
    /// The far and the near edge of the water and of the ground, in pixels.
    water: Option<[f32; 2]>,
    ground: Option<[f32; 2]>,
    /// Where the lowest wires can be. `None` if there is no sky, and then the only wire is near the upper edge.
    sky: Option<f32>,
    /// The left and the right end of the water and of the ground.
    room: [f32; 2],
    sizes: Sizes,
    /// What birds can stand behind.
    cover: Option<Hides>,
    dice: Dice,
    /// How many birds there are.
    count: usize,
    /// The length of the loop for them, and when something can begin in it.
    long: f32,
    moments: Moments,
    /// When somebody flies past, and when the pod turns around, as a part of the loop.
    passes: Vec<f32>,
    pod: f32,
    /// When the bird that flies away leaves, and when it comes back.
    trip: [f32; 2],
    actors: Vec<Actor>,
    tracks: Vec<Track>,
    /// The birds that are in the picture of the stage.
    own: Vec<Rect>,
}

/// How large birds are at a height of the water or the ground. The true size grows evenly with the distance below the horizon,
/// but at the far edge of a lake, a duck would be a speck.
struct Sizes {
    /// The horizon, and a height at which birds have the size `at_edge`.
    horizon: Option<f32>,
    edge: f32,
    at_edge: f32,
    /// The true ratio of two sizes is raised to this power.
    power: f32,
}

impl Sizes {
    fn at(&self, y: f32) -> f32 {
        let Some(horizon) = self.horizon else {
            return 1.0;
        };
        let ratio = ((y - horizon) / (self.edge - horizon)).max(0.01);
        self.at_edge * libm::powf(ratio, self.power)
    }

    /// `zones` are the water and the ground that are used, and `bottom` is the lower edge of the picture.
    fn new(horizon: Option<f32>, zones: &[[f32; 2]], bottom: f32) -> Self {
        /// The nearest birds are at most this many times as large as the farthest ones, and as large as this, unless they are far
        /// above the bottom of the picture.
        const MOST: f32 = 2.0;
        const NEAREST: f32 = 1.08;
        let far = zones.iter().map(|zone| zone[0]).fold(f32::MAX, f32::min);
        let edge = zones.iter().map(|zone| zone[1]).fold(f32::MIN, f32::max);
        let horizon = horizon.filter(|horizon| *horizon < far && far < edge);
        let below = |y: f32| y - horizon.unwrap_or_default();
        let ratio = (below(edge) / below(far).max(0.02 * below(edge))).max(1.001);
        Self {
            horizon,
            edge,
            at_edge: NEAREST * (below(edge) / below(bottom.max(edge))).sqrt(),
            power: (libm::logf(MOST) / libm::logf(ratio)).min(1.0),
        }
    }
}

pub(super) fn plan(birds: &[Bird], skins: &[Skin], choice: &Choice) -> Scene {
    let [width, height] = choice.size.map(|side| side as f32);
    let canvas = Point::new(width, height);
    let mut players = Vec::from_iter(birds.iter().zip(skins).enumerate().map(
        |(k, (bird, skin))| {
            let habit = Habit::of(bird);
            let (role, mut reasons) = Role::of(bird, &skin.rig);
            let (view, why_view) = View::of(bird, &skin.rig);
            reasons.push(why_view.clone());
            Player {
                bird: k,
                role,
                habit,
                view,
                why_view,
                skin,
                bounds: Rect::around(bird.outline.extremes.iter().copied()),
                feet: hidden_feet(bird),
                size: 0.0,
                flaw: None,
                reasons,
            }
        },
    ));
    let mut left_out = Vec::new();
    players.retain(|player| {
        let is_there = choice.there.contains(&player.bird);
        if is_there {
            let why = Reason::new("In the background already", Source::Stage, LEFT_OUT);
            left_out.push((player.bird, why));
        }
        !is_there
    });
    let heads = birds.iter().filter(|bird| bird.head.is_some()).count();
    let has_heads = 2 * heads > birds.len();
    let fault = |player: &Player| fault(&birds[player.bird], player.role, has_heads);
    let has = choice.stage.as_ref().map(Has::of);
    left_out.extend(drop_repeated(&mut players, choice, |player| {
        let is_fine = fault(player).is_none() && has.is_none_or(|has| has.suits(player.role));
        (is_fine, player.worth(birds))
    }));
    let faults = Vec::from_iter(players.iter().map(fault));
    let without = faults.iter().filter(|fault| fault.is_none()).count();
    let is_small = |fault: &Option<Fault>| fault.as_ref().is_some_and(|fault| !fault.is_large);
    // Birds with a large fault are better than nothing.
    let shows_large = without == 0 && !faults.iter().any(is_small);
    let mut faults = faults.into_iter();
    players.retain_mut(|player| {
        let Some(fault) = faults.next().flatten() else {
            return true;
        };
        let is_shown = shows_large || !fault.is_large && without < FEW;
        let so = match is_shown {
            true => "Shown, because there are few others",
            false => LEFT_OUT,
        };
        let why = Reason::new(sentence(&fault.known), fault.from, so);
        if is_shown {
            player.reasons.push(why);
            player.flaw = Some(fault.known);
        } else {
            left_out.push((player.bird, why));
        }
        is_shown
    });
    if let Some(has) = has {
        left_out.extend(drop_misfits(&mut players, choice.plot, has));
    }

    // Birds in the air don't rest. One of them can be the same bird as one that does.
    let rests = choice.plot == Plot::Rest && players.iter().any(|player| player.role != Role::Fly);
    let mut pair = None;
    if rests {
        let (mut flying, resting): (Vec<_>, Vec<_>) =
            (players.into_iter()).partition(|player| player.role == Role::Fly);
        players = resting;
        pair = find_pair(birds, &players, &flying, choice.seed)
            .map(|(who, k)| (who, flying.swap_remove(k)));
        left_out.extend(flying.iter().map(|player| {
            let why = Reason {
                so: "Left out, because the others rest".into(),
                ..player.reasons[0].clone()
            };
            (player.bird, why)
        }));
    }

    let chosen = pair.as_ref().map(|(who, _)| *who);
    let most = match &choice.stage {
        // Those that sit are on one wire.
        Some(stage) if !Has::of(stage).sky => {
            let others = players.iter().filter(|player| player.role != Role::Perch);
            choice.most.min(others.count() + TOGETHER)
        }
        _ => choice.most,
    };
    left_out.extend(pick(&mut players, birds, choice.seed, most, chosen));

    let count = |is_one: &dyn Fn(&Player) -> bool| players.iter().filter(|one| is_one(one)).count();
    let needs = Needs {
        water: count(&|player| matches!(player.role, Role::Swim | Role::Wade)),
        ground: count(&|player| player.role == Role::Walk),
        hidden: count(&|player| player.hides_feet()),
    };
    let mut habitats: Vec<(Habitat, usize)> = Vec::new();
    for player in &players {
        if let Some(habitat) = birds[player.bird].about.habitat {
            match habitats.iter_mut().find(|(known, _)| *known == habitat) {
                Some((_, count)) => *count += 1,
                None => habitats.push((habitat, 1)),
            }
        }
    }
    let (stage, why_stage) = match &choice.stage {
        Some(stage) => {
            let so = "It is behind the birds";
            let known = match stage.scenery {
                Some(_) => "A chosen picture",
                None => "A chosen photo",
            };
            let why = Reason::new(known, Source::Person, so);
            (stage.clone(), why)
        }
        None => Stage::choose(needs, &habitats),
    };
    let mut reasons = vec![why_stage];
    let part = stage.part(needs, width / height);
    let on_canvas = |y: f32| (y - part.top) / part.size().y * height;
    let across = |x: f32| ((x - part.left) / part.size().x).clamp(0.0, 1.0) * width;
    let zone = |zone: Option<[f32; 2]>| {
        let [far, near] = zone?.map(on_canvas);
        // At the very top, the heads of the birds would be outside.
        (far < 0.93 * height && near > 0.2 * height).then_some([far.max(0.0), near.min(height)])
    };
    let (water, ground) = (zone(stage.water), zone(stage.ground));
    // Above beaker's own pictures, wires look good everywhere.
    let sky = match stage.scenery {
        Some(_) => Some(height),
        None => Some(on_canvas(stage.sky)).filter(|end| *end > LOWEST_SKY * height),
    };
    let is_gone = |band: Option<_>, zone: Option<_>| band.is_some() && zone.is_none();
    let (no_water, no_ground, no_sky) = (
        needs.water > 0 && is_gone(stage.water, water),
        needs.ground > 0 && is_gone(stage.ground, ground),
        count(&|player| player.role == Role::Perch) > 0 && stage.sky > 0.0 && sky.is_none(),
    );
    if choice.stage.is_some() && (no_water || no_ground || no_sky) {
        // Too little of it is on the canvas, so other birds take the places of those that need it.
        let has = Has::of(&stage);
        let stage = Stage {
            water: stage.water.filter(|_| !no_water),
            ground: stage.ground.filter(|_| !no_ground),
            sky: if no_sky { 0.0 } else { stage.sky },
            ..stage
        };
        let choice = Choice {
            stage: Some(stage),
            ..choice.clone()
        };
        let mut scene = plan(birds, skins, &choice);
        let gone = [(no_water, "water"), (no_ground, "ground"), (no_sky, "sky")];
        for (_, what) in gone.into_iter().filter(|(is_gone, _)| *is_gone) {
            let none = has.lacks("No", what);
            let same = scene.left_out.iter_mut().filter(|(_, why)| *why == none);
            same.for_each(|(_, why)| *why = has.lacks("Too little", what));
        }
        return scene;
    }
    let used = [
        water.filter(|_| needs.water > 0),
        ground.filter(|_| needs.ground > 0),
    ];
    let mut zones = Vec::from_iter(used.into_iter().flatten());
    if zones.is_empty() {
        zones.extend(water.into_iter().chain(ground));
    }
    let end = match stage.sky {
        0.0 => height,
        sky => on_canvas(sky),
    };
    let tops = || zones.iter().map(|zone| zone[0]);
    let air = tops().reduce(f32::max).unwrap_or(end);
    let clear = tops().reduce(f32::min).unwrap_or(end);
    let own = stage.birds.iter().map(|&[left, top, right, bottom]| Rect {
        left: across(left),
        top: on_canvas(top),
        right: across(right),
        bottom: on_canvas(bottom),
    });
    let horizon = stage.horizon.map(on_canvas);
    let dice = Dice::new(choice.seed.wrapping_mul(0x9e37).wrapping_add(17));
    let speed = choice.lively.possible().speed;
    let long = choice.seconds * speed;
    let mut planner = Planner {
        choice,
        canvas,
        air: air.clamp(0.4 * height, height),
        clear: clear.clamp(0.4 * height, height),
        water,
        ground,
        sky,
        room: stage.across.map(across),
        sizes: Sizes::new(horizon, &zones, on_canvas(1.0)),
        own: own.collect(),
        cover: stage.cover.map(|cover| Hides {
            ridge: {
                let last = (cover.ridge.len() - 1) as f32;
                let at = |x: f32| (x / last - part.left) / part.size().x * width;
                let ridge = cover.ridge.iter().enumerate();
                let ridge = ridge.map(|(k, y)| Point::new(at(k as f32), on_canvas(*y)));
                ridge.collect()
            },
            across: cover.across.map(across),
            feet: on_canvas(cover.feet),
        }),
        dice,
        count: players.len().max(1),
        long,
        moments: Moments::default(),
        passes: Vec::new(),
        pod: 0.0,
        trip: [0.0; 2],
        actors: Vec::new(),
        tracks: Vec::new(),
    };
    let has = Has {
        sky: planner.sky.is_some(),
        water: planner.water.is_some(),
        ground: planner.ground.is_some(),
        cover: planner.cover.is_some(),
        ..Has::of(&stage)
    };
    left_out.extend(drop_misfits(&mut players, choice.plot, has));
    if !has.sky && players.iter().any(|player| player.role == Role::Perch) {
        let known = "No sky, and few other birds";
        reasons.push(Reason::new(
            known,
            Source::Stage,
            "Only one wire, at the top",
        ));
    }

    let count = players.len().max(1) as f32;
    let side = canvas
        .x
        .min(canvas.y)
        .min(0.8 * (canvas.x * canvas.y).sqrt());
    let usual = LARGEST * side / libm::powf(count, SMALLER);
    // The true sizes of a swan and a wren are too different for one picture, but not their square roots.
    let root = |player: &Player| {
        let size = player.habit.size(player.role == Role::Fly);
        size.map(f32::sqrt)
    };
    let middle = median(players.iter().filter_map(root));
    let usual = match planner.size_of_own(&stage.traits, middle) {
        // The birds in the picture show how far away it is. Specks are no fun, however.
        Some((size, known)) => {
            let so = "The others are about as large, or a little larger";
            reasons.push(Reason::new(known, Source::Stage, so));
            size.clamp(SPECK * usual, usual)
        }
        None => usual,
    };
    for player in &mut players {
        let bird = &birds[player.bird];
        let root = player.habit.size(player.role == Role::Fly).map(f32::sqrt);
        let times = root.zip(middle).map_or(1.0, |(own, middle)| own / middle);
        let times = times.clamp(DIFFERENT[0], DIFFERENT[1]);
        let Point { x: wide, y: high } = player.bounds.size();
        let room = match player.role {
            Role::Fly => planner.air,
            _ => canvas.y,
        };
        let size = (usual * times)
            .min(WIDEST * canvas.x / wide)
            .min(HIGHEST * room / high);
        // A blurred bird is smaller, but not by much, because the blur of dark and white birds is hard to measure.
        let crisp = match bird.about.detail {
            Some(detail) if detail <= BLURRED => (1.4 * bird.crisp()).max(0.75 * size),
            _ => f32::MAX,
        };
        let coarse = 1.6 * bird.unit;
        player.size = size.min(crisp).min(coarse);
        let why = player.habit.why_size(player.role == Role::Fly, times);
        player.reasons.push(why);
        if player.size < size {
            let known = if crisp < coarse {
                "Blurred in its photo"
            } else {
                "Small in its photo"
            };
            let less = 100.0 * (1.0 - player.size / size);
            let so = format!("Drawn {less:.0}% smaller");
            player.reasons.push(Reason::new(known, Source::Photo, so));
        }
    }
    // Birds that stand or swim side by side should leave some room between them.
    for roles in [&[Role::Walk][..], &[Role::Swim, Role::Wade]] {
        // Those behind the grass don't stand between the others.
        let of_these = |player: &&mut Player| roles.contains(&player.role) && !player.hides_feet();
        let wide = |player: &mut Player| player.bounds.size().x * player.size;
        let all = players.iter_mut().filter(of_these).map(wide).sum::<f32>();
        let room = MOST_COVERED * (planner.room[1] - planner.room[0]);
        let less = (room / all.max(1.0)).min(1.0);
        for player in players.iter_mut().filter(of_these) {
            player.size *= less;
        }
        if less < 1.0 {
            let count = players.iter_mut().filter(of_these).count();
            let known = match roles[0] {
                Role::Walk => format!("{count} birds share the ground"),
                _ => format!("{count} birds share the water"),
            };
            let so = format!("They are {:.0}% smaller", 100.0 * (1.0 - less));
            reasons.push(Reason::new(known, Source::Stage, so));
        }
    }
    // The same for birds that circle, whose wings need a lot of room.
    let is_on_surface = |player: &Player| !matches!(player.role, Role::Fly | Role::Perch);
    if !players.iter().any(is_on_surface) {
        let area = |player: &Player| {
            let Point { x, y } = player.bounds.size();
            x * y * player.size * player.size
        };
        let flying = |player: &&mut Player| player.role == Role::Fly;
        let all = (players.iter_mut().filter(flying))
            .map(|player| area(player))
            .sum::<f32>();
        let less = (FULL_SKY * width * planner.air / all.max(1.0))
            .sqrt()
            .min(1.0);
        for player in players.iter_mut().filter(flying) {
            player.size *= less;
        }
        if less < 1.0 {
            let count = players.iter_mut().filter(flying).count();
            let known = format!("{count} birds share the sky");
            let so = format!("They are {:.0}% smaller", 100.0 * (1.0 - less));
            reasons.push(Reason::new(known, Source::Stage, so));
        }
    }
    let of = |role: Role| {
        let has_role = |player: &&Player| player.role == role && !player.hides_feet();
        Vec::from_iter(players.iter().filter(has_role))
    };
    let hidden = Vec::from_iter(players.iter().filter(|player| player.hides_feet()));
    planner.set_times(&players, rests, pair.is_some());
    let wires = planner.perch(&of(Role::Perch), of(Role::Perch).len() < players.len());
    planner.hide(&hidden);
    if rests {
        planner.stand(&of(Role::Walk), planner.ground);
        // It is only shallow near the edge.
        let water = planner.water;
        let shallow = water.map(|[far, near]| [far + 0.6 * (near - far), near]);
        planner.stand(&of(Role::Wade), shallow);
        planner.float(&of(Role::Swim));
    } else {
        planner.walk(&of(Role::Walk));
        // The pod needs a lot of room, and those that stay near the edge find a place beside it.
        planner.swim(&of(Role::Swim));
        planner.wade(&of(Role::Wade));
        planner.fly(&of(Role::Fly));
    }
    let leaves = pair.as_ref().map(|(who, _)| *who);
    planner.enliven(&players, leaves);
    if let Some((who, flying)) = &pair {
        if let Some(who) = players.iter().find(|player| player.bird == *who) {
            planner.trip(who, flying);
        }
    }
    left_out.sort_unstable_by_key(|(bird, _)| *bird);
    Scene {
        zones: Zones {
            water,
            ground,
            across: planner.room,
            horizon,
        },
        reasons,
        size: choice.size,
        seconds: choice.seconds,
        speed,
        begin: if rests { 0.0 } else { planner.begin() },
        stage,
        part,
        wires,
        cover: planner
            .cover
            .filter(|_| !hidden.is_empty())
            .map(|cover| cover.feet),
        own: planner.own,
        actors: planner.actors,
        left_out,
    }
}

fn wish(choice: &Choice, bird: usize) -> Wish {
    choice.wishes.get(&bird).copied().unwrap_or_default()
}

/// `Stage::cover` on the canvas.
struct Hides {
    ridge: Vec<Point>,
    across: [f32; 2],
    feet: f32,
}

impl Hides {
    /// The height below which all of it between two places is hidden.
    fn top(&self, left: f32, right: f32) -> f32 {
        let at = |x: f32| {
            let pairs = self.ridge.windows(2);
            let mut pairs = pairs.filter(move |pair| (pair[0].x..=pair[1].x).contains(&x));
            let pair = pairs.next()?;
            let share = (x - pair[0].x) / (pair[1].x - pair[0].x);
            Some(pair[0].y + (pair[1].y - pair[0].y) * share)
        };
        let between = self.ridge.iter().filter(|p| (left..right).contains(&p.x));
        let all = between.map(|p| p.y).chain(at(left)).chain(at(right));
        all.fold(0.0, f32::max)
    }
}

/// What would spoil a scene about a bird.
struct Fault {
    /// Such a bird is only there if nobody else is.
    is_large: bool,
    known: String,
    from: Source,
}

fn fault(bird: &Bird, role: Role, has_heads: bool) -> Option<Fault> {
    let [left, top, right, bottom] = bird.is_cut;
    // In the water, the lower edge isn't seen.
    let is_cut = left || top || right || bottom && role != Role::Swim;
    let (is_large, known, from) = if bird.about.others > 0 {
        let known = "it overlaps another bird in its photo";
        (true, known.into(), Source::Photo)
    } else if bird.is_torn() {
        (true, Flaw::Torn.to_string(), Source::Outline)
    } else if is_cut {
        (true, Flaw::CutOff.to_string(), Source::Outline)
    } else if has_heads && bird.head.is_none() {
        (true, Flaw::Headless.to_string(), Source::Photo)
    } else if role == Role::Perch && has_open_wings(bird) {
        (true, "its wings are open".into(), Source::Photo)
    } else if bird.has_lost_part {
        (false, Flaw::Torn.to_string(), Source::Outline)
    } else if role == Role::Perch && bird.about.pose.is_none() {
        // A swimming pelican would look wrong on a wire.
        (false, "pose and feet unclear".into(), Source::Photo)
    } else {
        return None;
    };
    Some(Fault {
        is_large,
        known,
        from,
    })
}

/// What is in a picture.
#[derive(Clone, Copy)]
struct Has {
    sky: bool,
    water: bool,
    ground: bool,
    /// Something to stand behind.
    cover: bool,
    /// Whether it is somebody's photo. There can be more in it than anybody has found.
    is_photo: bool,
}

/// How the reasons end that are about what somebody has marked in a photo.
pub const MARKED: &str = "marked in the photo";

impl Has {
    fn of(stage: &Stage) -> Self {
        Self {
            sky: stage.sky > 0.0,
            water: stage.water.is_some(),
            ground: stage.ground.is_some(),
            cover: stage.cover.is_some(),
            is_photo: stage.scenery.is_none(),
        }
    }

    fn suits(&self, role: Role) -> bool {
        match role {
            Role::Swim | Role::Wade => self.water,
            Role::Walk => self.ground,
            Role::Perch => self.sky,
            Role::Fly => true,
        }
    }

    /// `how_much` is `No` or `Too little`.
    fn lacks(&self, how_much: &str, what: &str) -> Reason {
        let place = if self.is_photo {
            MARKED
        } else {
            "in the picture"
        };
        let known = format!("{how_much} {what} {place}");
        Reason::new(known, Source::Stage, LEFT_OUT)
    }
}

/// Keeps the best photo of each series. Returns the birds of the others. In a scene at rest, a bird in the air can be the same as
/// one that rests, so the series has a photo for each.
fn drop_repeated(
    players: &mut Vec<Player>,
    choice: &Choice,
    worth: impl Fn(&Player) -> (bool, f32),
) -> Vec<(usize, Reason)> {
    let flies = |player: &Player| choice.plot == Plot::Rest && player.role == Role::Fly;
    let mut best: BTreeMap<(usize, bool), ((bool, f32), usize)> = BTreeMap::new();
    for player in players.iter() {
        if let Some(shot) = choice.shots.get(player.bird) {
            let one = (worth(player), shot.photo);
            let best = best.entry((shot.series, flies(player))).or_insert(one);
            if one.0 > best.0 {
                *best = one;
            }
        }
    }
    let mut left_out = Vec::new();
    players.retain(|player| {
        let shot = choice.shots.get(player.bird);
        let is_best = shot.is_none_or(|shot| {
            let (_, photo) = best[&(shot.series, flies(player))];
            photo == shot.photo
        });
        if !is_best {
            let known = "Same series as another photo";
            let so = "Left out, because both show the same birds";
            left_out.push((player.bird, Reason::new(known, Source::Photo, so)));
        }
        is_best
    });
    left_out
}

/// Takes away the birds that have no place in such a picture. Returns them with the reasons.
fn drop_misfits(players: &mut Vec<Player>, plot: Plot, has: Has) -> Vec<(usize, Reason)> {
    // Birds whose feet are hidden in the photo can stand behind something. Otherwise, they are only there if they are alone.
    let all_hide = players.iter().all(Player::hides_feet);
    let fault = |player: &Player| match player.role {
        Role::Swim | Role::Wade if !has.water => Some(has.lacks("No", "water")),
        Role::Walk if !has.ground => Some(has.lacks("No", "ground")),
        Role::Walk if player.hides_feet() && !has.cover && !all_hide => Some(Reason::new(
            "Hidden feet, and nothing in the picture to stand behind",
            Source::Photo,
            LEFT_OUT,
        )),
        _ => None,
    };
    let others = players.iter().filter(|player| {
        let is_other = match player.role {
            Role::Perch => false,
            Role::Fly => plot != Plot::Rest,
            _ => true,
        };
        is_other && fault(player).is_none()
    });
    // A wire in front of a meadow looks wrong, but better than a picture with hardly any birds.
    let has_wires = has.sky || others.count() < FEW;
    let mut left_out = Vec::new();
    players.retain(|player| {
        let why = match player.role {
            Role::Perch if !has_wires => Some(has.lacks("No", "sky")),
            _ => fault(player),
        };
        let is_in = why.is_none();
        left_out.extend(why.map(|why| (player.bird, why)));
        is_in
    });
    left_out
}

/// The same text with a capital letter.
fn sentence(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().map(|letter| letter.to_ascii_uppercase());
    String::from_iter(first.into_iter().chain(letters))
}

/// Keeps at most so many birds: the clearest ones, of as many species as possible. Returns the others. The bird
/// `chosen` stays.
fn pick(
    players: &mut Vec<Player>,
    birds: &[Bird],
    seed: u64,
    most: usize,
    chosen: Option<usize>,
) -> Vec<(usize, Reason)> {
    if players.len() <= most {
        return Vec::new();
    }
    let mut dice = Dice::new(seed ^ 0x51c7);
    let mut score = |player: &Player| {
        let is_chosen = chosen == Some(player.bird);
        player.worth(birds) + if is_chosen { 1e3 } else { 0.0 } + dice.between(0.0, 0.3)
    };
    let scores = Vec::from_iter(players.iter().map(&mut score));
    let mut picked: Vec<usize> = Vec::new();
    while picked.len() < most {
        let worth = |k: &usize| {
            let same = picked
                .iter()
                .filter(|other| players[**other].habit == players[*k].habit);
            scores[*k] - 0.5 * same.count() as f32
        };
        let others = (0..players.len()).filter(|k| !picked.contains(k));
        let Some(best) = others.max_by(|a, b| worth(a).total_cmp(&worth(b))) else {
            break;
        };
        picked.push(best);
    }
    let mut number = 0..;
    let mut left_out = Vec::new();
    players.retain(|player| {
        let is_picked = number.next().is_some_and(|k| picked.contains(&k));
        if !is_picked {
            let known = format!("The scene has room for {most}");
            let so = "Left out, because others are clearer or of other species";
            left_out.push((player.bird, Reason::new(known, Source::Photo, so)));
        }
        is_picked
    });
    left_out
}

/// A bird that rests, and the position of one in the air that can take its place, because it is of the same species. The best
/// one is seen from the side and is as sharp as possible.
fn find_pair(
    birds: &[Bird],
    resting: &[Player],
    flying: &[Player],
    seed: u64,
) -> Option<(usize, usize)> {
    let species = |player: &Player| {
        let names = birds[player.bird].about.names.as_ref()?;
        // A genus or a family can have very different birds.
        let name = names.scientific.as_str();
        name.contains(' ').then_some(name)
    };
    let mut dice = Dice::new(seed ^ 0x9a1f);
    let mut best: Option<(f32, usize, usize)> = None;
    for one in resting {
        for (k, other) in flying.iter().enumerate() {
            let is_same = species(one).is_some() && species(one) == species(other);
            let (true, Some(takeoff)) = (is_same, Takeoff::new(one.skin, other.skin)) else {
                continue;
            };
            let is_side = takeoff.is_from_side && other.view != View::Front;
            let sharp = birds[other.bird].crisp().min(birds[one.bird].crisp());
            // A leap needs legs.
            let score = if is_side { 2.0 } else { 0.0 }
                + if one.hides_feet() { 0.0 } else { 2.0 }
                + (sharp / 200.0).min(1.0)
                + dice.roll();
            if best.is_none_or(|(most, ..)| score > most) {
                best = Some((score, one.bird, k));
            }
        }
    }
    best.map(|(_, one, k)| (one, k))
}

impl Player<'_> {
    /// How good its photo is.
    fn worth(&self, birds: &[Bird]) -> f32 {
        /// A bird that looks sharp at this size, in pixels per unit, is sharp enough.
        const CRISP: f32 = 150.0;
        let clear = (birds[self.bird].crisp() / CRISP).min(1.0);
        let is_side = matches!(self.view, View::Side { .. });
        clear + if is_side { 0.3 } else { 0.0 }
    }

    fn body(&self) -> Body {
        let axis = self.skin.rig.axis;
        let goes_right = !matches!(self.view, View::Side { goes_right: false });
        Body {
            size: self.size,
            view: self.view,
            pitch: pitch(axis, goes_right),
            half: self.bounds.size() / 2.0,
            hull: 0.62 * self.bounds.size().x / 2.0,
        }
    }

    /// Its feet can't be seen, although it stands on the ground.
    fn hides_feet(&self) -> bool {
        self.role == Role::Walk && self.skin.rig.legs.is_empty()
    }

    fn looks_right(&self) -> bool {
        match self.view {
            View::Side { goes_right } => goes_right,
            _ => self.skin.rig.faces_right,
        }
    }

    /// The point that is on the ground, the water line or the wire.
    fn base(&self) -> Point {
        let rig = &self.skin.rig;
        let bounds = &self.bounds;
        match self.role {
            Role::Fly => Point::default(),
            // The photo shows a swimmer from a little above, so its lower edge is in front of the water line.
            Role::Swim => Point::new(rig.body.x, bounds.bottom - 0.08 * bounds.size().y),
            _ => {
                let mut feet = Vec::from_iter(rig.legs.iter().map(|leg| leg.foot));
                if feet.is_empty() {
                    feet.clone_from(&self.feet);
                }
                // The toes of a bird that wades are under water.
                let shallow = bounds.bottom - 0.03 * bounds.size().y;
                if feet.is_empty() {
                    // The tail can reach far below the feet.
                    let below = rig.body.y + BELOW * rig.girth;
                    let down = match self.role {
                        Role::Wade => shallow,
                        _ => below.min(bounds.bottom),
                    };
                    return Point::new(rig.body.x, down);
                }
                let sum = feet.iter().fold(Point::default(), |sum, foot| sum + *foot);
                let middle = sum / feet.len() as f32;
                let lowest = feet.iter().map(|foot| foot.y).fold(f32::MIN, f32::max);
                let down = match self.role {
                    // The toes are in front of the foot.
                    Role::Walk => (lowest + 0.05).max(bounds.bottom - 0.10).min(bounds.bottom),
                    Role::Wade => shallow,
                    _ => middle.y,
                };
                Point::new(middle.x, down)
            }
        }
    }
}

impl Planner<'_> {
    /// The usual size of the birds in the picture that stand or swim where others can, if they were as near as the nearest ones,
    /// and how that is known. `traits` are those of the birds in the picture, and `middle` is the root of the true size of the
    /// others.
    fn size_of_own(
        &self,
        traits: &[Option<Traits>],
        middle: Option<f32>,
    ) -> Option<(f32, &'static str)> {
        /// The size to the eye of a typical bird, in units of the root of the area of its box.
        const TYPICAL: f32 = 0.6;
        let is_in =
            |y: f32, zone: &[f32; 2]| (zone[0]..=zone[1] + 0.02 * self.canvas.y).contains(&y);
        let zones = Vec::from_iter(self.water.into_iter().chain(self.ground));
        let there = (self.own.iter().enumerate())
            .filter(|(_, own)| zones.iter().any(|zone| is_in(own.bottom, zone)));
        let size = |own: &Rect| {
            let Point { x, y } = own.size();
            TYPICAL * (x * y).sqrt() / self.sizes.at(own.bottom)
        };
        // If their species are known as well, a swan isn't drawn as small as the ducks that are there.
        let true_size = |(k, own): (usize, &Rect)| {
            let root = traits.get(k)?.as_ref()?.size(false).sqrt();
            Some(size(own) * middle? / root)
        };
        let known = median(there.clone().filter_map(true_size));
        if let Some(size) = known {
            return Some((size, "Birds in the picture, and their species"));
        }
        let size = median(there.map(|(_, own)| size(own)))?;
        Some((size, "Birds in the picture"))
    }

    fn actor(&self, player: &Player, route: Route, why: &Why) -> Actor {
        let seed = self.choice.seed.wrapping_mul(1000) + player.bird as u64;
        let mut dice = Dice::new(seed ^ 0x5ce4e);
        let mut reasons = player.reasons.clone();
        let wish = wish(self.choice, player.bird);
        let lively = self.choice.lively.possible();
        let flap = if player.role == Role::Fly && player.skin.can_beat() {
            let flight = player.habit.flight();
            let often = lively.often * wish.often;
            let flap = Flap::new(flight, &player.skin.rig, often, self.long, &mut dice);
            reasons.push(player.habit.why_flight(flap.so()));
            Some(flap)
        } else {
            if player.role == Role::Fly {
                let known = "Unclear where its wings are";
                reasons.push(Reason::new(known, Source::Photo, "Glides all the time"));
            }
            None
        };
        reasons.extend_from_slice(&why.reasons);
        let much = match player.role {
            // In the air, a head that moves with each breath looks like shaking.
            Role::Fly => Moves {
                blink: lively.much,
                ..Moves::all(0.0)
            },
            _ => Moves::all(lively.much * wish.much),
        };
        Actor {
            bird: player.bird,
            name: player.habit.name().map(Into::into),
            role: player.role,
            verb: why.verb,
            flaw: player.flaw.clone(),
            reasons,
            body: player.body(),
            base: player.base(),
            route,
            flap,
            idle: Idle::new(self.long, much, &mut dice),
            trip: None,
            is_hidden: player.hides_feet(),
        }
    }

    /// Decides when the things happen that everybody looks at, before anything else gets its moments.
    fn set_times(&mut self, players: &[Player], rests: bool, leaves: bool) {
        let long = self.long;
        let often = self.choice.lively.possible().often;
        let [before, after] = QUIET.map(|quiet| quiet / often.max(1.0));
        let mut quiet = Vec::new();
        if leaves {
            self.trip = [[0.28, 0.40], [0.76, 0.85]].map(|[a, b]| self.dice.between(a, b) * long);
            quiet.extend(self.trip.map(|time| [time - before, time + after]));
        }
        self.pod = self.dice.roll();
        if !rests {
            let swims = |player: &Player| player.role == Role::Swim && player.view != View::Front;
            if players.iter().any(swims) {
                let turns = [0.25, 0.75].map(|part| (part - self.pod) * long);
                quiet.extend(turns.map(|time| [time - before / 2.0, time + after / 2.0]));
            }
            let passes = players.iter().any(|player| player.role == Role::Fly)
                && players
                    .iter()
                    .any(|player| !matches!(player.role, Role::Fly | Role::Perch));
            if passes {
                let count = (long * often.clamp(1.0, 2.0) / PASSES).round().max(1.0);
                let first = self.dice.roll();
                for k in 0..count as usize {
                    let time = (first + (k as f32 + self.dice.between(-0.22, 0.22)) / count) * long;
                    self.passes.push(time.rem_euclid(long));
                    quiet.push([time - before, time + after]);
                }
            }
        }
        let wishes = players.iter().map(|player| wish(self.choice, player.bird));
        let wishes = Vec::from_iter(wishes);
        self.moments = Moments::new(long, often / GAP, &wishes, quiet, &mut self.dice);
    }

    /// Gives the moments that are left to the birds. All of them have their places now.
    fn enliven(&mut self, players: &[Player], leaves: Option<usize>) {
        let long = self.long;
        let moments = std::mem::take(&mut self.moments);
        let mut dice = self.dice.fork();
        let rests = self.choice.plot == Plot::Rest;
        let mut members = Vec::new();
        let mut whose = Vec::new();
        for (k, actor) in self.actors.iter().enumerate() {
            let player = players.iter().find(|player| player.bird == actor.bird);
            let Some(player) = player.filter(|player| player.role != Role::Fly) else {
                continue;
            };
            let rig = &player.skin.rig;
            let is_side = matches!(player.view, View::Side { .. });
            let looks_at_us = rig.head.is_some_and(|head| head.looks_at_us);
            let can = Can {
                look: rig.head.is_some(),
                looks_at_us,
                preen: is_side
                    && rig.head.is_some()
                    && !looks_at_us
                    && (rests || player.role != Role::Swim),
                peck: is_side && !player.hides_feet() && player.role == Role::Walk,
                flick: rig.tail.is_some(),
                ..Can::default()
            };
            let mut busy = match &actor.route {
                Route::Ground(ground) => ground.busy(long),
                Route::Sit(sit) => sit.turns.iter().map(|turn| [*turn, Sit::TAKES]).collect(),
                _ => Vec::new(),
            };
            if leaves == Some(actor.bird) {
                let [leaves, lands] = self.trip;
                busy.push([leaves - 2.0, lands - leaves + 4.0]);
            }
            let at = actor.route.spot(0.0, long, player.skin, &actor.body);
            members.push(Member {
                can,
                at: at.map_or(Point::default(), |spot| {
                    spot.at / self.canvas.x.max(self.canvas.y)
                }),
                wish: wish(self.choice, actor.bird),
                busy,
                idle: actor.idle.clone(),
            });
            whose.push(k);
        }
        deal(&mut members, moments, &mut dice);
        for (k, member) in whose.into_iter().zip(members) {
            self.actors[k].idle = member.idle;
        }
    }

    /// When each of these birds goes somewhere and comes back, or turns around and back. All of them together get this part of
    /// the moments if they are at least half of the birds, and most of them do nothing of the kind. Some go on to another place
    /// before they come back, with the chance `goes_on`.
    fn times(
        &mut self,
        players: &[&Player],
        part: f32,
        least: usize,
        goes_on: f32,
        can: impl Fn(&Player) -> bool,
    ) -> Vec<Vec<f32>> {
        let wishes = players.iter().map(|player| match can(player) {
            true => wish(self.choice, player.bird),
            false => Wish {
                often: 0.0,
                ..Wish::default()
            },
        });
        let wishes = Vec::from_iter(wishes);
        let weights = wishes
            .iter()
            .map(|wish| wish.often.min(1.0) * self.dice.between(0.5, 1.5));
        let weights = Vec::from_iter(weights);
        let these = (2.0 * players.len() as f32 / self.count as f32).min(1.0);
        // How many times they go somewhere in this part of the moments, and when.
        let count = |moments: &Moments, these: f32, dice: &mut Dice| {
            (these * part * moments.count / (2.0 + goes_on) + dice.roll()).floor() as usize
        };
        let take = |moments: &mut Moments, count: usize, own: &mut Vec<f32>, dice: &mut Dice| {
            let rest = moments.rest;
            let away = [AWAY[0].min(0.4 * rest).max(2.2), AWAY[1].min(rest).max(5.0)];
            for _ in 0..count {
                let parts = if dice.roll() < goes_on { 3 } else { 2 };
                own.extend(moments.row(parts, away, own, dice));
            }
        };
        let (moments, dice) = (&mut self.moments, &mut self.dice);
        let more = wishes.iter().map(|wish| moments.more(*wish, dice));
        let more = Vec::from_iter(more);
        let all = count(moments, these, dice).max(least);
        let times = share(all, &weights, dice).into_iter().zip(more);
        let times = times.map(|(usual, mut more)| {
            let mut own = Vec::new();
            take(moments, usual, &mut own, dice);
            let others = count(&more, 1.0, dice);
            take(&mut more, others, &mut own, dice);
            own.sort_by(f32::total_cmp);
            own
        });
        times.collect()
    }

    fn track(&self, actor: &Actor, player: &Player) -> Track {
        let seconds = self.long;
        let (half, middle) = (player.bounds.size() / 2.0, player.bounds.center());
        let at = |k: usize| {
            let time = seconds * k as f32 / MOMENTS as f32;
            let shown = actor.at(time, seconds, player.skin)?;
            Some(shown.bounds(half, middle))
        };
        (0..MOMENTS).map(at).collect()
    }

    /// The moment at which the loop begins: the first one at which most can be seen of the birds, because some fly past, and the
    /// first frame is what people see while the rest is on its way.
    fn begin(&self) -> f32 {
        let canvas = Rect::around([Point::default(), self.canvas]);
        let seen = |k: usize| {
            let birds = Vec::from_iter(self.tracks.iter().filter_map(|track| track[k].as_ref()));
            let alone = birds.iter().enumerate().map(|(number, bird)| {
                let covered = birds[..number].iter().map(|other| shared(bird, other));
                shared(bird, &canvas) - covered.sum::<f32>()
            });
            alone.sum::<f32>()
        };
        let mut best = (0, seen(0));
        for k in 1..MOMENTS {
            let seen = seen(k);
            if seen > best.1 + 0.05 {
                best = (k, seen);
            }
        }
        self.long * best.0 as f32 / MOMENTS as f32
    }

    /// How much birds cover each other or crowd together, and how far they are outside if they shouldn't be.
    fn cost(&self, track: &Track, stays: bool) -> f32 {
        let overlap = |a: &Rect, b: &Rect| {
            let wide = (a.right.min(b.right) - a.left.max(b.left)).max(0.0);
            let high = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0);
            let area = |r: &Rect| r.size().x * r.size().y;
            wide * high / area(a).min(area(b)).max(1.0)
        };
        /// A bird is hidden if another one is in front of so much of it, and it may be so for this part of the loop.
        const HIDDEN: f32 = 0.2;
        const RARELY: f32 = 0.35;
        /// Birds that are closer together than this part of the canvas look like a crowd, unless they belong together.
        const CROWD: f32 = 0.3;
        let size = self.canvas;
        let mut cost = 0.0;
        let mut hidden = 0;
        for (k, now) in track.iter().enumerate() {
            let Some(now) = now else {
                continue;
            };
            let mut is_hidden = false;
            for other in self.tracks.iter().filter_map(|other| other[k].as_ref()) {
                let near = now.grown(0.25 * now.size().y);
                let covered = overlap(now, other);
                cost += covered + 3.0 * covered * covered + 0.4 * overlap(&near, other);
                let apart = now.center() - other.center();
                let apart = Point::new(apart.x / size.x, apart.y / size.y).length();
                cost += 0.3 * (1.0 - apart / CROWD).max(0.0);
                is_hidden |= covered > HIDDEN;
            }
            // It may go behind or in front of the birds in the picture, but not all the time.
            for own in &self.own {
                let covered = overlap(now, own);
                cost += 0.4 * covered;
                is_hidden |= covered > HIDDEN && own.bottom > now.bottom;
            }
            hidden += usize::from(is_hidden);
            if stays {
                let out = (-now.left).max(now.right - self.canvas.x).max(-now.top);
                cost += 3.0 * (out / now.size().x.max(1.0)).max(0.0);
            }
        }
        cost + 2.0 * (hidden as f32 - RARELY * track.len() as f32).max(0.0)
    }

    /// Adds birds that belong together, on the best of some random routes. `routes` gives one for each of them, and `why` is the
    /// reason for this kind of route.
    fn add(
        &mut self,
        players: &[&Player],
        stays: bool,
        mut why: Why,
        mut routes: impl FnMut(&Self, &mut Dice) -> Vec<Route>,
    ) {
        let known = "The best of some random places";
        let so = "Where it is, and in which direction it goes";
        why.reasons.push(Reason::new(known, Source::Chance, so));
        let mut best: Option<(f32, Vec<(Actor, Track)>)> = None;
        for _ in 0..TRIES {
            let mut dice = self.dice.fork();
            let routes = routes(self, &mut dice);
            let mut added = Vec::new();
            let mut cost = 0.0;
            for (player, route) in players.iter().zip(routes) {
                let actor = self.actor(player, route, &why);
                let track = self.track(&actor, player);
                cost += self.cost(&track, stays);
                added.push((actor, track));
            }
            if best.as_ref().is_none_or(|(least, _)| cost < *least) {
                best = Some((cost, added));
            }
        }
        for (actor, track) in best.into_iter().flat_map(|(_, added)| added) {
            self.actors.push(actor);
            self.tracks.push(track);
        }
    }

    /// Adds the reasons for a place on the water or on the ground, where the bird does something.
    fn why_place(&self, why: Why, place: &str, so: &str) -> Why {
        let known = format!("{place} in the picture");
        let why = why.with(Reason::new(known, Source::Stage, so));
        match self.sizes.horizon {
            Some(_) => {
                let so = "Larger where it is nearer";
                why.with(Reason::new("Height of the horizon", Source::Stage, so))
            }
            None => why,
        }
    }

    /// A height in a zone, from its far edge at 0 to its near edge at 1.
    /// If the water or the ground begins at the top of the picture, there is still room for the head of this bird.
    fn lane(&self, player: &Player, [far, near]: [f32; 2], part: f32) -> f32 {
        let high = (player.base().y - player.bounds.top) * player.size;
        // The bird gets larger on the way down.
        let far = (0..3).fold(far, |y, _| far.max(1.1 * high * self.sizes.at(y)));
        let far = far.min(near);
        far + (near - far) * part
    }

    fn walk(&mut self, players: &[&Player]) {
        let Some(zone) = self.ground else {
            return;
        };
        let order = self.shuffled(players.len());
        let can =
            |player: &Player| player.view != View::Front && player.habit.gait() != Gait::Barely;
        let times = self.times(players, WALKS, 1, 0.3, can);
        for ((player, lane), goes) in players.iter().zip(order).zip(times) {
            let (verb, so) = match player.habit.gait() {
                Gait::Barely => ("Stands", Some("Stays where it is")),
                _ if goes.is_empty() => ("Stands", None),
                Gait::Walks => ("Walks", Some("Goes step by step")),
                Gait::Runs => ("Runs", Some("Runs a little and stops")),
                Gait::Hops | Gait::Climbs => ("Hops", Some("Hops on the ground")),
            };
            let mut why = Why::new(verb);
            why.reasons.extend(so.map(|so| player.habit.why_gait(so)));
            let why = self.why_place(why, "Ground", "Is somewhere on it");
            self.add(&[player], true, why, |planner, dice| {
                let part = (lane as f32 + dice.between(0.2, 0.8)) / players.len() as f32;
                let y = planner.lane(player, zone, 0.12 + 0.76 * part);
                vec![planner.to_and_fro(player, y, 0.62, player.habit.gait(), &goes, dice)]
            });
        }
    }

    fn wade(&mut self, players: &[&Player]) {
        let Some(zone) = self.water else {
            return;
        };
        let times = self.times(players, WALKS, 1, 0.3, |player| player.view != View::Front);
        for (player, goes) in players.iter().zip(times) {
            let verb = if goes.is_empty() { "Stands" } else { "Wades" };
            let why = self.why_place(Why::new(verb), "Water", SHALLOW);
            self.add(&[player], true, why, |planner, dice| {
                // It is only shallow near the edge.
                let y = planner.lane(player, zone, dice.between(0.68, 0.95));
                vec![planner.to_and_fro(player, y, 0.25, Gait::Walks, &goes, dice)]
            });
        }
    }

    /// Birds whose feet can't be seen in the photo. They stand behind something, or else in front of the others, where the edge of
    /// the canvas hides their feet.
    fn hide(&mut self, players: &[&Player]) {
        for player in players {
            let so = match self.cover {
                Some(_) => "Stands behind the grass",
                None => "Stands at the lower edge of the picture",
            };
            let why = Why::new("Stands").with(Reason::new("Hidden feet", Source::Photo, so));
            self.add(&[player], true, why, |planner, dice| {
                let high = player.bounds.size().y * player.size;
                let ([left, right], near) = match &planner.cover {
                    Some(cover) => {
                        // As large as those on the ground in front of it.
                        let far = planner.ground.map_or(cover.feet, |ground| ground[0]);
                        (cover.across, planner.sizes.at(cover.feet.max(far)))
                    }
                    None => ([0.0, planner.canvas.x], 1.1),
                };
                let margin = player.body().half.x * player.size * near;
                let x = dice.between(left + margin, (right - margin).max(left + margin + 1.0));
                let y = match &planner.cover {
                    Some(cover) => {
                        // Most of a small bird is above it. The feet can be below what the photo shows, or above the
                        // end of the tail.
                        let top = cover.top(x - margin, x + margin);
                        let legs = (player.base().y - player.bounds.bottom) * player.size * near;
                        let y = cover.feet.min(top + 0.4 * high * near) + legs;
                        y.max(top + 0.1 * high * near)
                    }
                    None => planner.canvas.y + 0.04 * high,
                };
                let is_left = x < planner.canvas.x / 2.0;
                vec![Route::Sit(Sit {
                    at: Point::new(x, y),
                    goes_right: is_left == (dice.roll() < 0.75),
                    turns: Vec::new(),
                    near,
                })]
            });
        }
    }

    /// Birds that stand in their places, farther ones between nearer ones.
    fn stand(&mut self, players: &[&Player], zone: Option<[f32; 2]>) {
        let Some(zone) = zone else {
            return;
        };
        let order = self.shuffled(players.len());
        let turns = self.times(players, TURNS, 0, 0.0, |player| player.view != View::Front);
        for ((player, lane), turns) in players.iter().zip(order).zip(turns) {
            let why = Why::new("Stands");
            let why = match player.role {
                Role::Wade => self.why_place(why, "Water", SHALLOW),
                _ => self.why_place(why, "Ground", "Stands there"),
            };
            self.add(&[player], true, why, |planner, dice| {
                let part = (lane as f32 + dice.between(0.1, 0.9)) / players.len() as f32;
                let y = planner.lane(player, zone, 0.10 + 0.82 * part);
                let near = planner.sizes.at(y);
                // Most look into the scene.
                let (x, is_left) = planner.across(player, near, dice);
                vec![Route::Sit(Sit {
                    at: Point::new(x, y),
                    goes_right: is_left == (dice.roll() < 0.75),
                    turns: turns.clone(),
                    near,
                })]
            });
        }
    }

    /// Swimmers that stay in their places.
    fn float(&mut self, players: &[&Player]) {
        let Some(zone) = self.water else {
            return;
        };
        for player in players {
            let why = self.why_place(Why::new("Drifts"), "Water", "Drifts a little there");
            self.add(&[player], true, why, |planner, dice| {
                let line = planner.lane(player, zone, dice.between(0.2, 0.9));
                let near = planner.sizes.at(line);
                let (x, is_left) = planner.across(player, near, dice);
                vec![Route::Float(Float {
                    at: Point::new(x, line),
                    goes_right: is_left == (dice.roll() < 0.75),
                    sway: [dice.roll(), dice.roll(), dice.roll()],
                    near,
                })]
            });
        }
    }

    /// The bird `who` flies away as `flying`, which is another photo of it, and comes back. The others look up.
    fn trip(&mut self, who: &Player, flying: &Player) {
        let (seconds, [leaves, lands]) = (self.long, self.trip);
        let number = self.actors.iter().position(|actor| actor.bird == who.bird);
        let (Some(number), Some(takeoff)) = (number, Takeoff::new(who.skin, flying.skin)) else {
            return;
        };
        let actor = &mut self.actors[number];
        let known = "In the air in another photo of the same species";
        let so = "Flies away and comes back";
        let why = Reason::new(known, Source::Species, so);
        actor.reasons.insert(1, why);
        let known = "On the ground or in the water in another photo of the same species";
        let so = "Is shown while that bird is away";
        let mut reasons = flying.reasons[..1].to_vec();
        reasons.push(Reason::new(known, Source::Species, so));
        reasons.extend_from_slice(&takeoff.reasons[1..]);
        if let Route::Sit(sit) = &mut actor.route {
            // It may not turn around just before it leaves.
            sit.turns.clear();
        }
        let Some(shown) = actor.at(leaves, seconds, who.skin) else {
            return;
        };
        actor.trip = Some(Trip {
            takeoff: takeoff.clone(),
            flying: flying.bird,
            reasons,
            seat: Trip::seat_of(&shown),
            leaves,
            lands,
            canvas: self.canvas,
        });
        let (home, goes_right) = (shown.at, shown.right.x > 0.0);
        let seat = Trip::seat_of(&shown);
        let up = takeoff.at(1.1, &seat, &Pose::default()).place.at;

        // A few of the nearest ones look up, one after the other, and look after it for a while. If all did, the whole picture
        // would move at once.
        const WATCH: [usize; 2] = [3, 2];
        let mut dice = self.dice.fork();
        let places = self.actors.iter().enumerate().filter_map(|(k, other)| {
            let at = other.route.spot(leaves, seconds, who.skin, &other.body)?;
            (k != number).then(|| ((at.at - home).length() / self.canvas.x, k, at))
        });
        let mut places = Vec::from_iter(places);
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut watch = WATCH;
        let mut nearest: Option<(f32, usize)> = None;
        for (far, k, at) in places {
            let other = &mut self.actors[k];
            let looks_after = (at.width > 0.0) == goes_right;
            let is_side = matches!(other.body.view, View::Side { .. });
            if other.is_hidden && !is_side {
                continue;
            }
            let idle = &mut other.idle;
            let away = Point::new((up.x - at.at.x).abs(), at.at.y - up.y);
            let high = away.angle().clamp(0.0, 80.0);
            let turn = if looks_after { 3.0 } else { 12.0 };
            if watch[0] > 0 && dice.roll() < 0.7 {
                watch[0] -= 1;
                let known = "Another bird leaves";
                let why = Reason::new(known, Source::Chance, "Looks up after it");
                other.reasons.insert(1, why);
                let late = 0.3 + 1.5 * far + dice.between(0.0, 1.0);
                let nod = -(5.0 + 0.17 * high);
                idle.glance(leaves + late, dice.between(3.0, 8.0), turn, nod);
            }
            if watch[1] > 0 && dice.roll() < 0.4 {
                watch[1] -= 1;
                let early = dice.between(0.1, 1.2);
                idle.glance(lands - early, dice.between(1.8, 3.6), turn, -8.0);
            }
            let sits = matches!(other.route, Route::Sit(_)) && is_side && !looks_after;
            if sits && nearest.is_none_or(|(least, _)| far < least) {
                nearest = Some((far, k));
            }
        }
        // The nearest one that looks the other way turns around after it, and back when it has come home.
        if let Some((_, k)) = nearest {
            if let Route::Sit(sit) = &mut self.actors[k].route {
                let back = (lands + dice.between(1.5, 3.0)).min(seconds - 0.8);
                sit.turns = vec![leaves + dice.between(0.9, 1.6), back];
            }
        }
    }

    /// How far to the left and to the right a bird of this size can be on the water or on the ground.
    fn inside(&self, player: &Player, near: f32) -> [f32; 2] {
        let margin = player.body().half.x * player.size * near + 0.03 * self.canvas.x;
        let [left, right] = [self.room[0] + margin, self.room[1] - margin];
        if left < right {
            [left, right]
        } else {
            [(left + right) / 2.0; 2]
        }
    }

    /// A random place in this range, and whether it is in the left half of the canvas.
    fn across(&self, player: &Player, near: f32, dice: &mut Dice) -> (f32, bool) {
        let [left, right] = self.inside(player, near);
        let x = dice.between(left, right);
        (x, x < self.canvas.x / 2.0)
    }

    /// A route that covers at most this part of the canvas.
    fn to_and_fro(
        &self,
        player: &Player,
        y: f32,
        most: f32,
        gait: Gait,
        goes: &[f32],
        dice: &mut Dice,
    ) -> Route {
        let near = self.sizes.at(y);
        let body = player.body();
        let (from, is_left) = self.across(player, near, dice);
        let [left, right] = self.inside(player, near);
        let goes_right = player.view == View::Front || is_left;
        let room = if goes_right { right } else { left } - from;
        let room = room.clamp(-most * self.canvas.x, most * self.canvas.x);
        let wades = player.role == Role::Wade;
        let from = Point::new(from, y);
        Route::Ground(Ground::new(
            from,
            near,
            gait,
            wades,
            goes,
            room,
            &body,
            player.skin,
            self.long,
            dice,
        ))
    }

    fn shuffled(&mut self, count: usize) -> Vec<usize> {
        let mut order = Vec::from_iter(0..count);
        for k in (1..count).rev() {
            order.swap(k, self.dice.below(k + 1));
        }
        order
    }

    /// A pod that swims to one side and back. Its birds are in two or three rows, each between two of the row in front of it, and
    /// there is some room between them.
    fn swim(&mut self, players: &[&Player]) {
        /// In sizes of the birds, in a second.
        const FASTEST: f32 = 0.45;
        let Some(zone) = self.water else {
            return;
        };
        let (still, pod): (Vec<_>, Vec<_>) =
            (players.iter().copied()).partition(|player| player.view == View::Front);
        let middle = (zone[0] + zone[1]) / 2.0;
        let long =
            |player: &Player| 2.0 * player.body().half.x * player.size * self.sizes.at(middle);
        let [left, right] = self.room;
        let room = 0.96 * (right - left);
        let all = pod.iter().map(|player| long(player)).sum::<f32>();
        // Birds in different rows can cover each other a little if there isn't enough room.
        let dense = (0.7 * room / all.max(1.0)).clamp(0.5, 1.12);
        let rows = if pod.len() > 6 { 3 } else { 2 };
        // In a row, there is half a bird between two of them.
        let dense = dense.max(1.5 / rows as f32);
        let whole = dense * all;
        let slowest = pod
            .iter()
            .map(|player| player.size)
            .fold(f32::MAX, f32::min);
        let wide = ((room - whole) / 2.0)
            .min(FASTEST * slowest * self.long / 4.0)
            .max(0.0);
        let mut aside = Vec::new();
        let mut at = -whole / 2.0;
        for player in &pod {
            let own = dense * long(player);
            aside.push(at + own / 2.0);
            at += own;
        }
        let slack = (room - whole) / 2.0 - wide;
        let high = zone[1] - zone[0];
        let mut why = Why::new("Swims");
        if pod.len() > 1 {
            let so = "Swims together with them";
            why = why.with(Reason::new("Other swimmers", Source::Photo, so));
        }
        let why = self.why_place(why, "Water", "Swims to one side and back");
        self.add(&pod, true, why, |planner, dice| {
            let center = (left + right) / 2.0 + dice.between(-1.0, 1.0) * slack.max(0.0);
            let phase = planner.pod;
            let first = dice.below(rows);
            let deep = dice.between(-0.07, 0.07) * high;
            let swim = |k: usize, dice: &mut Dice| {
                let row = ((k + first) % rows) as f32 + dice.between(-0.22, 0.22);
                let part = 0.24 + 0.56 * (row + 0.5) / rows as f32;
                let line = planner.lane(pod[k], zone, part);
                Route::Swim(Swim {
                    center: Point::new(center + aside[k], line),
                    wide,
                    deep,
                    near: [line - deep, line + deep].map(|y| planner.sizes.at(y)),
                    // Not all turn around at the same time.
                    phase: phase + dice.between(-0.9, 0.9) / planner.long,
                    sway: [dice.roll(), dice.roll(), dice.roll()],
                })
            };
            (0..pod.len()).map(|k| swim(k, dice)).collect()
        });
        self.float(&still);
    }

    fn fly(&mut self, players: &[&Player]) {
        let (hovering, flying): (Vec<_>, Vec<_>) = (players.iter().copied())
            .partition(|player| player.habit.flight() == Some(Flight::Hovers));
        let (coming, flying): (Vec<_>, Vec<_>) =
            (flying.into_iter()).partition(|player| player.view == View::Front);
        // In front of a wide sky, birds circle in small groups. Above others, only some do, and the others pass by.
        let is_only_sky = self.actors.iter().all(|actor| actor.role == Role::Perch);
        let circling = match is_only_sky {
            true => flying.len().min(9),
            false => 0,
        };
        let (rings, passing) = flying.split_at(circling);
        let mut groups = Vec::new();
        let mut left = rings;
        while !left.is_empty() {
            let count = match left.len() {
                4 => 2,
                count => count.min(3),
            };
            let (group, others) = left.split_at(count);
            groups.push(group.to_vec());
            left = others;
        }
        let count = groups.len();
        for group in groups {
            self.circle(&group, count, is_only_sky);
        }
        let times = self.passes(passing);
        for (player, times) in passing.iter().zip(times) {
            let why = match is_only_sky {
                true => Reason::new(
                    "Many birds in the air",
                    Source::Photo,
                    "Flies past the others",
                ),
                false => Reason::new("Other birds below", Source::Photo, "Flies past above them"),
            };
            let why = Why::new("Flies past").with(why);
            self.add(&[player], false, why, |planner, dice| {
                vec![Route::Pass(planner.pass(player, &times, dice))]
            });
        }
        for player in coming {
            let why = Reason {
                so: "Comes closer from far away".into(),
                ..player.why_view.clone()
            };
            let why = Why::new("Comes closer").with(why);
            self.add(&[player], false, why, |planner, dice| {
                let (seconds, across) = (planner.long, planner.canvas.x);
                let from = Point::new(
                    dice.between(0.2, 0.8) * across,
                    dice.between(0.5, 0.85) * planner.air,
                );
                let to = Point::new(
                    from.x + dice.between(-0.3, 0.3) * across,
                    -0.06 * planner.canvas.y,
                );
                vec![Route::Approach(Approach {
                    from,
                    to,
                    distance: [9.0, 0.55],
                    starts: dice.roll() * seconds,
                    takes: 0.92 * seconds.min(16.0),
                    leaves: false,
                    sway: dice.roll(),
                })]
            });
        }
        for player in hovering {
            let why = Why::new("Hovers");
            self.add(&[player], true, why, |planner, dice| {
                let body = player.body();
                let margin = Point::new(0.8 + body.half.x, 0.6 + body.half.y) * body.size;
                let at = Point::new(
                    dice.between(margin.x, (planner.canvas.x - margin.x).max(margin.x + 1.0)),
                    dice.between(margin.y, (0.8 * planner.air).max(margin.y + 1.0)),
                );
                vec![Route::Hover(Hover {
                    at,
                    sway: [dice.roll(), dice.roll()],
                    goes_right: player.view == View::Front || at.x < planner.canvas.x / 2.0,
                })]
            });
        }
    }

    /// Birds on one circle, evenly distributed over it, so that they circle each other.
    fn circle(&mut self, group: &[&Player], groups: usize, is_only_sky: bool) {
        let size = group.iter().map(|player| player.size).fold(0.0, f32::max);
        let half = group
            .iter()
            .map(|player| player.body().half.x)
            .fold(0.0, f32::max);
        let laps = (self.long / 18.0).round().max(1.0);
        let least = size * (half + 0.9);
        let known = "No birds on the ground or in the water";
        let why = Reason::new(known, Source::Photo, "Circles in the sky");
        let why = Why::new("Circles").with(why);
        self.add(group, true, why, |planner, dice| {
            let Point { x: across, y: down } = planner.canvas;
            let down = if is_only_sky { down } else { planner.air };
            let flat = dice.between(0.30, 0.46);
            let room = (across / 2.0 - 0.8 * half * size).min(0.42 * down / flat);
            let share = if groups == 1 { 0.86 } else { 0.62 };
            let wide = dice.between(0.8, 1.0) * (share * room).max(least).min(5.2 * size.max(1.0));
            let reach = Point::new(wide + 0.9 * half * size, flat * wide + 0.9 * size);
            let within = |dice: &mut Dice, reach: f32, side: f32| match 2.0 * reach < side {
                true => dice.between(reach, side - reach),
                false => side / 2.0,
            };
            let center = Point::new(
                within(dice, reach.x, across),
                within(dice, reach.y, 0.96 * down),
            );
            let laps = if dice.roll() < 0.5 { laps } else { -laps };
            let phase = dice.roll();
            let sway = dice.roll();
            let circle = |k: usize, dice: &mut Dice| {
                let part = k as f32 / group.len() as f32;
                Route::Circle(Circle {
                    center: center + Point::new(0.0, dice.between(-0.3, 0.3) * size),
                    wide: wide * dice.between(0.92, 1.04),
                    flat,
                    laps,
                    phase: phase + part,
                    rise: dice.between(0.15, 0.4) * size,
                    sway: [sway, sway + dice.between(-0.15, 0.15), dice.roll()],
                    deep: 0.22,
                })
            };
            (0..group.len()).map(|k| circle(k, dice)).collect()
        });
    }

    /// When each of these birds flies past, whether it goes to the right then, and how many pixels in a second. Several fly past
    /// together, one after the other, so that there is nobody for a while. If there are few, they come more often.
    fn passes(&mut self, players: &[&Player]) -> Vec<Vec<(f32, bool, f32)>> {
        let mut all = vec![Vec::new(); players.len()];
        if players.is_empty() {
            return all;
        }
        let times = std::mem::take(&mut self.passes);
        // Above nobody else, they have no times yet.
        let times = match times.is_empty() {
            true => Vec::from_iter((0..2).map(|k| (k as f32 + self.dice.roll()) / 2.0 * self.long)),
            false => times,
        };
        let mut next = 0;
        let number = times.len().max(players.len());
        let mut comes_back = self.dice.roll() < 0.5;
        for (k, time) in times.iter().enumerate() {
            let count = (number + k) / times.len();
            let group = Vec::from_iter((0..count).map(|k| (next + k) % players.len()));
            next += count;
            // Most look to where they fly.
            let right = group.iter().filter(|k| players[**k].looks_right()).count();
            let goes_right = match players.len() {
                1 => players[0].looks_right() != (k % 2 == 1),
                _ if 2 * right == count => comes_back,
                _ => 2 * right > count,
            };
            comes_back = !goes_right;
            let speed = group.iter().map(|k| {
                let player = players[*k];
                // In sizes per second.
                let speed = match player.habit.flight() {
                    Some(Flight::Soars) => 2.2,
                    Some(Flight::Bounds) => 3.4,
                    _ => 2.8,
                };
                speed * player.size
            });
            let speed = speed.sum::<f32>() / count as f32;
            let mut late = 0.0;
            for k in group {
                all[k].push((time + late, goes_right, speed));
                late += self.dice.between(AFTER[0], AFTER[1]);
            }
        }
        all
    }

    /// Across the sky at these times.
    fn pass(&self, player: &Player, times: &[(f32, bool, f32)], dice: &mut Dice) -> Vec<Pass> {
        let long = self.long;
        let body = player.body();
        let small = player.habit.flight() == Some(Flight::Bounds);
        let pass = |&(starts, goes_right, speed): &(f32, bool, f32)| {
            let near = dice.between(0.7, 1.05);
            let size = body.size * near;
            let outside = (body.half.x + 0.3) * size;
            let whole = self.canvas.x + 2.0 * outside;
            let speed = speed.max(1.04 * whole / (long / times.len() as f32));
            let top = (body.half.y + 0.3) * size;
            let low = (0.80 * self.air - 0.5 * body.half.y * size).max(top + 1.0);
            Pass {
                goes_right,
                across: self.canvas.x,
                outside,
                height: dice.between(top, low),
                slope: dice.between(-0.7, 0.7) * size,
                rise: if small { 0.3 } else { 0.18 } * size,
                waves: (0.12 * long).round().max(1.0),
                phase: dice.roll(),
                starts: starts.rem_euclid(long),
                speed,
                near,
            }
        };
        times.iter().map(pass).collect()
    }

    /// Birds on wires, in random order and with random gaps.
    fn perch(&mut self, players: &[&Player], has_others: bool) -> Vec<Wire> {
        if players.is_empty() {
            return Vec::new();
        }
        let Point { x: across, y: down } = self.canvas;
        let lowest = if has_others { self.clear } else { down };
        let (room, most) = match self.sky {
            Some(sky) => (lowest.min(sky), if has_others { 2 } else { 4 }),
            None => (lowest, 1),
        };
        let order = self.shuffled(players.len());
        let on_wire = |number: usize, count: usize| {
            let own = order.iter().skip(number).step_by(count);
            Vec::from_iter(own.map(|k| players[*k]))
        };
        // How far the birds of each wire reach above and below it.
        let rows = |count: usize| {
            let row = |number: usize| {
                let own = on_wire(number, count);
                let reach = |far: fn(&Player) -> f32| {
                    let far = own.iter().map(|player| far(player) * player.size);
                    far.fold(0.0, f32::max) + 0.03 * down
                };
                let high = reach(|player| player.base().y - player.bounds.top);
                let low = reach(|player| player.bounds.bottom - player.base().y);
                [high, low]
            };
            Vec::from_iter((0..count).map(row))
        };
        let wide = |player: &Player| player.bounds.size().x * player.size;
        let all = players.iter().map(|player| wide(player)).sum::<f32>();
        let count = ((all / (0.62 * across)).ceil() as usize).max(players.len().div_ceil(TOGETHER));
        let count = count.clamp(1, most);
        // Birds can be a little smaller for another wire, but not much.
        let high = |count: usize| rows(count).as_flattened().iter().sum::<f32>();
        let count = (1..=count)
            .rev()
            .find(|count| room / high(*count) > 0.75)
            .unwrap_or(1);
        let less = (room / high(count)).min(1.0);
        // Above others, the wires are in the upper part of the air.
        let margin = (room - less * high(count)) / (count + 1 + usize::from(has_others)) as f32;
        let margin = if self.sky.is_some() { margin } else { 0.0 };

        let mut wires = Vec::new();
        let mut top = margin;
        for (number, [high, low]) in rows(count).into_iter().enumerate() {
            let y = top + less * high;
            top = y + less * low + margin;
            let sag = self.dice.between(0.012, 0.025) * down;
            let tilt = self.dice.between(-0.015, 0.015) * down;
            let points = [
                Point::new(0.0, y - tilt),
                Point::new(across / 2.0, y + 2.0 * sag),
                Point::new(across, y + tilt),
            ];
            wires.push(Wire(points, (0.0026 * across.min(down)).max(1.2)));
            self.line_up(&on_wire(number, count), players.len(), less, points);
        }
        wires
    }

    /// The birds of one wire, side by side. `all` counts those of all wires.
    fn line_up(&mut self, own: &[&Player], all: usize, less: f32, points: [Point; 3]) {
        let across = self.canvas.x;
        // Where each bird looks, when it turns around, and how far it reaches to both sides of its feet.
        let turns = self.times(own, TURNS, 0, 0.0, |player| player.view != View::Front);
        let seats = own
            .iter()
            .zip(turns)
            .enumerate()
            .map(|(k, (player, turns))| {
                let looks_right = player.looks_right();
                let goes_right = match self.dice.roll() < 0.75 {
                    true => 2 * k + 1 < own.len(),
                    false => looks_right,
                };
                let foot = player.base().x;
                let mut sides = [foot - player.bounds.left, player.bounds.right - foot];
                if goes_right != looks_right {
                    sides.reverse();
                }
                if !turns.is_empty() {
                    sides = [sides[0].max(sides[1]); 2];
                }
                (goes_right, turns, sides.map(|side| side * player.size))
            });
        let seats = Vec::from_iter(seats);
        let used = seats
            .iter()
            .map(|(.., [left, right])| left + right)
            .sum::<f32>();
        // Too many birds on one wire get smaller.
        let less = (0.86 * across / used).min(less);
        let shares = Vec::from_iter((0..=own.len()).map(|_| self.dice.between(0.5, 1.0)));
        let gap = (across - less * used).max(0.0) / shares.iter().sum::<f32>();
        let mut why = Why::new("Sits");
        if less < 0.97 {
            let so = format!("Drawn {:.0}% smaller", 100.0 * (1.0 - less));
            let known = match all {
                1 => "Little room above the others".into(),
                _ => format!("{all} birds share the wires"),
            };
            why = why.with(Reason::new(known, Source::Stage, so));
        }
        let mut x = 0.0;
        for ((player, share), (goes_right, turns, [left, right])) in
            own.iter().zip(&shares).zip(seats)
        {
            x += gap * share + less * left;
            let own = Player {
                size: less * player.size,
                ..(*player).clone()
            };
            let t = x / across;
            let [a, b, c] = points;
            let y = a.y * (1.0 - t) * (1.0 - t) + 2.0 * b.y * t * (1.0 - t) + c.y * t * t;
            let route = Route::Sit(Sit {
                at: Point::new(x, y),
                goes_right,
                turns,
                near: 1.0,
            });
            self.add(&[&own], true, why.clone(), |_, _| vec![route.clone()]);
            x += less * right;
        }
    }
}
