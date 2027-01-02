//! Who does what in a scene, and where. Each route is the best of some random ones, so that birds rarely cover each other.

mod join;
mod perch;
mod place;
mod real;
mod room;

use std::collections::BTreeMap;

use beaker_collage::backdrop::behind_boughs;
use beaker_collage::bough::Planted;
use beaker_collage::decor::{Origin, Site};
use beaker_collage::geometry::{median, Dice, Point, Rect};
use beaker_collage::perch::Kind;
use beaker_collage::pose::Habitat;
use beaker_collage::traits::{together, Flight, Gait, Traits};
use beaker_collage::{foot, Bird, Perch};

use super::explain::shared;
use super::habit::{has_open_wings, hidden_feet, Habit, Role, View, ON_GROUND, STANDS, UNCLEAR};
use super::route::{
    pitch, Approach, Body, Circle, Flap, Float, Ground, Hover, Paddle, Pass, Route, Sit, Swim, SWAY,
};
use super::stage::{name_of, Needs, Stage};
use super::trip::Trip;
use super::{
    Actor, At, Changes, Choice, Deed, Does, Plant, Plot, Scene, To, Where, Zones, IN_FRONT,
};
use crate::act::Moves;
use crate::dice::{distinct, For, Own, PICTURE};
use crate::idle::{deal, Can, Idle, Member, Notices, Stand};
use crate::pace::{
    ahead, share, Moments, Side, Way, Wish, AWAY, GAP_IN_SCENE, PASSES, QUIET, TURNS, WALKS,
};
use crate::reason::{number, Reason, Source};
use crate::rig::WINGS_STILL;
use crate::skin::{Pose, Skin};
use crate::sway::Swaying;
use crate::takeoff::Takeoff;
use crate::wind::Wind;
use perch::MARGIN;
use place::Fixed;
use real::Larger;

/// How many moments of the loop are compared, and how many routes for each bird.
const MOMENTS: usize = 64;
const TRIES: usize = 80;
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
/// So many birds sit on a wire, and the next one sits on another wire.
const TOGETHER: usize = 6;
/// Birds fly past above what is wider than this part of the canvas if others sit on it.
const WIDE_PERCH: f32 = 0.65;
/// Wires need sky that is at least as high as this part of the canvas.
const LOWEST_SKY: f32 = 0.2;
/// The boxes around birds that circle may cover this part of the sky.
const FULL_SKY: f32 = 0.16;
/// How far the feet are below the middle of the body if nothing is known about them, in units of its girth.
const BELOW: f32 = 1.2;
/// How far a bird sits below the edge of its perch if its body touches it, in units.
const DEEP: f32 = 0.05;
/// A bird is clearly blurred up to this detail, as in the output of `beaker detect`.
const BLURRED: f32 = 3.0;
/// In a shorter loop, nobody can fly away and come back in peace, in seconds.
const SHORTEST_TRIP: f32 = 6.0;
/// What birds that wade do on the water.
const SHALLOW: &str = "Stays near the edge, where it is shallow";
/// Nobody sees that birds are a little darker.
const DARKER: f32 = 0.9;
const LEFT_OUT: &str = "Not in the scene";
/// Birds without the end of their tail or a foot, or of which beaker doesn't know what they do, are only there if there are fewer
/// others than this.
const FEW: usize = 3;

/// If several birds fly past together, each comes so many seconds after the one before.
const AFTER: [f32; 2] = [0.5, 1.4];

/// What is known about a bird before it has a route.
#[derive(Clone)]
struct Player<'a> {
    bird: usize,
    own: Own,
    /// Somebody has chosen it.
    is_wanted: bool,
    role: Role,
    habit: Habit,
    view: View,
    why_view: Reason,
    skin: &'a Skin,
    /// The box around it, in units.
    bounds: Rect,
    /// Where its feet probably are, even if they can't be seen, in units.
    feet: Vec<Point>,
    /// With which point it would sit on something, in units, if its legs can't be seen.
    sits_on: Option<Point>,
    size: f32,
    /// What is wrong with it, and why it is there anyway.
    flaw: Option<Reason>,
    /// Why it has this role.
    reasons: Vec<Reason>,
    /// Why it has this size.
    why_size: Option<Reason>,
    /// What its photo and its species allow. The first one is what it does by itself in this scene.
    ways: Vec<Way>,
    /// Why it stays in its place, although others don't.
    why_stays: Option<Reason>,
    /// It flies in a scene in which everybody else rests. It is only there as another picture of one that flies away.
    is_extra: bool,
    /// What somebody wants of it, as far as that is possible.
    wish: Wish,
    /// Where somebody wants it to be, and that place on the canvas if it was chosen exactly.
    place: Option<&'a Where>,
    fixed: Option<Fixed>,
    /// Somebody has put it where there is nothing on which birds can stand, such as the sky or a wall.
    is_free: bool,
    /// Its size on the canvas if somebody has chosen its height, in pixels per unit. It is the same at any distance.
    exact: Option<f32>,
    /// Where it hops from there, also on the canvas, and when.
    hops: Vec<(f32, Point)>,
    /// On which perch of the scene it sits.
    perch: Option<usize>,
    /// The photo shows it on the ground, and here it stands on a wall or something else. `role` is [`Role::Perch`] then.
    is_up: bool,
    /// It sits on something flat.
    is_flat: bool,
}

/// What birds do on a route, and the reasons for the route.
#[derive(Clone)]
struct Why {
    way: Way,
    /// In one or two words.
    verb: &'static str,
    /// What one sees, as the beginning of a sentence.
    so: String,
    /// Another cause for that, after what the photo shows.
    and: Option<&'static str>,
    reasons: Vec<Reason>,
}

impl Why {
    fn new(way: Way, verb: &'static str, so: impl Into<String>) -> Self {
        Self {
            way,
            verb,
            so: so.into(),
            and: None,
            reasons: Vec::new(),
        }
    }

    fn with(mut self, reason: Reason) -> Self {
        self.reasons.push(reason);
        self
    }
}

/// Where a bird is at some moments of the loop.
type Track = Vec<Option<Spot>>;

/// A bird at a moment: the boxes around it and around its head, and its [`Shown::depth`](super::Shown::depth).
struct Spot {
    area: Rect,
    head: Option<Rect>,
    depth: f32,
    /// The bird goes its own way.
    is_free: bool,
}

struct Planner<'a> {
    birds: &'a [Bird],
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
    /// The same for the pod, and for those that would hide it.
    sides: Option<[[f32; 2]; 2]>,
    sizes: Sizes,
    /// What birds can sit on, on the canvas. Without any, they sit on wires.
    places: Vec<Perch>,
    /// Those in front, whose twigs are the last ones of these places.
    plants: Vec<Plant>,
    /// What birds can stand behind.
    cover: Option<Hides>,
    /// The dice of the picture, and those of each bird.
    all: Own,
    owns: Vec<Own>,
    /// How many birds there are.
    count: usize,
    /// The length of the loop for them, and when something can begin in it.
    long: f32,
    moments: Moments,
    /// All of them, before anybody got some.
    usual: Moments,
    /// When somebody flies past, and when the pod turns around, as a part of the loop.
    passes: Vec<f32>,
    pod: f32,
    /// The birds that fly away, and when: from the moment at which each of them leaves until it has come back.
    away: Vec<(usize, Vec<[f32; 2]>)>,
    actors: Vec<Actor>,
    tracks: Vec<Track>,
    /// What birds sit on, as soon as somebody does, and how much smaller they are there.
    perches: Vec<Perch>,
    smaller: f32,
    /// How much smaller all birds are, because some of them would have no room otherwise.
    common: f32,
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
    /// How long one meter is where birds have their full size. Only known if the scale of the picture is.
    meter: Option<f32>,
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
            meter: None,
        }
    }
}

pub(super) fn plan(birds: &[Bird], skins: &[Skin], choice: &Choice) -> Scene {
    if choice.plants.is_empty() {
        return with_changes(birds, skins, choice, choice.stage.is_some(), true);
    }
    let is_chosen = choice.stage.is_some();
    let stage = choice.stage.clone().unwrap_or_else(|| {
        // Plants from old prints look best in front of a painting, as in a collage on a bough.
        let is_new = |bird: &usize| choice.changes.new.contains(bird);
        let first = (0..birds.len()).filter(|bird| !is_new(bird));
        let first = Vec::from_iter(first.map(|bird| &birds[bird]));
        let mut stage = Stage::of(behind_boughs(&first, choice.seed));
        // Birds that stand are on the log or the rock, and not somewhere in the painting behind it.
        let is_low = |one: &Planted| one.decoration.origin().site == Site::Ground;
        stage.ground = stage.ground.filter(|_| !choice.plants.iter().any(is_low));
        stage
    });
    let mut choice = Choice {
        stage: Some(stage),
        ..choice.clone()
    };
    let mut scene = with_changes(birds, skins, &choice, is_chosen, true);
    if !scene.plants.is_empty() {
        return scene;
    }
    // Birds that belong on the ground are on the plants if nobody else would be there, as in a collage.
    if let Some(stage) = &mut choice.stage {
        stage.ground = None;
    }
    let other = with_changes(birds, skins, &choice, is_chosen, false);
    if !other.plants.is_empty() {
        return other;
    }
    let why = Reason::new("No bird can sit on them", Source::Photo, "No plants");
    scene.reasons.push(why.because("no bird can sit on them"));
    scene
}

/// Plans a scene, and again with new places for all if there is none for a bird that somebody has put in. See [`draft`].
fn with_changes(
    birds: &[Bird],
    skins: &[Skin],
    choice: &Choice,
    is_chosen: bool,
    is_strict: bool,
) -> Scene {
    let mut scene = draft(birds, skins, choice, is_chosen, is_strict, &[]);
    let Changes { out, wanted, .. } = &choice.changes;
    let without_place = |scene: &Scene| {
        let is_there = |bird: &usize| scene.actors.iter().any(|actor| actor.bird == *bird);
        let wanted = wanted.iter().copied();
        Vec::from_iter(wanted.filter(|bird| !out.contains(bird) && !is_there(bird)))
    };
    let missing = without_place(&scene);
    if missing.is_empty() {
        return scene;
    }
    // Somebody wants a bird for which there is no room between the others, or not even water.
    let new = choice.changes.new.iter().copied();
    let all = Choice {
        most: choice.most + wanted.len(),
        wanted: choice.wanted.iter().chain(wanted).copied().collect(),
        changes: Changes {
            wanted: Vec::new(),
            new: new.filter(|bird| !wanted.contains(bird)).collect(),
            ..choice.changes.clone()
        },
        ..choice.clone()
    };
    let other = draft(birds, skins, &all, is_chosen, is_strict, &[]);
    if without_place(&other).len() < missing.len() {
        return other;
    }
    let is_known = |bird: &usize| scene.left_out.iter().any(|(known, _)| known == bird);
    let missing = Vec::from_iter(missing.into_iter().filter(|bird| !is_known(bird)));
    let why = other.left_out.into_iter();
    scene
        .left_out
        .extend(why.filter(|(bird, _)| missing.contains(bird)));
    scene
}

/// `is_chosen` is whether somebody has chosen the stage, and not beaker. If `is_strict` is false, any bird can sit on the plants.
/// There is no room for the birds of `no_room`.
fn draft(
    birds: &[Bird],
    skins: &[Skin],
    choice: &Choice,
    is_chosen: bool,
    is_strict: bool,
    no_room: &[usize],
) -> Scene {
    let [width, height] = choice.size.map(|side| side as f32);
    let canvas = Point::new(width, height);
    let keys = distinct(&choice.keys, birds.len());
    let owns = Vec::from_iter(keys.iter().map(|&key| Own::new(choice.seed, key)));
    let mut players = Vec::from_iter(birds.iter().zip(skins).enumerate().map(
        |(k, (bird, skin))| {
            let habit = Habit::of(bird);
            let (role, reasons) = Role::of(bird, &skin.rig);
            let (view, why_view) = View::of(bird, &skin.rig);
            let bounds = Rect::around(bird.outline.extremes.iter().copied());
            let place = choice.places.get(&k);
            let exact = place.and_then(|place| place.height);
            Player {
                bird: k,
                own: owns[k],
                is_wanted: choice.wanted.contains(&k) || place.is_some_and(|one| one.at.is_some()),
                role,
                habit,
                view,
                why_view,
                skin,
                bounds,
                feet: hidden_feet(bird),
                sits_on: skin.rig.legs.is_empty().then(|| foot(bird)),
                size: 0.0,
                flaw: None,
                reasons,
                why_size: None,
                ways: Vec::new(),
                wish: wish(choice, k),
                place,
                fixed: None,
                is_free: false,
                exact: exact.map(|part| part * height / bounds.size().y.max(f32::MIN_POSITIVE)),
                hops: Vec::new(),
                perch: None,
                is_up: false,
                is_flat: false,
                why_stays: None,
                is_extra: false,
            }
        },
    ));
    for player in &mut players {
        player.go_on(choice.stage.as_ref());
        (player.ways, player.why_stays) = player.ways(choice.plot);
        player.is_extra =
            choice.plot == Plot::Rest && player.role == Role::Fly && !player.is_placed();
        if choice.journeys.contains_key(&player.bird) && player.role != Role::Fly {
            // It comes back to where it was.
            let stays = [Way::Stay, Way::Drift, Way::Sit];
            player.ways.retain(|way| stays.contains(way));
        }
        // If there is only one, nobody has to choose it. Whether a bird from the ground can sit on something depends on the stage.
        let is_open = |way: &Way| player.role == Role::Walk && *way == Way::Sit;
        let can = |way: &Way| player.ways.len() > 1 && player.ways.contains(way) || is_open(way);
        player.wish.way = player.wish.way.filter(can);
        if player.is_placed() {
            player.wish.side = None;
            // Somebody who passes by would rarely be there.
            let circles = player.ways.contains(&Way::Circle).then_some(Way::Circle);
            player.wish.way = player.wish.way.or(circles);
        }
    }
    let changes = &choice.changes;
    let asked = changes.wanted.iter().filter_map(|bird| {
        let player = players.iter().find(|player| player.bird == *bird)?;
        let is_there = choice.there.contains(bird);
        (!is_there).then(|| Player {
            is_wanted: true,
            ..player.clone()
        })
    });
    let mut asked = Vec::from_iter(asked);
    // These are only other pictures of birds that leave.
    let flying = |player: &Player| {
        choice
            .journeys
            .values()
            .any(|one| one.flying == player.bird)
    };
    let (doubles, others): (Vec<_>, Vec<_>) = players.into_iter().partition(flying);
    players = others;
    let mut left_out = Vec::new();
    players.retain(|player| {
        let is_there = choice.there.contains(&player.bird) && !player.is_placed();
        if is_there {
            let why = Reason::new("In the background already", Source::Stage, LEFT_OUT);
            let why = why.because("it is in the background already");
            left_out.push((player.bird, why));
        }
        !is_there
    });
    let (mut new, others): (Vec<_>, Vec<_>) =
        (players.into_iter()).partition(|player| changes.new.contains(&player.bird));
    players = others;
    // The same birds have the same places in any order.
    players.sort_by_key(|player| keys[player.bird]);
    let heads = players
        .iter()
        .filter(|player| birds[player.bird].head.is_some());
    let has_heads = 2 * heads.count() > players.len();
    let fault = |player: &Player| fault(&birds[player.bird], player.role, has_heads);
    let (plants, twigs) = plants(&choice.plants, canvas, is_strict);
    let seats = |stage: &Stage| [&stage.perches[..], &twigs[..]].concat();
    let known = choice.stage.as_ref().map(seats).unwrap_or_default();
    let has = choice.stage.as_ref().map(|stage| Has::of(stage, &known));
    left_out.extend(drop_repeated(&mut players, choice, |player| {
        let is_fine = fault(player).is_none() && has.is_none_or(|has| has.suits(player));
        (player.is_wanted, is_fine, player.worth(birds))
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
        let is_shown = player.is_wanted || shows_large || !fault.is_large && without < FEW;
        if is_shown {
            player.flaw = Some(fault.but_shown(player.is_wanted));
        } else {
            let why = Reason::new(fault.known, fault.from, LEFT_OUT);
            left_out.push((player.bird, why.because(fault.because)));
        }
        is_shown
    });
    if let Some(has) = has {
        left_out.extend(drop_misfits(&mut players, has));
    }

    players.retain(|player| !no_room.contains(&player.bird));

    let rests = choice.plot == Plot::Rest && players.iter().any(|player| player.role != Role::Fly);
    if !rests {
        let all = players.iter_mut().chain(&mut asked).chain(&mut new);
        all.for_each(|player| player.is_extra = false);
    }
    let speed = choice.lively.possible().speed;
    let mut journeys = Vec::from_iter(choice.journeys.iter().filter_map(|(who, journey)| {
        let flying = doubles.iter().find(|one| one.bird == journey.flying)?;
        let times = journey.away.iter();
        let times = times.map(|times| times.map(|time| time * speed));
        Some((*who, flying.clone(), times.collect()))
    }));
    let mut chosen = None;
    // Birds in the air don't rest. One of them can be the same bird as one that does.
    let (mut flying, others): (Vec<_>, Vec<_>) =
        (players.into_iter()).partition(|player| player.is_extra);
    players = others;
    let pair = find_pair(birds, &players, &flying)
        .filter(|_| journeys.is_empty() && choice.seconds * speed >= SHORTEST_TRIP);
    if let Some((who, k)) = pair {
        chosen = Some(who);
        journeys.push((who, flying.swap_remove(k), Vec::new()));
    }
    left_out.extend(flying.iter().map(Player::not_at_rest));

    let most = match &choice.stage {
        // Those that sit are on one wire.
        Some(stage) if stage.sky == 0.0 && known.is_empty() => {
            let others = players.iter().filter(|player| player.role != Role::Perch);
            choice.most.min(others.count() + TOGETHER)
        }
        _ => choice.most,
    };
    // Nobody with a place is left out.
    let most = most.max(players.iter().filter(|one| one.is_placed()).count());
    let (ranks, mut later) = pick(&mut players, birds, most, chosen);
    let now = changes.most.unwrap_or(most);
    let has_others = !later.is_empty();
    left_out.extend(later.iter().map(|player| (player.bird, full(now))));

    let needs = needs_of(&players);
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
        Some(stage) if is_chosen => {
            let so = "It is behind the birds";
            let known = match stage.scenery {
                Some(_) => "A chosen picture",
                None => "Your own photo",
            };
            let why = Reason::new(known, Source::Person, so);
            (stage.clone(), why)
        }
        stage => {
            let stage = stage.clone();
            let stage = stage.unwrap_or_else(|| Stage::choose(needs, &habitats));
            let why = stage.why(needs, &habitats, players.len());
            (stage, why)
        }
    };
    let mut reasons = vec![why_stage];
    for player in &mut players {
        player.go_down(&stage, &twigs, width / height);
    }
    let needs = needs_of(&players);
    let on_it = seats(&stage);
    let goes_up = |player: &&Player| {
        let wants = stage.ground.is_none() || player.wish.way == Some(Way::Sit);
        wants && player.can_go_up(&on_it)
    };
    let needs = Needs {
        perched: needs.perched + players.iter().filter(goes_up).count(),
        ..needs
    };
    let part = match choice.part {
        Some(part) => stage.framed(part, width / height),
        None => place::part(&stage, &players, needs, width / height),
    };
    let on_canvas = |y: f32| (y - part.top) / part.size().y * height;
    let across = |x: f32| ((x - part.left) / part.size().x).clamp(0.0, 1.0) * width;
    let zone = |zone: Option<[f32; 2]>, name: &str| {
        let [far, near] = zone?.map(on_canvas);
        // At the very top, the heads of the birds would be outside.
        let has_room = far < 0.93 * height && near > 0.2 * height;
        let is_used = players
            .iter()
            .any(|player| player.is_placed() && player.on() == Some(name));
        (has_room || is_used).then_some([far.max(0.0), near.min(height)])
    };
    let bands = [zone(stage.water, "water"), zone(stage.ground, "ground")];
    let ([water, ground], room) = beside(&plants, bands, stage.across.map(across), canvas);
    // Above beaker's own pictures, wires look good everywhere.
    let sky = match stage.scenery {
        Some(_) => Some(height),
        None => Some(on_canvas(stage.sky)).filter(|end| *end > LOWEST_SKY * height),
    };
    let horizon = stage.horizon.map(on_canvas);
    // Only what can be seen of a fence is a place for birds, and its lower end can be far below the canvas.
    let places = stage.perches.iter();
    let place = |at: Point| {
        let x = (at.x - part.left) / part.size().x;
        Point::new(x * width, on_canvas(at.y))
    };
    let places = places.filter_map(|perch| {
        let is_wanted = (players.iter()).any(|player| player.on() == Some(perch.called()));
        let margin = if is_wanted { 0.0 } else { MARGIN * width };
        let mut perch = perch.mapped(place).between(margin, width - margin)?;
        let of_ground = || {
            perch
                .stands
                .and_then(|y| real::meter(horizon, stage.eye, y))
        };
        perch.meter = perch.meter.or_else(|| of_ground().map(|meter| [meter; 2]));
        let is_seen = |at: &Point| (0.1..=0.97).contains(&(at.y / height));
        (is_wanted || perch.line.iter().all(is_seen)).then_some(perch)
    });
    let places = Vec::from_iter(places);
    // If nobody sits there, somebody who comes later can.
    let (mut places, unused) = match needs.perched {
        0 => (Vec::new(), places),
        _ => (places, Vec::new()),
    };
    let in_picture = places.len();
    places.extend_from_slice(&twigs);
    let is_gone = |band: Option<_>, zone: Option<_>| band.is_some() && zone.is_none();
    let (no_water, no_ground, no_sky) = (
        needs.water > 0 && is_gone(stage.water, water),
        needs.ground > 0 && is_gone(stage.ground, ground),
        needs.perched > 0 && places.is_empty() && stage.sky > 0.0 && sky.is_none(),
    );
    if choice.stage.is_some() && (no_water || no_ground || no_sky) {
        // Too little of it is on the canvas, so other birds take the places of those that need it.
        let has = Has::of(&stage, &on_it);
        let mut less = stage.clone();
        less.water = stage.water.filter(|_| !no_water);
        less.ground = stage.ground.filter(|_| !no_ground);
        if no_sky {
            less.sky = 0.0;
        }
        if in_picture == 0 {
            less.perches.clear();
        }
        let choice = Choice {
            stage: Some(less),
            ..choice.clone()
        };
        let mut scene = draft(birds, skins, &choice, is_chosen, is_strict, no_room);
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
    // Birds that fly past are above those that sit, unless it is a small thing, such as a bough.
    let is_wide = |perch: &&Perch| perch.length() > WIDE_PERCH * width;
    let seats = places[..in_picture]
        .iter()
        .filter(is_wide)
        .flat_map(|perch| &perch.line);
    let air = seats.map(|at| at.y).fold(air, f32::min);
    // In a photo of a place, everything below the horizon is lower than the eyes of a person.
    let eyes = horizon.filter(|_| stage.eye.is_some());
    let air = eyes.map_or(air, |eyes| air.min(eyes));
    let clear = tops().reduce(f32::min).unwrap_or(end);
    let own = stage.birds.iter().map(|&[left, top, right, bottom]| Rect {
        left: across(left),
        top: on_canvas(top),
        right: across(right),
        bottom: on_canvas(bottom),
    });
    let speed = choice.lively.possible().speed;
    let long = choice.seconds * speed;
    let mut planner = Planner {
        birds,
        choice,
        canvas,
        air: air.clamp(0.4 * height, height),
        clear: clear.clamp(0.4 * height, height),
        water,
        ground,
        sky,
        room,
        sides: None,
        sizes: Sizes::real(horizon, stage.eye, &zones, &places[..in_picture])
            .unwrap_or_else(|| Sizes::new(horizon, &zones, on_canvas(1.0))),
        own: own.collect(),
        plants: plants
            .into_iter()
            .map(|plant| plant.after(in_picture))
            .collect(),
        places,
        cover: stage.cover.as_ref().map(|cover| Hides {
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
        all: Own::new(choice.seed, PICTURE),
        owns,
        count: players.len().max(1),
        long,
        moments: Moments::default(),
        usual: Moments::default(),
        passes: Vec::new(),
        pod: 0.0,
        away: journeys
            .iter()
            .map(|(who, _, away)| (*who, away.clone()))
            .collect(),
        actors: Vec::new(),
        tracks: Vec::new(),
        perches: Vec::new(),
        smaller: 1.0,
        common: 1.0,
    };
    for player in &mut players {
        let at = player.place.and_then(|chosen| chosen.point(&stage));
        player.fixed = at.map(|at| {
            let has_distance = stage.surface(at).is_some();
            planner.fixed(player, place(at), has_distance)
        });
        let hops = (planner.deeds(player.bird)).filter(|deed| deed.does == Does::Hop);
        let hops = hops.filter_map(|deed| {
            let mut there = player.place?.clone();
            if let Some(To::Hop(to)) = deed.to {
                there.at = Some(At::Along(to));
            }
            Some((speed * deed.time, place(there.point(&stage)?)))
        });
        player.hops = hops.collect();
    }
    let has = Has {
        sky: planner.sky.is_some(),
        perches: &planner.places,
        water: planner.water.is_some(),
        ground: planner.ground.is_some(),
        cover: planner.cover.is_some(),
        is_photo: stage.scenery.is_none(),
    };
    let misfits = drop_misfits(&mut players, has);
    if choice.stage.is_none() && has_others && !misfits.is_empty() {
        // Others can take their places.
        let choice = Choice {
            stage: Some(stage),
            ..choice.clone()
        };
        return draft(birds, skins, &choice, is_chosen, is_strict, no_room);
    }
    left_out.extend(misfits);
    if !has.seats() && players.iter().any(|player| player.role == Role::Perch) {
        let known = "No sky, and few other birds";
        let why = Reason::new(known, Source::Stage, "Only one wire, at the top");
        let because = "the background has no sky, and there are few other birds";
        reasons.push(why.because(because));
    }

    // Those that come later don't change anything for the others.
    let asked = asked.into_iter().filter(|player| {
        let is_there = players.iter().any(|other| other.bird == player.bird);
        !is_there && !player.is_extra
    });
    later.retain(|player| !changes.wanted.contains(&player.bird));
    later.extend(asked);
    for player in new
        .into_iter()
        .filter(|one| !changes.wanted.contains(&one.bird))
    {
        let why = fault(&player)
            .map(|fault| Reason::new(fault.known, fault.from, LEFT_OUT).because(fault.because));
        left_out.push((player.bird, why.clone().unwrap_or_else(|| full(now))));
        later.extend(Some(player).filter(|player| why.is_none() && !player.is_extra));
    }
    for player in &mut later {
        player.go_down(&stage, &twigs, width / height);
    }
    let has = Has {
        perches: if unused.is_empty() {
            &planner.places
        } else {
            &unused
        },
        ..has
    };
    later.retain(|player| {
        let mut all = players.clone();
        all.push(player.clone());
        drop_misfits(&mut all, has);
        all.iter().any(|one| one.bird == player.bird)
    });
    planner.go_up(&mut players);
    left_out.extend(planner.make_room(&mut players));
    planner.thin_out(&players);
    if planner.places.is_empty() {
        planner.places = unused;
    }
    for player in &mut later {
        planner.go_up(std::slice::from_mut(player));
        let fault = fault(player);
        player.flaw = fault.map(|fault| fault.but_shown(player.is_wanted));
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
            let so = "The birds are about as large as those in the background";
            let why = Reason::new(known, Source::Stage, so);
            reasons.push(why.says(", so that they seem to be there together."));
            size.clamp(SPECK * usual, usual)
        }
        None => usual,
    };
    let shorter = canvas.x.min(canvas.y);
    // Birds on the plants are as large as in a collage, and only compared with each other.
    let on_plants = planner.size_on_plants(&players).map(|size| {
        let sitting = players.iter().filter(|player| player.role == Role::Perch);
        (size, median(sitting.filter_map(root)))
    });
    let real = planner.larger(&players, 1.0, shorter);
    reasons.extend(real.as_ref().map(Larger::why));
    let size = |player: &mut Player, air: f32| {
        let bird = &birds[player.bird];
        // A group isn't larger because of its species.
        let group = together(player.habit.others);
        let on_plant = on_plants.filter(|_| player.role == Role::Perch);
        let middle = on_plant.map_or(middle, |(_, middle)| middle);
        let times = root(player).zip(middle);
        let times = times.map_or(group.sqrt(), |(own, middle)| own / middle);
        let (times, of_group) = match real {
            Some(_) => (times * times, group),
            None => (times.clamp(DIFFERENT[0], DIFFERENT[1]), group.sqrt()),
        };
        // Where it will probably be, compared with the place at which it has its full size.
        let near = planner.near_of(player);
        let usual = match &real {
            Some(larger) => planner.real_size(player, larger, shorter),
            None => usual * times,
        };
        let usual = on_plant.map_or(usual, |(size, _)| size * times);
        let Point { x: wide, y: high } = player.bounds.size();
        let room = match player.role {
            Role::Fly => air,
            _ => canvas.y,
        };
        if let (Some(size), Some(place)) = (player.exact, player.place) {
            let part = 100.0 * place.height.unwrap_or_default();
            player.size = size;
            player.why_size = Some(self::chosen(&format!("{part:.0}% as high as the picture")));
            return times;
        }
        if let Some(scale) = player.place.and_then(|place| place.scale) {
            let (usual, so) = planner.usual_size(player, usual);
            player.size = scale * usual;
            player.why_size = Some(self::chosen(&format!("{scale} times as large as {so}")));
            return times;
        }
        let size = usual
            .min(WIDEST * canvas.x / (wide * near))
            .min(HIGHEST * room / (high * near));
        // A blurred bird is smaller, but not by much, because the blur of dark and white birds is hard to measure.
        let crisp = match bird.about.detail {
            Some(detail) if detail <= BLURRED => (1.4 * bird.crisp() / near).max(0.75 * size),
            _ => f32::MAX,
        };
        let coarse = 1.6 * bird.unit / near;
        player.size = size.min(crisp).min(coarse);
        player.why_size = (player.size < size).then(|| {
            let why = |known| Reason::new(known, Source::Photo, "Made smaller");
            match crisp < coarse {
                true => why("Blurred in its photo").says(" to hide the blur in your photo."),
                false => why("Small in its photo")
                    .because("it is small in your photo and would look blurred otherwise"),
            }
        });
        times / of_group
    };
    let air = planner.air;
    let times_of = Vec::from_iter(players.iter_mut().map(|player| size(player, air)));
    let is_out = |bird: &usize| changes.out.contains(bird);
    let gone = planner.too_many(&players, &ranks);
    if !gone.is_empty() {
        // Others can take their places.
        let no_room = no_room.iter().copied();
        let no_room = no_room.chain(gone.iter().map(|(bird, _)| *bird));
        let choice = Choice {
            stage: Some(stage),
            ..choice.clone()
        };
        let no_room = Vec::from_iter(no_room);
        let mut scene = draft(birds, skins, &choice, is_chosen, is_strict, &no_room);
        let is_there = |bird: usize| scene.actors.iter().any(|actor| actor.bird == bird);
        let gone = gone
            .into_iter()
            .filter(|(bird, _)| !is_there(*bird) && !is_out(bird));
        let gone = Vec::from_iter(gone);
        scene.left_out.extend(gone);
        scene.left_out.sort_unstable_by_key(|(bird, _)| *bird);
        return scene;
    }
    let (common, why) = planner.make_smaller(&mut players);
    reasons.extend(why);
    // The same for birds that circle, whose wings need a lot of room.
    let mut less_in_sky = 1.0;
    let is_on_surface = |player: &Player| !matches!(player.role, Role::Fly | Role::Perch);
    if !players.iter().any(is_on_surface) {
        let area = |player: &Player| {
            let Point { x, y } = player.bounds.size();
            x * y * player.size * player.size
        };
        let flying = |player: &&mut Player| player.role == Role::Fly && player.exact.is_none();
        let all = (players.iter_mut().filter(flying))
            .map(|player| area(player))
            .sum::<f32>();
        let less = (FULL_SKY * width * planner.air / all.max(1.0))
            .sqrt()
            .min(1.0);
        for player in players.iter_mut().filter(flying) {
            player.size *= less;
        }
        less_in_sky = less;
        if less < 1.0 {
            let count = players.iter_mut().filter(flying).count();
            let so = "The birds in the sky are small";
            reasons.push(shared_by(count, "share the sky", so));
        }
    }
    // Those on perches get smaller later.
    let seen = |player: &Player| match player.role {
        Role::Perch => common * player.size,
        _ => player.size,
    };
    let middle = median(players.iter().map(seen)).unwrap_or(1.0);
    let others = players.len().saturating_sub(1);
    let times_of = times_of.into_iter().chain(later.iter_mut().map(|player| {
        let times = size(player, air);
        player.shrink(common);
        if player.role == Role::Fly {
            player.size *= less_in_sky;
        }
        times
    }));
    let times_of = Vec::from_iter(times_of);
    for (player, times) in players.iter_mut().chain(&mut later).zip(times_of) {
        // The size in the scene can also have other causes.
        let seen = seen(player) / middle;
        let times = match times < 1.0 {
            true => times.max(seen).min(1.0),
            false => times.min(seen).max(1.0),
        };
        let is_flying = player.role == Role::Fly;
        let why = || player.habit.why_size(is_flying, times, others);
        player.why_size = Some(player.why_size.take().unwrap_or_else(why));
    }
    planner.common = common;
    planner.set_times(&players);
    let wind = planner.settle(&players);
    for (who, flying, _) in &journeys {
        match players.iter().find(|player| player.bird == *who) {
            Some(who) => planner.leave(who, flying, &players),
            None if choice.journeys.is_empty() => left_out.push(flying.not_at_rest()),
            None => {}
        }
    }
    // Seconds that somebody has chosen are those of the film.
    let is_told = !(choice.journeys.is_empty() && choice.deeds.is_empty());
    let begin = if rests || is_told {
        0.0
    } else {
        planner.begin()
    };
    let mut hides = players.iter().any(Player::hides_feet);

    // So many more birds come, and then those that somebody has put in.
    let is_asked = |player: &Player| changes.wanted.contains(&player.bird);
    let asked = later
        .iter()
        .filter(|player| is_asked(player) && !is_out(&player.bird));
    let there = planner.actors.iter().filter(|actor| !is_out(&actor.bird));
    let mut more = now.saturating_sub(there.count() + asked.count());
    for player in later {
        let (bird, is_hidden) = (player.bird, player.hides_feet());
        if !is_asked(&player) && more == 0 {
            continue;
        }
        let is_usual = !is_asked(&player) && !is_out(&bird);
        if planner.join(player) {
            hides |= is_hidden;
            more -= usize::from(is_usual);
            left_out.retain(|(other, _)| *other != bird);
        }
    }
    // Or some leave.
    let asked = changes.wanted.iter().filter(|bird| !ranks.contains(bird));
    let ranks = asked.chain(&ranks).filter(|bird| !is_out(bird));
    let ranks = ranks.filter(|bird| planner.actors.iter().any(|actor| actor.bird == **bird));
    let leave = Vec::from_iter(ranks.skip(now).copied());
    left_out.extend(leave.iter().map(|bird| (*bird, full(now))));
    let mut actors = planner.actors;
    actors.retain(|actor| !is_out(&actor.bird) && !leave.contains(&actor.bird));
    for actor in &mut actors {
        actor.trips.retain(|trip| !is_out(&trip.flying));
    }
    left_out.retain(|(bird, _)| !is_out(bird));
    left_out.sort_unstable_by_key(|(bird, _)| *bird);
    let swaying = (1..).zip(&planner.plants).map(|(k, plant)| {
        let seed = choice.seed.wrapping_mul(0x5851_f42d).wrapping_add(k);
        Swaying::new(&plant.planted, &wind, canvas.x, long, seed)
    });
    let swaying = Vec::from_iter(swaying);
    for actor in actors.iter_mut().filter(|actor| actor.is_in_front) {
        let (Some(twig), Route::Sit(sit)) = (actor.perch, &actor.route) else {
            continue;
        };
        let plant = (planner.plants.iter()).position(|plant| plant.twigs.contains(&twig));
        actor.holds_on = plant.map(|plant| (plant, swaying[plant].hold(sit.at)));
    }
    let light = stage.light.unwrap_or_default().part(choice.light);
    if light.gain < DARKER {
        let so = "The birds are darker than in your photos";
        let why = Reason::new("Light of the background", Source::Stage, so);
        reasons.push(why.because("the background is darker than a sunny day"));
    }
    Scene {
        light,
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
        begin,
        stage,
        part,
        perches: planner.perches,
        plants: planner.plants,
        swaying,
        wind,
        cover: planner.cover.filter(|_| hides).map(|cover| cover.feet),
        own: planner.own,
        actors,
        left_out,
    }
}

/// What these birds need from a picture.
fn needs_of(players: &[Player]) -> Needs {
    let on_it = || players.iter().filter(|one| !one.is_free);
    let count = |is_one: &dyn Fn(&Player) -> bool| on_it().filter(|one| is_one(one)).count();
    let others = players.iter().filter(|one| one.role != Role::Fly);
    Needs {
        water: count(&|player| matches!(player.role, Role::Swim | Role::Wade)),
        ground: count(&|player| player.role == Role::Walk),
        hidden: count(&|player| player.hides_feet()),
        perched: count(&|player| player.role == Role::Perch),
        size: median(others.filter_map(|one| one.habit.size(false))).unwrap_or(real::UNKNOWN),
    }
}

/// Who is in front of whom, by chance: for each of these birds, how many are behind it.
fn lanes(players: &[&Player]) -> Vec<usize> {
    let rolls = players
        .iter()
        .map(|player| player.own.dice(For::Lane).roll());
    let rolls = Vec::from_iter(rolls);
    let behind = |own: &f32| rolls.iter().filter(|other| *other < own).count();
    rolls.iter().map(behind).collect()
}

/// How a bird with this gait goes.
fn goes_by(gait: Gait) -> &'static str {
    match gait {
        Gait::Runs => "Runs",
        Gait::Hops | Gait::Climbs => "Hops",
        Gait::Walks | Gait::Barely => "Walks",
    }
}

/// The half of a range that somebody has chosen, or all of it.
fn half([left, right]: [f32; 2], side: Option<Side>) -> [f32; 2] {
    let middle = (left + right) / 2.0;
    match side {
        Some(Side::Left) => [left, middle],
        Some(Side::Right) => [middle, right],
        None => [left, right],
    }
}

/// The reason why a bird is where somebody has put it.
fn put_there(so: &str) -> Reason {
    Reason::new("Your choice", Source::Person, so).because("you put it there")
}

/// The reason for what somebody has chosen.
fn chosen(so: &str) -> Reason {
    Reason::new("Your choice", Source::Person, so).because("you chose it")
}

/// The plants of a scene, and their twigs: the parts that can be seen, if there are any.
fn plants(planted: &[Planted], canvas: Point, is_strict: bool) -> (Vec<Plant>, Vec<Perch>) {
    /// Birds can weigh so many times more than a twig would hold. In a print, nobody minds a pigeon on it, but a goose looks odd.
    const HEAVIER: f32 = 4.0;
    let mut twigs = Vec::new();
    let plants = planted.iter().map(|planted| {
        let first = twigs.len();
        let perches = planted.perches().into_iter();
        twigs.extend(perches.map(|perch| {
            let perch = perch.between(0.0, canvas.x).unwrap_or(perch);
            match is_strict {
                true => Perch {
                    holds: perch.holds.map(|most| HEAVIER * most),
                    ..perch
                },
                false => Perch {
                    holds: None,
                    kind: Kind::Log,
                    ..perch
                },
            }
        }));
        Plant {
            planted: *planted,
            twigs: first..twigs.len(),
        }
    });
    (plants.collect(), twigs)
}

/// Birds on the water or on the ground are beside the plants in front, which would hide them, or behind a log. Returns the
/// bands and the part of the width that is left for them. Without enough room, there is no band.
fn beside(
    plants: &[Plant],
    mut bands: [Option<[f32; 2]>; 2],
    mut room: [f32; 2],
    canvas: Point,
) -> ([Option<[f32; 2]>; 2], [f32; 2]) {
    /// They need this part of the canvas from left to right, and from far to near.
    const LEAST: [f32; 2] = [0.35, 0.04];
    let long = |[from, to]: [f32; 2]| to - from;
    for Plant { planted, .. } in plants {
        let Origin { bough, site, .. } = planted.decoration.origin();
        let Some(hidden) = bough.as_ref().map(|bough| planted.bounds(bough)) else {
            continue;
        };
        let is_low = |band: &[f32; 2]| hidden.bottom > band[0];
        if !bands.iter().flatten().any(is_low) {
            continue;
        }
        let left = [room[0], hidden.left.min(room[1])];
        let right = [hidden.right.max(room[0]), room[1]];
        let free = if long(left) > long(right) {
            left
        } else {
            right
        };
        if long(free) > LEAST[0] * canvas.x {
            room = free;
            continue;
        }
        for band in &mut bands {
            let behind = band.filter(|_| *site == Site::Ground);
            let behind = behind.map(|[far, near]| [far, near.min(hidden.top)]);
            *band = behind.filter(|band| long(*band) > LEAST[1] * canvas.y);
        }
    }
    (bands, room)
}

impl Plant {
    /// The same if there are so many perches before those of the plants.
    fn after(mut self, count: usize) -> Self {
        self.twigs = self.twigs.start + count..self.twigs.end + count;
        self
    }
}

fn wish(choice: &Choice, bird: usize) -> Wish {
    let wish = choice.wishes.get(&bird).copied();
    choice.lively.allow(wish.unwrap_or_default())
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

/// The reason why so many birds are small.
fn shared_by(count: usize, known: &str, so: &str) -> Reason {
    let why = Reason::new(format!("{count} birds {known}"), Source::Stage, so);
    match count {
        1 => why,
        2 => why.says(", so that both have room."),
        _ => why.says(&format!(
            ", so that all {} of them have room.",
            number(count)
        )),
    }
}

/// What would spoil a scene about a bird.
struct Fault {
    /// Such a bird is only there if nobody else is.
    is_large: bool,
    /// The beginning of `Partly hidden in your photo`.
    known: &'static str,
    /// The end of `Not in the scene, because`.
    because: &'static str,
    from: Source,
}

impl Fault {
    /// Why such a bird is there nevertheless.
    fn but_shown(&self, is_wanted: bool) -> Reason {
        let but = match is_wanted {
            true => "but in the scene, because you chose it",
            false => "but in the scene, because there are few other birds to choose from",
        };
        let why = Reason::new(self.known, self.from, self.known);
        why.says(&format!(" in your photo, {but}."))
    }
}

const OVERLAPS: &str = "Overlaps another bird";

fn fault(bird: &Bird, role: Role, has_heads: bool) -> Option<Fault> {
    let [left, top, right, bottom] = bird.is_cut;
    // In the water, the lower edge isn't seen.
    let is_cut = left || top || right || bottom && role != Role::Swim;
    let hides = "something hides a part of it in your photo";
    // Two or three birds look good together on the ground or in the water. On a bough, they would be at different heights, and in
    // the air, their wings don't move.
    let is_group = bird.about.others > 0;
    let is_low = matches!(role, Role::Swim | Role::Wade | Role::Walk);
    let fits_together = bird.about.others < 3 && is_low && bird.about.pose.is_some();
    let (is_large, known, because, from) = if is_group && !fits_together {
        (
            true,
            OVERLAPS,
            "it overlaps another bird in your photo",
            Source::Photo,
        )
    } else if bird.is_torn() {
        (true, "Partly hidden", hides, Source::Outline)
    } else if is_cut {
        let because = "the edge of your photo cuts it off";
        (true, "Cut off", because, Source::Outline)
    } else if has_heads && bird.head.is_none() && !is_group {
        let because = "its head can't be seen in your photo";
        (true, "Hidden head", because, Source::Photo)
    } else if role == Role::Perch && has_open_wings(bird) {
        let because = "its wings are open in your photo, which looks odd on a wire";
        (true, "Open wings", because, Source::Photo)
    } else if bird.has_lost_part {
        (false, "Partly hidden", hides, Source::Outline)
    } else if role == Role::Perch && bird.about.pose.is_none() {
        // A swimming pelican would look wrong on a wire.
        let because = "beaker can't tell from your photo what it does, and its feet can't be seen";
        (false, "Unclear what it does", because, Source::Photo)
    } else {
        return None;
    };
    Some(Fault {
        is_large,
        known,
        because,
        from,
    })
}

/// What is in a picture.
#[derive(Clone, Copy)]
struct Has<'a> {
    sky: bool,
    /// What birds can sit on.
    perches: &'a [Perch],
    water: bool,
    ground: bool,
    /// Something to stand behind.
    cover: bool,
    /// Whether it is somebody's photo. There can be more in it than anybody has found.
    is_photo: bool,
}

/// How the reasons end that are about what somebody has marked in a photo.
pub const MARKED: &str = "marked";

impl<'a> Has<'a> {
    /// `perches` are those of the stage and of the plants.
    fn of(stage: &'a Stage, perches: &'a [Perch]) -> Self {
        Self {
            sky: stage.sky > 0.0,
            perches,
            water: stage.water.is_some(),
            ground: stage.ground.is_some(),
            cover: stage.cover.is_some(),
            is_photo: stage.scenery.is_none(),
        }
    }

    /// Whether birds can sit somewhere, if only on a wire.
    fn seats(&self) -> bool {
        self.sky || !self.perches.is_empty()
    }

    fn suits(&self, player: &Player) -> bool {
        match player.role {
            Role::Swim | Role::Wade => self.water,
            Role::Walk => self.ground || player.can_go_up(self.perches),
            Role::Perch => self.seats(),
            Role::Fly => true,
        }
    }

    /// `how_much` is `No` or `Too little`.
    fn lacks(&self, how_much: &str, what: &str) -> Reason {
        let place = if self.is_photo {
            MARKED
        } else {
            "in this scene"
        };
        let needs = match what {
            "water" => "it is in the water in your photo",
            "ground" => "it needs ground to stand on",
            _ => "it would sit on a wire",
        };
        let has = match (self.is_photo, what) {
            (true, _) => format!(
                "{} {what} is {MARKED} in the background",
                how_much.to_lowercase()
            ),
            (false, "sky") => "the background has no sky for one".into(),
            (false, _) if how_much == "No" => "the background has none".into(),
            (false, _) => "hardly any is in the picture".into(),
        };
        let known = format!("{how_much} {what} {place}");
        let why = Reason::new(known, Source::Stage, LEFT_OUT);
        why.because(&format!("{needs}, and {has}"))
    }
}

/// Keeps the best photo of each series, and those that somebody has chosen. Returns the birds of the others. In a scene at rest, a bird in the air can be the same as
/// one that rests, so the series has a photo for each.
fn drop_repeated(
    players: &mut Vec<Player>,
    choice: &Choice,
    worth: impl Fn(&Player) -> (bool, bool, f32),
) -> Vec<(usize, Reason)> {
    let mut best = BTreeMap::new();
    for player in players.iter() {
        if let Some(shot) = choice.shots.get(player.bird) {
            let one = (worth(player), shot.photo);
            let best = best.entry((shot.series, player.is_extra)).or_insert(one);
            // Of two that are as good, it is the first photo.
            if one.0 > best.0 || one.0 == best.0 && one.1 < best.1 {
                *best = one;
            }
        }
    }
    let mut left_out = Vec::new();
    players.retain(|player| {
        let shot = choice.shots.get(player.bird);
        let is_best = shot.is_none_or(|shot| {
            let (_, photo) = best[&(shot.series, player.is_extra)];
            player.is_wanted || photo == shot.photo
        });
        if !is_best {
            let why = Reason::new("Clearer in another photo", Source::Photo, LEFT_OUT);
            let why = why.because("you have a better photo from the same moment");
            left_out.push((player.bird, why));
        }
        is_best
    });
    left_out
}

/// Takes away the birds that have no place in such a picture. Returns them with the reasons.
fn drop_misfits(players: &mut Vec<Player>, has: Has) -> Vec<(usize, Reason)> {
    // Birds whose feet are hidden in the photo can stand behind something. Otherwise, they are only there if they are alone.
    let all_hide = players.iter().all(Player::hides_feet);
    // A heron on a wire is better than nobody.
    let is_heavy = |player: &Player| {
        player.role == Role::Perch && has.perches.is_empty() && !player.suits_wire()
    };
    let all_are_heavy = players.iter().all(is_heavy);
    let fault = |player: &Player| match player.role {
        Role::Swim | Role::Wade if !has.water => Some(has.lacks("No", "water")),
        Role::Walk if !has.ground && player.can_go_up(has.perches) => None,
        Role::Walk if !has.ground => Some(has.lacks("No", "ground")),
        Role::Perch if !has.perches.is_empty() && !player.is_held(has.perches) => {
            let name = name_of(has.perches);
            let can_stand = has.ground && !player.skin.rig.legs.is_empty();
            let because = format!("the {name} is too thin for it");
            let why = Reason::new(format!("Too heavy for the {name}"), Source::Stage, LEFT_OUT);
            (!can_stand).then(|| why.because(&because))
        }
        Role::Perch if is_heavy(player) && !all_are_heavy && !player.is_wanted => {
            let why = Reason::new(real::TOO_HEAVY, Source::Species, LEFT_OUT);
            Some(why.because("a wire is too thin for it"))
        }
        Role::Walk if player.hides_feet() && !has.cover && !all_hide => {
            let because = "its feet can't be seen in your photo, and this background has no grass to hide that";
            Some(Reason::new("Hidden feet", Source::Photo, LEFT_OUT).because(because))
        }
        _ => None,
    };
    let others = players.iter().filter(|player| {
        let is_other = match player.role {
            Role::Perch => false,
            Role::Fly => !player.is_extra,
            _ => true,
        };
        is_other && fault(player).is_none()
    });
    // A wire in front of a meadow looks wrong, but better than a picture with hardly any birds.
    let has_wires = has.seats() || others.count() < FEW;
    let mut left_out = Vec::new();
    players.retain(|player| {
        let why = match player.role {
            _ if player.is_placed() => None,
            Role::Fly if player.on().is_some() => {
                let why = Reason::new("In the air in its photo", Source::Photo, LEFT_OUT);
                Some(why.because("it flies in your photo"))
            }
            Role::Perch if !has_wires => Some(has.lacks("No", "sky")),
            _ => fault(player),
        };
        let is_in = why.is_none();
        left_out.extend(why.map(|why| (player.bird, why)));
        is_in
    });
    left_out
}

/// Keeps at most so many birds: those that somebody wants, and then the clearest ones, of as many species as possible. The bird
/// `chosen` stays. Returns all that stay in this order, and the others, which would be next.
fn pick<'a>(
    players: &mut Vec<Player<'a>>,
    birds: &[Bird],
    most: usize,
    chosen: Option<usize>,
) -> (Vec<usize>, Vec<Player<'a>>) {
    let score = |player: &Player| {
        let is_chosen = player.is_wanted || chosen == Some(player.bird);
        let chance = player.own.dice(For::Pick).between(0.0, 0.3);
        let first = if is_chosen { 1e3 } else { 0.0 } + if player.is_placed() { 1e3 } else { 0.0 };
        player.worth(birds) + first + chance
    };
    let scores = Vec::from_iter(players.iter().map(score));
    let mut picked: Vec<usize> = Vec::new();
    while picked.len() < players.len() {
        let worth = |k: &usize| {
            let same = picked
                .iter()
                .filter(|other| players[**other].habit == players[*k].habit);
            scores[*k] - 0.5 * same.count() as f32
        };
        let others = (0..players.len()).filter(|k| !picked.contains(k));
        picked.extend(others.max_by(|a, b| worth(a).total_cmp(&worth(b))));
    }
    let (first, later) = picked.split_at(most.min(picked.len()));
    let later = later.iter().map(|k| players[*k].clone()).collect();
    let first = Vec::from_iter(first.iter().map(|k| players[*k].bird));
    players.retain(|player| first.contains(&player.bird));
    (first, later)
}

/// Why a bird isn't there if there are so many already.
fn full(most: usize) -> Reason {
    let because = match most {
        1 => "there is only room for one bird, and another one is clearer".into(),
        _ => {
            let others = format!("there are {} birds already", number(most));
            format!("{others}, which are clearer or of other species")
        }
    };
    Reason::new("Scene is full", Source::Photo, LEFT_OUT).because(&because)
}

/// A bird that rests, and the position of one in the air that can take its place, because it is of the same species. The best
/// one is seen from the side and is as sharp as possible.
fn find_pair(birds: &[Bird], resting: &[Player], flying: &[Player]) -> Option<(usize, usize)> {
    let species = |player: &Player| {
        let names = birds[player.bird].about.names.as_ref()?;
        // A genus or a family can have very different birds.
        let name = names.scientific.as_str();
        name.contains(' ').then_some(name)
    };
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
            let wanted = [one, other].into_iter().filter(|player| player.is_wanted);
            let score = 10.0 * wanted.count() as f32
                + if is_side { 2.0 } else { 0.0 }
                + if one.hides_feet() { 0.0 } else { 2.0 }
                + (sharp / 200.0).min(1.0)
                + one.own.with(other.own).dice(For::Pair).roll();
            if best.is_none_or(|(most, ..)| score > most) {
                best = Some((score, one.bird, k));
            }
        }
    }
    best.map(|(_, one, k)| (one, k))
}

impl Player<'_> {
    /// How much larger it is in its place than its full size, if that is `usual` for other birds there.
    fn near_or(&self, usual: f32) -> f32 {
        self.exact.map_or(usual, |exact| exact / self.size)
    }

    /// What its photo and its species allow. The plot only chooses which one is the first, and that is what the bird does by
    /// itself.
    fn ways(&self, plot: Plot) -> (Vec<Way>, Option<Reason>) {
        let is_side = self.view != View::Front;
        // The legs of birds that overlap don't move.
        let walks = is_side && self.habit.others == 0;
        let can_walk = walks && self.habit.gait() != Gait::Barely;
        let mut ways = match self.role {
            Role::Fly => {
                let hovers = self.habit.flight() == Some(Flight::Hovers);
                let ways = match is_side {
                    true => &[Way::Circle, Way::Pass][..],
                    false => &[Way::Approach],
                };
                let hovers = hovers.then_some(Way::Hover);
                hovers.into_iter().chain(ways.iter().copied()).collect()
            }
            Role::Swim if is_side => vec![Way::Swim, Way::Wander, Way::Drift],
            Role::Swim => vec![Way::Drift],
            Role::Wade if walks => vec![Way::Walk, Way::Wander, Way::Stay],
            // Nobody sees how it goes.
            Role::Walk if can_walk && self.hides_feet() => vec![Way::Stay, Way::Wander],
            Role::Walk if can_walk => vec![Way::Walk, Way::Wander, Way::Stay],
            Role::Wade | Role::Walk => vec![Way::Stay],
            Role::Perch => vec![Way::Sit],
        };
        let rests = plot == Plot::Natural && self.looks_back();
        let usual = |way: &Way| match plot {
            Plot::Natural if !rests => *way == Way::Wander,
            Plot::Natural | Plot::Rest => matches!(way, Way::Stay | Way::Drift),
            Plot::Roam => false,
        };
        let usual = ways.iter().position(usual).unwrap_or(0);
        ways[..=usual].rotate_right(1);
        let go = if self.role == Role::Swim {
            "swim"
        } else {
            "walk"
        };
        let why = match (plot, self.role) {
            (Plot::Rest, _) | (_, Role::Fly | Role::Perch) => None,
            _ if rests => {
                let why = Reason::new("Looks back", Source::Photo, "Stays in its place");
                let because = "it looks back in your photo, as if it rested";
                Some(why.because(because))
            }
            (Plot::Natural, _) | (_, Role::Swim) if !is_side => Some(self.why_still(go)),
            _ => None,
        };
        (ways, why)
    }

    /// Whether its bill points to where its tail is, because it looks over its back or sleeps.
    fn looks_back(&self) -> bool {
        /// The bill points at least so far back, as a part of its length.
        const BACK: f32 = 0.5;
        let ahead = if self.looks_right() { 1.0 } else { -1.0 };
        let head = self.skin.rig.head.as_ref();
        self.view != View::Front
            && head.is_some_and(|head| ahead * Point::toward(head.facing).x < -BACK)
    }

    /// Whether it does that here, because somebody has chosen it, or else by itself.
    fn does(&self, way: Way) -> bool {
        self.wish.way.or(self.ways.first().copied()) == Some(way)
    }

    /// How good its photo is.
    fn worth(&self, birds: &[Bird]) -> f32 {
        /// A bird that looks sharp at this size, in pixels per unit, is sharp enough.
        const CRISP: f32 = 150.0;
        let clear = (birds[self.bird].crisp() / CRISP).min(1.0);
        let is_side = matches!(self.view, View::Side { .. });
        clear + if is_side { 0.3 } else { 0.0 }
    }

    /// Why it stays where it is, although others `go` around.
    fn why_still(&self, go: &str) -> Reason {
        let why = self.why_view.clone();
        match why.known == UNCLEAR {
            true => why,
            false => why.because(&format!(
                "your photo doesn't show it from the side, which beaker needs to make it {go}"
            )),
        }
    }

    /// Why it isn't in a scene in which nobody flies.
    fn not_at_rest(&self) -> (usize, Reason) {
        let Reason { known, sure, .. } = &self.reasons[0];
        let why = Reason {
            sure: *sure,
            ..Reason::new(known, Source::Photo, LEFT_OUT)
        };
        let because = "because it flies in your photo, and the birds in this scene rest";
        (self.bird, why.says(&format!(", {because}.")))
    }

    fn body(&self) -> Body {
        let axis = self.skin.rig.axis;
        Body {
            size: self.size,
            view: self.view,
            pitch: pitch(axis, self.looks_right()),
            half: self.bounds.size() / 2.0,
            hull: 0.62 * self.bounds.size().x / 2.0,
        }
    }

    /// Its feet can't be seen, although it stands on the ground.
    fn hides_feet(&self) -> bool {
        self.role == Role::Walk && self.skin.rig.legs.is_empty() && !self.is_placed()
    }

    /// Whether its photo shows it going to the right. A bird that is seen from the front counts as one that does, so if it
    /// goes to the left, it is mirrored.
    fn looks_right(&self) -> bool {
        !matches!(self.view, View::Side { goes_right: false })
    }

    /// The point that is on the ground, the water line or the wire.
    fn base(&self) -> Point {
        let rig = &self.skin.rig;
        let bounds = &self.bounds;
        // As in a collage, but a little lower. Exactly on the perch, its body seems to float.
        if let (Role::Perch, Some(at)) = (self.role, self.sits_on) {
            return at - Point::new(0.0, DEEP);
        }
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
                    Role::Wade => shallow,
                    // The tail can be below the feet.
                    Role::Perch if !self.is_up && self.is_flat => lowest,
                    Role::Perch if !self.is_up => middle.y,
                    // The toes are in front of the foot.
                    _ => (lowest + 0.05).max(bounds.bottom - 0.10).min(bounds.bottom),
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
        let mut dice = player.own.dice(For::Body);
        let wish = player.wish;
        let lively = self.choice.lively.possible();
        let (first, others) = player.reasons.split_first().expect("a role has a reason");
        let has_place = player.on().is_some() || player.is_placed();
        let is_chosen = wish.way == Some(why.way) || has_place;
        let first = match is_chosen {
            true => first.clone(),
            false => first.clone().so(why.so.as_str()),
        };
        let first = match is_chosen || first.known == "On the ground" && why.so == ON_GROUND {
            // What it does in its photo says nothing about a place that somebody has chosen.
            true if has_place => Reason {
                text: None,
                ..first
            },
            true => first.same_in_photo(),
            false => first,
        };
        let first = match why.and {
            Some(and) => first.and(and),
            None => first,
        };
        let choice = is_chosen.then(|| match player.is_placed() {
            true => put_there(why.so.as_str()),
            false => chosen(why.so.as_str()),
        });
        let mut reasons = Vec::from_iter(choice.into_iter().chain([first]));
        reasons.extend(player.flaw.clone());
        reasons.extend_from_slice(&why.reasons);
        if let Some(side) = wish.side.filter(|_| why.way.has_side()) {
            reasons.push(chosen(match side {
                Side::Left => "Is on the left",
                Side::Right => "Is on the right",
            }));
        }
        let flies = player.role == Role::Fly && player.skin.can_beat();
        let flap = flies.then(|| {
            let flight = player.habit.flight();
            reasons.push(player.habit.why_flight());
            let often = lively.often * wish.often;
            Flap::new(flight, &player.skin.rig, often, self.long, &mut dice)
        });
        if player.role == Role::Fly && !flies {
            let known = "Unclear where its wings are";
            let why = Reason::new(known, Source::Photo, WINGS_STILL);
            reasons.push(why.because("beaker can't tell where they are in your photo"));
        }
        reasons.extend(player.why_size.clone());
        reasons.extend_from_slice(others);
        if !reasons.iter().any(|why| why.known == player.why_view.known) {
            let text = None;
            reasons.push(Reason {
                text,
                ..player.why_view.clone()
            });
        }
        // People read the first ones.
        reasons.sort_by_key(|why| why.text.is_none());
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
            way: why.way,
            ways: player.ways.clone(),
            verb: why.verb,
            flaw: player.flaw.as_ref().map(|why| why.known.clone()),
            reasons,
            body: player.body(),
            base: player.base(),
            route,
            flap,
            idle: match player.role {
                Role::Fly => Idle::new(self.long, much, &mut dice).in_flight(),
                _ => Idle::new(self.long, much, &mut dice),
            },
            trips: Vec::new(),
            cannot: self.deeds(player.bird).map(|deed| deed.does).collect(),
            is_hidden: player.hides_feet(),
            is_on_ground: player.role == Role::Walk && !player.hides_feet() && !player.is_free,
            perch: player.perch,
            holds_on: None,
            is_in_front: player
                .perch
                .is_some_and(|perch| self.plant_of(perch).is_some()),
        }
    }

    /// Gives birds their places and something to do there, and makes a wind that suits them.
    fn settle(&mut self, players: &[Player]) -> Wind {
        let of = |role: Role| {
            let has_role = |player: &&Player| {
                player.role == role && !player.hides_feet() && !player.is_placed()
            };
            Vec::from_iter(players.iter().filter(has_role))
        };
        let hidden = Vec::from_iter(players.iter().filter(|player| player.hides_feet()));
        let sit = of(Role::Perch);
        let has_others = sit.len() < players.len() || self.has_others();
        for player in players {
            self.put(player);
        }
        self.hover(&of(Role::Fly));
        self.perch(&sit, has_others);
        self.hide(&hidden);
        let on_their_own = |role: Role| -> (Vec<_>, Vec<_>) {
            (of(role).into_iter()).partition(|player| player.does(Way::Wander))
        };
        let [(walk, walkers), (wade, waders), (swim, swimmers)] =
            [Role::Walk, Role::Wade, Role::Swim].map(on_their_own);
        // They need most of the room. The others find places beside their ways.
        self.wander(&walk, self.ground);
        self.wander(&wade, self.shallow());
        self.paddle(&swim);
        // In this plot, those that stay are where all others could also go.
        let roams = self.choice.plot == Plot::Roam;
        let has_pod = roams || swimmers.iter().any(|player| player.does(Way::Swim));
        if has_pod {
            self.share_room(&swimmers, players);
        }
        let walks = |players: &[&Player]| roams || players.iter().any(|one| one.does(Way::Walk));
        match walks(&walkers) {
            true => self.walk(&walkers),
            false => self.stand(&walkers, self.ground),
        }
        // The pod needs a lot of room, and those that stay near the edge find a place beside it.
        if has_pod {
            self.swim(&swimmers);
        }
        match walks(&waders) {
            true => self.wade(&waders),
            false => self.stand(&waders, self.shallow()),
        }
        if !has_pod {
            self.float(&swimmers);
        }
        self.fly(&of(Role::Fly));
        for player in players.iter().filter(|player| player.role == Role::Fly) {
            self.fly_around(player);
        }
        self.enliven(players)
    }

    /// Decides when the things happen that everybody looks at, before anything else gets its moments.
    fn set_times(&mut self, players: &[Player]) {
        let long = self.long;
        let often = self.choice.lively.possible().often;
        let [before, after] = QUIET.map(|quiet| quiet / often.max(1.0));
        let mut quiet = Vec::new();
        let mut dice = self.all.dice(For::Trip);
        for (_, away) in &mut self.away {
            if away.is_empty() {
                away.push([[0.28, 0.40], [0.76, 0.85]].map(|[a, b]| dice.between(a, b) * long));
            }
            let times = away.iter().flatten();
            quiet.extend(times.map(|time| [time - before, time + after]));
        }
        self.pod = self.all.dice(For::Pod).roll();
        if players.iter().any(|player| player.does(Way::Swim)) {
            let turns = [0.25, 0.75].map(|part| (part - self.pod) * long);
            quiet.extend(turns.map(|time| [time - before / 2.0, time + after / 2.0]));
        }
        let passes = |player: &Player| {
            let way = player.wish.way;
            player.role == Role::Fly && matches!(way, None | Some(Way::Pass | Way::Approach))
        };
        let is_below = |player: &Player| !matches!(player.role, Role::Fly | Role::Perch);
        if players.iter().any(passes) && players.iter().any(is_below) {
            let count = (long * often.clamp(1.0, 2.0) / PASSES).round().max(1.0);
            let mut dice = self.all.dice(For::Passes);
            let first = dice.roll();
            for k in 0..count as usize {
                let time = (first + (k as f32 + dice.between(-0.22, 0.22)) / count) * long;
                self.passes.push(time.rem_euclid(long));
                quiet.push([time - before, time + after]);
            }
        }
        let wishes = players.iter().map(|player| player.wish);
        let wishes = Vec::from_iter(wishes);
        let mut dice = self.all.dice(For::Moments);
        self.moments = Moments::new(long, often / GAP_IN_SCENE, &wishes, quiet, &mut dice);
        self.usual = self.moments.clone();
    }

    /// What somebody lets a bird do in its place.
    fn deeds(&self, bird: usize) -> impl Iterator<Item = &Deed> {
        self.choice.deeds.get(&bird).into_iter().flatten()
    }

    /// Gives the moments that are left to the birds, and the pauses between them to the wind. All birds have their places now.
    fn enliven(&mut self, players: &[Player]) -> Wind {
        let long = self.long;
        let moments = std::mem::take(&mut self.moments);
        let quiet = moments.quiet.clone();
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
            let mut busy = match &actor.route {
                Route::Ground(ground) => ground.busy(long),
                Route::Paddle(paddle) => paddle.busy(long),
                Route::Sit(sit) => sit.turns.iter().map(|turn| [*turn, Sit::TAKES]).collect(),
                _ => Vec::new(),
            };
            let away = Vec::from_iter(self.times_away(actor.bird).into_iter().flatten());
            busy.extend((away.iter()).map(|[leaves, lands]| [leaves - 2.0, lands - leaves + 4.0]));
            let moves = &actor.idle.moves_to;
            busy.extend(moves.iter().map(|one| [one.time, one.takes()]));
            let perch = actor.perch.map(|perch| &self.perches[perch]);
            let hops = player.role == Role::Perch || player.habit.gait() == Gait::Hops;
            let is_alone = player.habit.others == 0;
            // Boughs are bent and short. A bird that hops aside there would be in the air.
            let hops = hops && !actor.is_in_front;
            let can = Can {
                look: rig.head.is_some(),
                looks_at_us,
                preen: is_side && rig.head.is_some() && !looks_at_us && actor.way != Way::Swim,
                peck: is_side && is_alone && !player.hides_feet() && player.role == Role::Walk,
                flick: rig.tail.is_some(),
                sidle: hops && is_alone && !player.hides_feet() && busy.is_empty(),
                ..Can::default()
            };
            let (half, middle) = (player.bounds.size() / 2.0, player.bounds.center());
            let faces_right = !matches!(player.view, View::Side { goes_right: false });
            let stand = |k: usize| {
                let time = (k as f32 + 0.5) / MOMENTS as f32 * long;
                let shown = actor.at(time, long, player.skin)?;
                let area = shown.bounds(half, middle);
                Some(Stand {
                    at: area.center(),
                    half: area.size() / 2.0,
                    unit: shown.size,
                    goes_right: (shown.right.x > 0.0) == faces_right,
                })
            };
            let at = actor.route.spot(0.0, long, player.skin, &actor.body);
            // Close to it, whatever it sits on is straight enough.
            let (mut slope, mut room) = (0.0, [f32::MAX; 2]);
            if let (Some(perch), Route::Sit(sit)) = (perch, &actor.route) {
                let (along, by) = (perch.nearest(sit.at), 0.5 * actor.body.size * sit.near);
                let way = perch.at(along + by) - perch.at(along - by);
                slope = if way.x > 0.0 { way.y / way.x } else { 0.0 };
                room = [along, perch.length() - along];
            }
            let mut member = Member {
                slope,
                room,
                own: player.own,
                dice: player.own.dice(For::Does),
                can,
                at: at.map_or(Point::default(), |spot| {
                    spot.at / self.canvas.x.max(self.canvas.y)
                }),
                stands: (0..MOMENTS).map(stand).collect(),
                notices: Vec::new(),
                wish: player.wish,
                busy,
                idle: actor.idle.clone(),
            };
            let speed = long / self.choice.seconds;
            let deeds = Vec::from_iter(self.deeds(actor.bird).map(|deed| Deed {
                time: speed * deed.time,
                long: deed.long.map(|long| speed * long),
                ..*deed
            }));
            let next = deeds.iter().map(|deed| deed.time);
            let next = Vec::from_iter(next.chain(away.iter().map(|[leaves, _]| leaves - 1.5)));
            let mut cannot = Vec::new();
            for deed in &deeds {
                // One thing ends while the next one begins.
                let most = next.iter().map(|next| ahead(deed.time, *next, long));
                let most = most.filter(|most| *most > 0.0).fold(0.5 * long, f32::min);
                let can = match deed.does {
                    Does::Hop => !actor.idle.moves_to.is_empty(),
                    _ => member.follow(deed, most + 0.5),
                };
                if !can {
                    cannot.push(deed.does);
                }
            }
            members.push(member);
            whose.push((k, cannot));
        }
        deal(&mut members, moments, self.all);
        let begins = members.iter().flat_map(|member| &member.busy);
        let begins = Vec::from_iter(begins.map(|[from, _]| *from));
        for ((k, cannot), mut member) in whose.into_iter().zip(members) {
            let actor = &mut self.actors[k];
            actor.cannot = cannot;
            actor.idle = member.idle;
            member.notices.sort_unstable();
            member.notices.dedup();
            actor.reasons.extend(member.notices.iter().map(|notices| {
                let so = match notices {
                    Notices::Look => "Looks where its neighbor looks",
                    Notices::HopCloser => "Hops closer to its neighbor",
                    Notices::HopAway => "Makes some room for its neighbor",
                };
                let why = Reason::new("Close to another bird", Source::Chance, so);
                why.says(" now and then.")
            }));
        }
        let mut dice = self.all.dice(For::Wind);
        Wind::new(long, self.choice.wind, &begins, &quiet, &mut dice)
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
            true => player.wish,
            false => Wish {
                often: 0.0,
                ..Wish::default()
            },
        });
        let wishes = Vec::from_iter(wishes);
        let mut own = Vec::from_iter(players.iter().map(|player| player.own.dice(For::Goes)));
        let weights = (wishes.iter().zip(&mut own))
            .map(|(wish, dice)| wish.often.min(1.0) * dice.between(0.5, 1.5));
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
        let (moments, dice) = (&mut self.moments, &mut self.all.dice(For::Goes));
        let more = wishes.iter().zip(players);
        let more =
            more.map(|(wish, player)| moments.more(*wish, &mut player.own.dice(For::GoesMore)));
        let more = Vec::from_iter(more);
        let all = count(moments, these, dice).max(least);
        // Somebody wants these to go somewhere, so they do, also if all moments are taken.
        let first = players.iter().zip(&mut own).map(|(player, dice)| {
            let mut own = Vec::new();
            if player.wish.way == Some(Way::Walk) {
                take(moments, 1, &mut own, dice);
                if own.is_empty() {
                    let mut others =
                        Moments::new(moments.long, 1.0, &[Wish::default()], Vec::new(), dice);
                    take(&mut others, 1, &mut own, dice);
                }
            }
            own
        });
        let first = Vec::from_iter(first);
        let given = first.iter().filter(|own| !own.is_empty()).count();
        let times = share(all.saturating_sub(given), &weights, dice);
        let times = times.into_iter().zip(more).zip(first).zip(&mut own);
        let times = times.map(|(((usual, mut more), mut own), dice)| {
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
        // A bird that sits or stands can turn around at any time, and somebody can change how often it does. So that its place
        // and those of the others don't depend on that, it looks to the other side in some of the moments.
        let mut turned = None;
        if let Route::Sit(sit) = &actor.route {
            let sits = |goes_right| {
                let sit = Sit {
                    goes_right,
                    turns: Vec::new(),
                    ..sit.clone()
                };
                Actor {
                    route: Route::Sit(sit),
                    ..actor.clone()
                }
            };
            let other = sit.goes_right ^ (player.view != View::Front);
            turned = Some([sits(sit.goes_right), sits(other)]);
        }
        let at = |k: usize| {
            let time = seconds * k as f32 / MOMENTS as f32;
            let actor = match &turned {
                Some(both) => &both[usize::from((k + player.bird) % 4 == 3)],
                None => actor,
            };
            let shown = actor.at(time, seconds, player.skin)?;
            let head = player.skin.rig.head.map(|head| {
                let (at, reach) = (shown.to_canvas(head.middle), head.radius * shown.size);
                Rect::around([at]).grown(reach)
            });
            Some(Spot {
                area: shown.bounds(half, middle),
                head,
                depth: shown.depth,
                is_free: actor.way == Way::Wander,
            })
        };
        (0..MOMENTS).map(at).collect()
    }

    /// The moment at which the loop begins: the first one at which most can be seen of the birds, because some fly past, and the
    /// first frame is what people see while the rest is on its way.
    fn begin(&self) -> f32 {
        let canvas = Rect::around([Point::default(), self.canvas]);
        let seen = |k: usize| {
            let birds = self.tracks.iter().filter_map(|track| track[k].as_ref());
            let birds = Vec::from_iter(birds.map(|spot| &spot.area));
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
        /// A bird is hidden if another one is in front of so much of it, and it may be so for this many seconds of the loop.
        const HIDDEN: f32 = 0.2;
        const SHORTLY: f32 = 4.0;
        /// Birds that are closer together than this part of the canvas look like a crowd, unless they belong together.
        const CROWD: f32 = 0.3;
        /// What it costs if a bird is in front of the head of another one.
        const HEAD: f32 = 10.0;
        /// Of two birds that overlap, one is in front of the other if its feet are so much lower, in heights of the smaller one.
        /// Otherwise they go through each other, and what that costs.
        const LOWER: f32 = 0.1;
        const THROUGH: f32 = 30.0;
        let size = self.canvas;
        let plants = self.plants.iter().filter_map(|plant| {
            let bough = plant.planted.decoration.origin().bough.as_ref()?;
            Some(plant.planted.bounds(bough))
        });
        let plants = Vec::from_iter(plants);
        let mut cost = 0.0;
        let mut hidden = 0;
        for (k, spot) in track.iter().enumerate() {
            let Some(spot) = spot else {
                continue;
            };
            let now = &spot.area;
            let mut is_hidden = false;
            for theirs in self.tracks.iter().filter_map(|other| other[k].as_ref()) {
                let (behind, before) = match spot.depth < theirs.depth {
                    true => (spot, theirs),
                    false => (theirs, spot),
                };
                let head = behind.head.as_ref();
                cost += HEAD * head.map_or(0.0, |head| shared(head, &before.area));
                let other = &theirs.area;
                let near = now.grown(0.25 * now.size().y);
                let covered = overlap(now, other);
                cost += covered + 3.0 * covered * covered + 0.4 * overlap(&near, other);
                let apart = now.center() - other.center();
                let apart = Point::new(apart.x / size.x, apart.y / size.y).length();
                cost += 0.3 * (1.0 - apart / CROWD).max(0.0);
                is_hidden |= covered > HIDDEN;
                let stand = behind.depth >= 1.0 && before.depth < IN_FRONT;
                let high = now.size().y.min(other.size().y);
                if (spot.is_free || theirs.is_free)
                    && stand
                    && before.depth - behind.depth < LOWER * high
                {
                    cost += THROUGH * (covered + if covered > 0.0 { 0.2 } else { 0.0 });
                }
            }
            // It may go behind or in front of the birds in the picture, but not all the time.
            for own in &self.own {
                let covered = overlap(now, own);
                cost += 0.4 * covered;
                is_hidden |= covered > HIDDEN && own.bottom > now.bottom;
            }
            hidden += usize::from(is_hidden);
            if stays {
                // Others can fly past behind a plant.
                let behind = plants.iter().map(|plant| overlap(now, plant));
                cost += behind.sum::<f32>();
                let out = (-now.left).max(now.right - self.canvas.x).max(-now.top);
                cost += 3.0 * (out / now.size().x.max(1.0)).max(0.0);
            }
        }
        let shortly = SHORTLY / self.long * track.len() as f32;
        cost + 2.0 * (hidden as f32 - shortly).max(0.0)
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
        let Some(first) = players.first() else {
            return;
        };
        for k in 0..TRIES {
            let mut dice = first.own.again(k).dice(For::Route);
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
        let known = format!("{place} in the background");
        let why = why.with(Reason::new(known, Source::Stage, so));
        match self.sizes.horizon {
            Some(_) => {
                let so = "Larger where it is nearer";
                why.with(Reason::new("Height of the horizon", Source::Stage, so))
            }
            None => why,
        }
    }

    /// How much larger than its full size this bird is at a height of the water or the ground.
    fn near(&self, player: &Player, y: f32) -> f32 {
        player.near_or(self.sizes.at(y))
    }

    /// A height in a zone, from its far edge at 0 to its near edge at 1.
    /// If the water or the ground begins at the top of the picture, there is still room for the head of this bird.
    fn lane(&self, player: &Player, [far, near]: [f32; 2], part: f32) -> f32 {
        let high = (player.base().y - player.bounds.top) * player.size;
        // The bird gets larger on the way down.
        let far = (0..3).fold(far, |y, _| far.max(1.1 * high * self.near(player, y)));
        let far = far.min(near);
        let far = self.visible_from(player, [far, near]);
        far + (near - far) * part
    }

    /// Whether this bird would hide swimmers behind it.
    fn is_before_water(&self, player: &Player) -> bool {
        match (player.role, self.water, self.ground) {
            (Role::Wade, ..) => true,
            (Role::Walk, Some([far, near]), Some(ground)) => {
                let y = (ground[0] + ground[1]) / 2.0;
                let top = player.bounds.top - player.base().y;
                let top = y + top * player.size * self.near(player, y);
                let middle = (far + near) / 2.0;
                top < middle && middle < y
            }
            _ => false,
        }
    }

    /// Gives one side of the picture to the pod, and the other one to the birds that would hide it. The pod is so slow that it
    /// would be behind them for many seconds.
    fn share_room(&mut self, swimmers: &[&Player], players: &[Player]) {
        let wide = |player: &Player| player.bounds.size().x * player.size;
        let pod = swimmers.iter().map(|player| wide(player)).sum::<f32>();
        let before = || players.iter().filter(|player| self.is_before_water(player));
        let others = before().map(wide).sum::<f32>();
        if pod == 0.0 || others == 0.0 {
            return;
        }
        let [left, right] = self.room;
        let share = (1.4 * others / (pod + 1.4 * others)).clamp(0.2, 0.8) * (right - left);
        // Most of those that somebody wants on one side should find it free.
        let wants = |side: Side| {
            before()
                .filter(|player| player.wish.side == Some(side))
                .count()
        };
        let (left_ones, right_ones) = (wants(Side::Left), wants(Side::Right));
        let by_chance = self.all.dice(For::Halves).roll() < 0.5;
        let is_left = match left_ones == right_ones {
            true => by_chance,
            false => left_ones > right_ones,
        };
        let [for_pod, for_others] = match is_left {
            true => [[left + share, right], [left, left + share]],
            false => [[left, right - share], [right - share, right]],
        };
        self.sides = Some([for_pod, for_others]);
    }

    fn walk(&mut self, players: &[&Player]) {
        let Some(zone) = self.ground else {
            return;
        };
        let order = lanes(players);
        let times = self.times(players, WALKS, 1, 0.3, |player| player.does(Way::Walk));
        for ((player, lane), goes) in players.iter().zip(order).zip(times) {
            let why = match (player.view, player.habit.gait()) {
                _ if player.wish.way == Some(Way::Stay) => {
                    Why::new(Way::Stay, "Stands", "Stays in its place")
                }
                _ if player.habit.others > 0 => {
                    let why = Reason::new(OVERLAPS, Source::Photo, "Stays in one place");
                    let why = why.because("another bird overlaps it in your photo");
                    Why::new(Way::Stay, "Stands", ON_GROUND).with(why)
                }
                (View::Front, _) => {
                    Why::new(Way::Stay, "Stands", ON_GROUND).with(player.why_still("walk"))
                }
                (_, gait) => {
                    let (verb, so) = match gait {
                        Gait::Barely => ("Stands", ON_GROUND),
                        _ if goes.is_empty() => ("Stands", ON_GROUND),
                        Gait::Walks => ("Walks", "Walks around"),
                        Gait::Runs => ("Runs", "Runs around"),
                        Gait::Hops | Gait::Climbs => ("Hops", "Hops around"),
                    };
                    let way = if verb == "Stands" {
                        Way::Stay
                    } else {
                        Way::Walk
                    };
                    let why = Why::new(way, verb, so);
                    match verb == "Stands" && gait != Gait::Barely {
                        true => why,
                        false => why.with(player.habit.why_gait()),
                    }
                }
            };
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
        let times = self.times(players, WALKS, 1, 0.3, |player| player.does(Way::Walk));
        for (player, goes) in players.iter().zip(times) {
            let why = match goes.is_empty() {
                true if player.wish.way == Some(Way::Stay) => {
                    Why::new(Way::Stay, "Stands", "Stays in its place")
                }
                true => Why::new(Way::Stay, "Stands", STANDS),
                false => Why::new(Way::Walk, "Wades", "Wades in shallow water"),
            };
            let why = self.why_place(why, "Water", SHALLOW);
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
            let goes = player.does(Way::Wander);
            let (way, verb) = match goes {
                true => (Way::Wander, goes_by(player.habit.gait())),
                false => (Way::Stay, "Stands"),
            };
            let place = match self.cover {
                Some(_) => "in the grass",
                None => "at the lower edge",
            };
            let so = format!("{verb} {place}");
            let known = Reason::new("Hidden feet", Source::Photo, so.as_str());
            let mut why = Why::new(way, verb, so).with(known);
            why.and = Some("its feet are hidden");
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
                let near = player.near_or(near);
                let [left, right] = half([left, right], player.wish.side);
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
                if goes {
                    // As far as the grass is about as high.
                    let top = |x: f32| {
                        let cover = planner.cover.as_ref();
                        cover.map_or(0.0, |cover| cover.top(x - margin, x + margin))
                    };
                    let is_in = |to: &f32| {
                        let is_inside = left + margin <= *to && *to <= right - margin;
                        is_inside && (top(*to) - top(x)).abs() < 0.2 * high * near
                    };
                    let room = [-1.0, 1.0].map(|side| {
                        let ways = (1..).map(|k| x + side * 0.2 * margin * k as f32);
                        ways.take_while(is_in).last().unwrap_or(x) - x
                    });
                    return vec![Route::Ground(Ground::wander(
                        Point::new(x, y),
                        near,
                        player.habit.gait(),
                        false,
                        room,
                        planner.part(player),
                        &player.body(),
                        player.skin,
                        planner.long,
                        dice,
                    ))];
                }
                let is_left = x < planner.canvas.x / 2.0;
                vec![Route::Sit(Sit {
                    at: Point::new(x, y),
                    goes_right: player.faces_right(is_left == (dice.roll() < 0.75)),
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
        let order = lanes(players);
        let turns = self.times(players, TURNS, 0, 0.0, |player| player.can_turn());
        for ((player, lane), turns) in players.iter().zip(order).zip(turns) {
            let (so, place, there) = match player.role {
                Role::Wade => (STANDS, "Water", SHALLOW),
                _ => (ON_GROUND, "Ground", "Stands there"),
            };
            let mut why = Why::new(Way::Stay, "Stands", so);
            why.reasons.extend(player.why_stays.clone());
            let why = self.why_place(why, place, there);
            self.add(&[player], true, why, |planner, dice| {
                let part = (lane as f32 + dice.between(0.1, 0.9)) / players.len() as f32;
                let y = planner.lane(player, zone, 0.10 + 0.82 * part);
                let near = planner.near(player, y);
                // Most look into the scene.
                let (x, is_left) = planner.across(player, near, dice);
                vec![Route::Sit(Sit {
                    at: Point::new(x, y),
                    goes_right: player.faces_right(is_left == (dice.roll() < 0.75)),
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
            let mut why = Why::new(Way::Drift, "Drifts", "Drifts on the water");
            why.reasons.extend(player.why_stays.clone());
            let why = self.why_place(why, "Water", "Drifts a little there");
            self.add(&[player], true, why, |planner, dice| {
                let line = planner.lane(player, zone, dice.between(0.2, 0.9));
                let near = planner.near(player, line);
                let (x, is_left) = planner.across(player, near, dice);
                vec![Route::Float(Float {
                    at: Point::new(x, line),
                    goes_right: player.faces_right(is_left == (dice.roll() < 0.75)),
                    sway: [dice.roll(), dice.roll(), dice.roll()],
                    near,
                })]
            });
        }
    }

    /// When this bird is away. `None` if it stays.
    fn times_away(&self, bird: usize) -> Option<&[[f32; 2]]> {
        let its = self.away.iter().find(|(who, _)| *who == bird);
        its.map(|(_, away)| away.as_slice())
    }

    /// On which way a bird flies away and comes back: to one of both sides, and more or less steeply, so that it crosses the
    /// others as little as possible. It looks to that side from the beginning.
    fn way(
        &mut self,
        number: usize,
        who: &Player,
        flying: &Player,
        takeoff: &Takeoff,
        [leaves, lands]: [f32; 2],
    ) -> Trip {
        /// How much steeper it can be than usual, in degrees, and what each degree costs.
        const STEEPER: [f32; 5] = [0.0, 12.0, 24.0, 36.0, 48.0];
        const EACH: f32 = 0.005;
        let mut best: Option<(f32, Actor, Trip)> = None;
        let is_first = self.actors[number].trips.is_empty();
        let can_turn = is_first && who.place.is_none_or(|place| place.faces.is_none());
        for turns in [false, true].into_iter().filter(|turns| can_turn || !turns) {
            let mut actor = self.actors[number].clone();
            if let Route::Sit(Sit { goes_right, .. }) | Route::Float(Float { goes_right, .. }) =
                &mut actor.route
            {
                *goes_right ^= turns;
            }
            let mut trip = Trip {
                ways: [takeoff, takeoff].map(Takeoff::clone),
                flying: flying.bird,
                reasons: Vec::new(),
                leaves,
                lands,
                canvas: self.canvas,
            };
            let farthest = trip.farthest();
            let mut whole = 0.0;
            for (k, times) in [[leaves, farthest], [farthest, lands]]
                .into_iter()
                .enumerate()
            {
                let ways = STEEPER.map(|by| {
                    trip.ways[k] = takeoff.steeper(by);
                    let actor = Actor {
                        trips: vec![trip.clone()],
                        ..actor.clone()
                    };
                    let cost = self.crosses(number, &actor, [who, flying], times);
                    (cost + EACH * by, by)
                });
                let way = ways.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
                let (cost, by) = way.unwrap_or_default();
                trip.ways[k] = takeoff.steeper(by);
                whole += cost;
            }
            if best.as_ref().is_none_or(|(least, ..)| whole < *least) {
                best = Some((whole, actor, trip));
            }
        }
        let (_, actor, mut trip) = best.expect("there are two sides");
        self.actors[number] = actor;
        let [up, down] = trip.ways.each_ref().map(|way| way.climb);
        let so = format!("Climbs at an angle of {up:.0}°, and comes back at {down:.0}°");
        let known = "The way that crosses the fewest birds";
        trip.reasons.push(Reason::new(known, Source::Chance, so));
        trip
    }

    /// For how long a bird covers others between two moments, where a head counts more than the rest. `photos` are those in which
    /// it sits and flies.
    fn crosses(
        &self,
        number: usize,
        actor: &Actor,
        photos: [&Player; 2],
        [from, to]: [f32; 2],
    ) -> f32 {
        const STEP: f32 = 0.1;
        const HEAD: f32 = 3.0;
        let count = ((to - from) / STEP) as usize;
        let at = |k: usize| {
            let time = from + (k as f32 + 0.5) * STEP;
            let shown = actor.at(time, self.long, photos[0].skin)?;
            let photo = photos[usize::from(shown.bird != photos[0].bird)];
            let area = shown.bounds(photo.bounds.size() / 2.0, photo.bounds.center());
            let now = (time / self.long * MOMENTS as f32) as usize % MOMENTS;
            let others = self.tracks.iter().enumerate();
            let others =
                others.filter_map(|(k, track)| track[now].as_ref().filter(|_| k != number));
            let covers = |other: &Spot| {
                let head = other.head.as_ref().map_or(0.0, |head| shared(head, &area));
                shared(&other.area, &area) + HEAD * head
            };
            Some(others.map(covers).sum::<f32>())
        };
        STEP * (0..count).filter_map(at).sum::<f32>()
    }

    /// The bird `who` flies away as `flying`, which is another photo of it, and comes back, maybe several times.
    fn leave(&mut self, who: &Player, flying: &Player, players: &[Player]) {
        let number = self.actors.iter().position(|actor| actor.bird == who.bird);
        let (Some(number), Some(takeoff)) = (number, Takeoff::new(who.skin, flying.skin)) else {
            return;
        };
        if let Route::Sit(sit) = &mut self.actors[number].route {
            // It may not turn around just before it leaves.
            sit.turns.clear();
        }
        let times = Vec::from_iter(self.times_away(who.bird).into_iter().flatten().copied());
        for times in times {
            self.trip(number, who, flying, &takeoff, times, players);
        }
    }

    /// It flies away and comes back once. The others look up.
    fn trip(
        &mut self,
        number: usize,
        who: &Player,
        flying: &Player,
        takeoff: &Takeoff,
        times @ [leaves, lands]: [f32; 2],
        players: &[Player],
    ) {
        let seconds = self.long;
        let mut trip = self.way(number, who, flying, takeoff, times);
        let actor = &mut self.actors[number];
        let sits = |actor: &Actor, time: f32| actor.at(time, seconds, who.skin);
        let Some(shown) = sits(actor, leaves) else {
            return;
        };
        // For a small bird, the edge of the picture is far away, so it has to fly faster to be outside in time.
        let middle = trip.farthest();
        let ends = [middle - 0.01, middle + 0.01].map(|time| (time, sits(actor, time)));
        let is_seen = |trip: &Trip| {
            let mut ends = ends.iter();
            ends.any(|(time, shown)| shown.is_some_and(|shown| trip.at(*time, shown).is_some()))
        };
        while is_seen(&trip) {
            for way in &mut trip.ways {
                way.speed *= 1.1;
            }
        }
        let (so, is_first) = ("Flies away and comes back", actor.trips.is_empty());
        if is_first {
            let why = if self.choice.journeys.is_empty() {
                let known = "In the air in another photo of the same species";
                let why = Reason::new(known, Source::Species, so);
                why.because("another of your photos shows this species in flight")
            } else {
                chosen(so)
            };
            let second = 1 + usize::from(actor.flaw.is_some());
            actor.reasons.insert(second, why);
        }
        let known = "On the ground or in the water in another photo of the same species";
        let mut reasons = vec![flying.reasons[0].clone().so(so)];
        let so = "Is shown while that bird is away";
        reasons.push(Reason::new(known, Source::Species, so));
        let others = takeoff.reasons[1..].iter().chain(&trip.reasons).cloned();
        reasons.extend(others.map(|why| Reason { text: None, ..why }));
        let (home, goes_right) = (shown.at, shown.right.x > 0.0);
        let seat = Trip::seat_of(&shown);
        let up = trip.ways[0].at(1.1, &seat, &Pose::default()).place.at;
        let count = actor.trips.len();
        actor.trips.push(Trip { reasons, ..trip });

        // A few of the nearest ones look up, one after the other, and look after it for a while. If all did, the whole picture
        // would move at once.
        const WATCH: [usize; 2] = [3, 2];
        /// Somebody who often leaves is less interesting, and so is the second one who does.
        const LATER: [usize; 2] = [1, 1];
        let places = self.actors.iter().enumerate().filter_map(|(k, other)| {
            let at = other.route.spot(leaves, seconds, who.skin, &other.body)?;
            (k != number).then(|| ((at.at - home).length() / self.canvas.x, k, at))
        });
        let mut places = Vec::from_iter(places);
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        let others = self.actors.iter().enumerate();
        let others = others.filter(|(k, _)| *k != number);
        let is_first = is_first && others.into_iter().all(|(_, other)| other.trips.is_empty());
        let mut watch = if is_first { WATCH } else { LATER };
        let mut nearest: Option<(f32, usize)> = None;
        for (far, k, at) in places {
            let other = &mut self.actors[k];
            let mut own = self.owns[other.bird];
            if !is_first {
                own = own.with(self.owns[who.bird]).again(count);
            }
            let mut dice = own.dice(For::Watches);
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
                let known = "Another bird flies away";
                let why = Reason::new(known, Source::Chance, "Looks up after a while");
                let second = 1 + usize::from(other.flaw.is_some());
                let why = why.because("another bird flies away");
                if !other.reasons.iter().any(|one| one.known == why.known) {
                    other.reasons.insert(second, why);
                }
                let late = 0.3 + 1.5 * far + dice.between(0.0, 1.0);
                let nod = -(5.0 + 0.17 * high);
                idle.glance(leaves + late, dice.between(3.0, 8.0), turn, nod);
            }
            if watch[1] > 0 && dice.roll() < 0.4 {
                watch[1] -= 1;
                let early = dice.between(0.1, 1.2);
                idle.glance(lands - early, dice.between(1.8, 3.6), turn, -8.0);
            }
            let player = players.iter().find(|player| player.bird == other.bird);
            let can_turn = is_first && player.is_some_and(Player::can_turn);
            let sits = matches!(other.route, Route::Sit(_)) && can_turn && !looks_after;
            let stays = !self.away.iter().any(|(away, _)| *away == other.bird);
            if sits && stays && nearest.is_none_or(|(least, _)| far < least) {
                nearest = Some((far, k));
            }
        }
        // The nearest one that looks the other way turns around after it, and back when it has come home.
        if let Some((_, k)) = nearest {
            let own = self.owns[self.actors[k].bird].again(0);
            let mut dice = own.dice(For::Watches);
            if let Route::Sit(sit) = &mut self.actors[k].route {
                let back = (lands + dice.between(1.5, 3.0)).min(seconds - 0.8);
                sit.turns = vec![leaves + dice.between(0.9, 1.6), back];
            }
        }
    }

    /// How far to the left and to the right a bird of this size can be on the water or on the ground.
    fn inside(&self, player: &Player, near: f32) -> [f32; 2] {
        let margin = player.body().half.x * player.size * near + 0.03 * self.canvas.x;
        let [left, right] = half(self.room, player.wish.side);
        let [left, right] = match self.sides {
            // Somebody who has chosen a side gets it, even if the pod is there.
            Some([_, [from, to]])
                if self.is_before_water(player)
                    && (player.wish.side.is_none()
                        || to.min(right) - from.max(left) > 2.0 * margin) =>
            {
                [left.max(from), right.min(to)]
            }
            _ => [left, right],
        };
        let [left, right] = [left + margin, right - margin];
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
        let near = self.near(player, y);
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

    /// Where it is only shallow: near the edge of the water.
    fn shallow(&self) -> Option<[f32; 2]> {
        let [far, near] = self.water?;
        Some([far + 0.6 * (near - far), near])
    }

    /// Which part of the time a bird is on its way that goes its own, at this liveliness.
    fn part(&self, player: &Player) -> f32 {
        let often = self.choice.lively.possible().often * player.wish.often;
        often / (often + 0.6)
    }

    /// Birds that go their own ways on the ground, each on its own line, so that nobody goes through somebody else.
    fn wander(&mut self, players: &[&Player], zone: Option<[f32; 2]>) {
        /// For how much of the time of others a bird with stiff legs goes.
        const STIFF: f32 = 0.45;
        let Some(zone) = zone else {
            return;
        };
        for (player, lane) in players.iter().zip(lanes(players)) {
            let gait = match player.role {
                Role::Wade => Gait::Walks,
                _ => player.habit.gait(),
            };
            let why = match player.role {
                Role::Wade => {
                    let why = Why::new(Way::Wander, "Wades", "Wades around in shallow water");
                    self.why_place(why, "Water", SHALLOW)
                }
                _ => {
                    let verb = goes_by(gait);
                    let why = Why::new(Way::Wander, verb, format!("{verb} around"));
                    let why = why.with(player.habit.why_gait());
                    self.why_place(why, "Ground", "Is somewhere on it")
                }
            };
            // Legs that can't be moved one by one look wrong on a long way, unless the bird hops anyway.
            let is_smooth = matches!(gait, Gait::Hops | Gait::Climbs) || player.skin.stride() > 0.0;
            let less = if is_smooth { 1.0 } else { STIFF };
            self.add(&[player], true, why, |planner, dice| {
                let part = (lane as f32 + dice.between(0.2, 0.8)) / players.len() as f32;
                let y = planner.lane(player, zone, 0.1 + 0.8 * part);
                let near = planner.near(player, y);
                let (x, _) = planner.across(player, near, dice);
                vec![Route::Ground(Ground::wander(
                    Point::new(x, y),
                    near,
                    gait,
                    player.role == Role::Wade,
                    planner.inside(player, near).map(|end| end - x),
                    less * planner.part(player),
                    &player.body(),
                    player.skin,
                    planner.long,
                    dice,
                ))]
            });
        }
    }

    /// Birds that go their own ways on the water. Each comes a little nearer and goes farther away again, but stays between the
    /// lines of the others.
    fn paddle(&mut self, players: &[&Player]) {
        /// In sizes of the birds, in a second.
        const FASTEST: [f32; 2] = [0.9, 1.5];
        /// How steep their ways are at most. Steeper ones would need pictures of them from the front.
        const STEEPEST: f32 = 0.22;
        let Some(zone) = self.water else {
            return;
        };
        for (player, lane) in players.iter().zip(lanes(players)) {
            let why = Why::new(Way::Wander, "Swims", "Swims around");
            let why = self.why_place(why, "Water", "Swims its own way there");
            self.add(&[player], true, why, |planner, dice| {
                let line = |dice: &mut Dice| {
                    let part = (lane as f32 + dice.between(0.15, 0.85)) / players.len() as f32;
                    planner.lane(player, zone, 0.15 + 0.7 * part)
                };
                let y = line(dice);
                let near = planner.near(player, y);
                let (x, _) = planner.across(player, near, dice);
                let mut at = y;
                let fastest = dice.between(FASTEST[0], FASTEST[1]);
                vec![Route::Paddle(Paddle::new(
                    Point::new(x, y),
                    near,
                    planner.inside(player, near).map(|end| end - x),
                    fastest,
                    planner.part(player),
                    player.size,
                    planner.long,
                    dice,
                    |way, dice| {
                        let most = STEEPEST * way.abs();
                        at += (line(dice) - at).clamp(-most, most);
                        (at, planner.near(player, at))
                    },
                ))]
            });
        }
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
            (players.iter().copied()).partition(|player| !player.does(Way::Swim));
        let middle = (zone[0] + zone[1]) / 2.0;
        let long =
            |player: &Player| 2.0 * player.body().half.x * player.size * self.near(player, middle);
        let [left, right] = self.sides.map_or(self.room, |[side, _]| side);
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
        let why = match pod.len() {
            0 | 1 => Why::new(Way::Swim, "Swims", "Swims back and forth"),
            _ => {
                let so = "Swims together with them";
                let why = Reason::new("Other swimmers", Source::Photo, so);
                Why::new(Way::Swim, "Swims", "Swims with the others").with(why)
            }
        };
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
                    near: [line - deep, line + deep].map(|y| planner.near(pod[k], y)),
                    // Not all turn around at the same time.
                    phase: phase + dice.between(-0.9, 0.9) / planner.long,
                    sway: [dice.roll(), dice.roll(), dice.roll()],
                })
            };
            (0..pod.len()).map(|k| swim(k, dice)).collect()
        });
        self.float(&still);
    }

    /// Birds that stay where they are in the air. They choose first, because the others move at times that depend on how
    /// lively they are.
    fn hover(&mut self, players: &[&Player]) {
        for player in players.iter().filter(|player| player.does(Way::Hover)) {
            let why = Why::new(Way::Hover, "Hovers", "Hovers");
            self.add(&[player], true, why, |planner, dice| {
                let body = player.body();
                let margin = Point::new(0.8 + body.half.x, 0.6 + body.half.y) * body.size;
                let [left, right] = half([0.0, planner.canvas.x], player.wish.side);
                let (left, right) = (left + margin.x, right - margin.x);
                let at = Point::new(
                    dice.between(left, right.max(left + 1.0)),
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

    fn fly(&mut self, players: &[&Player]) {
        /// So many circle if nobody has chosen what they do.
        const CIRCLE: usize = 9;
        let (coming, flying): (Vec<_>, Vec<_>) = (players.iter().copied())
            .filter(|player| !player.does(Way::Hover))
            .partition(|player| player.does(Way::Approach));
        // In front of a wide sky, birds circle in small groups. Above others, only some do, and the others pass by. Behind a
        // plant, they would be hidden for much of each round.
        let mut others = self.actors.iter();
        let is_only_sky = self.plants.is_empty()
            && others.all(|actor| matches!(actor.role, Role::Perch | Role::Fly));
        let is_chosen = |player: &&&Player| player.wish.way == Some(Way::Circle);
        let mut free = match is_only_sky {
            true => CIRCLE.saturating_sub(flying.iter().filter(is_chosen).count()),
            false => 0,
        };
        let (rings, passing): (Vec<_>, Vec<_>) = flying.iter().partition(|player| {
            let usual = player.wish.way.is_none() && free > 0;
            free -= usize::from(usual);
            usual || is_chosen(player)
        });
        let mut groups = Vec::new();
        let mut left = &rings[..];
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
        let times = self.passes(&passing);
        for (player, times) in passing.iter().zip(times) {
            let why = Why::new(Way::Pass, "Flies past", "Flies past");
            let why = match (player.wish.way, is_only_sky) {
                (Some(_), _) => why,
                (None, true) => {
                    let so = "Flies past the others";
                    why.with(Reason::new("Many birds in the air", Source::Photo, so))
                }
                (None, false) => {
                    let so = "Flies past above them";
                    why.with(Reason::new("Other birds below", Source::Photo, so))
                }
            };
            self.add(&[player], false, why, |planner, dice| {
                vec![Route::Pass(planner.pass(player, &times, dice))]
            });
        }
        for player in coming {
            let why = player
                .why_view
                .clone()
                .so("Comes closer instead of flying past");
            let why = Why::new(Way::Approach, "Comes closer", "Flies toward you").with(why);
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
    }

    /// Birds on one circle, evenly distributed over it, so that they circle each other.
    fn circle(&mut self, group: &[&Player], groups: usize, is_only_sky: bool) {
        /// How much larger the circle can become, because the birds sway and each one has its own circle.
        const FARTHEST: f32 = 1.04 * (1.0 + SWAY);
        /// How far a bird can be above or below its circle, in its own size, if there is enough room for that.
        const BOBS: f32 = 0.7;
        /// The least height of the circle, compared with its width.
        const FLATTEST: f32 = 0.2;
        const DEEP: f32 = 0.22;
        let most =
            |of: fn(&Player) -> f32| group.iter().map(|player| of(player)).fold(0.0, f32::max);
        let size = most(|player| player.size);
        let half = Point::new(
            most(|player| player.body().half.x * player.size),
            most(|player| player.body().half.y * player.size),
        );
        let laps = (self.long / 18.0).round().max(1.0);
        let so = match group.len() {
            1 => "Circles in the sky".into(),
            2 => "Circles with another bird".into(),
            count => format!("Circles with {} others", number(count - 1)),
        };
        let why = Why::new(Way::Circle, "Circles", so);
        let known = "No birds on the ground or in the water";
        let why = match is_only_sky {
            true => why.with(Reason::new(known, Source::Photo, "Circles in the sky")),
            false => why,
        };
        self.add(group, true, why, |planner, dice| {
            // Half of the room that there is.
            let high = if is_only_sky {
                planner.canvas.y
            } else {
                planner.air
            };
            let sides = Point::new(planner.canvas.x, 0.96 * high) / 2.0;
            // On a smaller circle, a bird would seem to turn on the spot. If even that one is too large for the picture, the
            // birds are smaller, which is the same as if the picture was larger.
            let least = 0.5 * half.x + 0.9 * size;
            let needs = Point::new(
                FARTHEST * least + half.x,
                FLATTEST * FARTHEST * least + half.y + 0.2 * BOBS * size,
            );
            let less = (sides.x / needs.x).min(sides.y / needs.y).min(1.0);
            let sides = sides / less;
            let room = (sides.x - half.x) / FARTHEST;
            let share = if groups == 1 { 1.0 } else { 0.7 };
            let wide = (dice.between(0.8, 1.0) * share * room).min(5.2 * size);
            let wide = wide.max(least);
            let free = sides.y - half.y;
            let bobs = (free - FLATTEST * FARTHEST * wide) / (BOBS * size);
            let bobs = bobs.clamp(0.2, 1.0) * size;
            let flattest = ((free - BOBS * bobs) / (FARTHEST * wide)).max(FLATTEST);
            let flat = dice.between(0.30, 0.46).min(flattest);
            let reach = Point::new(
                FARTHEST * wide + half.x,
                flat * FARTHEST * wide + half.y + BOBS * bobs,
            );
            let within = |dice: &mut Dice, reach: f32, side: f32| match reach < side {
                true => dice.between(reach, 2.0 * side - reach),
                false => side,
            };
            let center = Point::new(
                within(dice, reach.x, sides.x),
                // It is larger at the top, where it is nearer.
                within(dice, reach.y, sides.y) + DEEP * half.y,
            );
            let laps = if dice.roll() < 0.5 { laps } else { -laps };
            let phase = dice.roll();
            let sway = dice.roll();
            let circle = |k: usize, dice: &mut Dice| {
                let part = k as f32 / group.len() as f32;
                let off = Point::new(0.0, dice.between(-0.3, 0.3) * bobs);
                Route::Circle(Circle {
                    center: (center + off) * less,
                    wide: wide * dice.between(0.92, 1.04) * less,
                    flat,
                    laps,
                    phase: phase + part,
                    rise: dice.between(0.15, 0.4) * bobs * less,
                    sway: [sway, sway + dice.between(-0.15, 0.15), dice.roll()],
                    near: less,
                    deep: DEEP,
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
        let mut dice = self.all.again(0).dice(For::Passes);
        let times = match times.is_empty() {
            true => Vec::from_iter((0..2).map(|k| (k as f32 + dice.roll()) / 2.0 * self.long)),
            false => times,
        };
        let mut next = 0;
        let number = times.len().max(players.len());
        let mut comes_back = dice.roll() < 0.5;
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
            for who in group {
                all[who].push((time + late, goes_right, speed));
                let mut dice = players[who].own.again(k).dice(For::Passes);
                late += dice.between(AFTER[0], AFTER[1]);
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
                middle: Point::new(self.canvas.x / 2.0, dice.between(top, low)),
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
}
