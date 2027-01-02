//! Birds that move through a scene: some circle in the sky or fly by, others swim in a pod, walk around or sit on a wire.
//!
//! [`Scene::new`] gives each bird a [`Role`] that suits what it does in its photo, chooses a [`Stage`], and plans a route for
//! each bird. [`Scene::at`] says where all birds are at a moment, and a [`Painter`] draws them.
//! `docs/development/scenes.md` explains the choices.

pub mod air;
mod brief;
pub mod explain;
pub mod frame;
mod habit;
mod light;
pub mod paint;
mod painter;
mod plan;
mod reel;
mod route;
mod stage;
mod still;
mod surfaces;
mod text;
mod trip;

use std::collections::BTreeMap;
use std::ops::Range;

use beaker_collage::bough::Planted;
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::{Bird, Perch, Place, Scenery};
use serde::{Deserialize, Serialize};

use air::Air;
pub use brief::{At, Brief, Deed, Does, To, Toward, Where, Who};
pub use habit::{Role, View};
pub use light::Light;
pub use painter::Painter;
pub use reel::Reel;
pub use stage::{Needs, Stage};
pub use still::canvas;
pub use surfaces::CELLS;

use crate::idle::Idle;
use crate::pace::{Lively, Side, Way, Wish};
use crate::reason::Reason;
use crate::skin::{Pose, Skin};
use crate::sway::{Held, Moved, Swaying};
use crate::wind::Wind;
use route::{Body, Flap, Route, Spot};
use trip::Trip;

/// A bird of a scene with everything that its frames need.
#[derive(Debug, Clone)]
pub struct Actor {
    /// Its position in the list of birds.
    pub bird: usize,
    /// The name of its species, or of its genus or family if the species is uncertain.
    pub name: Option<String>,
    pub role: Role,
    /// What it does in this scene, and all that somebody can choose for it with a [`Wish`], because its photo and its species
    /// allow it. The first one is what it does by itself in this [`Plot`].
    pub way: Way,
    pub ways: Vec<Way>,
    /// What it does in this scene in one or two words, for example `Circles`.
    pub verb: &'static str,
    /// What is wrong with it, for example that it is partly hidden in the photo. It is there because there are few others.
    pub flaw: Option<String>,
    /// Why it does that, and why it is where it is, the most important reason first. The first one is that of the role.
    pub reasons: Vec<Reason>,
    body: Body,
    /// The point that is on the ground, the water line or the wire, in units.
    base: Point,
    route: Route,
    flap: Option<Flap>,
    idle: Idle,
    /// When it flies away and comes back, and how.
    trips: Vec<Trip>,
    /// What it should do, but can't with this photo or in this place.
    pub cannot: Vec<Does>,
    /// Its feet can't be seen in the photo, so it stands behind something.
    is_hidden: bool,
    /// It stands on the ground, where it has a shadow.
    is_on_ground: bool,
    /// What it sits on: the position in [`Scene::perches`].
    pub perch: Option<usize>,
    /// It sits on a plant, which is in front of everything else.
    is_in_front: bool,
    /// The position of that plant in [`Scene::plants`], and the point of it at which the bird holds on.
    holds_on: Option<(usize, Held)>,
}

/// A plant in front of everything in a scene, apart from the birds that sit on it.
#[derive(Debug, Clone, PartialEq)]
pub struct Plant {
    pub planted: Planted,
    /// The positions of its twigs in [`Scene::perches`].
    twigs: Range<usize>,
}

/// Where a bird is at a moment, and how it looks.
#[derive(Debug, Clone, Copy)]
pub struct Shown {
    /// Position in [`Scene::actors`].
    pub actor: usize,
    /// Its picture: the position in the list of birds.
    pub bird: usize,
    /// Where the origin of the bird is on the canvas, and where one unit to the right and one down lead from there.
    pub at: Point,
    pub right: Point,
    pub down: Point,
    /// The point that touches the ground, the water or the wire, on the canvas.
    pub base: Point,
    pub pose: Pose,
    /// Pixels per unit.
    pub size: f32,
    /// Birds with a smaller number are farther away, and are drawn first.
    pub depth: f32,
    /// The height of the water line. What is below it is under water.
    pub water: Option<f32>,
    /// The place on the ground below the bird, and how far the bird is above it, in units.
    pub ground: Option<(Point, f32)>,
    /// How fast it goes over the water, in sizes per second, negative to the left.
    pub speed: f32,
}

impl Shown {
    pub fn to_canvas(&self, p: Point) -> Point {
        self.at + self.right * p.x + self.down * p.y
    }

    /// Where it is on the canvas, as in a collage.
    pub fn seat(&self) -> Place {
        let is_mirrored = self.right.x * self.down.y - self.right.y * self.down.x < 0.0;
        let across = if is_mirrored { -self.right } else { self.right };
        Place {
            turn: across.angle(),
            is_mirrored,
            ..Place::new(self.bird, self.at, self.size)
        }
    }

    /// The box around the bird as it is in the photo.
    fn bounds(&self, half: Point, middle: Point) -> Rect {
        let center = self.to_canvas(middle);
        let reach = Point::new(
            self.right.x.abs() * half.x + self.down.x.abs() * half.y,
            self.right.y.abs() * half.x + self.down.y.abs() * half.y,
        );
        Rect::around([center - reach, center + reach])
    }
}

/// The [`Shown::depth`] of birds on a plant, which is more than any height on a canvas.
const IN_FRONT: f32 = 1e6;

#[derive(Debug, Clone)]
pub struct Scene {
    pub size: [u32; 2],
    /// How long the loop is.
    pub seconds: f32,
    /// How much faster the time of the birds goes, so their loop is longer by this factor.
    speed: f32,
    /// The moment of the routes at which it begins.
    begin: f32,
    pub stage: Stage,
    /// The pictures among which beaker chooses, from the one that suits these birds best, also if somebody has chosen the stage.
    pub suiting: Vec<Scenery>,
    /// The light in which the birds are. Every picture of a bird goes through [`Light::shine`].
    pub light: Light,
    /// The part of the stage's picture that is behind the birds, in fractions of the picture.
    pub part: Rect,
    /// What birds sit on: a fence or something else in the picture, or wires, which are behind all birds.
    pub perches: Vec<Perch>,
    pub plants: Vec<Plant>,
    /// What the wind does to them, in the same order.
    pub swaying: Vec<Swaying>,
    /// It also moves what is in the picture of the stage, see [`air`].
    wind: Wind,
    pub actors: Vec<Actor>,
    /// Where the birds that are in the picture of the stage are on the canvas, in the order of [`Stage::birds`].
    pub own: Vec<Rect>,
    /// The height at which grass or something else of the stage hides the feet of birds behind it, in pixels. See
    /// [`paint::front`].
    pub cover: Option<f32>,
    /// Where the water, the ground and the horizon are on the canvas.
    pub zones: Zones,
    /// Why this is the stage, and what is true of all birds.
    pub reasons: Vec<Reason>,
    /// Birds that the stage has no place for, or of which a part is missing, and why.
    pub left_out: Vec<(usize, Reason)>,
    plan: plan::Plan,
}

/// The parts of the stage on the canvas, in pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Zones {
    /// The far and the near edge of the water on which birds swim, and of the ground. `None` if no bird could be seen there.
    pub water: Option<[f32; 2]>,
    pub ground: Option<[f32; 2]>,
    /// The left and the right end of both.
    pub across: [f32; 2],
    /// The height of the camera's eyes, which can be outside of the canvas.
    pub horizon: Option<f32>,
}

/// What happens in a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Plot {
    /// Each bird does what its photo shows. Those that swim or walk go their own ways through the picture and rest now and then,
    /// others stay and look around, and somebody flies past.
    #[default]
    Natural,
    /// Birds circle, fly by, swim along together and walk around a little.
    Roam,
    /// Birds sit, stand and swim in their places, and look around now and then. If one of them is also in the air in another
    /// photo, it flies away after a while, the others look up, and it comes back.
    Rest,
}

/// What can be chosen about a scene.
#[derive(Debug, Clone)]
pub struct Choice {
    /// `None` is the picture of beaker that suits the birds best.
    pub stage: Option<Stage>,
    pub size: [u32; 2],
    pub seconds: f32,
    pub seed: u64,
    pub lively: Lively,
    /// How strong the wind is, compared with what is usual, in the range of [`Wind::STRENGTHS`]. At 0, there is none.
    pub wind: f32,
    /// What somebody wants of single birds, by their positions in the list.
    pub wishes: BTreeMap<usize, Wish>,
    /// Where somebody wants single birds to be. Nothing may be [wrong](Where::mistake) about it. Those with a [place](Where::at) are
    /// never left out.
    pub places: BTreeMap<usize, Where>,
    /// The birds that somebody lets fly away. The others stay, unless nobody has been chosen and one of them can leave.
    pub journeys: BTreeMap<usize, Journey>,
    /// What somebody lets single birds do in their places, in the order of the times. Everything else happens around that.
    pub deeds: BTreeMap<usize, Vec<Deed>>,
    /// A part of the stage's picture, in fractions, that somebody wants to see. The canvas shows as little more as possible.
    /// `None` is the part that suits the birds.
    pub part: Option<Rect>,
    pub plot: Plot,
    /// How much of the [light of the place](Stage::light) is on the birds, from 0 to 1. With 0, they look as in their photos.
    pub light: f32,
    /// At most this many birds. If there are more, the scene has the clearest ones, of as many species as possible.
    pub most: usize,
    /// How many birds there will be if more of them come with [`Scene::fill`]. The first ones are then only so large that the others
    /// have room beside them. 0 if nobody else comes.
    pub expected: usize,
    /// Whether all birds get smaller if they don't fit beside each other in a place whose scale is known. Otherwise, only as many are
    /// there as have room at their true size. That is for somebody who has chosen how many birds there are.
    pub squeeze: bool,
    /// The birds of the list that are in the photo behind the scene already.
    pub there: Vec<usize>,
    /// The birds of the list that somebody has chosen one by one. They come first, and are only left out if the scene has no
    /// place for what they do, for example no water.
    pub wanted: Vec<usize>,
    /// Plants in front, at their places on the canvas, for example those of [`stand`](beaker_collage::bough::stand). Birds that sit
    /// are on them or on something in the picture, and not on wires.
    pub plants: Vec<Planted>,
    /// Which photo each bird is from. Only one photo of each series is used, because the others show the same birds. Empty if
    /// there is only one of each.
    pub shots: Vec<Shot>,
    /// The [key](crate::key) of each bird. What chance decides about a bird depends on the seed and on its key. Without keys, it
    /// depends on the positions in the list. With them, the order of the list doesn't matter.
    pub keys: Vec<u32>,
}

/// A bird that flies away and comes back.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Journey {
    /// The bird of the list that shows it in the air. Several birds can have the same one, and it is nowhere else.
    pub flying: usize,
    /// When it is away: from the second of the film at which it leaves to that at which it is back. Both are in their order, and it
    /// can come back after the end, in the next loop. Empty if nobody has chosen that.
    pub away: Vec<[f32; 2]>,
}

/// The number of a photo, and of its series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shot {
    pub photo: usize,
    pub series: usize,
}

impl Scene {
    /// Plans a scene. `skins` are the meshes of the birds, in the same order. The same seed gives the same scene.
    pub fn new(birds: &[Bird], skins: &[Skin], choice: &Choice) -> Self {
        plan::plan(birds, skins, choice, &[])
    }

    /// The scene after something has changed: the list of birds, or what somebody wants of them. Birds of which nothing has changed do
    /// the same as before in the same place. One that has changed stays in its place if it can, and new ones find theirs between the
    /// others. They only come while there are fewer than [`Choice::most`], except for those that are [wanted](Choice::wanted) now and
    /// weren't before. Birds that were left out only come if that number is larger now.
    ///
    /// If everything is livelier or takes longer, all birds stay in their places. With another stage, size, seed or plot, or with
    /// other plants, this is the same as [`Scene::new`]. Birds are the same if they have the same [key](Choice::keys).
    pub fn fill(&self, birds: &[Bird], skins: &[Skin], choice: &Choice) -> Self {
        plan::fill(self, birds, skins, choice)
    }

    /// The best places for the birds that [`fill`](Self::fill) would have in the scene. Nobody else comes, and nobody leaves as long
    /// as there is a place for what they do.
    pub fn rearrange(&self, birds: &[Bird], skins: &[Skin], choice: &Choice) -> Self {
        plan::rearrange(self, birds, skins, choice)
    }

    /// The size of a bird when it is near, in pixels per unit. `None` if the bird is left out.
    pub fn largest(&self, bird: usize) -> Option<f32> {
        let sizes = self.actors.iter().filter_map(|actor| {
            // A bough can be much nearer than the ground.
            let size = actor.body.size * actor.route.near().max(1.0);
            let trip = actor.trips.iter().find(|trip| trip.flying == bird);
            let flying = trip.map(|trip| size * trip.ways[0].size);
            flying.or((actor.bird == bird).then_some(size))
        });
        Some(1.25 * sizes.reduce(f32::max)?)
    }

    /// How many pixels one of the canvas becomes in a picture of this size, across and down.
    pub fn times(&self, size: [u32; 2]) -> Point {
        let [x, y] = [0, 1].map(|k| size[k] as f32 / self.size[k] as f32);
        Point::new(x, y)
    }

    /// Where points of the canvas are in a picture of this size.
    fn larger(&self, points: &[Point], size: [u32; 2]) -> Vec<Point> {
        let times = self.times(size);
        let larger = |p: &Point| Point::new(p.x * times.x, p.y * times.y);
        points.iter().map(larger).collect()
    }

    /// The length of the loop for the birds.
    fn long(&self) -> f32 {
        self.seconds * self.speed
    }

    /// [The wind](Wind::at) at a moment and a place on the canvas, `x` pixels from its left edge.
    pub fn wind(&self, time: f32, x: f32) -> f32 {
        let time = self.begin + time * self.speed;
        self.wind.at(time, x / self.size[0] as f32)
    }

    /// All birds that can be seen at a moment, from back to front.
    pub fn at(&self, time: f32, skins: &[Skin]) -> Vec<Shown> {
        let shown = self.actors.iter().enumerate();
        let shown = shown.filter_map(|(k, actor)| {
            let skin = &skins[actor.bird];
            let mut shown = actor.at(self.begin + time * self.speed, self.long(), skin)?;
            // Wires go past in front of the grass, and birds with hidden feet are behind it.
            match self.cover {
                _ if actor.is_in_front => {}
                Some(line) if actor.role == Role::Perch => shown.depth = 2.0 + line,
                Some(line) if actor.is_hidden => shown.depth = shown.depth.min(1.0 + line),
                _ => {}
            }
            let rig = &skins[shown.bird].rig;
            if matches!(actor.role, Role::Walk | Role::Perch | Role::Wade) && !rig.is_cut {
                // A bird that turns around is narrow for a moment. The wind hardly moves it then, so that it doesn't jump.
                let right = shown.right.x / shown.size;
                let forward = self.wind.side() * if rig.faces_right { right } else { -right };
                let wind = self.wind(actor.idle.step(time), shown.base.x);
                actor.idle.lean_with(wind, forward, &mut shown.pose);
            }
            let perch = actor.perch.map(|perch| &self.perches[perch]);
            if let Some(
                perch @ Perch {
                    stands: Some(y), ..
                },
            ) = perch
            {
                // Birds that stand on the ground in front of a fence are also in front of those that sit on it.
                shown.depth = 1.0 + y;
                let is_there = shown.bird == actor.bird && perch.kind.is_broad();
                shown.ground = is_there.then_some((shown.base, 0.0));
            }
            Some(Shown { actor: k, ..shown })
        });
        let mut shown = Vec::from_iter(shown);
        shown.sort_by(|a, b| a.depth.total_cmp(&b.depth));
        shown
    }

    /// The place of a bird at a moment, as in [`Choice::places`]. For one that flies, this is the middle of its way. Without the
    /// `height`, a bird that somebody moves gets larger and smaller with the distance.
    pub fn place(&self, shown: &Shown) -> Where {
        let actor = &self.actors[shown.actor];
        let at = actor.route.middle().unwrap_or(shown.base);
        let (part, [width, height]) = (self.part, self.size.map(|side| side as f32));
        let at = [
            part.left + at.x / width * part.size().x,
            part.top + at.y / height * part.size().y,
        ];
        let is_mirrored = shown.right.x < 0.0;
        let goes_right = is_mirrored == matches!(actor.view(), View::Side { goes_right: false });
        let side = if goes_right { Side::Right } else { Side::Left };
        // In the air, it gets larger and smaller on its way.
        let size = match actor.role {
            Role::Fly => actor.body.size,
            _ => shown.size,
        };
        Where {
            at: Some(At::Point(at)),
            faces: (actor.role != Role::Fly).then_some(side),
            height: Some(2.0 * actor.body.half.y * size / height),
            ..Where::default()
        }
    }

    /// Where a bird sits at a moment, because it can hop along its perch, or where it sat before it flew away.
    fn seat(&self, actor: &Actor, time: f32) -> Option<Point> {
        let Route::Sit(sit) = &actor.route else {
            return None;
        };
        let time = (self.begin + time * self.speed).rem_euclid(self.long());
        Some(sit.at + actor.idle.aside(time) * (actor.body.size * sit.near))
    }

    /// All birds that can be seen, as in [`Scene::at`], if the wind also moves what they sit on.
    fn seen(&self, time: f32, skins: &[Skin], air: Option<&Air>) -> Vec<Shown> {
        let mut shown = self.at(time, skins);
        if let Some(air) = air {
            air.carry(self, time, &mut shown);
        }
        let plants = Vec::from_iter((0..self.plants.len()).map(|plant| self.bent(plant, time)));
        for bird in &mut shown {
            if let Some((plant, held)) = &self.actors[bird.actor].holds_on {
                let off = held.off(&plants[*plant]);
                (bird.at, bird.base) = (bird.at + off, bird.base + off);
            }
        }
        shown
    }

    /// How the wind bends a plant at a moment.
    fn bent(&self, plant: usize, time: f32) -> Vec<Moved> {
        self.swaying[plant].at(self.begin + time * self.speed)
    }
}

impl Actor {
    /// The position in the list of birds of the one that is in the air while this bird is away, and why it is that one.
    pub fn in_flight(&self) -> Option<(usize, &[Reason])> {
        let trip = self.trips.first()?;
        Some((trip.flying, &trip.reasons))
    }

    /// From where the photo shows the bird.
    pub fn view(&self) -> View {
        self.body.view
    }

    /// The point of the bird that touches the ground, the water or the wire, in units.
    pub fn base(&self) -> Point {
        self.base
    }

    fn at(&self, time: f32, seconds: f32, skin: &Skin) -> Option<Shown> {
        let time = time.rem_euclid(seconds);
        let mut spot = self.route.spot(time, seconds, skin, &self.body)?;
        spot.at += self.idle.aside(time) * (self.body.size * spot.near);
        let mut pose = self.idle.pose(time);
        (pose.swing, pose.lift) = (spot.pose.swing, spot.pose.lift);
        let mut above = 0.0;
        if self.role == Role::Fly {
            // In the air, a head that moves with each breath looks like shaking.
            (pose.breath, pose.lean, pose.crouch) = (0.0, 0.0, 0.0);
        }
        if let Some(flap) = &self.flap {
            above = flap.beat(time, &mut pose);
        }
        let shown = self.shown(&spot, pose, above);
        let mut trips = self.trips.iter();
        match trips.find_map(|trip| Some((trip, trip.moment(time, seconds)?))) {
            Some((trip, moment)) => trip.at(moment, shown),
            None => Some(shown),
        }
    }

    fn shown(&self, spot: &Spot, pose: Pose, above: f32) -> Shown {
        let size = self.body.size * spot.near;
        let goes_right = !matches!(self.body.view, View::Side { goes_right: false });
        let width = if goes_right { spot.width } else { -spot.width };
        let across = Point::toward(spot.turn) * size;
        let (right, down) = (across * width, Point::new(-across.y, across.x));
        let base = spot.at - Point::new(0.0, above * size);
        let at = base - right * self.base.x - down * self.base.y;
        let is_in_water = matches!(self.role, Role::Swim | Role::Wade);
        let depth = match self.role {
            Role::Fly => 0.1 * spot.near,
            Role::Perch if self.is_in_front => IN_FRONT,
            Role::Perch => 0.2,
            // Farther down in the picture is nearer.
            _ => 1.0 + spot.at.y + spot.air * size,
        };
        Shown {
            actor: 0,
            bird: self.bird,
            at,
            right,
            down,
            base,
            pose,
            size,
            depth,
            water: is_in_water.then_some(spot.at.y + spot.air * size),
            ground: (self.is_on_ground)
                .then_some((spot.at + Point::new(0.0, spot.air * size), spot.air)),
            speed: spot.speed,
        }
    }
}

#[cfg(test)]
mod tests;
