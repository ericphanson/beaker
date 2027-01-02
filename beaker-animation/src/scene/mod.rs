//! Birds that move through a scene: some circle in the sky or fly by, others swim in a pod, walk around or sit on a wire.
//!
//! [`Scene::new`] gives each bird a [`Role`] that suits what it does in its photo, chooses a [`Stage`], and plans a route for
//! each bird. [`Scene::states`] says what all birds do at a moment, [`Scene::show`] what they look like then, and a [`Painter`]
//! draws them.
//! `docs/development/scenes.md` explains the choices.

mod able;
pub mod air;
mod body;
mod brief;
pub mod explain;
#[cfg(any(test, feature = "flock"))]
pub mod flock;
mod food;
pub mod frame;
mod habit;
mod leave;
mod light;
pub mod paint;
mod painter;
pub mod paper;
mod plan;
mod play;
mod reel;
mod route;
mod script;
mod stage;
mod still;
mod surfaces;
mod text;
mod tones;

use std::collections::BTreeMap;
use std::ops::Range;

use beaker_collage::bough::Planted;
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::traits::Traits;
use beaker_collage::{Bird, Perch, Place, Scenery, Sizes};
use beaker_world::Floor;
pub use beaker_world::Input;
use serde::{Deserialize, Serialize};

use air::Air;
pub use brief::{At, Brief, Deed, Does, To, Toward, Where, Who};
pub use habit::{Role, View};
pub use light::Light;
pub use painter::Painter;
pub use paper::{Home, Paper};
pub use reel::{Made, Reel};
pub use stage::{Needs, Stage};
pub use still::canvas;
pub use surfaces::CELLS;
pub use tones::Tones;

use crate::draw::FINER;
use crate::gif::step;
use crate::pace::{Lively, Side, Way, Wish};
use crate::skin::{Pose, Skin};
use crate::state::{Camera, On, State};
use crate::sway::{Held, Moved, Swaying};
use crate::wind::Wind;
use beaker_collage::reason::Reason;
use body::Body;
use play::{holds, Play};
use script::Script;

/// A bird of a scene with everything that its frames need.
#[derive(Debug, Clone)]
pub struct Actor {
    /// Its position in the list of birds.
    pub bird: usize,
    /// No other bird of the scene has this [key](crate::key).
    pub key: u32,
    /// The name of its species, or of its genus or family if the species is uncertain.
    pub name: Option<String>,
    is_species: bool,
    /// See [`Tones::faint`].
    lightness: f32,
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
    /// What it does when, and what it looks like then.
    script: Script,
    body: Body,
    /// What it should do, but can't with this photo or in this place.
    pub cannot: Vec<Does>,
    /// What is known about its species.
    traits: Option<Traits>,
    /// Whether it can go to another place, or swim there, if something happens that isn't in its script.
    can_go: bool,
    /// Its feet can't be seen in the photo, so it stands behind something.
    is_hidden: bool,
    /// What it sits on: the position in [`Scene::perches`].
    pub perch: Option<usize>,
    /// If that is a twig of a plant, the position of the plant in [`Scene::plants`], and the point of it at which the bird holds on.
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
    /// How far it goes while the picture is taken. So it is blurred if it is fast.
    pub blur: Point,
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

    /// Whether it is so far outside of a canvas of this size that nobody can see it.
    fn is_outside(&self, canvas: Point) -> bool {
        let far = 2.5 * self.size;
        let is_near = |at: f32, side: f32| (-far..side + far).contains(&at);
        !is_near(self.at.x, canvas.x) || !is_near(self.at.y, canvas.y)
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

/// The [`Shown::depth`] of birds on a plant or on paper, which is more than any height on a canvas.
const IN_FRONT: f32 = 1e6;

#[derive(Debug, Clone)]
pub struct Scene {
    pub size: [u32; 2],
    /// How long the loop is.
    pub seconds: f32,
    seed: u64,
    /// How much faster the time of the birds goes, so their loop is longer by this factor.
    speed: f32,
    /// The moment of the routes at which it begins.
    begin: f32,
    pub stage: Stage,
    /// The pictures among which beaker chooses, from the one that suits these birds best, also if somebody has chosen the stage.
    pub suiting: Vec<Scenery>,
    /// The light in which the birds are. Every picture of a bird goes through [`Light::shine`].
    pub light: Light,
    tones: Tones,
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
    /// Plants move in steps, as small movements do in a GIF, see [`gif`](crate::gif).
    steps: bool,
    /// What a collage has instead of a stage.
    pub paper: Option<Paper>,
    /// `None` for a collage, whose places come from its design.
    plan: Option<plan::Plan>,
    /// Where birds can go.
    floor: Floor,
    /// What they do after people have done something. Otherwise, they follow their scripts.
    play: Option<Play>,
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
    /// How large birds are beside each other. Usually [`Sizes::Natural`], and in a place whose scale is known, all of them are then
    /// as large as they would be there, or larger by the same factor if nobody would see them.
    pub sizes: Sizes,
    /// At most this many birds. If there are more, the scene has the clearest ones, of as many species as possible.
    pub most: usize,
    /// How many birds there will be if more of them come with [`Scene::fill`]. The first ones are then only so large that the others
    /// have room beside them. 0 if nobody else comes.
    pub expected: usize,
    /// The birds of the list that aren't there yet, for example because they are still being cut out. They count for the choice of the
    /// stage and for the sizes, and get their places with [`Scene::fill`] when they come.
    pub coming: Vec<usize>,
    /// Whether all birds get smaller if they don't fit beside each other in a place whose scale is known. Otherwise, only as many are
    /// there as have room at their true size. That is for somebody who has chosen how many birds there are, but not for
    /// [`Sizes::True`].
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
    /// The bird of the list that shows it in the air. Several birds can have the same one, and it is nowhere else. Without one, the bird
    /// is in the air for less than a second, and is blurred there.
    pub flying: Option<usize>,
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
        plan::plan(birds, skins, choice, None, &[]).with_trips(birds, skins, choice, None)
    }

    /// The scene after something has changed: the list of birds, or what somebody wants of them. Birds of which nothing has changed do
    /// the same as before in the same place. One that has changed stays in its place if it can, and new ones find theirs between the
    /// others. They only come while there are fewer than [`Choice::most`], except for those that are [wanted](Choice::wanted) now and
    /// weren't before. Birds that were left out only come if that number is larger now.
    ///
    /// If everything is livelier or takes longer, all birds stay in their places. With another stage, size, seed or plot, or with
    /// other plants, this is the same as [`Scene::new`]. Birds are the same if they have the same [key](Choice::keys).
    pub fn fill(&self, birds: &[Bird], skins: &[Skin], choice: &Choice) -> Self {
        plan::fill(self, birds, skins, choice).with_trips(birds, skins, choice, Some(self))
    }

    /// The best places for the birds that [`fill`](Self::fill) would have in the scene. Nobody else comes, and nobody leaves as long
    /// as there is a place for what they do.
    pub fn rearrange(&self, birds: &[Bird], skins: &[Skin], choice: &Choice) -> Self {
        let scene = plan::rearrange(self, birds, skins, choice);
        scene.with_trips(birds, skins, choice, Some(self))
    }

    /// The size of a bird when it is near, in pixels per unit. `None` if the bird is left out.
    pub fn largest(&self, bird: usize) -> Option<f32> {
        let sizes = self.actors.iter().filter_map(|actor| {
            // A bough can be much nearer than the ground.
            let near = actor.script.route.near().max(1.0);
            let size = self.usual(actor) * near;
            let flight = actor.body.flight.as_ref();
            let flight = flight.filter(|flight| flight.bird == bird);
            let flying = flight.map(|flight| size * flight.takeoff.size);
            flying.or((actor.bird == bird).then_some(size))
        });
        let finer = if self.paper.is_some() { FINER } else { 1.25 };
        Some(finer * sizes.reduce(f32::max)?)
    }

    /// For a GIF, in which small movements that never stop go in steps, so that the file stays small.
    fn in_steps(mut self) -> Self {
        for actor in &mut self.actors {
            actor.body.manner.in_steps();
        }
        self.steps = self.paper.is_some();
        self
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

    /// What turns the places of the birds into points of the canvas.
    pub fn camera(&self) -> Camera {
        Camera::new(self.size[1] as f32)
    }

    /// How many pixels a unit of this bird has if it is neither near nor far.
    fn usual(&self, actor: &Actor) -> f32 {
        self.camera().scale * actor.body.size
    }

    /// The lower right corner of the canvas.
    fn canvas(&self) -> Point {
        let [width, height] = self.size.map(|side| side as f32);
        Point::new(width, height)
    }

    /// [The wind](Wind::at) at a moment and a place on the canvas, `x` pixels from its left edge.
    pub fn wind(&self, time: f32, x: f32) -> f32 {
        let time = self.begin + time * self.speed;
        self.wind.at(time, x / self.size[0] as f32)
    }

    /// What each bird does at a moment, in the order of the actors. `None` if it is outside of the canvas.
    pub fn states(&self, time: f32) -> Vec<Option<State>> {
        let passed = time * self.speed;
        let scripts = self
            .actors
            .iter()
            .map(|actor| actor.script.state(self.begin + passed));
        match &self.play {
            Some(play) => play.states(passed, scripts),
            None => scripts.collect(),
        }
    }

    /// All birds that can be seen at a moment, from back to front.
    pub fn at(&self, time: f32, skins: &[Skin]) -> Vec<Shown> {
        self.show(&self.states(time), time, skins)
    }

    /// How birds look in these states, one for each actor, from back to front. The wind at the moment `time` moves them, too.
    pub fn show(&self, states: &[Option<State>], time: f32, skins: &[Skin]) -> Vec<Shown> {
        let (camera, canvas) = (self.camera(), self.canvas());
        let birds = self.actors.iter().zip(states).enumerate();
        let birds = birds.filter_map(|(k, (actor, state))| {
            let state = state.as_ref()?;
            let skin = &skins[actor.bird];
            let mut shown = actor.body.show(actor.bird, state, &camera, skin);
            if shown.is_outside(canvas) {
                return None;
            }
            // Wires go past in front of the grass, and birds with hidden feet are behind it.
            match (self.cover, state.on) {
                (_, On::Perch(Some(perch))) if self.plant_of(perch).is_some() => {
                    shown.depth = IN_FRONT;
                }
                (Some(line), On::Perch(_)) => shown.depth = 2.0 + line,
                (Some(line), _) if actor.is_hidden => shown.depth = shown.depth.min(1.0 + line),
                _ => {}
            }
            let rig = &skins[shown.bird].rig;
            if !matches!(state.on, On::Air | On::Water | On::Paper) && !rig.is_cut {
                // A bird that turns around is narrow for a moment. The wind hardly moves it then, so that it doesn't jump.
                let right = shown.right.x / shown.size;
                let forward = self.wind.side() * if rig.faces_right { right } else { -right };
                let manner = &actor.body.manner;
                let wind = self.wind(manner.step(time), shown.base.x);
                manner.lean_with(wind, forward, &mut shown.pose);
            }
            let perch = match state.on {
                On::Perch(Some(perch)) => Some(&self.perches[perch]),
                _ => None,
            };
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
        let mut birds = Vec::from_iter(birds);
        birds.sort_by(|a, b| a.depth.total_cmp(&b.depth));
        birds
    }

    /// The plant in front whose twig this perch is.
    fn plant_of(&self, perch: usize) -> Option<usize> {
        let mut plants = self.plants.iter();
        plants.position(|plant| plant.twigs.contains(&perch))
    }

    /// The place of a bird at a moment, as in [`Choice::places`]. For one that flies, this is the middle of its way. Without the
    /// `height`, a bird that somebody moves gets larger and smaller with the distance.
    pub fn place(&self, shown: &Shown) -> Where {
        let actor = &self.actors[shown.actor];
        let camera = self.camera();
        let middle = actor.script.route.middle();
        let at = middle.map_or(shown.base, |at| camera.to_canvas(at));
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
            Role::Fly => self.usual(actor),
            _ => shown.size,
        };
        Where {
            at: Some(At::Point(at)),
            faces: (actor.role != Role::Fly).then_some(side),
            height: Some(2.0 * actor.body.half.y * size / height),
            ..Where::default()
        }
    }

    /// The middle of the way of a bird that flies, on the canvas. This is where it is [placed](Where::at).
    pub fn middle_of(&self, actor: &Actor) -> Option<Point> {
        let flies = actor.role == Role::Fly;
        let middle = actor.script.route.middle().filter(|_| flies);
        middle.map(|at| self.camera().to_canvas(at))
    }

    /// All birds that can be seen, as in [`Scene::at`], if the wind also moves what they sit on.
    fn seen(&self, time: f32, skins: &[Skin], air: Option<&Air>) -> Vec<Shown> {
        let states = self.states(time);
        let mut shown = self.show(&states, time, skins);
        if let Some(air) = air {
            air.carry(self, time, &states, &mut shown);
        }
        let plants = Vec::from_iter((0..self.plants.len()).map(|plant| self.bent(plant, time)));
        for bird in &mut shown {
            let off = match self.visitor(bird.actor, time) {
                Some(_) => self.carried(bird, states[bird.actor].as_ref(), &plants),
                None => {
                    let held = self.actors[bird.actor].holds_on.as_ref();
                    let holds = states[bird.actor].as_ref().map_or(1.0, holds);
                    held.map(|(plant, held)| held.off(&plants[*plant]) * holds)
                }
            };
            if let Some(off) = off {
                (bird.at, bird.base) = (bird.at + off, bird.base + off);
            }
        }
        shown
    }

    /// How the wind bends a plant at a moment.
    fn bent(&self, plant: usize, time: f32) -> Vec<Moved> {
        let time = if self.steps { step(time) } else { time };
        let passed = time * self.speed;
        let play = self.play.as_ref();
        let loads = play.map_or_else(Vec::new, |play| play.loads(plant, passed));
        self.swaying[plant].under(self.begin + passed, &loads, passed)
    }
}

impl Actor {
    /// The cutouts used by this bird, including its second pose if it has one for flight.
    pub fn cutouts(&self) -> impl Iterator<Item = usize> {
        std::iter::once(self.bird).chain(self.in_flight().map(|(bird, _)| bird))
    }

    /// The position in the list of birds of the one that is in the air while this bird is away, and why it is that one.
    pub fn in_flight(&self) -> Option<(usize, &[Reason])> {
        let flight = self.body.flight.as_ref()?;
        Some((flight.bird, &flight.reasons))
    }

    /// From where the photo shows the bird.
    pub fn view(&self) -> View {
        self.body.view
    }

    /// The point of the bird that touches the ground, the water or the wire, in units.
    pub fn base(&self) -> Point {
        self.body.base
    }

    /// Whether it looks to the other side than in its photo, if it stays in its place.
    pub fn is_mirrored(&self) -> Option<bool> {
        let goes_right = match &self.script.route {
            route::Route::Sit(sit) => sit.goes_right,
            route::Route::Float(float) => float.goes_right,
            _ => return None,
        };
        Some(goes_right == matches!(self.view(), View::Side { goes_right: false }))
    }

    /// How it looks at a moment of the loop.
    fn at(&self, time: f32, camera: &Camera, skin: &Skin) -> Option<Shown> {
        let state = self.script.state(time)?;
        Some(self.body.show(self.bird, &state, camera, skin))
    }
}

#[cfg(test)]
mod tests;
