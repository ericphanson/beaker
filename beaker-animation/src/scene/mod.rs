//! Birds that move through a scene: some circle in the sky or fly by, others swim in a pod, walk around or sit on a wire.
//!
//! [`Scene::new`] gives each bird a [`Role`] that suits what it does in its photo, chooses a [`Stage`], and plans a route for
//! each bird. [`Scene::at`] says where all birds are at a moment, and [`paint::Stickers`] draws them. `docs/scenes.md`
//! explains the choices.

mod habit;
mod idle;
pub mod paint;
mod plan;
mod route;
mod stage;
mod trip;

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::setting::Wire;
use beaker_collage::Bird;

pub use habit::{Flight, Gait, Habit, Role, View};
pub use stage::{Needs, Stage};

use crate::act::{Act, Moves};
use crate::skin::{Pose, Skin};
use idle::Idle;
use route::{Body, Flap, Route, Spot};
use trip::Away;

/// A bird of a scene with everything that its frames need.
#[derive(Debug, Clone)]
pub struct Actor {
    /// Its position in the list of birds.
    pub bird: usize,
    pub role: Role,
    body: Body,
    /// The point that is on the ground, the water line or the wire, in units.
    base: Point,
    route: Route,
    flap: Option<Flap>,
    does: Does,
    /// When it isn't there, because another photo shows it in the air.
    away: Option<Away>,
    /// The depth of a bird in the air that comes from the ground or the water.
    depth: Option<f32>,
}

/// Small movements that go on while the bird follows its route.
#[derive(Debug, Clone)]
enum Does {
    Act(Act),
    Idle(Idle),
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

#[derive(Debug, Clone)]
pub struct Scene {
    pub size: [u32; 2],
    /// How long the loop is.
    pub seconds: f32,
    pub stage: Stage,
    /// The part of the stage's picture that is behind the birds, in fractions of the picture.
    pub part: Rect,
    /// Wires on which birds sit. They are behind all birds.
    pub wires: Vec<Wire>,
    pub actors: Vec<Actor>,
    /// Birds that the stage has no place for, or of which a part is missing.
    pub left_out: Vec<usize>,
}

/// What happens in a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Plot {
    /// Birds circle, fly by, swim along and walk around.
    #[default]
    Roam,
    /// Birds sit, stand and swim in their places, and look around now and then. If one of them is also in the air in another
    /// photo, it flies away after a while, the others look up, and it comes back.
    Rest,
}

/// What can be chosen about a scene.
#[derive(Debug, Clone, Copy)]
pub struct Choice {
    /// `None` is the stage that suits the birds best.
    pub stage: Option<beaker_collage::Scenery>,
    pub size: [u32; 2],
    pub seconds: f32,
    pub seed: u64,
    pub moves: Moves,
    pub plot: Plot,
}

impl Scene {
    /// Plans a scene. `skins` are the meshes of the birds, in the same order. The same seed gives the same scene.
    pub fn new(birds: &[Bird], skins: &[Skin], choice: &Choice) -> Self {
        plan::plan(birds, skins, choice)
    }

    /// All birds that can be seen at a moment, from back to front.
    pub fn at(&self, time: f32, skins: &[Skin]) -> Vec<Shown> {
        let shown = self.actors.iter().enumerate();
        let shown = shown.filter_map(|(k, actor)| {
            let skin = &skins[actor.bird];
            let shown = actor.at(time, self.seconds, skin)?;
            Some(Shown { actor: k, ..shown })
        });
        let mut shown = Vec::from_iter(shown);
        shown.sort_by(|a, b| a.depth.total_cmp(&b.depth));
        shown
    }
}

impl Actor {
    fn at(&self, time: f32, seconds: f32, skin: &Skin) -> Option<Shown> {
        let time = time.rem_euclid(seconds);
        if self.away.is_some_and(|away| away.is_at(time)) {
            return None;
        }
        let mut spot = self.route.spot(time, seconds, skin, &self.body)?;
        let mut pose = match &self.does {
            Does::Act(act) => act.pose(time),
            Does::Idle(idle) => idle.pose(time),
        };
        // The scene moves the whole bird, and beats its wings.
        (pose.hop, pose.beat, pose.wings) = (0.0, 0.0, [0.0; 2]);
        let is_busy = spot.pose.nod != 0.0;
        if is_busy {
            pose = pose.times(0.3);
        }
        pose.nod += spot.pose.nod;
        pose.lean += spot.pose.lean;
        (pose.swing, pose.lift) = (spot.pose.swing, spot.pose.lift);
        let mut above = 0.0;
        if let Some(flap) = &self.flap {
            above = flap.beat(time, &mut pose);
        }
        if let Some(away) = &self.away {
            let leap = away.leap(time, &mut pose);
            spot.at.y -= leap * self.body.size * spot.near;
            spot.air += leap;
        }
        Some(self.shown(&spot, pose, above))
    }

    fn shown(&self, spot: &Spot, pose: Pose, above: f32) -> Shown {
        let size = self.body.size * spot.near;
        let (right, down) = match spot.flat {
            Some((height, toward)) => {
                let turned = Point::toward(toward - self.body.axis);
                let squashed = |p: Point| Point::new(p.x, p.y * height) * size;
                (squashed(turned), squashed(Point::new(-turned.y, turned.x)))
            }
            None => {
                let goes_right = !matches!(self.body.view, View::Side { goes_right: false });
                let width = if goes_right { spot.width } else { -spot.width };
                let across = Point::toward(spot.turn) * size;
                (across * width, Point::new(-across.y, across.x))
            }
        };
        let base = right * self.base.x + down * self.base.y;
        let at = spot.at - Point::new(0.0, above * size) - base;
        let is_on_ground = match &self.route {
            Route::Trip(trip) => trip.ground.is_some(),
            _ => self.role == Role::Walk,
        };
        let is_in_water = matches!(self.role, Role::Swim | Role::Wade);
        let depth = match self.role {
            Role::Fly if self.depth.is_some() => self.depth.unwrap_or_default(),
            Role::Fly => 0.1 * spot.near,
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
            pose,
            size,
            depth,
            water: is_in_water.then_some(spot.at.y + spot.air * size),
            ground: is_on_ground.then_some((spot.at + Point::new(0.0, spot.air * size), spot.air)),
            speed: spot.speed,
        }
    }
}

#[cfg(test)]
mod tests;
