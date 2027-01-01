//! Birds with a place that somebody has chosen. They are there first, and the others find their places around them.

use beaker_collage::geometry::{Point, Rect};

use super::perch::Place;
use super::{Planner, Player, Why};
use crate::dice::For;
use crate::idle::Move;
use crate::pace::{ahead, Side, Way};
use crate::scene::habit::{Role, View, ON_GROUND, STANDS};
use crate::scene::route::{Float, Route, Sit};
use crate::scene::stage::{Needs, Stage};

/// A chosen place on the canvas.
#[derive(Clone, Copy)]
pub(super) struct Fixed {
    at: Point,
    /// How large birds are there, compared with their full size.
    pub near: f32,
    /// On which perch it is, and how many pixels from its left end.
    perch: Option<(usize, f32)>,
}

/// The part of the stage that suits the birds, with all places that somebody has chosen.
pub(super) fn part(stage: &Stage, players: &[Player], needs: Needs, canvas: f32) -> Rect {
    /// How much is shown beside, above and below such a place, as a part of the picture, so that one sees the whole bird.
    const BESIDE: f32 = 0.05;
    const ABOVE: f32 = 0.1;
    const BELOW: f32 = 0.03;
    let part = stage.part(needs, canvas);
    let chosen = players.iter().filter_map(|player| player.place);
    let corners = chosen
        .filter_map(|place| place.point(stage))
        .flat_map(|at| {
            let corners = [Point::new(-BESIDE, -ABOVE), Point::new(BESIDE, BELOW)];
            corners.map(|by| at + by)
        });
    let inside = |at: Point| Point::new(at.x.clamp(0.0, 1.0), at.y.clamp(0.0, 1.0));
    let corners = Vec::from_iter(corners.map(inside));
    if corners.iter().all(|at| part.contains(*at)) {
        return part;
    }
    let ends = [
        Point::new(part.left, part.top),
        Point::new(part.right, part.bottom),
    ];
    stage.framed(Rect::around(ends.into_iter().chain(corners)), canvas)
}

impl Player<'_> {
    /// What somebody wants it to be on.
    pub fn on(&self) -> Option<&str> {
        self.place?.on.as_deref()
    }

    /// Whether somebody has chosen its place, and not only what it is on.
    pub fn is_placed(&self) -> bool {
        self.place.is_some_and(|place| place.at.is_some())
    }

    /// Whether it goes to the right, or looks to there. Somebody can have chosen that.
    pub fn faces_right(&self, by_chance: bool) -> bool {
        let side = self.place.and_then(|place| place.faces);
        side.map_or(by_chance, |side| side == Side::Right)
    }

    /// Whether it can look to the other side now and then.
    pub fn can_turn(&self) -> bool {
        let is_open = |place: &super::Where| place.faces.is_none() && place.at.is_none();
        self.view != View::Front && self.place.is_none_or(is_open)
    }

    /// Gives it the role that it has on what somebody has chosen for it, whatever it does in its photo. A bird that flies there
    /// can't have another one.
    pub fn go_on(&mut self) {
        let Some(on) = self.on().filter(|_| self.role != Role::Fly) else {
            return;
        };
        let has_legs = !self.skin.rig.legs.is_empty();
        let role = match on {
            "ground" => Role::Walk,
            "water" if self.role != Role::Swim && has_legs => Role::Wade,
            "water" => Role::Swim,
            _ => Role::Perch,
        };
        self.is_up = role == Role::Perch && matches!(self.role, Role::Walk | Role::Wade);
        self.role = role;
    }
}

impl Planner<'_> {
    /// The place of this bird, which is at this point of the canvas. `None` if nobody can see it.
    pub fn fixed(&self, player: &Player, at: Point) -> Option<Fixed> {
        if !Rect::of_size(self.canvas).contains(at) {
            return None;
        }
        if player.role != Role::Perch {
            let near = self.sizes.at(at.y);
            let perch = None;
            return Some(Fixed { at, near, perch });
        }
        let mut perches = self.places.iter().enumerate();
        let (number, perch) = perches.find(|(_, perch)| player.on() == Some(perch.called()))?;
        let along = perch.nearest(at);
        Some(Fixed {
            at,
            near: self.ruler(perch).near(along),
            perch: Some((number, along)),
        })
    }

    /// Lets a bird hop to these places beside its own, each at its moment. It is in its place again after it was away, or halfway
    /// between the last hop and the first one.
    fn moves(&self, bird: usize, hops: Vec<(f32, Point)>) -> Vec<Move> {
        let [Some((first, _)), Some((last, to))] =
            [hops.first(), hops.last()].map(Option::<&_>::copied)
        else {
            return Vec::new();
        };
        let away = self.times_away(bird).unwrap_or_default();
        let back = away
            .iter()
            .map(|[leaves, lands]| (leaves + lands) / 2.0 % self.long);
        let mut all = Vec::from_iter(back.map(|time| (time, Point::default(), false)));
        if all.is_empty() && to != Point::default() {
            let rest = match ahead(last, first, self.long) {
                0.0 => self.long,
                rest => rest,
            };
            all.push(((last + rest / 2.0) % self.long, Point::default(), true));
        }
        all.extend(hops.into_iter().map(|(time, to)| (time, to, true)));
        Move::row(all)
    }

    /// Puts a bird in its place.
    pub fn put(&mut self, player: &Player) {
        let Some(Fixed { at, near, perch }) = player.fixed else {
            return;
        };
        let mut dice = player.own.dice(For::Route);
        // Most look into the scene.
        let goes_right = player.faces_right((at.x < self.canvas.x / 2.0) == (dice.roll() < 0.75));
        let turns = Vec::new();
        let (own, route, why) = if let Some((perch, along)) = perch {
            if self.perches.is_empty() {
                self.perches = std::mem::take(&mut self.places);
            }
            let place = Place {
                perch,
                along,
                goes_right,
            };
            let perch = &self.perches[perch];
            let (own, route) = self.sits(player, perch, place, turns);
            let why = Self::why_sits(&self.perches, perch).of(&own);
            (own, route, why)
        } else if player.role == Role::Swim {
            let route = Route::Float(Float {
                at,
                goes_right,
                sway: [dice.roll(), dice.roll(), dice.roll()],
                near,
            });
            let why = Why::new(Way::Drift, "Drifts", "Drifts on the water");
            (player.clone(), route, why)
        } else {
            let route = Route::Sit(Sit {
                at,
                goes_right,
                turns,
                near,
            });
            let so = match player.role {
                Role::Wade => STANDS,
                _ => ON_GROUND,
            };
            (player.clone(), route, Why::new(Way::Stay, "Stands", so))
        };
        let mut actor = self.actor(&own, route, &why);
        if perch.is_some() {
            let unit = actor.body.size * near;
            let to = player.hops.iter();
            let to = to.map(|(time, to)| (*time, (*to - at) / unit));
            actor.idle.moves_to = self.moves(player.bird, to.collect());
        }
        self.tracks.push(self.track(&actor, &own));
        self.actors.push(actor);
    }
}
