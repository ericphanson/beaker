//! Birds with a place that somebody has chosen. They are there first, and the others find their places around them.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::Perch;

use super::perch::Place;
use super::{Planner, Player, Why};
use crate::dice::For;
use crate::idle::Move;
use crate::pace::{ahead, Side, Way};
use crate::scene::brief::is_surface;
use crate::scene::habit::{Role, View, ON_GROUND, STANDS};
use crate::scene::route::{Float, Route, Sit};
use crate::scene::stage::{Needs, Stage};

/// A chosen place on the canvas.
#[derive(Clone, Copy)]
pub(super) struct Fixed {
    at: Point,
    /// How large birds are there, compared with their full size.
    pub near: f32,
    /// On which perch it is, and how far from its left end.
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
        let before = || self.faced_right().unwrap_or(by_chance);
        side.map_or_else(before, |side| side == Side::Right)
    }

    /// Whether it can look to the other side now and then.
    pub fn can_turn(&self) -> bool {
        let is_open = |place: &super::Where| place.faces.is_none() && place.at.is_none();
        self.view != View::Front && self.place.is_none_or(is_open)
    }

    /// Gives it the role that suits what somebody has chosen, whatever it does in its photo. Without `on`, its place decides that: a
    /// bird swims or wades if it does so in its photo and there is water, and otherwise it stands there, on the ground or in front
    /// of anything else. Somebody who says what is there can know more about the picture than beaker, but there is nothing above
    /// the horizon. A bird that flies can't have another role.
    pub fn go_on(&mut self, stage: Option<&Stage>) {
        let (Some(place), false) = (self.place, self.role == Role::Fly) else {
            return;
        };
        let point = stage.and_then(|stage| Some((stage, place.point(stage)?)));
        let on = match (place.on.as_deref(), point) {
            (Some(on), Some((stage, at))) if is_surface(on) => (!stage.is_above(at)).then_some(on),
            (None, Some((stage, at))) => {
                let swims = matches!(self.role, Role::Swim | Role::Wade);
                let there = stage.surface(at);
                there.filter(|there| swims || *there == "ground")
            }
            (None, None) => return,
            (on, _) => on,
        };
        let has_legs = !self.skin.rig.legs.is_empty();
        let role = match on {
            None | Some("ground") => Role::Walk,
            Some("water") if place.on.is_none() => self.role,
            Some("water") if self.role != Role::Swim && has_legs => Role::Wade,
            Some("water") => Role::Swim,
            Some(_) => Role::Perch,
        };
        self.is_free = on.is_none();
        self.is_up = role == Role::Perch && matches!(self.role, Role::Walk | Role::Wade);
        self.role = role;
    }
}

impl Planner {
    /// The place of this bird, which is at this point of the canvas. `has_distance` is whether the water or the ground is there.
    pub fn fixed(&self, player: &Player, at: Point, has_distance: bool) -> Fixed {
        let mut perches = self.places.iter().enumerate();
        let is_it = |(_, perch): &(usize, &Perch)| player.on() == Some(perch.called());
        let perch = perches.find(|one| player.role == Role::Perch && is_it(one));
        let near = match perch {
            Some((_, perch)) => self.ruler(perch).near(perch.nearest(at)),
            None if has_distance => self.sizes.at(at.y),
            None => self.usual_near(player),
        };
        let perch = perch.map(|(number, perch)| (number, perch.nearest(at)));
        Fixed { at, near, perch }
    }

    /// How large a bird usually is in this scene, compared with its full size. In the sky or on a wall, nobody can say how far away it
    /// is, and the distance below the horizon would make it a speck.
    fn usual_near(&self, player: &Player) -> f32 {
        if self.sizes.meter.is_some() {
            return self.near_of(player);
        }
        let zone = self.ground.or(self.water);
        zone.map_or(1.0, |[far, near]| self.sizes.at((far + near) / 2.0))
    }

    /// Lets a bird that flies do so around the place that somebody has chosen for it.
    pub fn fly_around(&mut self, player: &Player) {
        let Some(Fixed { at, .. }) = player.fixed else {
            return;
        };
        let count = self.actors.len();
        self.hover(&[player]);
        self.fly(&[player]);
        for number in count..self.actors.len() {
            self.actors[number].script.route.go_to(at);
            self.tracks[number] = self.track(&self.actors[number], player);
        }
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
        let Some(Fixed { at, near, perch }) = player.fixed.filter(|_| player.role != Role::Fly)
        else {
            return;
        };
        let near = player.near_or(near);
        let mut dice = player.own.dice(For::Route);
        let goes_right = player.faces_right(player.looks_right());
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
            let (own, route) = self.sits(player, &self.perches[perch], place, turns);
            let why = self.why_sits(&self.perches, perch).of(&own);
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
                _ if player.is_free => "Stands there",
                _ => ON_GROUND,
            };
            (player.clone(), route, Why::new(Way::Stay, "Stands", so))
        };
        let mut actor = self.actor(&own, route, &why);
        if perch.is_some() {
            let unit = actor.body.size * near;
            let to = player.hops.iter();
            let to = to.map(|(time, to)| (*time, (*to - at) / unit));
            actor.script.idle.moves_to = self.moves(player.bird, to.collect());
        }
        self.tracks.push(self.track(&actor, &own));
        self.actors.push(actor);
    }
}
