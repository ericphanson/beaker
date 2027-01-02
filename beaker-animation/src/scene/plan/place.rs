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

/// A point that is so close to a perch means the perch, as a part of the height of the picture.
const NEAR: f32 = 0.025;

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

    /// Whether it sits on a perch if somebody has put it beside one: because it does so in its photo, or because it would stand in
    /// front of nothing otherwise.
    fn would_sit(&self) -> bool {
        let own = self.own_role;
        let can = own == Role::Perch || self.is_free && own != Role::Fly;
        can && self.is_placed() && self.on().is_none()
    }

    /// Whether somebody has put it beside something in the background that it sits on then.
    pub fn is_put_onto(&self, stage: &Stage) -> bool {
        let at = self.place.and_then(|place| place.point(stage));
        let in_heights = |at: Point| Point::new(at.x * stage.ratio, at.y);
        let is_at = |at: Point| {
            let mut perches = stage.perches.iter().map(|perch| perch.mapped(in_heights));
            perches.any(|perch| (perch.at(perch.nearest(at)) - at).length() < NEAR)
        };
        self.would_sit() && at.is_some_and(|at| is_at(in_heights(at)))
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
        let sits = player.role == Role::Perch;
        let perch = match player.on() {
            Some(on) => {
                let mut perches = self.to_sit_on().iter().enumerate();
                perches.find(|(_, perch)| sits && perch.called() == on)
            }
            None => self.perch_at(at).filter(|_| sits),
        };
        let near = match perch {
            Some((_, perch)) => self.ruler(perch).near(perch.nearest(at)),
            None if has_distance => self.sizes.at(at.y),
            None => self.usual_near(player),
        };
        let perch = perch.map(|(number, perch)| (number, perch.nearest(at)));
        Fixed { at, near, perch }
    }

    /// What birds can sit on, including wires as soon as there are some.
    fn to_sit_on(&self) -> &[Perch] {
        match self.perches.is_empty() {
            true => &self.places,
            false => &self.perches,
        }
    }

    /// The nearest perch, if it is so near to this point of the canvas that somebody who chooses this point means the perch.
    fn perch_at(&self, at: Point) -> Option<(usize, &Perch)> {
        let perches = self.to_sit_on().iter().enumerate();
        let far = |perch: &Perch| (perch.at(perch.nearest(at)) - at).length();
        let all = perches.map(|(number, perch)| (far(perch), number, perch));
        let (far, number, perch) = all.min_by(|a, b| a.0.total_cmp(&b.0))?;
        (far < NEAR * self.canvas.y).then_some((number, perch))
    }

    /// Lets a bird sit on the perch at this point if it does so in its photo, or if it would stand in front of nothing otherwise.
    pub fn go_onto(&self, player: &mut Player, at: Point) {
        if player.would_sit() && self.perch_at(at).is_some() {
            player.is_up = player.own_role != Role::Perch;
            (player.role, player.is_free) = (Role::Perch, false);
            (player.ways, player.why_stays) = (vec![Way::Sit], None);
        }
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

    /// Lets a bird that flies do so around the place that somebody has chosen for it, and as before if it was there already.
    pub fn fly_around(&mut self, player: &Player) {
        let Some(Fixed { at, .. }) = player.fixed else {
            return;
        };
        let count = self.actors.len();
        self.hover(&[player]);
        self.fly(&[player]);
        for number in count..self.actors.len() {
            // So it goes on from where somebody has let go of it.
            let way = self.actors[number].way;
            let before = player.was.and_then(|was| player.flight_as(was.actor, way));
            let route = &mut self.actors[number].script.route;
            *route = before.unwrap_or_else(|| route.clone());
            route.go_to(at);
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
