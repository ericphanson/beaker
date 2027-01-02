//! Birds that come later, one by one, while all others keep their places.

use beaker_collage::geometry::Rect;
use beaker_collage::Perch;

use super::perch::{Place, MARGIN};
use super::{drop_misfits, fault, has_heads, Planner, Player, LEFT_OUT};
use crate::dice::For;
use crate::pace::{Side, TURNS};
use crate::reason::{Reason, Source};
use crate::scene::habit::Role;
use crate::scene::route::Route;

/// The least room between a bird on a perch and its neighbors, in its own widths.
const BESIDE: f32 = 0.04;
/// How high a wire is above and below everything else, as a part of the canvas.
const APART: f32 = 0.03;

impl Planner {
    /// Lets one more bird come, or a changed one come again, and returns it. Nothing changes for those that are there. `others` are
    /// those with their sizes, and the reason says why there is no place for this bird.
    pub fn come<'a>(
        &mut self,
        mut player: Player<'a>,
        others: &[Player<'a>],
    ) -> Result<Player<'a>, Reason> {
        let first = self.plants.first().map(|plant| plant.twigs.start);
        let twigs = first.map_or(Vec::new(), |first| self.in_picture()[first..].to_vec());
        player.go_down(&self.stage, &twigs, self.canvas.x / self.canvas.y);
        self.fix(&mut player);
        // What was in its photo can be another one now.
        let is_at_home = player.place_before().is_some() || player.was_up();
        let mut all = others.to_vec();
        all.push(Player {
            was: player.was.filter(|_| is_at_home),
            ..player.clone()
        });
        let misfits = drop_misfits(&mut all, self.has());
        if let Some((_, why)) = (misfits.into_iter()).find(|(bird, _)| *bird == player.bird) {
            return Err(why);
        }
        self.go_up(std::slice::from_mut(&mut player));
        let fault = fault(player.photo, player.role, has_heads(others));
        player.flaw = fault.map(|fault| fault.but_shown(player.is_wanted));
        self.size_of_one_more(&mut player);
        if let Some(size) = player.size_before() {
            let is_beside = player.role == Role::Perch && !player.is_placed();
            player.size = if is_beside { size / self.smaller } else { size };
        }
        if let Some(why) = (self.is_too_much(&player, others)).filter(|_| !player.is_sure()) {
            return Err(why);
        }

        // What is decided for all at first is decided for this bird alone now.
        let all = std::mem::replace(&mut self.all, player.own);
        let mut dice = player.own.dice(For::Moments);
        self.moments = self.usual.of_one_more(player.wish, &mut dice);
        self.count = 1;
        let count = self.actors.len();
        self.settle(std::slice::from_ref(&player));
        self.all = all;
        if self.actors.len() > count {
            return Ok(player);
        }
        let why = Reason::new("No free place", Source::Stage, LEFT_OUT);
        Err(why.because("there is no free place for it beside the others"))
    }

    /// Gives a bird a place between those that sit already, or on another wire if there is none. Without one, it isn't there.
    pub fn sit_beside(&mut self, player: &Player, has_others: bool) {
        /// How much chance counts beside the distance from the others.
        const CHANCE: f32 = 6.0;
        let player = Player {
            size: self.smaller * player.size,
            ..player.clone()
        };
        let before = player.place_before().and_then(|actor| {
            let perch = actor.perch.filter(|perch| *perch < self.perches.len())?;
            let place = Place {
                perch,
                along: self.perches[perch].nearest(actor.script.route.start()),
                goes_right: player.faces_right(player.looks_right()),
            };
            Some(vec![place])
        });
        let mut free = before.unwrap_or_else(|| self.free(&player, false));
        if free.is_empty() {
            let wire = self.another_wire(&player, has_others);
            self.perches.extend(wire);
            free = self.free(&player, false);
        }
        if free.is_empty() && player.is_sure() {
            free = self.free(&player, true);
        }
        let mut dice = player.own.dice(For::Perch);
        let mut best: Option<(f32, Place)> = None;
        for place in free {
            let perch = &self.perches[place.perch];
            let (own, route) = self.sits(&player, perch, place, Vec::new());
            let actor = self.actor(&own, route, &self.why_sits(&self.perches, place.perch));
            let cost = self.cost(&self.track(&actor, &own), true) + dice.between(0.0, CHANCE);
            if best.as_ref().is_none_or(|(least, _)| cost < *least) {
                best = Some((cost, place));
            }
        }
        let Some((_, place)) = best else {
            return;
        };
        let other = Place {
            goes_right: !place.goes_right,
            ..place
        };
        let can_turn = player.can_turn() && self.is_free(&player, other, false);
        let turns = self.times(&[&player], TURNS, 0, 0.0, |_| can_turn);
        let turns = turns.into_iter().next().unwrap_or_default();
        let perch = &self.perches[place.perch];
        let (own, mut route) = self.sits(&player, perch, place, turns);
        if let (Route::Sit(sit), Some(at)) = (&mut route, player.point_before()) {
            sit.at = at;
        }
        let why = self.why_sits(&self.perches, place.perch).of(&own);
        self.add(&[&own], true, why, |_, _| vec![route.clone()]);
    }

    /// Places on all perches where this bird covers nobody, or is as far inside as it has to be if it `covers` somebody.
    fn free(&self, player: &Player, covers: bool) -> Vec<Place> {
        /// So many places are tried on each perch.
        const PLACES: usize = 64;
        /// Most birds look into the picture.
        const INWARD: f32 = 0.75;
        let mut dice = player.own.dice(For::Faces);
        let mut free = Vec::new();
        for perch in 0..self.perches.len() {
            if !player.fits(&self.perches[perch]) {
                continue;
            }
            let long = self.perches[perch].length();
            for k in 0..if long > 0.0 { PLACES } else { 1 } {
                let along = (k as f32 + 0.5) / PLACES as f32 * long;
                let is_left = self.perches[perch].at(along).x < self.canvas.x / 2.0;
                let place = Place {
                    perch,
                    along,
                    goes_right: player.faces_right(is_left == (dice.roll() < INWARD)),
                };
                free.extend(Some(place).filter(|place| self.is_free(player, *place, covers)));
            }
        }
        free
    }

    fn is_free(&self, player: &Player, place: Place, can_cover: bool) -> bool {
        let perch = &self.perches[place.perch];
        let at = perch.at(place.along);
        let near = player.near_or(self.ruler(perch).near(place.along));
        let reach = player.reach(place.goes_right).map(|reach| reach * near);
        let beside = BESIDE * (reach[0] + reach[1]);
        let [left, right] = [at.x - reach[0], at.x + reach[1]];
        let top = at.y - (player.base().y - player.bounds.top) * player.size * near;
        let margin = MARGIN * self.canvas.x;
        let is_inside =
            margin <= left && right <= self.canvas.x - margin && 0.03 * top.abs() <= top;
        let is_left = at.x < self.canvas.x / 2.0;
        let is_right_side = (player.wish.side).is_none_or(|side| (side == Side::Left) == is_left);
        let covers = |other: &Rect| {
            other.left - beside < right
                && left < other.right + beside
                && other.top < at.y
                && top < other.bottom
        };
        let sit = self.actors.iter().zip(&self.tracks);
        let mut sit = sit.filter(|(actor, _)| actor.perch.is_some());
        let mut is_covered = || {
            self.own.iter().any(covers)
                || sit.any(|(_, track)| track.iter().flatten().any(|spot| covers(&spot.area)))
        };
        is_inside && is_right_side && (can_cover || !is_covered())
    }

    /// One more wire, in the middle of the largest gap above, between or below the others that is high enough for this bird.
    fn another_wire(&self, player: &Player, has_others: bool) -> Option<Perch> {
        /// So many wires are in front of a sky, and above others.
        const MOST: [usize; 2] = [4, 3];
        let is_full = self.perches.len() >= MOST[usize::from(has_others)];
        if is_full || !self.perches.iter().all(|perch| perch.is_drawn) {
            return None;
        }
        let down = self.canvas.y;
        let lowest = if has_others { self.clear } else { down };
        let lowest = lowest.min(self.wires);
        // What the wires and the birds on them cover.
        let mut covered = Vec::from_iter(self.perches.iter().map(|perch| {
            let heights = perch.line.iter().map(|at| at.y);
            [
                heights.clone().fold(f32::MAX, f32::min),
                heights.fold(0.0, f32::max),
            ]
        }));
        for (actor, track) in self.actors.iter().zip(&self.tracks) {
            let Some(perch) = actor.perch else {
                continue;
            };
            for spot in track.iter().flatten() {
                covered[perch][0] = covered[perch][0].min(spot.area.top);
                covered[perch][1] = covered[perch][1].max(spot.area.bottom);
            }
        }
        covered.sort_by(|a, b| a[0].total_cmp(&b[0]));
        covered.push([lowest; 2]);
        let mut top = 0.0;
        let gaps = covered.into_iter().map(|[from, to]| {
            let gap = [top, from];
            top = to.max(top);
            gap
        });
        let [from, to] = gaps.max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))?;
        let high = (player.base().y - player.bounds.top) * player.size;
        let low = (player.bounds.bottom - player.base().y) * player.size;
        let free = to - from - high - low - 2.0 * APART * down;
        // Wires sag a little.
        (free > 0.0).then(|| {
            let y = from + APART * down + high + 0.4 * free;
            self.wire(y, &mut player.own.dice(For::Wires))
        })
    }

    /// Whether somebody is there who doesn't sit on a perch.
    pub fn has_others(&self) -> bool {
        self.actors.iter().any(|actor| actor.role != Role::Perch)
    }
}
