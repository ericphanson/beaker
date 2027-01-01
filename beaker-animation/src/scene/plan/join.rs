//! Birds that come later: when somebody puts one in or wants more of them, all others keep their places.

use beaker_collage::geometry::Rect;
use beaker_collage::Perch;

use super::perch::{Place, MARGIN};
use super::{Planner, Player};
use crate::dice::For;
use crate::pace::{Side, TURNS};
use crate::reason::{Reason, Source};
use crate::scene::habit::Role;
use crate::scene::View;

/// The least room between a bird on a perch and its neighbors, in its own widths.
const BESIDE: f32 = 0.04;
/// How high a wire is above and below everything else, as a part of the canvas.
const APART: f32 = 0.03;

impl Planner<'_> {
    /// Gives a bird a free place, and something to do there. Returns whether there is one.
    pub fn join(&mut self, player: Player, rests: bool) -> bool {
        // What was decided for all is decided for this bird alone now.
        self.all = player.own;
        let mut dice = player.own.dice(For::Moments);
        self.moments = self.usual.of_one_more(player.wish, &mut dice);
        self.count = 1;
        let count = self.actors.len();
        // The wind stays as it is.
        _ = self.settle(&[player], rests);
        self.actors.len() > count
    }

    /// Gives a bird another place, where it does what somebody has chosen for it. If there is none, it goes on as before.
    pub fn again<'a>(&mut self, players: &mut [Player<'a>], player: Player<'a>, rests: bool) {
        let known = players.iter_mut().find(|one| one.bird == player.bird);
        let number = self.actors.iter().position(|one| one.bird == player.bird);
        let (Some(known), Some(number)) = (known, number) else {
            return;
        };
        let (mut actor, mut track) = (self.actors.remove(number), self.tracks.remove(number));
        if self.join(player.clone(), rests) {
            let new = self.actors.pop().zip(self.tracks.pop());
            (actor, track) = new.unwrap_or((actor, track));
            *known = player;
        } else {
            let why = Reason::new("No room elsewhere", Source::Stage, "Goes on as before");
            let why = why.because("there is no room for what you chose between the others");
            actor.reasons.insert(0, why);
        }
        self.actors.insert(number, actor);
        self.tracks.insert(number, track);
    }

    /// Gives a bird a place between those that sit already, or on another wire if there is none. Without one, it isn't there.
    pub fn sit_beside(&mut self, player: &Player, has_others: bool) {
        /// How much chance counts beside the distance from the others.
        const CHANCE: f32 = 6.0;
        let player = Player {
            size: self.smaller * player.size,
            ..player.clone()
        };
        let mut free = self.free(&player);
        if free.is_empty() {
            let wire = self.another_wire(&player, has_others);
            self.perches.extend(wire);
            free = self.free(&player);
        }
        let mut dice = player.own.dice(For::Perch);
        let mut best: Option<(f32, Place)> = None;
        for place in free {
            let perch = &self.perches[place.perch];
            let (own, route) = self.sits(&player, perch, place, Vec::new());
            let actor = self.actor(&own, route, &Self::why_sits(&self.perches, perch));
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
        let can_turn = player.view != View::Front && self.is_free(&player, other);
        let turns = self.times(&[&player], TURNS, 0, 0.0, |_| can_turn);
        let turns = turns.into_iter().next().unwrap_or_default();
        let perch = &self.perches[place.perch];
        let (own, route) = self.sits(&player, perch, place, turns);
        let why = Self::why_sits(&self.perches, perch).of(&own);
        self.add(&[&own], true, why, |_, _| vec![route.clone()]);
    }

    /// Places on all perches where this bird covers nobody.
    fn free(&self, player: &Player) -> Vec<Place> {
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
                    goes_right: is_left == (dice.roll() < INWARD),
                };
                free.extend(Some(place).filter(|place| self.is_free(player, *place)));
            }
        }
        free
    }

    fn is_free(&self, player: &Player, place: Place) -> bool {
        let perch = &self.perches[place.perch];
        let at = perch.at(place.along);
        let near = self.ruler(perch).near(place.along);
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
        is_inside
            && is_right_side
            && !self.own.iter().any(covers)
            && !sit.any(|(_, track)| track.iter().flatten().any(|spot| covers(&spot.area)))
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
        let lowest = lowest.min(self.sky?);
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
