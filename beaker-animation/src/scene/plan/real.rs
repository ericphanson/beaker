//! Birds in front of a place whose scale is known. They are as large as they would be there: a wren on a near twig is large, and a
//! crow on a roof is small. That does more for such a scene than anything else, because birds of any other size look pasted on.
//! Only if they would be hard to see, they are somewhat larger.

use beaker_collage::geometry::median;
use beaker_collage::reason::{Reason, Source};
use beaker_collage::traits::{together, Life};
use beaker_collage::{Perch, Sizes as Beside};

use super::{Planner, Player, Sizes};
use crate::pace::Way;
use crate::scene::habit::{Role, ON_GROUND};
use crate::scene::stage::{name_of, Stage, CLEAR};

/// The true size to the eye of a bird about which nothing is known, in centimeters: that of a thrush.
pub const UNKNOWN: f32 = 12.0;

/// Parts of the shorter side of the canvas, for birds that stand or swim, and for those that sit. If they look smaller than this,
/// they are made larger, but don't quite reach it, and at most [`LARGER`] times. Among leaves and twigs, a bird has to be larger
/// to be found.
const SEEN: [f32; 2] = [0.055, 0.065];
const LARGER: f32 = 2.5;
/// Birds that are at least this many times as far away as the nearest one never make the others larger. Otherwise, small birds on distant
/// lamps would make giants of those in front.
const FAR_AWAY: f32 = 2.0;
/// A single bird that is still smaller than this is made somewhat larger.
const SPECK: f32 = 0.018;
/// Birds in the air can be at any distance. They look as large as those on the ground or on a perch, but the one in the middle has
/// at least the first size, and at most the second one.
const IN_AIR: [f32; 2] = [0.045, 0.095];
/// What is known about a bird that doesn't sit on a wire.
pub const TOO_HEAVY: &str = "Too heavy for a wire";
/// How far down in their zone birds probably are.
const MIDDLE: f32 = 0.6;

/// How long one meter is where the water or the ground is at the height `y`. A camera at eye level sees everything that is as high
/// as itself at the height of the horizon.
pub fn meter(horizon: Option<f32>, eye: Option<f32>, y: f32) -> Option<f32> {
    let below = y - horizon?;
    let eye = eye.filter(|eye| *eye > 0.0)?;
    (below > 0.0).then_some(below / eye)
}

impl Sizes {
    /// The sizes in a place whose scale is known, and `None` if it isn't known for everything that is used: `zones` are the water
    /// and the ground, and `places` is what birds sit on.
    pub fn real(
        horizon: Option<f32>,
        eye: Option<f32>,
        zones: &[[f32; 2]],
        places: &[Perch],
    ) -> Option<Self> {
        let of_place = |perch: &Perch| perch.meter.map(|[left, right]| (left + right) / 2.0);
        let meters: Option<Vec<f32>> = places.iter().map(of_place).collect();
        let edge = zones.iter().map(|zone| zone[1]).reduce(f32::max);
        let on_surface = edge.and_then(|edge| meter(horizon, eye, edge));
        let meter = match (on_surface, &meters?[..]) {
            (Some(meter), _) => meter,
            // Nobody swims or walks there.
            (None, meters @ [_, ..]) => meters.iter().sum::<f32>() / meters.len() as f32,
            (None, []) => return None,
        };
        let curve = beaker_world::Sizes {
            horizon: horizon.filter(|_| on_surface.is_some()),
            edge: edge.unwrap_or_default(),
            ..beaker_world::Sizes::SAME
        };
        let meter = Some(meter);
        Some(Self { curve, meter })
    }
}

/// How many times as large as they would be there birds are. It is the same for all that stand, swim or sit, because people compare them.
#[derive(Debug, Clone, Copy)]
pub(super) struct Larger {
    /// In the air. `None` if nobody is there.
    fly: Option<f32>,
    /// Everywhere else.
    most: f32,
    /// How large the nearest bird that is not in the air is because of its distance, compared with its full size. 0 if nobody is there.
    nearest: f32,
}

impl Larger {
    pub fn why(&self) -> Reason {
        let so = "The birds are as large as they would be there";
        let why = Reason::new("Scale of the background", Source::Stage, so);
        match self.most > 1.15 {
            true => why.says(&format!(
                ", and then up to {:.1} times as large, so that you can see them.",
                self.most
            )),
            false => why.says("."),
        }
    }
}

impl Planner {
    /// How large this bird will probably be, compared with its full size. Only in a place whose scale is known, because it makes a
    /// great difference there.
    pub fn near_of(&self, player: &Player) -> f32 {
        if player.exact.is_some() {
            return 1.0;
        }
        if let Some(fixed) = player.fixed {
            return fixed.near;
        }
        let Some(meter) = self.sizes.meter else {
            return 1.0;
        };
        let zone = match player.role {
            Role::Swim | Role::Wade => self.water,
            Role::Walk => self.ground,
            Role::Perch => {
                let meters = self.in_picture().iter().filter_map(|perch| perch.meter);
                let meters = Vec::from_iter(meters.map(|[left, right]| (left + right) / 2.0));
                return match &meters[..] {
                    [] => 1.0,
                    meters => meters.iter().sum::<f32>() / meters.len() as f32 / meter,
                };
            }
            Role::Fly => None,
        };
        zone.map_or(1.0, |[far, near]| {
            let far = self.visible_from(player, [far, near]);
            self.sizes.at(far + MIDDLE * (near - far))
        })
    }

    /// How much larger than in reality these birds have to be so that one can see them, if the scale of the place is known. Those in
    /// front decide that, and those far away can only make it less. Others are there already that are `most` times as large. `side` is
    /// the shorter side of the canvas.
    pub fn larger(&self, players: &[Player], most: f32, side: f32) -> Option<Larger> {
        self.sizes.meter?;
        if self.choice.sizes == Beside::True {
            return Some(Larger {
                fly: Some(1.0),
                most: 1.0,
                nearest: 0.0,
            });
        }
        // A size that somebody has chosen says nothing about the distance.
        let below = players
            .iter()
            .filter(|player| player.role != Role::Fly && player.exact.is_none());
        let seen = below.map(|player| {
            let sits = player.role == Role::Perch;
            let seen = self.looks(player) / (SEEN[usize::from(sits)] * side);
            (self.near_of(player), sits, seen)
        });
        let seen = Vec::from_iter(seen);
        let nearest = seen.iter().map(|(near, ..)| *near).fold(0.0, f32::max);
        // If only those count that are less than `times` as far away as the nearest one.
        let larger = |times: f32| {
            let of = |is_one: fn(bool) -> bool| {
                let some = seen.iter().filter(|(near, ..)| near * times > nearest);
                let some = some.filter(|(_, sits, _)| is_one(*sits));
                let seen = median(some.map(|(.., seen)| *seen))?;
                Some(libm::powf(1.0 / seen, 0.8).clamp(1.0, LARGER))
            };
            let all = of(|_| true)?;
            // Many small birds on a bench would make a giant of the goose beside it. So those that sit don't count more than the
            // others, whatever their numbers are.
            Some(match (of(|sits| !sits), of(|sits| sits)) {
                (Some(below), Some(up)) => all.min((below * up).sqrt()),
                _ => all,
            })
        };
        let larger = [larger(FAR_AWAY), larger(f32::MAX)];
        let larger = larger.into_iter().flatten().reduce(f32::min);
        let most = larger.map_or(most, |larger| larger.max(most));
        let in_air = Vec::from_iter(players.iter().filter(|player| player.role == Role::Fly));
        let count = in_air.len().max(1) as f32;
        let fly = median(in_air.iter().map(|player| self.looks(player))).map(|middle| {
            let [least, largest] = IN_AIR.map(|part| part * side / libm::powf(count, 0.25));
            (most * middle).clamp(least, largest) / middle
        });
        Some(Larger { fly, most, nearest })
    }

    /// The full size of a bird in such a place, in lengths for one of its units.
    pub fn real_size(&self, player: &Player, larger: &Larger, side: f32) -> f32 {
        let times = match player.role {
            // It can be the first one there.
            Role::Fly => larger.fly.or_else(|| {
                let own = self.larger(std::slice::from_ref(player), larger.most, side)?;
                own.fly
            }),
            // It comes later and is in front of those that have decided how large the others are. So it gets its true size.
            _ if self.near_of(player) >= FAR_AWAY * larger.nearest => None,
            _ => Some(larger.most),
        };
        let looks = times.unwrap_or(1.0) * self.looks(player);
        let is_true = self.choice.sizes == Beside::True;
        let speck = if is_true { 0.0 } else { SPECK * side };
        let looks = if looks < speck {
            (looks * speck).sqrt()
        } else {
            looks
        };
        looks / self.near_of(player)
    }

    /// The full size of a bird that is as large as it would be there, and what that is called. Nobody knows that if the scale of the
    /// picture isn't known, so it is the size `usual` then.
    pub fn usual_size(&self, player: &Player, usual: f32) -> (f32, &'static str) {
        match self.sizes.meter {
            Some(meter) => (self.true_size(player) * meter, "it would be there"),
            None => (usual, "usual"),
        }
    }

    /// How large a bird would look where it probably is.
    fn looks(&self, player: &Player) -> f32 {
        let meter = self.sizes.meter.unwrap_or(1.0);
        self.true_size(player) * meter * self.near_of(player)
    }

    /// Its size to the eye in meters, which is that of all others if somebody wants that.
    fn true_size(&self, player: &Player) -> f32 {
        let alike = self.alike.map(|size| size * player.together());
        alike.unwrap_or(player.true_size())
    }

    /// The far edge of a zone for this bird. If the scale of the place is known, the first bird stands no farther away than where it
    /// still has the size [`CLEAR`], and a small one, which never has it, is close to the near edge. Each bird that comes after it has
    /// more room behind, because they would stand in a row otherwise.
    pub fn visible_from(&self, player: &Player, [far, near]: [f32; 2]) -> f32 {
        /// The part of the zone that every bird has at least, and how much more it has for each one that is there already, in its own
        /// heights.
        const LEAST: f32 = 0.3;
        const BEHIND: f32 = 0.8;
        let (Some(meter), Some(horizon)) = (self.sizes.meter, self.sizes.curve.horizon) else {
            return far;
        };
        let size = self.true_size(player) * meter;
        let needs = CLEAR * self.canvas.x.min(self.canvas.y) / size;
        let y = horizon + (self.sizes.curve.edge - horizon) * needs;
        let is_beside = |role: Role| match role {
            Role::Fly | Role::Perch => false,
            role => (role == Role::Walk) == (player.role == Role::Walk),
        };
        let others = self.actors.iter().filter(|actor| is_beside(actor.role));
        let behind = BEHIND * others.count() as f32 * player.bounds.size().y * size;
        far.max(y.min(near - LEAST * (near - far)) - behind)
    }
}

impl Player<'_> {
    /// Its size to the eye, in meters.
    pub fn true_size(&self) -> f32 {
        let size = self.habit.size(self.role == Role::Fly);
        size.unwrap_or(UNKNOWN * self.together()) / 100.0
    }

    /// How much larger it is because others are in the same cutout.
    pub fn together(&self) -> f32 {
        together(self.habit.others)
    }

    /// Whether one of these holds it. A crow doesn't sit on a thin twig.
    pub fn is_held(&self, perches: &[Perch]) -> bool {
        perches.iter().any(|perch| self.fits(perch))
    }

    /// Whether this perch holds it.
    pub fn fits(&self, perch: &Perch) -> bool {
        if let Some(on) = self.on() {
            return on == perch.called();
        }
        /// Nothing is known about it, and most birds are small.
        const USUAL: f32 = 60.0;
        let mass = self.habit.traits().map_or(USUAL, |traits| traits.mass);
        let mass = mass * (1.0 + self.habit.others as f32);
        perch.holds.is_none_or(|most| mass <= most)
    }

    /// A bird that sits in its photo stands on the ground if everything in the picture is too thin for it, or so far away that
    /// nobody would see it there.
    pub fn go_down(&mut self, stage: &Stage, plants: &[Perch], canvas: f32) {
        let can_stand = stage.ground.is_some() && !self.skin.rig.legs.is_empty();
        let is_open = self.role == Role::Perch && self.on().is_none();
        if !is_open || !can_stand || self.is_held(plants) {
            return;
        }
        if stage.perches.is_empty() {
            if plants.is_empty() && !self.suits_wire() {
                let because = "a wire is too thin for it";
                let why = Reason::new(TOO_HEAVY, Source::Species, ON_GROUND).because(because);
                self.stand(why);
            }
            return;
        }
        let name = name_of(&stage.perches);
        let size = 100.0 * self.true_size();
        let mut held = stage
            .perches
            .iter()
            .filter(|perch| self.fits(perch))
            .peekable();
        let (known, because) = if held.peek().is_none() {
            let because = format!("the {name} in the picture is too thin for it");
            (format!("Too heavy for the {name}"), because)
        } else if !held.any(|perch| stage.shows(size, perch, canvas)) {
            let because = format!("the {name} is so far away that you could hardly see it there");
            (format!("Distance of the {name}"), because)
        } else {
            return;
        };
        self.stand(Reason::new(known, Source::Stage, ON_GROUND).because(&because));
    }

    /// Stands on the ground instead of sitting, and stays there.
    fn stand(&mut self, why: Reason) {
        self.role = Role::Walk;
        self.ways = vec![Way::Stay];
        self.wish.way = None;
        self.reasons.push(why);
    }

    /// Whether anybody has seen such a bird on a wire. Hawks, crows and parrots sit there, but no herons, ducks or eagles.
    pub fn suits_wire(&self) -> bool {
        /// The mass of the heaviest bird, and of the heaviest one that lives on or beside the water, in grams.
        const MOST: f32 = 1500.0;
        const MOST_AT_WATER: f32 = 300.0;
        self.habit.traits().is_none_or(|traits| {
            let is_at_water = matches!(traits.life, Life::Wader | Life::Swimmer);
            traits.mass <= if is_at_water { MOST_AT_WATER } else { MOST }
        })
    }
}
