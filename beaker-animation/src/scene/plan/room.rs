//! Room for the birds of a scene, which have sizes, but no places yet. If they don't fit beside each other, all of them get smaller, so
//! that they still belong together. In a place whose scale is known, that would make dots of them, and everybody sees how large a bird
//! is beside a bench. So only as many are there as have room.

use beaker_collage::reason::{Reason, Source};

use super::{shared_by, Planner, Player, LEFT_OUT};
use crate::scene::habit::Role;

/// The widths of all birds on the ground or on the water may add up to this part of the room that they have.
const MOST_COVERED: f32 = 0.85;
/// Those that stand or swim beside each other.
const SIDE_BY_SIDE: [&[Role]; 2] = [&[Role::Walk], &[Role::Swim, Role::Wade]];

impl Planner {
    /// How much smaller birds are at most to make room for each other, so that fewer of them are there if that isn't enough. `None`
    /// if they get as small as they have to.
    pub fn least(&self) -> Option<f32> {
        self.sizes.meter?;
        match self.choice.sizes {
            // As good as 1
            beaker_collage::Sizes::True => Some(0.999),
            _ => (!self.choice.squeeze).then_some(0.8),
        }
    }

    /// The birds for which there is no room, and why. `ranks` has the best birds first, which stay. Birds that somebody has chosen stay as
    /// well, and so does one that flies away and comes back.
    pub fn too_many(&self, players: &[Player], ranks: &[usize]) -> Vec<(usize, Reason)> {
        let is_first = |player: &Player| player.is_wanted || self.times_away(player.bird).is_some();
        let mut there = Vec::from_iter(players.iter().filter(|player| !player.is_placed()));
        let mut gone = Vec::new();
        loop {
            let next = self.without_seat(&there, ranks, is_first);
            let next = next.or_else(|| self.without_ground(&there, ranks, is_first));
            let Some((bird, place)) = next else {
                return gone;
            };
            there.retain(|player| player.bird != bird);
            gone.push((bird, no_room(&place)));
        }
    }

    /// Why one more bird has no room beside these others on the ground or on the water. `None` if it has.
    pub fn is_too_much(&self, player: &Player, others: &[Player]) -> Option<Reason> {
        let all = Vec::from_iter(others.iter().chain([player]));
        let ranks = Vec::from_iter(all.iter().map(|player| player.bird));
        let (bird, place) = self.without_ground(&all, &ranks, |_| false)?;
        (bird == player.bird).then(|| no_room(&place))
    }

    /// The same as [`without_seat`](Self::without_seat) for birds on the ground or on the water.
    fn without_ground(
        &self,
        players: &[&Player],
        ranks: &[usize],
        is_first: impl Fn(&Player) -> bool,
    ) -> Option<(usize, String)> {
        let least = self.least()?;
        SIDE_BY_SIDE.iter().find_map(|roles| {
            if self.side_by_side(players, roles) >= least {
                return None;
            }
            let these = players
                .iter()
                .filter(|one| is_beside(one, roles) && !is_first(one));
            let last = these.max_by_key(|one| ranks.iter().position(|bird| *bird == one.bird))?;
            let place = if roles[0] == Role::Walk {
                "ground"
            } else {
                "water"
            };
            Some((last.bird, place.into()))
        })
    }

    /// How much smaller these birds have to be so that there is some room between those with these roles, or 1.
    fn side_by_side(&self, players: &[&Player], roles: &[Role]) -> f32 {
        let wide = |player: &&&Player| player.bounds.size().x * player.size * self.near_of(player);
        let these = players.iter().filter(|player| is_beside(player, roles));
        let all = these.map(|player| wide(&player)).sum::<f32>();
        let room = MOST_COVERED * (self.room[1] - self.room[0]);
        (room / all.max(f32::MIN_POSITIVE)).min(1.0)
    }

    /// Makes all birds so much smaller that each of them has room, and returns how much. Those on the ground, on the water, in the air
    /// and on something in the picture get smaller together, because people compare them with each other. The reason is there if it
    /// is the same for all.
    pub fn make_smaller(&self, players: &mut [Player]) -> (f32, Option<Reason>) {
        let all = Vec::from_iter(players.iter().filter(|player| !player.is_placed()));
        let count = |roles: &[Role]| all.iter().filter(|one| is_beside(one, roles)).count();
        let sit = Vec::from_iter(all.iter().filter(|one| one.role == Role::Perch).copied());
        let on_perches = self.less(&sit, sit.len() < players.len());
        let [ground, water] =
            SIDE_BY_SIDE.map(|roles| (self.side_by_side(&all, roles), count(roles)));
        let all = [
            (ground.0, ground.1, "share the ground"),
            (water.0, water.1, "share the water"),
            (on_perches, sit.len(), "sit side by side"),
        ];
        let least = all.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
        let (less, count, known) = least.expect("there are three");
        for player in players.iter_mut() {
            player.shrink(less);
        }
        // Those that sit say it themselves.
        let is_known = less == 1.0 || on_perches == less && count == players.len();
        let why = (!is_known).then(|| shared_by(count, known, "The birds are small"));
        (less, why)
    }
}

impl Player<'_> {
    /// Makes a bird as much smaller as the others. Those on perches get smaller when they get their places.
    pub fn shrink(&mut self, less: f32) {
        if self.role != Role::Perch && !self.is_placed() && self.exact.is_none() {
            self.size *= less;
        }
    }
}

fn no_room(place: &str) -> Reason {
    let because = format!("there is no room for more birds of their true size on the {place}");
    let why = Reason::new(format!("No room on the {place}"), Source::Stage, LEFT_OUT);
    why.because(&because)
}

/// Whether it stands or swims beside others with these roles. Those behind the grass don't stand between the others.
fn is_beside(player: &Player, roles: &[Role]) -> bool {
    roles.contains(&player.role) && !player.hides_feet() && player.exact.is_none()
}
