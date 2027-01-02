//! Birds that are close together notice each other. Now and then, when one looks somewhere, another one looks there, too, a little
//! later, or one hops closer to its neighbor or a little away from it. Nothing more happens because of that: somebody does
//! something less for each time.

use beaker_collage::geometry::Point;

use super::{Doing, Member, Spell, TURN};
use crate::dice::{race, For, Own};
use crate::pace::{ahead, share};
use crate::skin::smooth;
use crate::state::Gesture;

/// In a shorter loop, there is no time for this, in seconds.
pub(super) const SHORTEST: f32 = 10.0;
/// A look is clear enough for others if the bill goes up or down by so many degrees.
const CLEAR: f32 = 4.0;
/// How far the bill goes up or down if somebody follows a look: far enough that one sees it at both of them.
const SHOWS: [f32; 2] = [8.0, 11.0];
/// How much later the other one looks there: at least, usually so much more, and at most, in seconds.
const LATER: [f32; 3] = [0.5, 0.8, 3.2];
/// How long it keeps looking there.
const STAYS: [f32; 2] = [2.5, 8.0];
/// How likely it is that nobody does, where 1 is how likely a bird is that touches the first one.
const NOBODY: f32 = 0.4;
/// How likely it is that a bird hops closer or away, if one can.
const HOPS: f32 = 0.6;
/// How far it hops, as a part of its width.
const FAR: [f32; 2] = [0.15, 0.4];
/// How long it stays there, in seconds.
const AWAY: [f32; 2] = [5.0, 14.0];
/// It hops away if there is less room than this part of its width, and never leaves less than the other.
const TIGHT: [f32; 2] = [0.1, 0.05];

/// Where a bird is at some moment, in pixels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Stand {
    pub at: Point,
    /// Half of its width and height.
    pub half: Point,
    /// The length of a unit of its rig.
    pub unit: f32,
    pub goes_right: bool,
}

impl Stand {
    /// Whether they are at about the same height.
    fn is_beside(&self, other: &Self) -> bool {
        (self.at.y - other.at.y).abs() < 0.5 * (self.half.y + other.half.y)
    }

    /// How much room there is between them.
    fn gap(&self, other: &Self) -> f32 {
        (self.at.x - other.at.x).abs() - self.half.x - other.half.x
    }

    /// 1 for birds that touch, and 0 if one more would fit between them.
    fn nearness(&self, other: &Self) -> f32 {
        match self.is_beside(other) {
            true => 1.0 - smooth(self.gap(other) / (self.half.x + other.half.x)),
            false => 0.0,
        }
    }
}

/// What a bird does because of its neighbor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Notices {
    Look,
    HopCloser,
    HopAway,
}

/// Lets one bird hop closer to its neighbor or away from it, and back.
pub(super) fn sidle(members: &mut [Member], picture: Own) {
    let mut all = Vec::new();
    let hops = |one: &Member| one.can.sidle && one.wish.often > 0.0;
    for (k, one) in members.iter().enumerate().filter(|(_, one)| hops(one)) {
        let Some(stand) = one.stand(0.0) else {
            continue;
        };
        let wide = 2.0 * stand.half.x;
        // How far away the nearest neighbor to the left and to the right is, and the nearest bird at any height, at any time.
        let (mut near, mut room) = ([f32::MAX; 2], one.room.map(|room| room / wide));
        let others = members.iter().filter(|other| !std::ptr::eq(*other, one));
        for other in others.flat_map(|other| other.stands.iter().flatten()) {
            let side = usize::from(other.at.x > stand.at.x);
            let gap = stand.gap(other) / wide;
            if stand.is_beside(other) {
                near[side] = near[side].min(gap);
            }
            if (stand.at.y - other.at.y).abs() < stand.half.y + other.half.y {
                room[side] = room[side].min(gap);
            }
        }
        let side = usize::from(near[1] < near[0]);
        let gap = near[side];
        let (toward, free, notices) = match gap < TIGHT[0] {
            true => (1 - side, room[1 - side] - TIGHT[0], Notices::HopAway),
            false => (side, room[side] - TIGHT[1], Notices::HopCloser),
        };
        let by = one.own.dice(For::Sidles).between(FAR[0], FAR[1]).min(free);
        if gap < 1.0 && by >= FAR[0] {
            let by = if toward == 1 { by } else { -by };
            let by = Point::new(by, by * one.slope) * (wide / stand.unit);
            all.push((k, by, notices));
        }
    }
    if picture.dice(For::Sidles).roll() > HOPS {
        return;
    }
    let chances = all.iter();
    let chances = chances.map(|(k, ..)| (1.0, members[*k].own.again(0).dice(For::Sidles)));
    let Some(chosen) = race(chances) else {
        return;
    };
    let (k, by, notices) = all[chosen];
    let mut dice = members[k].own.again(1).dice(For::Sidles);
    let singles = Vec::from_iter(singles(members));
    for _ in 0..singles.len().min(8) {
        let (owner, old) = singles[dice.below(singles.len())];
        let does = members[owner].stop(old);
        let stays = dice.between(AWAY[0], AWAY[1].min(0.5 * members[k].idle.long));
        if members[k].is_free(old.from, stays) {
            let spell = Spell { long: stays, ..old };
            members[k].goes_on(spell, Doing::Sidle(by));
            members[k].notices.push(notices);
            return;
        }
        members[owner].goes_on(old, does);
    }
}

/// Everything that birds do, without rows of several looks, and whose it is.
fn singles(members: &[Member]) -> impl Iterator<Item = (usize, Spell)> + '_ {
    members.iter().enumerate().flat_map(|(k, one)| {
        let single = one.idle.does.iter().filter(|(spell, doing)| {
            !matches!(doing, Doing::Sidle(_)) && one.busy.contains(&[spell.from, spell.long])
        });
        single.map(move |(spell, _)| (k, *spell))
    })
}

/// Lets birds look where their neighbors look. Nothing begins in the times `quiet`.
pub(super) fn notice(members: &mut [Member], quiet: &[[f32; 2]]) {
    let looks = members.iter().enumerate().flat_map(|(who, one)| {
        let looks = one
            .idle
            .does
            .iter()
            .filter_map(|(spell, doing)| match doing {
                Doing::Does(Gesture::Look { nod, turn, .. }) if nod.abs() > CLEAR => {
                    Some((spell.from, *nod, *turn))
                }
                _ => None,
            });
        looks
            .enumerate()
            .map(move |(number, look)| (who, number, look))
    });
    let looks = Vec::from_iter(looks);
    // Those that somebody has followed, or that follow another one.
    let mut kept: Vec<(usize, f32)> = Vec::new();
    for (who, number, (from, nod, turn)) in looks {
        let long = members[who].idle.long;
        let Some(first) = members[who].stand(from) else {
            continue;
        };
        let is_still_there = (members[who].idle.does.iter()).any(|(spell, _)| spell.from == from);
        if !is_still_there || kept.contains(&(who, from)) {
            continue;
        }
        let near = members.iter().enumerate().map(|(k, other)| {
            let can = k != who && other.can.look && other.wish.often > 0.0;
            let stand = other.stand(from).filter(|_| can);
            stand.map_or(0.0, |stand| first.nearness(&stand))
        });
        let near = Vec::from_iter(near.chain([NOBODY]));
        let mut dice = members[who].own.again(number).dice(For::Notices);
        let other = (share(1, &near, &mut dice).iter()).position(|count| *count > 0);
        let Some(other) = other.filter(|other| *other < members.len()) else {
            continue;
        };
        let more = -LATER[1] * libm::logf(1.0 - dice.roll());
        let at = (from + (LATER[0] + more).min(LATER[2])) % long;
        if (quiet.iter()).any(|[from, to]| ahead(*from, at, long) < to - from) {
            continue;
        }
        let stays = dice.between(STAYS[0], STAYS[1]);
        let turns = dice.between(TURN[0], TURN[1]);
        let look = Spell {
            from: at,
            long: stays,
            ease: [turns; 2],
        };
        // Somebody does something less, if possible at about that time.
        let between = |a: f32, b: f32| ahead(a, b, long).min(ahead(b, a, long));
        let mut instead = Vec::from_iter(
            singles(members).filter(|(k, spell)| *k != who && !kept.contains(&(*k, spell.from))),
        );
        instead.sort_by(|a, b| between(a.1.from, at).total_cmp(&between(b.1.from, at)));
        let fits = instead.into_iter().any(|(owner, old)| {
            let does = members[owner].stop(old);
            let fits = members[other].is_free(at, stays);
            if !fits {
                members[owner].goes_on(old, does);
            }
            fits
        });
        let Some(stand) = members[other].stand(at).filter(|_| fits) else {
            continue;
        };
        let nod = nod.signum() * nod.abs().max(dice.between(SHOWS[0], SHOWS[1]));
        for (spell, doing) in &mut members[who].idle.does {
            let Doing::Does(Gesture::Look { nod: old, .. }) = doing else {
                continue;
            };
            if spell.from == from {
                *old = nod;
            }
        }
        let one = &mut members[other];
        let (nod, turn) = if one.can.looks_at_us {
            let side = if first.goes_right { 1.0 } else { -1.0 };
            (0.5 * nod, side * dice.between(10.0, 16.0))
        } else if stand.goes_right == first.goes_right {
            (nod * dice.between(0.7, 1.1), turn * dice.between(0.7, 1.1))
        } else {
            // What the other one sees is behind it.
            (nod * dice.between(0.7, 1.1), dice.between(10.0, 14.0))
        };
        let doing = Doing::Does(Gesture::Look {
            nod,
            turn,
            reach: 0.0,
        });
        one.goes_on(look, doing);
        one.notices.push(Notices::Look);
        kept.extend([(who, from), (other, at)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dice::PICTURE;
    use crate::idle::{deal, Can, Idle};
    use crate::manner::Moves;
    use crate::pace::{Moments, Wish, GAP_IN_SCENE, SECONDS};

    /// Two birds close together and one alone. `see` is whether they know where the others are.
    fn three(seed: u64, often: f32, see: bool) -> Vec<Member> {
        let member = |x: f32| {
            let own = Own::new(seed, x as u64);
            let stand = Stand {
                at: Point::new(x, 100.0),
                half: Point::new(40.0, 40.0),
                unit: 30.0,
                goes_right: true,
            };
            Member {
                own,
                dice: own.dice(For::Does),
                can: Can {
                    look: true,
                    preen: true,
                    sidle: true,
                    ..Can::default()
                },
                at: stand.at / 800.0,
                wish: Wish {
                    often,
                    ..Wish::default()
                },
                busy: Vec::new(),
                idle: Idle::new(SECONDS, Moves::all(1.0), &mut own.dice(For::Body)).0,
                stands: if see { vec![Some(stand)] } else { Vec::new() },
                notices: Vec::new(),
                slope: 0.5,
                room: [f32::MAX; 2],
            }
        };
        let mut all = Vec::from_iter([100.0, 200.0, 600.0].map(member));
        let wishes = Vec::from_iter(all.iter().map(|one| one.wish));
        let pace = 2.0 / GAP_IN_SCENE;
        let own = Own::new(seed, PICTURE);
        let mut dice = own.dice(For::Moments);
        let moments = Moments::new(SECONDS, pace, &wishes, Vec::new(), &mut dice);
        deal(&mut all, moments, own);
        all
    }

    #[test]
    fn birds_sometimes_look_where_their_neighbor_looks() {
        let (mut looks, mut hops) = (0, 0);
        let all = 200;
        for seed in 0..all {
            let (before, after) = (three(seed, 1.0, false), three(seed, 1.0, true));
            let count = |all: &[Member]| all.iter().map(|one| one.idle.does.len()).sum::<usize>();
            assert!(count(&after) <= count(&before), "no more happens");
            assert!(after[2].notices.is_empty(), "nobody is near the third one");
            for (one, other) in [(0, 1), (1, 0)] {
                if after[one].notices.contains(&Notices::Look) {
                    looks += 1;
                    let begins = |k: usize| {
                        let does = after[k].idle.does.iter();
                        does.filter(|(_, doing)| matches!(doing, Doing::Does(Gesture::Look { .. })))
                            .map(|(spell, _)| spell.from)
                    };
                    let follows = begins(one).any(|time| {
                        let since = |first: f32| ahead(first, time, SECONDS);
                        begins(other)
                            .any(|first| (LATER[0]..=LATER[2] + 0.01).contains(&since(first)))
                    });
                    assert!(follows, "seed {seed}");
                }
                if after[one].notices.contains(&Notices::HopCloser) {
                    hops += 1;
                    // The first one is on the left, and hops to the right.
                    let far = (0..360).map(|k| after[one].idle.aside(0.1 * k as f32));
                    let far = far.map(|far| {
                        assert!((far.y - 0.5 * far.x).abs() < 1e-5, "along the slope");
                        far.x
                    });
                    let far = far.fold(0.0, |a: f32, b| if b.abs() > a.abs() { b } else { a });
                    assert!(if one == 0 { far > 0.0 } else { far < 0.0 }, "{far}");
                    // It doesn't touch the other one.
                    assert!(far.abs() * 30.0 < 20.0, "{far}");
                }
            }
        }
        // In 36 seconds, two neighbors look at the same thing about once, and hop less often.
        assert!((all / 4..all * 3 / 2).contains(&looks), "{looks} looks");
        assert!((all / 5..all).contains(&hops), "{hops} hops");
        let quiet = (0..all).flat_map(|seed| three(seed, 0.0, true));
        assert!(quiet.into_iter().all(|one| one.notices.is_empty()));
    }
}
