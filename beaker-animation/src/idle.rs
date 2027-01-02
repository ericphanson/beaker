//! When a bird does something in its place. It is never quite still: it blinks, and its head never points to exactly the same
//! place for long. Now and then it looks somewhere, stays like that for a while, and looks back later. It preens, picks at the
//! ground or flicks its tail, and if it flies, it beats its wings a few times. When all of this happens is decided for all birds of
//! a picture together, in [`deal`]. What it looks like is in [`manner`](crate::manner).

use beaker_collage::geometry::{Dice, Point};

use crate::dice::{race, For, Own};
use crate::manner::Moves;
use crate::manner::{in_the_air, Manner, BLINK, FLICK, HOP, SPREADS};
use crate::pace::{ahead, share, Moments, Wish, REST, STAYS};
use crate::scene::{Deed, Does, To, Toward};
use crate::skin::{smooth, soft};
use crate::state::{Begun, Gesture};

mod company;

pub(crate) use company::{Notices, Stand};

/// How long a turn of the head takes, in seconds.
const TURN: [f32; 2] = [0.45, 0.75];
/// Sometimes it looks somewhere else before it looks back, above all a bird that stays in its place.
const LOOKS_ON: [f32; 2] = [0.25, 0.45];
/// How far a bird turns its head to a side that stays in its place, in degrees, and how far up or down.
const TO_THE_SIDE: [f32; 2] = [12.0, 18.0];
const UP_OR_DOWN: f32 = 9.0;
/// How many times they beat at most before they are still again.
const MOST_BEATS: usize = 3;
/// The wings of a bird in its place beat more slowly than those of one that gets somewhere.
pub(crate) const SLOWLY: f32 = 0.8;
/// How long it preens, and how long it needs for one pick at the ground.
const PREENS: [f32; 2] = [2.6, 4.6];
const PECK: f32 = 1.1;
/// How long the eyes are open: at least, and how much longer on average.
const OPEN: [f32; 2] = [2.5, 4.5];
/// Its head is still for so many seconds, and then it turns a little in this time. It nods and turns by these degrees at most.
const HOLDS: [f32; 2] = [1.3, 4.6];
const SETTLES: f32 = 0.45;
const SETTLED: [f32; 2] = [2.5, 4.5];
/// How long it takes to shift the weight, how long a bird stays like that, and how far it leans, in degrees.
const SHIFT: f32 = 1.8;
const LEANS: [f32; 2] = [6.0, 14.0];
const LEAN: [f32; 2] = [0.8, 1.6];
/// Some birds move more than others.
const EAGER: [f32; 2] = [0.3, 1.7];
/// Birds that can beat their wings get so many times more moments, because that is what people notice first.
const FLIES: f32 = 3.0;

/// Something that takes a while and is over again: when it begins, how long it takes, and how much of that the beginning and the
/// end take.
#[derive(Debug, Clone, Copy)]
struct Spell {
    from: f32,
    long: f32,
    ease: [f32; 2],
}

impl Spell {
    /// How long ago it has begun at a moment of a loop, if it isn't over yet.
    fn since(&self, time: f32, whole: f32) -> Option<f32> {
        Some(ahead(self.from, time, whole)).filter(|since| *since < self.long)
    }

    /// Whether it goes on for a part of this time.
    fn overlaps(&self, from: f32, long: f32, whole: f32) -> bool {
        self.since(from, whole).is_some() || ahead(from, self.from, whole) < long
    }

    fn begun(&self, gesture: Gesture, since: f32) -> Begun {
        Begun {
            gesture,
            since,
            long: self.long,
            ease: self.ease,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Doing {
    Does(Gesture),
    /// It hops so far at the beginning, in units, and back at the end.
    Sidle(Point),
}

const BEAT: usize = 5;

impl Doing {
    /// Its position in the list of things that a bird can choose from.
    fn kind(&self) -> usize {
        let Self::Does(gesture) = self else {
            return 4;
        };
        match gesture {
            Gesture::Look { .. } => 0,
            Gesture::Preen => 1,
            Gesture::Peck(_) => 2,
            Gesture::Flick => 3,
            Gesture::Hop => 4,
            Gesture::Beat { .. } => BEAT,
            _ => unreachable!("nobody chooses this"),
        }
    }
}

/// When it has hopped for so long, and the same for a hop at the end of a time that is `long`, if it is in one of them.
fn hops(since: f32, long: f32) -> impl Iterator<Item = f32> {
    let hops = [since, since - long + HOP].into_iter();
    hops.filter(|since| (0.0..HOP).contains(since))
}

/// One hop on the way to another place.
fn hop_aside(since: f32) -> Begun {
    Begun {
        gesture: Gesture::HopAside,
        since,
        long: HOP,
        ease: [0.1; 2],
    }
}

/// What a bird can do in its place.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Can {
    pub look: bool,
    /// It looks at us, and turns its head to both sides instead of up and down.
    pub looks_at_us: bool,
    pub preen: bool,
    pub peck: bool,
    pub flick: bool,
    pub hop: bool,
    /// It can hop a little to the side if somebody is there.
    pub sidle: bool,
    /// How many times a second it beats its wings.
    pub beat: Option<f32>,
    /// It never goes anywhere, so people should notice what it does in its place.
    pub stays: bool,
}

/// A bird goes to another place beside its own, in some hops, or at once while nobody sees it, and stays there.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Move {
    pub time: f32,
    hops: f32,
    /// From where to where, in units beside its place.
    from: Point,
    to: Point,
}

impl Move {
    /// How far a bird gets in one hop, in units.
    const FAR: f32 = 1.0;

    /// Several of them in a loop, each with the time, the place, and whether somebody can see it.
    pub fn row(mut all: Vec<(f32, Point, bool)>) -> Vec<Self> {
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut from = all.last().map_or(Point::default(), |(_, to, _)| *to);
        let row = all.into_iter().map(|(time, to, is_seen)| {
            let hops = ((to - from).length() / Self::FAR).ceil();
            let hops = if is_seen { hops } else { 0.0 };
            let from = std::mem::replace(&mut from, to);
            Self {
                time,
                hops,
                from,
                to,
            }
        });
        row.collect()
    }

    pub fn takes(&self) -> f32 {
        self.hops * HOP
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Idle {
    /// The length of the loop.
    long: f32,
    /// How long after the beginning of the loop its own one begins.
    does: Vec<(Spell, Doing)>,
    blinks: Vec<f32>,
    /// When it shifts its weight, and by how many degrees it leans then.
    shift: (Spell, f32),
    /// When it looks up at a bird in the air, and how far its head turns and nods for that.
    glances: Vec<(Spell, [f32; 2])>,
    /// When it goes to another place.
    pub moves_to: Vec<Move>,
    /// How its head nods and turns from each of these moments on, while it does nothing else, in degrees.
    heads: Vec<(f32, [f32; 2])>,
}

impl Idle {
    /// It does nothing now and then yet. Also returns how it moves.
    pub fn new(long: f32, moves: Moves, dice: &mut Dice) -> (Self, Manner) {
        let mut blinks = Vec::new();
        let mut at = dice.roll() * OPEN[0];
        while at < long - 1.0 {
            blinks.push(at);
            at += OPEN[0] - OPEN[1] * libm::logf(1.0 - dice.roll());
        }
        let from = dice.roll() * long;
        let stays = dice.between(LEANS[0], LEANS[1]).min(0.6 * long);
        let side = if dice.roll() < 0.5 { -1.0 } else { 1.0 };
        let shift = Spell {
            from,
            long: stays,
            ease: [SHIFT.min(0.4 * stays); 2],
        };
        let lean = side * dice.between(LEAN[0], LEAN[1]);
        let manner = Manner::new(long, moves, dice);
        let mut heads = Vec::new();
        let mut at = 0.0;
        while heads.is_empty() || at < long - HOLDS[0] {
            heads.push((at, SETTLED.map(|most| dice.between(-most, most))));
            at += dice.between(HOLDS[0], HOLDS[1]);
        }
        let idle = Self {
            long,
            does: Vec::new(),
            blinks,
            shift: (shift, lean),
            glances: Vec::new(),
            heads,
            moves_to: Vec::new(),
        };
        (idle, manner)
    }

    /// For a bird that flies somewhere. It holds its head still unless it looks somewhere.
    pub fn in_flight(mut self) -> Self {
        self.heads.clear();
        self
    }

    /// How its head nods and turns while it does nothing else, in degrees.
    pub fn head(&self, time: f32) -> [f32; 2] {
        let time = time.rem_euclid(self.long);
        // The first one begins with the loop.
        let Some(now) = self.heads.iter().rposition(|(from, _)| *from <= time) else {
            return [0.0; 2];
        };
        let (from, to) = self.heads[now];
        let (_, last) = self.heads[now.checked_sub(1).unwrap_or(self.heads.len() - 1)];
        let share = soft((time - from) / SETTLES);
        [0, 1].map(|k| last[k] + (to[k] - last[k]) * share)
    }

    /// It looks up at something in the air from then on, for some seconds. `turn` and `nod` are as in
    /// [`Pose`](crate::Pose).
    pub fn glance(&mut self, from: f32, long: f32, turn: f32, nod: f32) {
        let ease = [0.5, 1.1];
        self.glances.push((Spell { from, long, ease }, [turn, nod]));
    }

    /// Whether it does nothing of its own from then on for so long.
    pub fn is_free(&self, from: f32, long: f32) -> bool {
        !self
            .spells()
            .any(|spell| spell.overlaps(from, long, self.long))
    }

    /// Takes away what it would do from then on for so long, because it isn't in its place.
    pub fn pause(&mut self, from: f32, long: f32) {
        let whole = self.long;
        (self.does).retain(|(spell, _)| !spell.overlaps(from, long, whole));
        (self.glances).retain(|(spell, _)| !spell.overlaps(from, long, whole));
    }

    fn spells(&self) -> impl Iterator<Item = &Spell> {
        let glances = self.glances.iter().map(|(spell, _)| spell);
        self.does.iter().map(|(spell, _)| spell).chain(glances)
    }

    /// The last time that it went to another place, and how many hops it has made since then.
    fn moved(&self, time: f32) -> Option<(&Move, f32)> {
        let all = self.moves_to.iter();
        let all = all.map(|one| (one, ahead(one.time, time, self.long) / HOP));
        all.min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// How far it is from its place, in units.
    pub fn aside(&self, time: f32) -> Point {
        let moved = self.moved(time).map(|(one, hops)| {
            let over = if hops < one.hops {
                (hops.floor() + in_the_air(hops.fract())) / one.hops
            } else {
                1.0
            };
            one.from + (one.to - one.from) * over
        });
        let does =
            self.does.iter().map(
                |(spell, doing)| match (doing, spell.since(time, self.long)) {
                    (Doing::Sidle(by), Some(since)) => {
                        let over = |since: f32| in_the_air(since / HOP);
                        *by * (over(since) - over(since - spell.long + HOP))
                    }
                    _ => Point::default(),
                },
            );
        does.fold(moved.unwrap_or_default(), |sum, by| sum + by)
    }

    /// What it has begun to do and isn't over yet.
    pub fn begun(&self, time: f32) -> Vec<Begun> {
        let mut all = Vec::new();
        for (spell, doing) in &self.does {
            let Some(since) = spell.since(time, self.long) else {
                continue;
            };
            match *doing {
                Doing::Does(gesture) => all.push(spell.begun(gesture, since)),
                Doing::Sidle(_) => all.extend(hops(since, spell.long).map(hop_aside)),
            }
        }
        if let Some((_, hops)) = self.moved(time).filter(|(one, hops)| *hops < one.hops) {
            all.push(hop_aside(hops.fract() * HOP));
        }
        let glances = self.glances.iter();
        let glances = glances.map(|(spell, [turn, nod])| {
            let (turn, nod) = (*turn, *nod);
            (*spell, Gesture::Glance { nod, turn })
        });
        let (shift, lean) = self.shift;
        let blinks = self.blinks.iter().map(|from| Spell {
            from: *from,
            long: BLINK,
            ease: [0.5 * BLINK; 2],
        });
        let more = (glances.chain([(shift, Gesture::Lean(lean))]))
            .chain(blinks.map(|spell| (spell, Gesture::Blink)));
        all.extend(more.filter_map(|(spell, gesture)| {
            Some(spell.begun(gesture, spell.since(time, self.long)?))
        }));
        all
    }
}

/// A bird that gets some of the moments of its picture.
pub(crate) struct Member {
    pub own: Own,
    /// For what it does.
    pub dice: Dice,
    pub can: Can,
    /// Where it is, in units of the longer side of the picture.
    pub at: Point,
    pub wish: Wish,
    /// When it does something else already, and how long that takes.
    pub busy: Vec<[f32; 2]>,
    pub idle: Idle,
    /// Where it is at moments that are evenly spread over the loop, unless it is away. Empty if it does not notice its neighbors.
    pub stands: Vec<Option<Stand>>,
    /// What it does because of its neighbors.
    pub notices: Vec<Notices>,
    /// How far down what it sits on goes, for each pixel to the right, and how far it can go to the left and to the right there.
    pub slope: f32,
    pub room: [f32; 2],
}

impl Member {
    /// Whether it does this just before or after a moment.
    fn is_beside(&self, now: f32, kind: usize) -> bool {
        let (does, whole) = (&self.idle.does, self.idle.long);
        let before = does
            .iter()
            .map(|(spell, doing)| (ahead(spell.from, now, whole), doing));
        let after = does
            .iter()
            .map(|(spell, doing)| (ahead(now, spell.from, whole), doing));
        let nearest = [
            before.min_by(|a, b| a.0.total_cmp(&b.0)),
            after.min_by(|a, b| a.0.total_cmp(&b.0)),
        ];
        nearest
            .into_iter()
            .flatten()
            .any(|(_, doing)| doing.kind() == kind)
    }

    fn is_free(&self, from: f32, long: f32) -> bool {
        let whole = self.idle.long;
        let overlaps = |&[other, takes]: &[f32; 2]| {
            ahead(other, from, whole) < takes + REST || ahead(from, other, whole) < long + REST
        };
        long + REST < whole && !self.busy.iter().any(overlaps)
    }

    /// It does this because somebody wants it, and has finished `most` seconds later. Returns whether it can do that.
    pub fn follow(&mut self, deed: &Deed, most: f32) -> bool {
        /// How long it looks somewhere and how long it preens, if nobody has said that.
        const LOOKS: f32 = 2.0;
        const PREENS: f32 = 3.5;
        const TURNS: f32 = 0.6;
        let can = &self.can;
        let faces_right = (self.stand(deed.time)).is_none_or(|stand| stand.goes_right);
        let (can, long, ease, gesture) = match (deed.does, deed.to) {
            (Does::Look, Some(To::Look(to))) => {
                let (nod, turn, reach) = match (to, can.looks_at_us) {
                    (Toward::Up, _) => (-UP_OR_DOWN, 0.0, 0.0),
                    (Toward::Down, _) => (1.3 * UP_OR_DOWN, 0.0, 0.0),
                    (Toward::Left, true) => (0.0, -TO_THE_SIDE[1], 0.0),
                    (Toward::Right, true) => (0.0, TO_THE_SIDE[1], 0.0),
                    // It looks there already, so it stretches its neck.
                    _ if (to == Toward::Right) == faces_right => (-2.0, 0.0, 0.04),
                    // It can't look back in this photo, but a little toward us.
                    _ => (0.0, TO_THE_SIDE[0], 0.0),
                };
                let long = deed.long.unwrap_or(LOOKS) + TURNS;
                (can.look, long, TURNS, Gesture::Look { nod, turn, reach })
            }
            (Does::Preen, _) => (can.preen, deed.long.unwrap_or(PREENS), 0.8, Gesture::Preen),
            (Does::Peck, _) => {
                let times = (deed.long.unwrap_or(2.0 * PECK).min(most) / PECK)
                    .round()
                    .max(1.0);
                (can.peck, PECK * times, 0.1, Gesture::Peck(times))
            }
            (Does::Tail, _) => (can.flick, FLICK, 0.1, Gesture::Flick),
            _ => (false, 0.0, 0.0, Gesture::Flick),
        };
        if can {
            let long = long.min(most);
            self.does(deed.time, long, [ease.min(0.4 * long); 2], gesture);
            // This is longer than what it does, so nobody does something else instead.
            self.busy.push([deed.time, long + REST]);
        }
        can
    }

    fn stand(&self, time: f32) -> Option<Stand> {
        let part = time / self.idle.long;
        let number = (part * self.stands.len() as f32) as usize;
        *self.stands.get(number)?
    }

    /// Takes something away that it would do.
    fn stop(&mut self, old: Spell) -> Doing {
        let is_old = |spell: &Spell| spell.from == old.from;
        let does = &mut self.idle.does;
        let number = does.iter().position(|(spell, _)| is_old(spell));
        self.busy.retain(|busy| *busy != [old.from, old.long]);
        does.remove(number.expect("it does this")).1
    }

    /// Adds something else to what it does.
    fn goes_on(&mut self, spell: Spell, doing: Doing) {
        self.idle.does.push((spell, doing));
        self.busy.push([spell.from, spell.long]);
    }

    fn does(&mut self, from: f32, long: f32, ease: [f32; 2], gesture: Gesture) {
        let spell = Spell { from, long, ease };
        self.idle.does.push((spell, Doing::Does(gesture)));
    }

    /// Somewhere else than the last time.
    fn look(&self, last: [f32; 2], dice: &mut Dice) -> Gesture {
        if self.can.stays {
            let side = match last[1] {
                0.0 => {
                    if dice.roll() < 0.5 {
                        -1.0
                    } else {
                        1.0
                    }
                }
                turn => -turn.signum(),
            };
            return Gesture::Look {
                nod: dice.between(-UP_OR_DOWN, UP_OR_DOWN),
                turn: side * dice.between(TO_THE_SIDE[0], TO_THE_SIDE[1]),
                reach: 0.0,
            };
        }
        let mut next = [0.0; 2];
        for _ in 0..8 {
            next = match self.can.looks_at_us {
                true => [dice.between(-4.0, 4.0), dice.between(-16.0, 16.0)],
                false => [dice.between(-9.0, 9.0), dice.between(-10.0, 14.0)],
            };
            let far = |other: [f32; 2]| (next[0] - other[0]).abs() + (next[1] - other[1]).abs();
            // A turn that is too small looks like shaking.
            if far(last).min(far([0.0; 2])) > 10.0 {
                break;
            }
        }
        let reach = match self.can.looks_at_us {
            true => 0.0,
            false => dice.between(-0.01, 0.03),
        };
        Gesture::Look {
            nod: next[0],
            turn: next[1],
            reach,
        }
    }
}

/// Gives the moments to the birds. Those that should move more often get some more of their own, so that the others move as
/// they would without them.
pub(crate) fn deal(members: &mut [Member], moments: Moments, all: Own) {
    let more = members.iter();
    let more = more.map(|one| moments.more(one.wish, &mut one.own.dice(For::DoesMore)));
    let more = Vec::from_iter(more);
    let usual = moments.rest;
    let quiet = moments.quiet.clone();
    give(members, moments, usual, all);
    for (one, more) in members.iter_mut().zip(more) {
        let own = one.own;
        give(std::slice::from_mut(one), more, usual, own);
    }
    if members.iter().all(|one| one.idle.long >= company::SHORTEST) {
        company::sidle(members, all);
        company::notice(members, &quiet);
    }
}

/// Gives the moments to the birds, in random order, so that no part of the loop is livelier than the others. Who gets one rests
/// before and after that, and its neighbors rarely move then. Only beats of the wings come twice in a row if the bird can do
/// something else, and only one bird at a time beats them. `usual` is how long birds rest on average, without wishes.
fn give(members: &mut [Member], moments: Moments, usual: f32, all: Own) {
    let (long, rest) = (moments.long, moments.rest);
    let mut free = Vec::from_iter(moments.rest().into_iter().enumerate());
    let mut dice = all.dice(For::Gets);
    for k in (1..free.len()).rev() {
        free.swap(k, dice.below(k + 1));
    }
    let eager = members.iter().map(|one| {
        let more = if one.can.beat.is_some() { FLIES } else { 1.0 };
        more * one.wish.often.min(1.0) * one.own.dice(For::Eager).between(EAGER[0], EAGER[1])
    });
    let eager = Vec::from_iter(eager);
    // What somebody wants comes first.
    let given = members.iter().flat_map(|one| {
        let does = one.idle.does.iter();
        does.map(|(spell, _)| (spell.from, one.at))
    });
    let mut given = Vec::from_iter(given);
    let mut beats: Vec<[f32; 2]> = Vec::new();
    let between = |a: f32, b: f32| ahead(a, b, long).min(ahead(b, a, long));
    while let Some((number, now)) = free.pop() {
        let weights = members.iter().zip(&eager).map(|(one, eager)| {
            if !one.is_free(now, 1.0) {
                return 0.0;
            }
            let rests = (one.busy.iter())
                .map(|[from, takes]| ahead(from + takes, now, long).min(ahead(now, *from, long)));
            let rested = rests.fold(f32::MAX, f32::min) / rest;
            let is_near = (given.iter())
                .any(|(at, place)| between(*at, now) < 3.0 && (one.at - *place).length() < 0.25);
            eager * smooth(rested) * if is_near { 0.2 } else { 1.0 }
        });
        let own = members
            .iter()
            .map(|one| one.own.again(number).dice(For::Gets));
        let Some(who) = race(weights.zip(own)) else {
            continue;
        };
        let one = &mut members[who];
        let dice = &mut one.dice.fork();
        let own = usual / one.wish.often.max(1.0);
        let stays = [STAYS[0].min(0.3 * own), STAYS[1].min(0.9 * own)];
        // Where it could look back.
        let back = |one: &Member, from: f32, free: &[(usize, f32)], dice: &mut Dice| {
            let at = free.iter().enumerate().filter(|(_, (_, at))| {
                let gone = ahead(from, *at, long);
                // In a short loop, it could still look around when it begins to do so again.
                let all = ahead(now, from, long) + gone;
                (stays[0]..stays[1]).contains(&gone) && one.is_free(now, all + 1.0)
            });
            let at = Vec::from_iter(at.map(|(k, _)| k));
            (!at.is_empty()).then(|| at[dice.below(at.len())])
        };
        let can = one.can;
        let can_beat = can.beat.is_some_and(|rate| {
            let most = (MOST_BEATS as f32 + SPREADS) / (SLOWLY * rate);
            let is_alone = |&[from, takes]: &[f32; 2]| {
                ahead(from, now, long) > takes + 0.5 && ahead(now, from, long) > most + 0.5
            };
            one.is_free(now, most) && beats.iter().all(is_alone)
        });
        let looks = if can.beat.is_some() { 0.1 } else { 0.56 };
        let kinds = [
            (can.look && back(one, now, &free, dice).is_some(), looks),
            (can.preen && one.is_free(now, PREENS[1]), 0.14),
            (can.peck && one.is_free(now, 2.0 * PECK), 0.16),
            (can.flick, if can.stays { 0.05 } else { 0.14 }),
            (can.hop, 0.14),
            (can_beat, 1.0),
        ];
        let choose = |is_new: bool, dice: &mut Dice| {
            let weights = (0..).zip(kinds).map(|(kind, (can, weight))| {
                let is_same = is_new && kind < BEAT && one.is_beside(now, kind);
                if can && !is_same {
                    weight
                } else {
                    0.0
                }
            });
            share(1, &Vec::from_iter(weights), dice)
                .iter()
                .position(|count| *count > 0)
        };
        let Some(kind) = choose(true, dice).or_else(|| choose(false, dice)) else {
            continue;
        };
        let takes = match kind {
            0 => {
                let mut from = now;
                let mut looks = [0.0; 2];
                let mut turn = dice.between(TURN[0], TURN[1]);
                loop {
                    let Some(next) = back(one, from, &free, dice) else {
                        break ahead(now, from, long) + turn;
                    };
                    let (_, to) = free.remove(next);
                    let look = one.look(looks, dice);
                    let takes = dice.between(TURN[0], TURN[1]);
                    // The last turn ends while the next one begins, so the head goes straight from one to the other.
                    one.does(from, ahead(from, to, long) + takes, [turn, takes], look);
                    if let Gesture::Look { nod, turn, .. } = look {
                        looks = [nod, turn];
                    }
                    (from, turn) = (to, takes);
                    if dice.roll() > LOOKS_ON[usize::from(can.stays)] {
                        break ahead(now, from, long) + turn;
                    }
                }
            }
            1 => {
                let long = dice.between(PREENS[0], PREENS[1]);
                one.does(now, long, [0.8, 0.9], Gesture::Preen);
                long
            }
            2 => {
                let times = (1 + dice.below(2)) as f32;
                one.does(now, PECK * times, [0.1; 2], Gesture::Peck(times));
                PECK * times
            }
            3 => {
                one.does(now, FLICK, [0.1; 2], Gesture::Flick);
                FLICK
            }
            4 => {
                one.does(now, HOP, [0.1; 2], Gesture::Hop);
                HOP
            }
            _ => {
                let rate = SLOWLY * can.beat.expect("it has wings");
                let count = (1 + dice.below(MOST_BEATS)) as f32;
                let long = (count + SPREADS) / rate;
                one.does(now, long, [0.1; 2], Gesture::Beat { rate, count });
                beats.push([now, long]);
                long
            }
        };
        one.busy.push([now, takes]);
        given.push((now, one.at));
    }
}
