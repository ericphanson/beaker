//! What a bird does in its place. It breathes and blinks all the time, and now and then it looks somewhere, stays like that for a
//! while, and looks back later. It preens, picks at the ground or flicks its tail, and if it flies, it beats its wings a few
//! times. When all of this happens is decided for all birds of a picture together, in [`deal`].

use beaker_collage::geometry::{Dice, Point};

use crate::act::Moves;
use crate::pace::{ahead, share, Moments, Wish};
use crate::rhythm::Rhythm;
use crate::skin::{smooth, soft, Pose};

const TAU: f32 = std::f32::consts::TAU;
/// How long a turn of the head takes, and how long a bird looks there, in seconds.
const TURN: [f32; 2] = [0.45, 0.75];
const STAYS: [f32; 2] = [3.5, 16.0];
/// Sometimes it looks somewhere else before it looks back.
const LOOKS_ON: f32 = 0.25;
/// How long it preens, how long it needs for one pick at the ground, and for a flick of its tail.
const PREENS: [f32; 2] = [2.6, 4.6];
const PECK: f32 = 1.1;
const FLICK: f32 = 0.55;
const HOP: f32 = 0.62;
const BLINK: f32 = 0.24;
/// How long the eyes are open: at least, and how much longer on average.
const OPEN: [f32; 2] = [2.5, 4.5];
/// Breaths per second.
const BREATHS: [f32; 2] = [0.27, 0.38];
/// How long it takes to shift the weight, how long a bird stays like that, and how far it leans, in degrees.
const SHIFT: f32 = 1.8;
const LEANS: [f32; 2] = [6.0, 14.0];
const LEAN: [f32; 2] = [0.8, 1.6];
/// Some birds move more than others.
const EAGER: [f32; 2] = [0.3, 1.7];
/// How long a bird rests at least between two things, in seconds.
const REST: f32 = 1.2;

/// Something that takes a while and is over again: when it begins, how long it takes, and how much of that the beginning and the
/// end take.
#[derive(Debug, Clone, Copy)]
struct Spell {
    from: f32,
    long: f32,
    ease: [f32; 2],
}

impl Spell {
    /// From 0 to 1.
    fn at(&self, since: f32) -> f32 {
        let [first, last] = self.ease;
        soft(since / first) * (1.0 - soft((since - self.long + last) / last))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Doing {
    Look {
        nod: f32,
        turn: f32,
        reach: f32,
    },
    Preen,
    /// It picks at the ground this many times.
    Peck(f32),
    Flick,
    Hop,
    /// It beats its wings this many times, so often in a second.
    Beat(f32, f32),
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
    pub beat: Option<Rhythm>,
}

#[derive(Debug, Clone)]
pub(crate) struct Idle {
    /// The length of the loop.
    long: f32,
    /// How much of each motion it shows.
    moves: Moves,
    /// How long after the beginning of the loop its own one begins.
    does: Vec<(Spell, Doing)>,
    blinks: Vec<f32>,
    /// When it shifts its weight, and by how many degrees it leans then.
    shift: (Spell, f32),
    /// When it looks up at a bird in the air, and how far its head turns and nods for that.
    glances: Vec<(Spell, [f32; 2])>,
    breaths: f32,
    phase: f32,
}

impl Idle {
    /// Only breathes and blinks.
    pub fn new(long: f32, moves: Moves, dice: &mut Dice) -> Self {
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
        Self {
            long,
            moves,
            does: Vec::new(),
            blinks,
            shift: (shift, side * dice.between(LEAN[0], LEAN[1])),
            glances: Vec::new(),
            breaths: (dice.between(BREATHS[0], BREATHS[1]) * long)
                .round()
                .max(1.0),
            phase: dice.roll(),
        }
    }

    /// It looks up at something in the air from then on, for some seconds. `turn` and `nod` are as in [`Pose`].
    pub fn glance(&mut self, from: f32, long: f32, turn: f32, nod: f32) {
        let ease = [0.5, 1.1];
        self.glances.push((Spell { from, long, ease }, [turn, nod]));
    }

    pub fn pose(&self, time: f32) -> Pose {
        let moves = &self.moves;
        let mut pose = Pose::default();
        for (spell, doing) in &self.does {
            let since = ahead(spell.from, time, self.long);
            if since >= spell.long {
                continue;
            }
            let share = spell.at(since);
            match *doing {
                Doing::Look { nod, turn, reach } => {
                    pose.nod += nod * share * moves.nod;
                    pose.reach += reach * share * moves.nod;
                    pose.turn += turn * share * moves.look;
                    // The body follows a little.
                    pose.lean += 0.1 * nod * share * moves.nod;
                }
                Doing::Preen => {
                    // Small movements of the bill, a few at a time.
                    let busy = soft(1.5 * libm::sinf(since * 0.45 * TAU) + 0.7);
                    let share = share * moves.nod;
                    pose.nod += share * (21.0 + 2.0 * busy * libm::sinf(since * 1.3 * TAU));
                    pose.turn += 7.0 * share;
                    pose.reach -= 0.025 * share;
                }
                Doing::Peck(times) => {
                    let part = (since / spell.long * times).fract();
                    let down = soft(part / 0.4) * (1.0 - soft((part - 0.55) / 0.45));
                    pose.nod += 16.0 * down * moves.nod;
                    pose.lean += 13.0 * down * moves.nod;
                }
                Doing::Flick => pose.tail += 7.0 * flick(since / FLICK) * moves.tail,
                Doing::Hop => hop(&mut pose, since / HOP, moves.hop),
                Doing::Beat(beats, row) => {
                    let rhythm = Rhythm {
                        beats,
                        row,
                        glide: 1.0,
                    };
                    rhythm.flap(since * beats, moves.wings, &mut pose);
                }
            }
        }
        for (spell, [turn, nod]) in &self.glances {
            let share = spell.at(ahead(spell.from, time, self.long));
            let to = |from: f32, to: f32| from + (to - from) * share;
            pose.nod = to(pose.nod, nod * moves.nod);
            pose.turn = to(pose.turn, turn * moves.look);
            pose.reach = to(pose.reach, 0.03 * moves.nod);
            pose.lean = to(pose.lean, -1.5 * moves.nod);
        }
        let (spell, lean) = &self.shift;
        let share = spell.at(ahead(spell.from, time, self.long)) * moves.breathe;
        pose.lean += lean * share;
        pose.crouch += 0.014 * share;
        let blink = self
            .blinks
            .iter()
            .map(|from| ahead(*from, time, self.long) / BLINK);
        let blink = blink
            .filter(|part| *part < 1.0)
            .map(|part| match part < 0.35 {
                // An eye closes faster than it opens.
                true => smooth(part / 0.35),
                false => smooth((1.0 - part) / 0.45),
            });
        if moves.blink > 0.0 {
            pose.blink = blink.fold(0.0, f32::max);
        }
        let breaths = self.breaths * time / self.long + self.phase;
        pose.breath = 0.013 * moves.breathe * libm::sinf(breaths * TAU);
        pose
    }
}

fn flick(part: f32) -> f32 {
    match part < 0.3 {
        true => soft(part / 0.3),
        false => soft((1.0 - part) / 0.7),
    }
}

/// Down, up in an arc, and down again when it lands.
fn hop(pose: &mut Pose, part: f32, height: f32) {
    const PUSH: f32 = 0.28;
    const LAND: f32 = 0.72;
    if part < PUSH {
        pose.crouch += 0.07
            * height
            * smooth(part / (0.6 * PUSH))
            * (1.0 - smooth((part - 0.6 * PUSH) / (0.4 * PUSH)));
    } else if part < LAND {
        let air = (part - PUSH) / (LAND - PUSH);
        pose.hop += 0.20 * height * 4.0 * air * (1.0 - air);
        pose.lean += 2.0 * height * (1.0 - 2.0 * air);
    } else {
        let after = (part - LAND) / (1.0 - LAND);
        pose.crouch += 0.06 * height * smooth(after / 0.3) * (1.0 - smooth((after - 0.3) / 0.7));
    }
}

/// A bird that gets some of the moments of its picture.
pub(crate) struct Member {
    pub can: Can,
    /// Where it is, in units of the longer side of the picture.
    pub at: Point,
    pub wish: Wish,
    /// When it does something else already, and how long that takes.
    pub busy: Vec<[f32; 2]>,
    pub idle: Idle,
}

impl Member {
    fn is_free(&self, from: f32, long: f32) -> bool {
        let whole = self.idle.long;
        let overlaps = |&[other, takes]: &[f32; 2]| {
            ahead(other, from, whole) < takes + REST || ahead(from, other, whole) < long + REST
        };
        long + REST < whole && !self.busy.iter().any(overlaps)
    }

    fn does(&mut self, from: f32, long: f32, ease: [f32; 2], doing: Doing) {
        self.idle.does.push((Spell { from, long, ease }, doing));
    }

    /// Somewhere else than the last time.
    fn look(&self, last: [f32; 2], dice: &mut Dice) -> Doing {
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
        Doing::Look {
            nod: next[0],
            turn: next[1],
            reach,
        }
    }
}

/// Gives the moments to the birds, one after the other. Who gets one has rested for a while, and isn't beside the bird that moved
/// just before. A bird doesn't do the same thing twice in a row.
pub(crate) fn deal(members: &mut [Member], moments: Moments, dice: &mut Dice) {
    let (long, rest) = (moments.long, moments.rest);
    let stays = [STAYS[0].min(0.3 * rest), STAYS[1].min(0.9 * rest)];
    let mut free = moments.rest();
    free.reverse();
    let eager = members
        .iter()
        .map(|one| one.wish.often * dice.between(EAGER[0], EAGER[1]));
    let eager = Vec::from_iter(eager);
    let mut last_done = vec![None; members.len()];
    let mut before: Option<(f32, Point)> = None;
    while let Some(now) = free.pop() {
        let weights = members.iter().zip(&eager).map(|(one, eager)| {
            if !one.is_free(now, 1.0) {
                return 0.0;
            }
            let since = (one.busy.iter()).map(|[from, takes]| ahead(from + takes, now, long));
            let rested = since.fold(f32::MAX, f32::min) / rest;
            let is_near = before
                .is_some_and(|(at, place)| now - at < 3.0 && (one.at - place).length() < 0.25);
            eager * smooth(rested) * if is_near { 0.2 } else { 1.0 }
        });
        let weights = Vec::from_iter(weights);
        let Some(who) = (share(1, &weights, dice).iter()).position(|count| *count > 0) else {
            continue;
        };
        let one = &mut members[who];
        // Where it could look back.
        let back = |one: &Member, from: f32, free: &[f32], dice: &mut Dice| {
            let at = free.iter().enumerate().filter(|(_, at)| {
                let gone = ahead(from, **at, long);
                (stays[0]..stays[1]).contains(&gone)
                    && one.is_free(now, ahead(now, **at, long) + 1.0)
            });
            let at = Vec::from_iter(at.map(|(k, _)| k));
            (!at.is_empty()).then(|| at[dice.below(at.len())])
        };
        let can = one.can;
        let kinds = [
            (can.look && back(one, now, &free, dice).is_some(), 0.56),
            (can.preen && one.is_free(now, PREENS[1]), 0.14),
            (can.peck, 0.16),
            (can.flick, 0.14),
            (can.hop, 0.14),
            (can.beat.is_some(), 1.0),
        ];
        let choose = |is_new: bool, dice: &mut Dice| {
            let weights = (0..).zip(kinds).map(|(kind, (can, weight))| {
                let is_same = is_new && last_done[who] == Some(kind);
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
        let only_beats = can.beat.is_some();
        let Some(kind) = choose(!only_beats, dice) else {
            continue;
        };
        last_done[who] = Some(kind);
        let takes = match kind {
            0 => {
                let mut from = now;
                let mut looks = [0.0; 2];
                let mut turn = dice.between(TURN[0], TURN[1]);
                loop {
                    let Some(next) = back(one, from, &free, dice) else {
                        break ahead(now, from, long) + turn;
                    };
                    let to = free.remove(next);
                    let look = one.look(looks, dice);
                    let takes = dice.between(TURN[0], TURN[1]);
                    // The last turn ends while the next one begins, so the head goes straight from one to the other.
                    one.does(from, ahead(from, to, long) + takes, [turn, takes], look);
                    if let Doing::Look { nod, turn, .. } = look {
                        looks = [nod, turn];
                    }
                    (from, turn) = (to, takes);
                    if dice.roll() > LOOKS_ON {
                        break ahead(now, from, long) + turn;
                    }
                }
            }
            1 => {
                let long = dice.between(PREENS[0], PREENS[1]);
                one.does(now, long, [0.8, 0.9], Doing::Preen);
                long
            }
            2 => {
                let times = (1 + dice.below(2)) as f32;
                one.does(now, PECK * times, [0.1; 2], Doing::Peck(times));
                PECK * times
            }
            3 => {
                one.does(now, FLICK, [0.1; 2], Doing::Flick);
                FLICK
            }
            4 => {
                one.does(now, HOP, [0.1; 2], Doing::Hop);
                HOP
            }
            _ => {
                let rhythm = can.beat.expect("it has wings");
                let row = (rhythm.row + dice.between(-1.5, 1.5)).round().max(1.0);
                let long = row / rhythm.beats;
                one.does(now, long, [0.1; 2], Doing::Beat(rhythm.beats, row));
                long
            }
        };
        one.busy.push([now, takes]);
        before = Some((now, one.at));
    }
}
