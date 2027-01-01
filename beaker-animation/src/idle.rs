//! What a bird does in its place. It is never quite still: it breathes, blinks, sways a little over its feet, and its head never
//! points to exactly the same place for long. Now and then it looks somewhere, stays like that for a while, and looks back later.
//! It preens, picks at the ground or flicks its tail, and if it flies, it beats its wings a few times. When all of this happens is
//! decided for all birds of a picture together, in [`deal`].

use beaker_collage::geometry::{Dice, Point};

use crate::act::Moves;
use crate::dice::{race, For, Own};
use crate::gif;
use crate::pace::{ahead, share, Moments, Wish, REST, STAYS};
use crate::scene::{Deed, Does, To, Toward};
use crate::skin::{smooth, soft, Pose};

mod company;

pub(crate) use company::{Notices, Stand};

const TAU: f32 = std::f32::consts::TAU;
/// How long a turn of the head takes, in seconds.
const TURN: [f32; 2] = [0.45, 0.75];
/// Sometimes it looks somewhere else before it looks back, above all a bird that stays in its place.
const LOOKS_ON: [f32; 2] = [0.25, 0.45];
/// How far a bird turns its head to a side that stays in its place, in degrees, and how far up or down.
const TO_THE_SIDE: [f32; 2] = [12.0, 18.0];
const UP_OR_DOWN: f32 = 9.0;
/// How many beats it takes until the wings have left the pose of the photo and beat fully, and until they are in it again.
const SPREADS: f32 = 0.5;
/// How many times they beat at most before they are still again.
const MOST_BEATS: usize = 3;
/// The wings of a bird in its place beat more slowly than those of one that gets somewhere.
pub(crate) const SLOWLY: f32 = 0.8;
/// How long it preens, how long it needs for one pick at the ground, and for a flick of its tail.
const PREENS: [f32; 2] = [2.6, 4.6];
const PECK: f32 = 1.1;
const FLICK: f32 = 0.55;
const HOP: f32 = 0.62;
const BLINK: f32 = 0.24;
/// How long the eyes are open: at least, and how much longer on average.
const OPEN: [f32; 2] = [2.5, 4.5];
/// Breaths per second, and how much wider and narrower the chest gets.
const BREATHS: [f32; 2] = [0.27, 0.38];
const BREATH: f32 = 0.03;
/// How a bird sways over its feet while it does nothing else, and how its tail goes up and down. Each of these waves takes about so
/// many seconds, and goes so many degrees to each side.
const SWAYS: [[f32; 2]; 3] = [[9.0, 0.5], [5.5, 0.35], [3.4, 0.2]];
const TAIL: [[f32; 2]; 2] = [[6.5, 0.6], [2.9, 0.5]];
/// Its head is still for so many seconds, and then it turns a little in this time. It nods and turns by these degrees at most.
const HOLDS: [f32; 2] = [1.3, 4.6];
const SETTLES: f32 = 0.45;
const SETTLED: [f32; 2] = [2.5, 4.5];
/// How much the strongest gust makes it lean, and how much that lifts its tail, in degrees.
const GUST: [f32; 2] = [0.9, 2.0];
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
    /// From 0 to 1.
    fn at(&self, since: f32) -> f32 {
        let [first, last] = self.ease;
        soft(since / first) * (1.0 - soft((since - self.long + last) / last))
    }

    /// How much of the hop at its beginning and of the one at its end is over, from 0 to 1.
    fn hops(&self, since: f32) -> [f32; 2] {
        [since, since - self.long + HOP].map(|since| (since / HOP).clamp(0.0, 1.0))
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
    /// It hops so far at the beginning, in units, and back at the end.
    Sidle(Point),
    /// It beats its wings this many times, so often in a second.
    Beat(f32, f32),
}

const BEAT: usize = 5;

impl Doing {
    /// Its position in the list of things that a bird can choose from.
    fn kind(&self) -> usize {
        match self {
            Self::Look { .. } => 0,
            Self::Preen => 1,
            Self::Peck(_) => 2,
            Self::Flick => 3,
            Self::Hop | Self::Sidle(_) => 4,
            Self::Beat(..) => BEAT,
        }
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
    /// How much of each motion it shows.
    moves: Moves,
    /// How long after the beginning of the loop its own one begins.
    does: Vec<(Spell, Doing)>,
    blinks: Vec<f32>,
    /// When it shifts its weight, and by how many degrees it leans then.
    shift: (Spell, f32),
    /// When it looks up at a bird in the air, and how far its head turns and nods for that.
    glances: Vec<(Spell, [f32; 2])>,
    /// When it goes to another place.
    pub moves_to: Vec<Move>,
    breaths: f32,
    phase: f32,
    /// How often each of the [`SWAYS`] and of the waves of its [`TAIL`] comes in a loop, and where it begins.
    sways: [[f32; 2]; SWAYS.len()],
    tail: [[f32; 2]; TAIL.len()],
    /// How its head nods and turns from each of these moments on, while it does nothing else, in degrees.
    heads: Vec<(f32, [f32; 2])>,
    /// Whether it breathes and sways in steps.
    steps: bool,
}

impl Idle {
    /// Does nothing but what it always does.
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
        let lean = side * dice.between(LEAN[0], LEAN[1]);
        let breaths = (dice.between(BREATHS[0], BREATHS[1]) * long).round();
        let phase = dice.roll();
        let mut wave = |[takes, _]: [f32; 2]| {
            let times = (long / takes * dice.between(0.85, 1.15)).round();
            [times.max(1.0), dice.roll()]
        };
        let (sways, tail) = (SWAYS.map(&mut wave), TAIL.map(&mut wave));
        let mut heads = Vec::new();
        let mut at = 0.0;
        while heads.is_empty() || at < long - HOLDS[0] {
            heads.push((at, SETTLED.map(|most| dice.between(-most, most))));
            at += dice.between(HOLDS[0], HOLDS[1]);
        }
        Self {
            long,
            moves,
            does: Vec::new(),
            blinks,
            shift: (shift, lean),
            glances: Vec::new(),
            breaths: breaths.max(1.0),
            phase,
            sways,
            tail,
            heads,
            steps: false,
            moves_to: Vec::new(),
        }
    }

    /// For a bird that flies somewhere. It holds its head still unless it looks somewhere.
    pub fn in_flight(mut self) -> Self {
        self.heads.clear();
        self
    }

    /// For a GIF, see [`gif::step`]. What it does now and then stays as it is.
    pub fn in_steps(&mut self) {
        self.steps = true;
    }

    /// The moment whose small movements it shows at this one.
    pub fn step(&self, time: f32) -> f32 {
        match self.steps {
            true => gif::step(time),
            false => time,
        }
    }

    /// The wind pushes it a little, and lifts its tail. `wind` is as in [`Wind::at`](crate::Wind::at), and `forward` is 1 if it
    /// comes from behind, -1 if it comes from the front, and between them while the bird turns around.
    pub fn lean_with(&self, wind: f32, forward: f32, pose: &mut Pose) {
        let wind = wind.clamp(-2.0, 2.0);
        pose.lean += GUST[0] * wind * forward * self.moves.breathe;
        pose.tail += GUST[1] * wind * self.moves.tail;
    }

    /// What it always does. `time` is within the loop.
    fn always(&self, time: f32) -> Pose {
        let moves = &self.moves;
        let part = self.step(time) / self.long;
        let wave = |([times, begins], [_, far]): (&[f32; 2], [f32; 2])| {
            far * libm::sinf((times * part + begins) * TAU)
        };
        let mut pose = Pose {
            lean: self.sways.iter().zip(SWAYS).map(wave).sum::<f32>() * moves.breathe,
            tail: self.tail.iter().zip(TAIL).map(wave).sum::<f32>() * moves.tail,
            breath: BREATH * moves.breathe * libm::sinf((self.breaths * part + self.phase) * TAU),
            ..Pose::default()
        };
        // The first one begins with the loop.
        if let Some(now) = self.heads.iter().rposition(|(from, _)| *from <= time) {
            let (from, to) = self.heads[now];
            let (_, last) = self.heads[now.checked_sub(1).unwrap_or(self.heads.len() - 1)];
            let share = soft((time - from) / SETTLES);
            let [nod, turn] = [0, 1].map(|k| last[k] + (to[k] - last[k]) * share);
            (pose.nod, pose.turn) = (nod * moves.nod, turn * moves.look);
        }
        pose
    }

    /// It looks up at something in the air from then on, for some seconds. `turn` and `nod` are as in [`Pose`].
    pub fn glance(&mut self, from: f32, long: f32, turn: f32, nod: f32) {
        let ease = [0.5, 1.1];
        self.glances.push((Spell { from, long, ease }, [turn, nod]));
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
        let does = self.does.iter().map(|(spell, doing)| {
            let since = ahead(spell.from, time, self.long);
            match doing {
                Doing::Sidle(by) if since < spell.long => {
                    let [there, back] = spell.hops(since).map(in_the_air);
                    *by * (there - back)
                }
                _ => Point::default(),
            }
        });
        does.fold(moved.unwrap_or_default(), |sum, by| sum + by)
    }

    pub fn pose(&self, time: f32) -> Pose {
        let moves = &self.moves;
        let mut pose = self.always(time.rem_euclid(self.long));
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
                Doing::Sidle(_) => {
                    for part in spell.hops(since) {
                        hop(&mut pose, part, 0.6);
                    }
                }
                Doing::Beat(beats, row) => {
                    let (count, rest) = (since * beats, row + SPREADS - since * beats);
                    // They get faster at first, and slower at the end.
                    let late = |count: f32| (SPREADS - count).max(0.0).powi(2) / (2.0 * SPREADS);
                    let turns = count - SPREADS / 2.0 + late(count) - late(rest);
                    let share = soft(count / SPREADS) * soft(rest / SPREADS);
                    pose.flap(turns, moves.wings * share);
                }
            }
        }
        if let Some((_, hops)) = self.moved(time).filter(|(one, hops)| *hops < one.hops) {
            hop(&mut pose, hops.fract(), 0.6);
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
        pose
    }
}

fn flick(part: f32) -> f32 {
    match part < 0.3 {
        true => soft(part / 0.3),
        false => soft((1.0 - part) / 0.7),
    }
}

/// When a bird leaves the ground in a hop, and when it lands.
const PUSH: f32 = 0.28;
const LAND: f32 = 0.72;

/// How much of its way through the air is over.
fn in_the_air(part: f32) -> f32 {
    ((part - PUSH) / (LAND - PUSH)).clamp(0.0, 1.0)
}

/// Down, up in an arc, and down again when it lands.
fn hop(pose: &mut Pose, part: f32, height: f32) {
    if part < PUSH {
        pose.crouch += 0.07
            * height
            * smooth(part / (0.6 * PUSH))
            * (1.0 - smooth((part - 0.6 * PUSH) / (0.4 * PUSH)));
    } else if part < LAND {
        let air = (part - PUSH) / (LAND - PUSH);
        pose.hop += 0.20 * height * 4.0 * air * (1.0 - air);
        pose.lean += 1.5 * height * libm::sinf(air * TAU);
    } else {
        let after = (part - LAND) / (1.0 - LAND);
        pose.crouch += 0.06 * height * smooth(after / 0.3) * (1.0 - smooth((after - 0.3) / 0.7));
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
        let (can, long, ease, doing) = match (deed.does, deed.to) {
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
                (can.look, long, TURNS, Doing::Look { nod, turn, reach })
            }
            (Does::Preen, _) => (can.preen, deed.long.unwrap_or(PREENS), 0.8, Doing::Preen),
            (Does::Peck, _) => {
                let times = (deed.long.unwrap_or(2.0 * PECK).min(most) / PECK)
                    .round()
                    .max(1.0);
                (can.peck, PECK * times, 0.1, Doing::Peck(times))
            }
            (Does::Tail, _) => (can.flick, FLICK, 0.1, Doing::Flick),
            _ => (false, 0.0, 0.0, Doing::Flick),
        };
        if can {
            let long = long.min(most);
            self.does(deed.time, long, [ease.min(0.4 * long); 2], doing);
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

    fn does(&mut self, from: f32, long: f32, ease: [f32; 2], doing: Doing) {
        self.idle.does.push((Spell { from, long, ease }, doing));
    }

    /// Somewhere else than the last time.
    fn look(&self, last: [f32; 2], dice: &mut Dice) -> Doing {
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
            return Doing::Look {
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
        Doing::Look {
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
                    if let Doing::Look { nod, turn, .. } = look {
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
                let rate = SLOWLY * can.beat.expect("it has wings");
                let row = (1 + dice.below(MOST_BEATS)) as f32;
                let long = (row + SPREADS) / rate;
                one.does(now, long, [0.1; 2], Doing::Beat(rate, row));
                beats.push([now, long]);
                long
            }
        };
        one.busy.push([now, takes]);
        given.push((now, one.at));
    }
}
