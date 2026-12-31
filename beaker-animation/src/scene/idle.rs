//! What a bird does while nothing happens: it breathes, looks somewhere else now and then, blinks, shifts its weight, flicks
//! its tail, preens or picks at the ground. All of this happens at irregular times, and rarely in two birds at once. When
//! another bird flies up, it raises its head.

use beaker_collage::geometry::Dice;

use crate::skin::{smooth, Pose};

const TAU: f32 = std::f32::consts::TAU;

/// Something that takes a while and is over again: when it begins and ends, and how long it takes to begin and to end.
#[derive(Debug, Clone, Copy)]
struct Spell {
    from: f32,
    to: f32,
    ease: [f32; 2],
}

impl Spell {
    /// From 0 to 1.
    fn at(&self, time: f32) -> f32 {
        let [first, last] = self.ease;
        smooth((time - self.from) / first) * (1.0 - smooth((time - self.to + last) / last))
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
    /// It raises its bill, which trembles.
    Sing,
    /// It picks at the ground this many times.
    Peck(f32),
}

#[derive(Debug, Clone)]
pub(crate) struct Idle {
    seconds: f32,
    does: Vec<(Spell, Doing)>,
    blinks: Vec<f32>,
    flicks: Vec<f32>,
    /// When it shifts its weight, and by how many degrees it leans then.
    shifts: Vec<(Spell, f32)>,
    /// When it looks up at a bird in the air, and how far its head turns and nods for that.
    glances: Vec<(Spell, [f32; 2])>,
    breaths: f32,
    phase: f32,
}

/// What the photo shows the bird doing, and what it goes on to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Mood {
    #[default]
    Calm,
    /// It holds its head still and has its eyes closed or its bill in its plumage, so it only breathes.
    Asleep,
    Eats,
    Preens,
    Sings,
}

/// What a bird can do in its place.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Can {
    pub preen: bool,
    pub peck: bool,
    pub mood: Mood,
    /// It looks at us, and turns its head to both sides instead of up and down.
    pub looks_at_us: bool,
}

impl Idle {
    pub fn new(can: Can, seconds: f32, dice: &mut Dice) -> Self {
        let mut does = Vec::new();
        let mut blinks = Vec::new();
        // It has done nothing for a while when the loop begins, and again when it ends.
        let mut at = dice.between(0.2, 2.6);
        // How likely it preens and picks at the ground.
        let [preens, pecks] = match can.mood {
            Mood::Preens => [0.75, 0.0],
            Mood::Eats => [0.0, 0.8],
            _ => [0.16, 0.18],
        };
        let (preens, pecks) = (
            if can.preen { preens } else { 0.0 },
            if can.peck { pecks } else { 0.0 },
        );
        while at < seconds - 1.6 && can.mood != Mood::Asleep {
            let roll = dice.roll();
            let long = if can.mood == Mood::Sings && roll < 0.7 {
                let long = dice.between(1.2, 2.2);
                does.push((
                    Spell {
                        from: at,
                        to: at + long,
                        ease: [0.2, 0.3],
                    },
                    Doing::Sing,
                ));
                long
            } else if roll < preens {
                let long = dice.between(1.8, 3.2);
                does.push((
                    Spell {
                        from: at,
                        to: at + long,
                        ease: [0.35, 0.45],
                    },
                    Doing::Preen,
                ));
                long
            } else if roll < preens + pecks {
                let times = (1 + dice.below(2)) as f32;
                let long = 0.75 * times + 0.1;
                does.push((
                    Spell {
                        from: at,
                        to: at + long,
                        ease: [0.1, 0.1],
                    },
                    Doing::Peck(times),
                ));
                long
            } else {
                let long = dice.between(0.9, 2.8);
                let look = if can.looks_at_us {
                    Doing::Look {
                        nod: dice.between(-6.0, 6.0),
                        turn: dice.between(9.0, 21.0) * if dice.roll() < 0.5 { -1.0 } else { 1.0 },
                        reach: 0.0,
                    }
                } else {
                    Doing::Look {
                        nod: dice.between(-13.0, 13.0),
                        turn: dice.between(-14.0, 20.0),
                        reach: dice.between(-0.01, 0.04),
                    }
                };
                let ease = [dice.between(0.13, 0.26), dice.between(0.15, 0.35)];
                does.push((
                    Spell {
                        from: at,
                        to: at + long,
                        ease,
                    },
                    look,
                ));
                if dice.roll() < 0.4 {
                    blinks.push(at);
                }
                long
            };
            at += long + dice.between(0.1, 2.4);
        }
        does.retain(|(spell, _)| spell.to < seconds - 0.05);
        let mut at = dice.between(0.5, 3.5);
        while at < seconds - 0.4 && can.mood != Mood::Asleep {
            blinks.push(at);
            at += dice.between(2.2, 5.5);
        }
        blinks.sort_by(f32::total_cmp);
        let flicks = match dice.roll() < 0.6 {
            true => vec![dice.between(0.05, 0.9) * seconds],
            false => Vec::new(),
        };
        let from = dice.between(0.05, 0.6) * seconds;
        let to = from + dice.between(2.0, 0.35 * seconds);
        let lean = dice.between(1.0, 2.2) * if dice.roll() < 0.5 { -1.0 } else { 1.0 };
        Self {
            seconds,
            does,
            blinks,
            flicks,
            shifts: vec![(
                Spell {
                    from,
                    to,
                    ease: [0.7, 0.8],
                },
                lean,
            )],
            glances: Vec::new(),
            breaths: (dice.between(0.45, 0.65) * seconds).round().max(1.0),
            phase: dice.roll(),
        }
    }

    /// It looks up at something in the air from then on, for some seconds. `turn` and `nod` are as in [`Pose`].
    pub fn glance(&mut self, from: f32, long: f32, turn: f32, nod: f32) {
        let ease = [0.35, 0.7];
        self.glances.push((
            Spell {
                from,
                to: from + long,
                ease,
            },
            [turn, nod],
        ));
    }

    pub fn pose(&self, time: f32) -> Pose {
        const BLINK: f32 = 0.22;
        const FLICK: f32 = 0.42;
        let time = time.rem_euclid(self.seconds);
        let mut pose = Pose::default();
        for (spell, doing) in &self.does {
            let share = spell.at(time);
            if share == 0.0 {
                continue;
            }
            match *doing {
                Doing::Look { nod, turn, reach } => {
                    (pose.nod, pose.turn, pose.reach) = (nod * share, turn * share, reach * share);
                    pose.lean += 0.1 * nod * share;
                }
                Doing::Sing => {
                    let gone = time - spell.from;
                    pose.nod = share * (-11.0 + 1.5 * libm::sinf(gone * 3.0 * TAU));
                    pose.reach = 0.02 * share;
                    pose.breath = 0.01 * share * libm::sinf(gone * 3.0 * TAU);
                }
                Doing::Preen => {
                    // Small quick movements of the bill, a few at a time.
                    let gone = time - spell.from;
                    let busy = smooth(3.0 * libm::sinf(gone * 0.9 * TAU) + 1.0);
                    pose.nod = share * (27.0 + 2.5 * busy * libm::sinf(gone * 1.8 * TAU));
                    pose.turn = share * 9.0;
                    pose.reach = -0.03 * share;
                }
                Doing::Peck(times) => {
                    let part = (time - spell.from) / (spell.to - spell.from) * times;
                    let part = part.clamp(0.0, times - 1e-3).fract();
                    let down = smooth(part / 0.32) * (1.0 - smooth((part - 0.6) / 0.4));
                    (pose.nod, pose.lean) = (20.0 * down, 17.0 * down);
                }
            }
        }
        for (spell, [turn, nod]) in &self.glances {
            let share = spell.at(time);
            let to = |from: f32, to: f32| from + (to - from) * share;
            pose.nod = to(pose.nod, *nod);
            pose.turn = to(pose.turn, *turn);
            pose.reach = to(pose.reach, 0.035);
            pose.lean = to(pose.lean, -2.0);
        }
        for (spell, lean) in &self.shifts {
            let share = spell.at(time);
            pose.lean += lean * share;
            pose.crouch += 0.018 * share;
        }
        let part = |starts: &[f32], takes: f32| {
            let mut parts = starts.iter().map(|start| (time - start) / takes);
            parts.rfind(|part| (0.0..1.0).contains(part))
        };
        // An eye closes faster than it opens.
        pose.blink = part(&self.blinks, BLINK).map_or(0.0, |part| match part < 0.35 {
            true => smooth(part / 0.35),
            false => smooth((1.0 - part) / 0.45),
        });
        pose.tail = part(&self.flicks, FLICK).map_or(0.0, |part| match part < 0.25 {
            true => 9.0 * smooth(part / 0.25),
            false => 9.0 * smooth((1.0 - part) / 0.75),
        });
        let breaths = self.breaths * time / self.seconds + self.phase;
        pose.breath += 0.013 * libm::sinf(breaths * TAU);
        pose
    }
}
