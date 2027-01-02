//! The wind in a picture. There is only one, so that everything in it moves in the same air: gusts cross the picture at uneven
//! times, and between them there is a breeze that never quite stops. What moves in the wind decides how: wood bends slowly,
//! leaves flutter, and a cloud hardly cares.

use beaker_collage::geometry::Dice;

use crate::pace::ahead;

const TAU: f32 = std::f32::consts::TAU;

/// A gust is strongest after this time, and almost over after four times that, in seconds.
const RISES: f32 = 0.8;
/// After this time, nothing is left of it.
const LASTS: f32 = 9.0 * RISES;
/// How long it takes to cross the picture, in seconds.
const CROSSES: f32 = 1.6;
/// In this time, there is a strong gust, a weaker one, and sometimes a faint one between them, in seconds.
const ROUND: f32 = 12.0;
/// How strong they are. The strongest one of a loop is 1.
const STRONG: [f32; 2] = [0.6, 1.0];
const WEAKER: [f32; 2] = [0.4, 0.65];
const FAINT: f32 = 0.3;
/// How strong the breeze is at most, to either side, and how large the waves are that it consists of. The first one goes to and
/// fro about once in a [`ROUND`], and the last one five times.
const BREEZE: f32 = 0.4;
const WAVES: [f32; 5] = [0.5, 0.9, 1.0, 0.7, 0.5];

/// The wind in a loop.
#[derive(Debug, Clone)]
pub struct Wind {
    long: f32,
    pub(crate) strength: f32,
    from_left: bool,
    /// When each gust comes into the picture, and how strong it is.
    gusts: Vec<(f32, f32)>,
    waves: Vec<Wave>,
}

#[derive(Debug, Clone, Copy)]
struct Wave {
    size: f32,
    /// How often it goes to and fro in the loop.
    times: f32,
    begins: f32,
}

impl Wind {
    /// What the strength can be. 1 is usual, and at 0, nothing moves.
    pub const STRENGTHS: [f32; 2] = [0.0, 3.0];

    /// A strong gust doesn't come in the times `quiet`, from one moment to another one. It rather comes when none of the
    /// moments `begins` is near, which are those at which birds begin to do something.
    pub fn new(
        long: f32,
        strength: f32,
        begins: &[f32],
        quiet: &[[f32; 2]],
        dice: &mut Dice,
    ) -> Self {
        let rounds = (long / ROUND).round().max(1.0);
        let round = long / rounds;
        // How far everything else is from the top of a gust that comes at this time.
        let calm = |time: f32| {
            let top = time + RISES;
            let is_in = |[from, to]: &[f32; 2]| ahead(*from, top, long) <= ahead(*from, *to, long);
            if quiet.iter().any(is_in) {
                return -1.0;
            }
            let near = (begins.iter()).map(|at| ahead(*at, top, long).min(ahead(top, *at, long)));
            near.fold(long, f32::min)
        };
        let strongest = dice.below(rounds as usize);
        let mut gusts = Vec::new();
        for k in 0..rounds as usize {
            let some = [(); 6].map(|()| (k as f32 + dice.between(0.0, 0.4)) * round);
            let time = some
                .into_iter()
                .max_by(|a, b| calm(*a).total_cmp(&calm(*b)));
            let time = time.expect("there are six");
            let strong = dice.between(STRONG[0], STRONG[1]);
            gusts.push((time, if k == strongest { 1.0 } else { strong }));
            let later = dice.between(0.4, 0.6) * round;
            gusts.push((time + later, dice.between(WEAKER[0], WEAKER[1])));
            if dice.roll() < 0.5 {
                gusts.push((time + dice.between(0.4, 0.6) * later, FAINT));
            }
        }
        let waves = (1u8..).zip(WAVES).map(|(k, size)| Wave {
            size,
            times: ((f32::from(k) + dice.between(-0.35, 0.35)) * long / ROUND)
                .round()
                .max(1.0),
            begins: dice.roll(),
        });
        let mut waves = Vec::from_iter(waves);
        let some = (0..400).map(|k| swell(&waves, k as f32 / 400.0).abs());
        let most = some.fold(f32::MIN_POSITIVE, f32::max);
        for wave in &mut waves {
            wave.size *= BREEZE / most;
        }
        let wind = Self {
            long,
            strength: 1.0,
            from_left: dice.roll() < 0.5,
            gusts,
            waves,
        };
        wind.with(strength)
    }

    /// The same wind, but stronger or weaker.
    pub fn with(self, strength: f32) -> Self {
        Self {
            strength: strength.clamp(Self::STRENGTHS[0], Self::STRENGTHS[1]),
            ..self
        }
    }

    /// How strong it is at a moment and a place. `x` is 0 at the left edge of the picture and 1 at the right edge, and can be
    /// outside of it. 1 is the strongest gust of the usual strength, and at 0, everything is as it is in the picture. The
    /// breeze goes a little to both sides of that.
    pub fn at(&self, time: f32, x: f32) -> f32 {
        let time = time - self.later(x);
        let gust = |(from, strong): &(f32, f32)| {
            let first = ahead(*from, time, self.long);
            // In a short loop, the gust of the last time isn't over yet.
            let times = (0..).map(|k| first + k as f32 * self.long);
            let times = times.take_while(|since| *since < LASTS);
            let shape = |since: f32| {
                let part = since / RISES;
                part * part * libm::expf(2.0 * (1.0 - part))
            };
            strong * times.map(shape).sum::<f32>()
        };
        let gusts = self.gusts.iter().map(gust).sum::<f32>();
        self.strength * (gusts + swell(&self.waves, time / self.long))
    }

    /// How many seconds later than at the edge where it comes into the picture the wind is at a place. `x` is as for [`at`](Self::at).
    pub(crate) fn later(&self, x: f32) -> f32 {
        CROSSES * if self.from_left { x } else { 1.0 - x }
    }

    /// 1 if it blows to the right, and -1 if it blows to the left.
    pub fn side(&self) -> f32 {
        if self.from_left {
            1.0
        } else {
            -1.0
        }
    }
}

/// The breeze at a part of the loop.
fn swell(waves: &[Wave], part: f32) -> f32 {
    let wave = |wave: &Wave| wave.size * libm::sinf(TAU * (wave.times * part + wave.begins));
    waves.iter().map(wave).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pace::SECONDS;

    const LENGTHS: [f32; 6] = [2.0, 5.0, 12.0, 20.0, SECONDS, 90.0];

    fn wind(long: f32, seed: u64) -> Wind {
        Wind::new(long, 1.0, &[], &[], &mut Dice::new(seed))
    }

    #[test]
    fn it_never_jumps_and_ends_as_it_began() {
        for (seed, long) in (0..60).flat_map(|seed| LENGTHS.map(|long| (seed, long))) {
            let wind = wind(long, seed);
            for x in [-0.2, 0.0, 0.5, 1.3] {
                let mut last = wind.at(0.0, x);
                assert!((last - wind.at(long, x)).abs() < 1e-3);
                for k in 1..=(long * 50.0) as usize {
                    let next = wind.at(k as f32 / 50.0, x);
                    let off = (next - last).abs();
                    assert!(off < 0.12, "seed {seed}, {long} s: {last} {next}");
                    last = next;
                }
            }
        }
    }

    #[test]
    fn there_are_gusts_with_a_breeze_between_them() {
        for seed in 0..60 {
            let wind = wind(SECONDS, seed);
            assert!((6..=9).contains(&wind.gusts.len()));
            let all = Vec::from_iter((0..3600).map(|k| wind.at(k as f32 / 100.0, 0.3)));
            let most = all.iter().copied().fold(0.0, f32::max);
            assert!((0.7..1.7).contains(&most), "{most}");
            let least = all.iter().copied().fold(0.0, f32::min);
            assert!((-BREEZE - 0.01..0.0).contains(&least), "{least}");
            // Most of the time, only the breeze is there, and it moves.
            let calm = all.iter().filter(|now| now.abs() < BREEZE).count();
            assert!(calm * 2 > all.len(), "{calm}");
            let is_still = all.windows(200).any(|some| {
                let far = some.iter().map(|now| (now - some[0]).abs());
                far.fold(0.0, f32::max) < 0.002
            });
            assert!(!is_still, "seed {seed}");
        }
    }

    #[test]
    fn a_gust_crosses_the_picture() {
        for seed in 0..20 {
            let wind = wind(SECONDS, seed);
            let far = (1.0 + wind.side()) / 2.0;
            for k in 0..360 {
                let time = k as f32 / 10.0;
                let later = wind.at(time + CROSSES, far);
                assert!((wind.at(time, 1.0 - far) - later).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn strong_gusts_come_when_the_birds_rest() {
        let (quiet, begins) = ([[1.0, 4.0]], [6.0, 7.0, 14.0, 26.0]);
        let mut near = [0; 2];
        for seed in 0..100 {
            let calm = Wind::new(SECONDS, 1.0, &begins, &quiet, &mut Dice::new(seed));
            for (wind, near) in [calm, wind(SECONDS, seed)].iter().zip(&mut near) {
                let strong = wind.gusts.iter().filter(|(_, strong)| *strong > WEAKER[1]);
                let mut tops = strong.map(|(from, _)| (from + RISES) % SECONDS);
                let is_bad = |top: f32| {
                    (quiet[0][0]..quiet[0][1]).contains(&top)
                        || begins.iter().any(|at| (at - top).abs() < 0.5)
                };
                *near += usize::from(tops.any(is_bad));
            }
        }
        assert!(near[0] * 5 < near[1], "{near:?}");
    }

    #[test]
    fn without_strength_nothing_moves() {
        let wind = Wind::new(SECONDS, 0.0, &[], &[], &mut Dice::new(1));
        assert!((0..360).all(|k| wind.at(k as f32 / 10.0, 0.5) == 0.0));
    }

    #[test]
    fn it_is_the_same_on_every_device() {
        let wind = wind(SECONDS, 1);
        let some = [0.0, 7.3, 21.9, 35.5].map(|time| wind.at(time, 0.4).to_bits());
        let wanted = [1042050618, 1042115813, 1048994805, 1048875416];
        assert_eq!(some, wanted, "not even the last bit differs");
    }
}
