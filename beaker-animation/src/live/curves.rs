//! Numbers that change over time, from which a browser makes those of any moment.

/// How many numbers there are in a second before some are left out.
pub(super) const PER_SECOND: f32 = 40.0;
/// Of these, every 16th is enough for what is slow, and for the beats of a wing, all are needed.
pub(super) const STRIDES: [usize; 5] = [16, 8, 4, 2, 1];
/// One unit of the points has so many steps.
pub(super) const STEPS: f32 = 32.0;

/// A curve through these numbers, which are equally far apart in time and begin again after the last one (Catmull-Rom). `at` goes
/// from 0 to 1. `player.js` has the same.
pub(super) fn between(numbers: &[f32], at: f32) -> f32 {
    let count = numbers.len();
    if count == 1 {
        return numbers[0];
    }
    let at = at * count as f32;
    let (first, s) = (at.floor() as usize, at - at.floor());
    let [a, b, c, d] = [count - 1, 0, 1, 2].map(|k| numbers[(first + k) % count]);
    b + 0.5 * s * (c - a + s * (2.0 * a - 5.0 * b + 4.0 * c - d + s * (3.0 * (b - c) + d - a)))
}

/// As few numbers as are enough for a curve that is nowhere farther than `close` from these. `matters` says at which moments
/// somebody can see it. At the others, it does what is easiest.
pub(super) fn fewer(mut numbers: Vec<f32>, matters: &[bool], close: f32) -> Vec<i32> {
    let count = numbers.len();
    if let Some(first) = matters.iter().position(|matters| *matters) {
        let seen = Vec::from_iter((first..first + count).filter(|k| matters[k % count]));
        for (k, &from) in seen.iter().enumerate() {
            // Half of a gap is like the end before it, and the other half like the beginning after it.
            let to = seen.get(k + 1).copied().unwrap_or(first + count);
            for gap in from + 1..to {
                let near = if gap - from <= to - gap { from } else { to };
                numbers[gap % count] = numbers[near % count];
            }
        }
    }
    let whole = |number: f32| (number * STEPS).round() as i32;
    let (least, most) = numbers
        .iter()
        .fold((f32::MAX, f32::MIN), |(least, most), &number| {
            (least.min(number), most.max(number))
        });
    if most - least <= close {
        return vec![whole((least + most) / 2.0)];
    }
    for stride in STRIDES {
        let some = Vec::from_iter(numbers.iter().copied().step_by(stride));
        let is_close = |k: usize| {
            let off = between(&some, k as f32 / count as f32) - numbers[k];
            !matters[k] || off.abs() <= close
        };
        if stride == 1 || (0..count).all(is_close) {
            return Vec::from_iter(some.into_iter().map(whole));
        }
    }
    unreachable!("the last stride is 1")
}
